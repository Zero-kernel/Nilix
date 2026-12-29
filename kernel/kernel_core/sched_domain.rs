//! Topology-Aware SMP `sched_domain` Hierarchy & `util_clamp`-Aware Placement
//!
//! Builds a 3-tier Linux-style scheduling domain hierarchy from CPUID (`0x1F` /
//! `0x0B` / `0x01`) and ACPI SRAT NUMA topology:
//! - [`SchedDomainLevel::Smt`]: Simultaneous Multithreading (Hyper-Threading) siblings
//!   sharing a physical core
//! - [`SchedDomainLevel::Mc`]: Multi-Core peers sharing an L3 Last-Level Cache (LLC)
//! - [`SchedDomainLevel::Numa`]: Cross-LLC / cross-NUMA-node system domain
//!
//! # Lock & Performance Discipline
//! - All per-CPU topology entries are stored in a fixed 64-entry atomic table
//!   (`CPU_TOPOLOGY`) — zero heap allocation, zero locks on tick/wakeup/selection
//!   paths, and 100% safe to read from IRQ or scheduler contexts.
//! - Topology writers serialize changes during bring-up or from process
//!   context. Never register or reconfigure a CPU from an interrupt handler.
//! - Placement prefers idle physical cores (all SMT siblings idle) within the
//!   local LLC before falling back to idle SMT siblings, remote LLCs, or remote
//!   NUMA nodes, while honoring task + system `util_clamp` (`uclamp_min` / `uclamp_max`).

use core::sync::atomic::{AtomicU64, Ordering};

/// Maximum logical CPUs represented in the `u64` topology bitmasks.
pub const MAX_TOPOLOGY_CPUS: usize = 64;

/// Normalized full CPU compute capacity (matches Linux `SCHED_CAPACITY_SCALE`).
pub const SCHED_CAPACITY_SCALE: u16 = 1024;

/// Scheduling domain hierarchy levels ordered bottom-up (lowest migration cost first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedDomainLevel {
    /// Hyper-Thread / SMT siblings sharing one physical core.
    Smt,
    /// Multi-Core peers sharing one Last-Level Cache (L3 / LLC).
    Mc,
    /// Cross-LLC / cross-NUMA-node domain.
    Numa,
}

impl SchedDomainLevel {
    /// Minimum queue-length imbalance required to justify migrating a Ready task
    /// across this domain level (cheaper intra-LLC, more conservative cross-NUMA).
    #[inline]
    pub const fn imbalance_threshold(self, base_threshold: usize) -> usize {
        let base = if base_threshold == 0 {
            1
        } else {
            base_threshold
        };
        match self {
            Self::Smt => 1,
            Self::Mc => base,
            Self::Numa => base.saturating_mul(2),
        }
    }
}

/// Compact per-CPU topology identity packed into a single lock-free `AtomicU64`.
///
/// Bit layout:
/// - `[0..12]`: `smt_id` (12 bits)
/// - `[12..24]`: `core_id` (12 bits)
/// - `[24..36]`: `llc_id` (12 bits)
/// - `[36..48]`: `numa_node` (12 bits)
/// - `[48..60]`: `capacity` (12 bits, `1..=1024`, 0 => default `1024`)
/// - `[63]`: `valid` bit (1 when explicitly populated by CPUID/SRAT)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTopology {
    pub smt_id: u16,
    pub core_id: u16,
    pub llc_id: u16,
    pub numa_node: u16,
    pub capacity: u16,
}

impl CpuTopology {
    #[inline]
    pub const fn default_for_cpu(cpu_id: usize) -> Self {
        Self {
            smt_id: 0,
            core_id: (cpu_id & 0x0fff) as u16,
            llc_id: 0,
            numa_node: 0,
            capacity: SCHED_CAPACITY_SCALE,
        }
    }

    #[inline]
    const fn pack(self) -> u64 {
        let smt = (self.smt_id as u64) & 0x0fff;
        let core = (self.core_id as u64) & 0x0fff;
        let llc = (self.llc_id as u64) & 0x0fff;
        let numa = (self.numa_node as u64) & 0x0fff;
        let cap = if self.capacity == 0 {
            SCHED_CAPACITY_SCALE as u64
        } else if self.capacity > SCHED_CAPACITY_SCALE {
            SCHED_CAPACITY_SCALE as u64
        } else {
            self.capacity as u64
        };
        (1u64 << 63) | (cap << 48) | (numa << 36) | (llc << 24) | (core << 12) | smt
    }

    #[inline]
    const fn unpack(raw: u64, cpu_id: usize) -> Self {
        if (raw & (1u64 << 63)) == 0 {
            return Self::default_for_cpu(cpu_id);
        }
        let cap = ((raw >> 48) & 0x0fff) as u16;
        Self {
            smt_id: (raw & 0x0fff) as u16,
            core_id: ((raw >> 12) & 0x0fff) as u16,
            llc_id: ((raw >> 24) & 0x0fff) as u16,
            numa_node: ((raw >> 36) & 0x0fff) as u16,
            capacity: if cap == 0 { SCHED_CAPACITY_SCALE } else { cap },
        }
    }
}

static CPU_TOPOLOGY: [AtomicU64; MAX_TOPOLOGY_CPUS] =
    [const { AtomicU64::new(0) }; MAX_TOPOLOGY_CPUS];

// Serialize moves between cores so concurrent registrations cannot lose peers.
// Readers take no locks. Each row describes a complete core, with an implicit
// self bit so an unregistered CPU defaults to a singleton. Online state and
// task affinity can change independently and do not belong in this table.
static TOPOLOGY_WRITER: spin::Mutex<()> = spin::Mutex::new(());
static SMT_SIBLINGS: [AtomicU64; MAX_TOPOLOGY_CPUS] =
    [const { AtomicU64::new(0) }; MAX_TOPOLOGY_CPUS];

fn publish_siblings(mask: u64) {
    let mut rem = mask;
    while rem != 0 {
        let cpu = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        SMT_SIBLINGS[cpu].store(mask, Ordering::Release);
    }
}

fn update_cpu_topology(cpu: usize, update: impl FnOnce(CpuTopology) -> CpuTopology) {
    if cpu >= MAX_TOPOLOGY_CPUS {
        return;
    }
    let _writer = TOPOLOGY_WRITER.lock();
    let old = cpu_topology(cpu);
    let raw = update(old).pack();
    // Compare the canonical 12-bit identities that readers actually observe.
    let new = CpuTopology::unpack(raw, cpu);
    let core = |t: CpuTopology| (t.numa_node, t.llc_id, t.core_id);
    if core(old) != core(new) {
        let mut joined = bit(cpu);
        for other in 0..MAX_TOPOLOGY_CPUS {
            if other != cpu && core(cpu_topology(other)) == core(new) {
                joined |= bit(other);
            }
        }
        // A reader racing a move may see different generations across rows.
        // Publish both groups before making the new topology entry visible.
        publish_siblings(smt_sibling_mask(cpu, !bit(cpu)));
        publish_siblings(joined);
    }
    CPU_TOPOLOGY[cpu].store(raw, Ordering::Release);
}

/// Register or update topology metadata for `cpu_id`.
#[inline]
pub fn register_cpu_topology(cpu_id: usize, topo: CpuTopology) {
    update_cpu_topology(cpu_id, |_| topo);
}

#[cfg(test)]
static TOPOLOGY_READS: AtomicU64 = AtomicU64::new(0);

/// Read the topology entry for `cpu_id` (falls back to flat single-LLC core-per-CPU).
#[inline]
pub fn cpu_topology(cpu_id: usize) -> CpuTopology {
    #[cfg(test)]
    TOPOLOGY_READS
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("test probe count overflow");

    if cpu_id < MAX_TOPOLOGY_CPUS {
        CpuTopology::unpack(CPU_TOPOLOGY[cpu_id].load(Ordering::Acquire), cpu_id)
    } else {
        CpuTopology::default_for_cpu(cpu_id)
    }
}

/// Update only the NUMA node assignment for `cpu_id` (e.g., from ACPI SRAT parsing)
/// while preserving previously discovered SMT/Core/LLC/capacity fields.
pub fn set_cpu_numa_node(cpu_id: usize, numa_node: u16) {
    update_cpu_topology(cpu_id, |topo| CpuTopology {
        numa_node: numa_node & 0x0fff,
        ..topo
    });
}

/// Update only the relative compute capacity for `cpu_id` (`1..=1024`).
pub fn set_cpu_capacity(cpu_id: usize, capacity: u16) {
    update_cpu_topology(cpu_id, |topo| CpuTopology {
        capacity: capacity.clamp(1, SCHED_CAPACITY_SCALE),
        ..topo
    });
}

/// Reset all topology entries back to defaults (for hosted tests).
#[cfg(test)]
pub fn reset_topology_for_test() {
    let _writer = TOPOLOGY_WRITER.lock();
    for (slot, siblings) in CPU_TOPOLOGY.iter().zip(&SMT_SIBLINGS) {
        siblings.store(0, Ordering::Release);
        slot.store(0, Ordering::Release);
    }
}

/// Decode x86-64 CPUID leaf `0x1F` / `0x0B` extended topology into [`CpuTopology`]
/// and register it for `cpu_id`.
pub fn detect_and_register_current_cpu_topology(cpu_id: usize, fallback_apic_id: u32) {
    if cpu_id >= MAX_TOPOLOGY_CPUS {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        let max_leaf = unsafe { __cpuid(0) }.eax;
        let topo_leaf = if max_leaf >= 0x1F && (unsafe { __cpuid_count(0x1F, 0) }.ebx & 0xffff) != 0
        {
            Some(0x1F)
        } else if max_leaf >= 0x0B && (unsafe { __cpuid_count(0x0B, 0) }.ebx & 0xffff) != 0 {
            Some(0x0B)
        } else {
            None
        };

        let mut smt_shift: u32 = 0;
        let mut core_shift: u32 = 0;
        let mut x2apic_id: u32 = fallback_apic_id;

        if let Some(leaf) = topo_leaf {
            for subleaf in 0..8u32 {
                let res = unsafe { __cpuid_count(leaf, subleaf) };
                let level_type = (res.ecx >> 8) & 0xff;
                if level_type == 0 {
                    break;
                }
                x2apic_id = res.edx;
                let shift = res.eax & 0x1f;
                match level_type {
                    1 => smt_shift = shift,  // SMT level
                    2 => core_shift = shift, // Core level
                    _ => {}
                }
            }
            if core_shift < smt_shift {
                core_shift = smt_shift;
            }
        } else if max_leaf >= 1 {
            x2apic_id = (unsafe { __cpuid(1) }.ebx >> 24) & 0xff;
        }

        let smt_mask = if smt_shift == 0 {
            0
        } else {
            (1u32 << smt_shift.min(12)) - 1
        };
        let smt_id = (x2apic_id & smt_mask) as u16;
        let core_raw = x2apic_id >> smt_shift.min(31);
        let core_bits = core_shift.saturating_sub(smt_shift).min(12);
        let core_id = if core_bits == 0 {
            (core_raw & 0x0fff) as u16
        } else {
            (core_raw & ((1u32 << core_bits) - 1)) as u16
        };
        let llc_id = ((x2apic_id >> core_shift.min(31)) & 0x0fff) as u16;
        update_cpu_topology(cpu_id, |prev| CpuTopology {
            smt_id,
            core_id,
            llc_id,
            ..prev
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = fallback_apic_id;
        register_cpu_topology(cpu_id, CpuTopology::default_for_cpu(cpu_id));
    }
}

#[inline]
const fn bit(cpu: usize) -> u64 {
    if cpu < 64 {
        1u64 << cpu
    } else {
        0
    }
}

/// Bitmask of online CPUs sharing the same physical core (SMT siblings) as `cpu`.
pub fn smt_sibling_mask(cpu: usize, online_mask: u64) -> u64 {
    if cpu >= MAX_TOPOLOGY_CPUS {
        return 0;
    }
    (SMT_SIBLINGS[cpu].load(Ordering::Acquire) | bit(cpu)) & online_mask
}

/// Bitmask of online CPUs sharing the same Last-Level Cache (L3 / LLC) as `cpu`.
pub fn llc_domain_mask(cpu: usize, online_mask: u64) -> u64 {
    if cpu >= MAX_TOPOLOGY_CPUS {
        return 0;
    }
    let me = cpu_topology(cpu);
    let mut mask = 0u64;
    let mut rem = online_mask;
    while rem != 0 {
        let other = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let t = cpu_topology(other);
        if t.numa_node == me.numa_node && t.llc_id == me.llc_id {
            mask |= bit(other);
        }
    }
    mask
}

/// Bitmask of online CPUs on the same NUMA node as `cpu`.
pub fn numa_domain_mask(cpu: usize, online_mask: u64) -> u64 {
    if cpu >= MAX_TOPOLOGY_CPUS {
        return 0;
    }
    let me = cpu_topology(cpu);
    let mut mask = 0u64;
    let mut rem = online_mask;
    while rem != 0 {
        let other = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let t = cpu_topology(other);
        if t.numa_node == me.numa_node {
            mask |= bit(other);
        }
    }
    mask
}

/// Returns the domain span bitmask for `cpu` at `level`.
#[inline]
pub fn domain_span(cpu: usize, level: SchedDomainLevel, online_mask: u64) -> u64 {
    match level {
        SchedDomainLevel::Smt => smt_sibling_mask(cpu, online_mask),
        SchedDomainLevel::Mc => llc_domain_mask(cpu, online_mask),
        SchedDomainLevel::Numa => online_mask,
    }
}

/// Returns `true` iff `cpu` AND every online SMT sibling on the same physical core are idle.
#[inline]
pub fn is_physical_core_idle(
    cpu: usize,
    online_mask: u64,
    is_idle: &impl Fn(usize) -> bool,
) -> bool {
    let mut siblings = smt_sibling_mask(cpu, online_mask);
    if siblings == 0 {
        return is_idle(cpu);
    }
    while siblings != 0 {
        let s = siblings.trailing_zeros() as usize;
        siblings &= siblings - 1;
        if !is_idle(s) {
            return false;
        }
    }
    true
}

#[inline]
fn for_each_staggered_in_mask(mask: u64, start_cpu: usize, mut f: impl FnMut(usize)) {
    if mask == 0 {
        return;
    }
    let start = if start_cpu < 64 { start_cpu } else { 0 };
    let upper = if start == 63 {
        0
    } else {
        mask & (!0u64 << (start + 1))
    };
    let lower = mask & !upper;
    for mut half in [upper, lower] {
        while half != 0 {
            let cpu = half.trailing_zeros() as usize;
            half &= half - 1;
            f(cpu);
        }
    }
}

/// Lazily sample each online CPU at most once per placement, including peers
/// outside the task's affinity. Reuse the advisory hints across domains and
/// capacity passes, even when a core has many idle siblings.
fn idle_probe(is_idle: impl Fn(usize) -> bool) -> impl FnMut(u64) -> bool {
    let mut idle = 0u64;
    let mut busy = 0u64;
    move |mask| {
        if mask & busy != 0 {
            return false;
        }
        let mut rem = mask & !idle;
        while rem != 0 {
            let cpu = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if !is_idle(cpu) {
                busy |= bit(cpu);
                return false;
            }
            idle |= bit(cpu);
        }
        true
    }
}

/// Search `domain_mask` for the best idle/halted CPU respecting:
/// 1. `uclamp_min` capacity fitness (`cpu.capacity >= eff_uclamp_min`)
/// 2. Idle physical core (all SMT siblings idle) over idle hyperthread sibling
/// 3. Warm polling empty idle > empty idle > shortest-queue idle/halted
#[allow(clippy::too_many_arguments)]
fn pick_idle_in_domain(
    domain_mask: u64,
    online_mask: u64,
    start_cpu: usize,
    exclude_cpu: Option<usize>,
    eff_uclamp_min: u32,
    require_fit: bool,
    all_idle: &mut impl FnMut(u64) -> bool,
    is_halted: &impl Fn(usize) -> bool,
    is_polling: &impl Fn(usize) -> bool,
    queue_len: &impl Fn(usize) -> usize,
) -> Option<usize> {
    if domain_mask == 0 {
        return None;
    }
    let mut best_core_polling: Option<usize> = None;
    let mut best_core_empty: Option<usize> = None;
    let mut best_smt_polling: Option<usize> = None;
    let mut best_smt_empty: Option<usize> = None;
    let mut best_idle_or_halted: Option<(usize, bool, bool, usize, bool, bool)> = None;

    for_each_staggered_in_mask(domain_mask, start_cpu, |cpu| {
        if exclude_cpu == Some(cpu) {
            return;
        }
        let idle = all_idle(bit(cpu));
        let halted = !idle && is_halted(cpu);
        if !idle && !halted {
            return;
        }
        let cap = cpu_topology(cpu).capacity as u32;
        let fits_uclamp = cap >= eff_uclamp_min;
        if require_fit && !fits_uclamp {
            return;
        }
        let core_idle = idle && all_idle(smt_sibling_mask(cpu, online_mask));
        let len = queue_len(cpu);
        let polling = is_polling(cpu);

        if fits_uclamp && idle && len == 0 {
            if core_idle {
                if polling && best_core_polling.is_none() {
                    best_core_polling = Some(cpu);
                }
                if best_core_empty.is_none() {
                    best_core_empty = Some(cpu);
                }
            } else {
                if polling && best_smt_polling.is_none() {
                    best_smt_polling = Some(cpu);
                }
                if best_smt_empty.is_none() {
                    best_smt_empty = Some(cpu);
                }
            }
        }

        let cand = (cpu, fits_uclamp, core_idle, len, idle, polling);
        let better = match best_idle_or_halted {
            None => true,
            Some((_, b_fit, b_core, b_len, b_idle, b_poll)) => {
                (fits_uclamp && !b_fit)
                    || (fits_uclamp == b_fit && core_idle && !b_core)
                    || (fits_uclamp == b_fit && core_idle == b_core && len < b_len)
                    || (fits_uclamp == b_fit
                        && core_idle == b_core
                        && len == b_len
                        && idle
                        && !b_idle)
                    || (fits_uclamp == b_fit
                        && core_idle == b_core
                        && len == b_len
                        && idle == b_idle
                        && polling
                        && !b_poll)
            }
        };
        if better {
            best_idle_or_halted = Some(cand);
        }
    });

    best_core_polling
        .or(best_core_empty)
        .or(best_smt_polling)
        .or(best_smt_empty)
        .or_else(|| best_idle_or_halted.map(|(cpu, ..)| cpu))
}

/// Topology-aware + `util_clamp`-aware CPU placement for newly spawned work.
///
/// Search order:
/// 1. Keep `preferred_cpu` if allowed, its physical core is idle, and its capacity
///    satisfies `eff_uclamp_min`.
/// 2. Search `same LLC` -> `same NUMA` -> `all online` for an idle physical core
///    (then idle SMT sibling / halted CPU) satisfying `eff_uclamp_min`.
///    Background tasks clamped to `eff_uclamp_max <= 256` avoid waking remote
///    NUMA nodes when an eligible CPU exists in the local LLC.
/// 3. Saturated fallback: pick the least-loaded eligible CPU (preferring CPUs
///    fitting `eff_uclamp_min`) when imbalance exceeds the domain threshold.
#[allow(clippy::too_many_arguments)]
pub fn select_topology_target_cpu(
    online_mask: u64,
    preferred_cpu: usize,
    allowed_cpus: u64,
    base_imbalance_threshold: usize,
    task_uclamp_min: u32,
    task_uclamp_max: u32,
    is_idle: impl Fn(usize) -> bool,
    is_halted: impl Fn(usize) -> bool,
    is_polling: impl Fn(usize) -> bool,
    queue_len: impl Fn(usize) -> usize,
) -> Option<usize> {
    let eligible = if allowed_cpus == 0 {
        online_mask
    } else {
        online_mask & allowed_cpus
    };
    if eligible == 0 {
        return None;
    }
    let (eff_min, eff_max) =
        crate::sched_policy::effective_uclamp(task_uclamp_min, task_uclamp_max);
    let preferred_allowed = preferred_cpu < 64 && (eligible & bit(preferred_cpu)) != 0;
    let mut all_idle = idle_probe(is_idle);
    if preferred_allowed
        && all_idle(smt_sibling_mask(preferred_cpu, online_mask))
        && (cpu_topology(preferred_cpu).capacity as u32) >= eff_min
    {
        return Some(preferred_cpu);
    }

    let llc_mask = llc_domain_mask(preferred_cpu, online_mask) & eligible;
    let numa_mask = numa_domain_mask(preferred_cpu, online_mask) & eligible;

    // Background low-uclamp_max tasks pack within local LLC instead of waking remote NUMA CPUs.
    let pack_local_llc = eff_max <= 256 && llc_mask != 0;

    // Pass 1: strictly require `cpu.capacity >= eff_min`; Pass 2 (only if eff_min > 0
    // and no idle CPU satisfied capacity): relax capacity check while preserving domain order.
    let passes: &[bool] = if eff_min > 0 {
        &[true, false]
    } else {
        &[false]
    };
    for &require_fit in passes {
        // 1. Local LLC (best cache locality)
        if let Some(cpu) = pick_idle_in_domain(
            llc_mask,
            online_mask,
            preferred_cpu,
            Some(preferred_cpu),
            eff_min,
            require_fit,
            &mut all_idle,
            &is_halted,
            &is_polling,
            &queue_len,
        ) {
            return Some(cpu);
        }
        // If preferred itself is idle (even on a shared SMT sibling), keep it before leaving LLC.
        if preferred_allowed
            && all_idle(bit(preferred_cpu))
            && (!require_fit || (cpu_topology(preferred_cpu).capacity as u32) >= eff_min)
        {
            return Some(preferred_cpu);
        }
        if !pack_local_llc {
            // 2. Local NUMA node (other LLCs on same node)
            if let Some(cpu) = pick_idle_in_domain(
                numa_mask & !llc_mask,
                online_mask,
                preferred_cpu,
                Some(preferred_cpu),
                eff_min,
                require_fit,
                &mut all_idle,
                &is_halted,
                &is_polling,
                &queue_len,
            ) {
                return Some(cpu);
            }
            // 3. Remote NUMA nodes
            if let Some(cpu) = pick_idle_in_domain(
                eligible & !numa_mask,
                online_mask,
                preferred_cpu,
                Some(preferred_cpu),
                eff_min,
                require_fit,
                &mut all_idle,
                &is_halted,
                &is_polling,
                &queue_len,
            ) {
                return Some(cpu);
            }
        }
    }

    // Saturated fallback: least-loaded eligible CPU, preferring capacity >= eff_min.
    let search_mask = if pack_local_llc { llc_mask } else { eligible };
    let mut best: Option<(usize, bool, usize)> = None;
    for_each_staggered_in_mask(search_mask, preferred_cpu, |cpu| {
        let fit = (cpu_topology(cpu).capacity as u32) >= eff_min;
        let len = queue_len(cpu);
        let better = match best {
            None => true,
            Some((_, b_fit, b_len)) => (fit && !b_fit) || (fit == b_fit && len < b_len),
        };
        if better {
            best = Some((cpu, fit, len));
        }
    });
    let (least_cpu, least_fit, least_len) = best?;
    if !preferred_allowed {
        return Some(least_cpu);
    }
    let pref_fit = (cpu_topology(preferred_cpu).capacity as u32) >= eff_min;
    if least_fit && !pref_fit {
        return Some(least_cpu);
    }
    let preferred_len = queue_len(preferred_cpu);
    let threshold = if (llc_mask & bit(least_cpu)) != 0 {
        SchedDomainLevel::Mc.imbalance_threshold(base_imbalance_threshold)
    } else {
        SchedDomainLevel::Numa.imbalance_threshold(base_imbalance_threshold)
    };
    if least_cpu != preferred_cpu && least_len.saturating_add(threshold) < preferred_len {
        Some(least_cpu)
    } else {
        Some(preferred_cpu)
    }
}

/// Topology-aware wake-affine CPU selection for a freshly readied task.
///
/// Prefers `home_cpu` when free (warm cache/TLB), otherwise prefers an idle
/// physical core in the same LLC -> idle SMT sibling in same LLC -> same NUMA
/// -> remote NUMA, falling back to `home_cpu` under saturation.
#[allow(clippy::too_many_arguments)]
pub fn select_topology_wake_affine_cpu(
    online_mask: u64,
    home_cpu: usize,
    allowed_cpus: u64,
    task_uclamp_min: u32,
    task_uclamp_max: u32,
    is_idle: impl Fn(usize) -> bool,
    is_halted: impl Fn(usize) -> bool,
    queue_len: impl Fn(usize) -> usize,
) -> Option<usize> {
    let eligible = if allowed_cpus == 0 {
        online_mask
    } else {
        online_mask & allowed_cpus
    };
    if eligible == 0 {
        return None;
    }
    let (eff_min, _eff_max) =
        crate::sched_policy::effective_uclamp(task_uclamp_min, task_uclamp_max);
    let home_allowed = home_cpu < 64 && (eligible & bit(home_cpu)) != 0;
    let mut all_idle = idle_probe(is_idle);
    if home_allowed
        && (all_idle(bit(home_cpu)) || is_halted(home_cpu))
        && (cpu_topology(home_cpu).capacity as u32) >= eff_min
    {
        return Some(home_cpu);
    }

    let llc_mask = llc_domain_mask(home_cpu, online_mask) & eligible;
    let numa_mask = numa_domain_mask(home_cpu, online_mask) & eligible;
    let no_poll = |_: usize| false;

    let passes: &[bool] = if eff_min > 0 {
        &[true, false]
    } else {
        &[false]
    };
    for &require_fit in passes {
        if let Some(cpu) = pick_idle_in_domain(
            llc_mask,
            online_mask,
            home_cpu,
            Some(home_cpu),
            eff_min,
            require_fit,
            &mut all_idle,
            &is_halted,
            &no_poll,
            &queue_len,
        ) {
            return Some(cpu);
        }
        if let Some(cpu) = pick_idle_in_domain(
            numa_mask & !llc_mask,
            online_mask,
            home_cpu,
            Some(home_cpu),
            eff_min,
            require_fit,
            &mut all_idle,
            &is_halted,
            &no_poll,
            &queue_len,
        ) {
            return Some(cpu);
        }
        if let Some(cpu) = pick_idle_in_domain(
            eligible & !numa_mask,
            online_mask,
            home_cpu,
            Some(home_cpu),
            eff_min,
            require_fit,
            &mut all_idle,
            &is_halted,
            &no_poll,
            &queue_len,
        ) {
            return Some(cpu);
        }
    }
    if home_allowed {
        return Some(home_cpu);
    }
    let mut least: Option<(usize, usize)> = None;
    for_each_staggered_in_mask(eligible, home_cpu, |cpu| {
        let len = queue_len(cpu);
        if least.is_none_or(|(_, best_len)| len < best_len) {
            least = Some((cpu, len));
        }
    });
    least.map(|(cpu, _)| cpu)
}

/// Bottom-up topology-aware load-balance pair selector.
///
/// Scans scheduling domains in ascending migration-cost order (`Smt` -> `Mc` -> `Numa`)
/// and returns the first `(src_cpu, dst_cpu)` pair whose imbalance exceeds the
/// domain's threshold (`1` within SMT, `base_threshold` within LLC, `2 * base_threshold`
/// across LLC/NUMA). Keeps migrations cache-local whenever intra-LLC balancing suffices.
pub fn pick_domain_balance_pair(
    online_mask: u64,
    base_threshold: usize,
    queue_len: impl Fn(usize) -> usize,
) -> Option<(usize, usize)> {
    if online_mask.count_ones() < 2 {
        return None;
    }

    for level in [
        SchedDomainLevel::Smt,
        SchedDomainLevel::Mc,
        SchedDomainLevel::Numa,
    ] {
        let threshold = level.imbalance_threshold(base_threshold);
        let mut visited = 0u64;
        let mut best_pair: Option<(usize, usize, usize)> = None;

        let mut rem = online_mask;
        while rem != 0 {
            let seed = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if (visited & bit(seed)) != 0 {
                continue;
            }
            let span = domain_span(seed, level, online_mask);
            visited |= span;
            if span.count_ones() < 2 {
                continue;
            }
            let mut busiest: Option<(usize, usize)> = None;
            let mut idlest: Option<(usize, usize)> = None;
            let mut s = span;
            while s != 0 {
                let c = s.trailing_zeros() as usize;
                s &= s - 1;
                let len = queue_len(c);
                if busiest.is_none_or(|(_, bl)| len > bl) {
                    busiest = Some((c, len));
                }
                if idlest.is_none_or(|(_, il)| len < il) {
                    idlest = Some((c, len));
                }
            }
            if let (Some((src, bl)), Some((dst, il))) = (busiest, idlest) {
                if src != dst && bl > il.saturating_add(threshold) {
                    let delta = bl - il;
                    if best_pair.is_none_or(|(_, _, bd)| delta > bd) {
                        best_pair = Some((src, dst, delta));
                    }
                }
            }
        }
        if let Some((src, dst, _)) = best_pair {
            return Some((src, dst));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin::Mutex;

    static TOPO_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn place(
        wake: bool,
        online: u64,
        home: usize,
        allowed: u64,
        idle: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let never = |_| false;
        let empty = |_| 0;
        if wake {
            select_topology_wake_affine_cpu(online, home, allowed, 0, 1024, idle, never, empty)
        } else {
            select_topology_target_cpu(online, home, allowed, 2, 0, 1024, idle, never, never, empty)
        }
    }

    #[test]
    fn sibling_masks_follow_topology_online_state_and_affinity() {
        let _guard = TOPO_TEST_LOCK.lock();
        reset_topology_for_test();
        let select = |online, allowed| {
            [false, true].map(|wake| place(wake, online, 3, allowed, |cpu| matches!(cpu, 1 | 2)))
        };

        // CPU 0 is busy and outside affinity. It still makes CPU 1 a shared
        // core candidate, unless it goes offline. CPU 2 has a private core.
        register_cpu_topology(
            1,
            CpuTopology {
                core_id: 0x1000, // Canonicalizes to CPU 0's core.
                smt_id: 1,
                ..CpuTopology::default_for_cpu(1)
            },
        );
        assert_eq!(select(0b1111, 0b0110), [Some(2); 2]);
        assert_eq!(select(0b1110, 0b0110), [Some(1); 2]);
        assert_eq!(select(0b1111, 0b0010), [Some(1); 2]);
        assert_eq!(select(0b1101, 0b0010), [None; 2]);

        set_cpu_capacity(1, 512);
        assert_eq!(smt_sibling_mask(0, u64::MAX), 0b0011);
        set_cpu_numa_node(1, 1);
        assert_eq!(smt_sibling_mask(0, u64::MAX), 0b0001);
        assert_eq!(smt_sibling_mask(1, u64::MAX), 0b0010);
        set_cpu_numa_node(1, 0);
        assert_eq!(smt_sibling_mask(1, u64::MAX), 0b0011);
        assert_eq!(cpu_topology(1).capacity, 512);

        let original = cpu_topology(1);
        register_cpu_topology(
            1,
            CpuTopology {
                llc_id: 1,
                ..original
            },
        );
        assert_eq!(smt_sibling_mask(0, u64::MAX), 0b0001);
        register_cpu_topology(1, original);
        assert_eq!(smt_sibling_mask(0, u64::MAX), 0b0011);

        register_cpu_topology(0, CpuTopology::default_for_cpu(2));
        assert_eq!(smt_sibling_mask(1, u64::MAX), 0b0010);
        assert_eq!(smt_sibling_mask(2, u64::MAX), 0b0101);
        assert_eq!(smt_sibling_mask(0, 0b1110), 0b0100);
        reset_topology_for_test();
        assert_eq!(smt_sibling_mask(2, u64::MAX), 0b0100);
    }

    #[test]
    fn placement_bounds_topology_and_idle_reads_for_64_cpus() {
        let _guard = TOPO_TEST_LOCK.lock();
        reset_topology_for_test();
        for shared_core in [false, true] {
            if shared_core {
                for cpu in 1..MAX_TOPOLOGY_CPUS {
                    register_cpu_topology(cpu, CpuTopology::default_for_cpu(0));
                }
                assert_eq!(smt_sibling_mask(63, u64::MAX), u64::MAX);
            }

            // Busy preferred CPU, 63 idle candidates in the same LLC. Test
            // both the topology scan bound and the widest possible SMT group.
            for wake in [false, true] {
                let seen = core::cell::Cell::new(0u64);
                let idle = |cpu| {
                    assert_eq!(seen.get() & bit(cpu), 0, "repeated idle probe on CPU {cpu}");
                    seen.set(seen.get() | bit(cpu));
                    cpu != 63
                };
                TOPOLOGY_READS.store(0, Ordering::Relaxed);
                let picked = place(wake, u64::MAX, 63, 0, idle);
                assert_eq!(picked, Some(0));
                assert_eq!(seen.get(), u64::MAX);
                let reads = TOPOLOGY_READS.load(Ordering::Relaxed);
                assert!(
                    reads <= 4 * MAX_TOPOLOGY_CPUS as u64,
                    "{reads} topology reads"
                );
            }
        }
        reset_topology_for_test();
    }

    #[test]
    fn sched_domain_smt_llc_numa_placement_and_uclamp() {
        let _guard = TOPO_TEST_LOCK.lock();
        reset_topology_for_test();
        crate::sched_policy::reset_uclamp_sysctl_for_test();

        // Build a 2-node, 2-LLC, 4-CPU SMT topology:
        // Node 0 / LLC 0: Core 0 = (CPU 0, CPU 1), Core 1 = (CPU 2, CPU 3)
        // Node 1 / LLC 1: Core 0 = (CPU 4, CPU 5)
        register_cpu_topology(
            0,
            CpuTopology {
                smt_id: 0,
                core_id: 0,
                llc_id: 0,
                numa_node: 0,
                capacity: 1024,
            },
        );
        register_cpu_topology(
            1,
            CpuTopology {
                smt_id: 1,
                core_id: 0,
                llc_id: 0,
                numa_node: 0,
                capacity: 1024,
            },
        );
        register_cpu_topology(
            2,
            CpuTopology {
                smt_id: 0,
                core_id: 1,
                llc_id: 0,
                numa_node: 0,
                capacity: 1024,
            },
        );
        register_cpu_topology(
            3,
            CpuTopology {
                smt_id: 1,
                core_id: 1,
                llc_id: 0,
                numa_node: 0,
                capacity: 512,
            },
        );
        register_cpu_topology(
            4,
            CpuTopology {
                smt_id: 0,
                core_id: 0,
                llc_id: 1,
                numa_node: 1,
                capacity: 1024,
            },
        );
        register_cpu_topology(
            5,
            CpuTopology {
                smt_id: 1,
                core_id: 0,
                llc_id: 1,
                numa_node: 1,
                capacity: 1024,
            },
        );
        let online = 0b11_1111u64;
        assert_eq!(smt_sibling_mask(0, online), 0b00_0011);
        assert_eq!(llc_domain_mask(0, online), 0b00_1111);
        assert_eq!(numa_domain_mask(4, online), 0b11_0000);

        // 1. SMT sibling avoidance: CPU 0 is busy; CPU 1 is its SMT sibling (idle),
        //    CPU 2 & CPU 3 form an idle physical core in the same LLC.
        //    Must choose CPU 2 (idle physical core) over CPU 1 (busy core's SMT sibling)!
        let picked = select_topology_target_cpu(
            online,
            0,
            0,
            2,
            0,
            1024,
            |c| c != 0,
            |_| false,
            |_| false,
            |c| if c == 0 { 1 } else { 0 },
        );
        assert_eq!(picked, Some(2));

        // 2. Low uclamp_max (<= 256) packs within local LLC (Node 0) instead of waking
        //    idle remote NUMA Node 1 (CPUs 4/5) when Node 0 is busy.
        let bg_picked = select_topology_target_cpu(
            online,
            0,
            0,
            2,
            0,
            128,
            |c| c >= 4,
            |_| false,
            |_| false,
            |c| if c < 4 { 2 } else { 0 },
        );
        assert!(bg_picked.unwrap() < 4);

        // 3. High uclamp_min (768) rejects capacity-512 CPU 3 and picks capacity-1024 CPU 4.
        let hi_picked = select_topology_target_cpu(
            online,
            0,
            0,
            2,
            768,
            1024,
            |c| c == 3 || c == 4 || c == 5,
            |_| false,
            |_| false,
            |c| if c < 3 { 2 } else { 0 },
        );
        assert_eq!(hi_picked, Some(4));

        // 4. Bottom-up domain load balancing: intra-LLC imbalance of 3 (> 2) wins before
        //    cross-NUMA balancing; cross-NUMA requires delta > 4 (2 * base_threshold).
        let intra = pick_domain_balance_pair(online, 2, |c| match c {
            0 => 4,
            1 => 4,
            2 => 1,
            3 => 1,
            _ => 0,
        });
        assert!(matches!(intra, Some((0 | 1, 2 | 3))));

        // Cross-NUMA imbalance of 3 (<= 4) does NOT migrate across NUMA nodes;
        // imbalance of 5 (> 4) DOES migrate across NUMA nodes.
        let no_numa = pick_domain_balance_pair(online, 2, |c| if c < 4 { 3 } else { 0 });
        assert_eq!(no_numa, None);
        let yes_numa = pick_domain_balance_pair(online, 2, |c| if c < 4 { 5 } else { 0 });
        assert!(matches!(yes_numa, Some((0..=3, 4 | 5))));

        reset_topology_for_test();
    }
}
