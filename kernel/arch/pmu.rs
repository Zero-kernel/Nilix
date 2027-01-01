//! Architectural x86_64 Performance Monitoring Unit (PMU) driver.
//!
//! Probes CPUID leaf `0x0A` (Intel Architectural Performance Monitoring) to discover
//! general-purpose and fixed PMU counters, programs `LAPIC LVT_PERF` -> vector `0xF9`
//! for per-CPU overflow interrupts when supported, and cleanly degrades to RDTSC /
//! timer-tick sampling on virtualized TCG targets without hardware PMU counters.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use spin::{Mutex, Once};
use x86_64::instructions::interrupts;
use x86_64::registers::model_specific::Msr;

use crate::apic;

/// IDT vector reserved for LAPIC PMU counter overflow interrupts (below `0xFA` profile IPI).
pub const PMU_OVERFLOW_VECTOR: u8 = 0xF9;

const MSR_IA32_PMC0: u32 = 0x0C1;
const MSR_IA32_PERFEVTSEL0: u32 = 0x186;
const MSR_IA32_PERF_GLOBAL_STATUS: u32 = 0x38E;
const MSR_IA32_PERF_GLOBAL_CTRL: u32 = 0x38F;
const MSR_IA32_PERF_GLOBAL_OVF_CTRL: u32 = 0x390;

const PERFEVTSEL_USR: u64 = 1 << 16;
const PERFEVTSEL_OS: u64 = 1 << 17;
const PERFEVTSEL_INT: u64 = 1 << 20;
const PERFEVTSEL_EN: u64 = 1 << 22;

/// Intel SDM Vol. 3B §19.2.2: `IA32_PMC0` (`0x0C1`) only accepts 32-bit writes
/// (bits 63:32 MUST be 0 to avoid `#GP(0)`); bit 31 is sign-extended to `bit_width`.
const PMC0_MAX_PERIOD: u64 = 0x7FFF_FFFF;

/// Minimum hardware PMU overflow reload period. Prevents a caller passing
/// `sample_period = 1` on `CPU_CYCLES`/`INSTRUCTIONS` from inducing an
/// uninterruptible `PMU_OVERFLOW_VECTOR` IRQ storm that starves timer ticks
/// and SMP TLB shootdown ACKs.
pub const PMC0_MIN_PERIOD: u64 = 10_000;

/// Architectural PMU capabilities discovered from `CPUID.0Ah`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmuCapabilities {
    pub version: u8,
    pub num_gp_counters: u8,
    pub bit_width: u8,
    pub event_mask_len: u8,
    pub num_fixed_counters: u8,
    pub event_unavailable_mask: u8,
}

impl PmuCapabilities {
    pub const fn supports_overflow_irq(self) -> bool {
        self.version >= 2 && self.num_gp_counters >= 1 && self.bit_width >= 32
    }

    pub const fn counter_mask(self) -> u64 {
        if self.bit_width == 0 || self.bit_width >= 64 {
            u64::MAX
        } else {
            (1u64 << self.bit_width) - 1
        }
    }

    /// Check `CPUID.0Ah.EAX[31:24]` and `EBX` to verify an architectural event bit is available.
    pub const fn is_event_available(self, ebx_bit: u8) -> bool {
        if ebx_bit >= self.event_mask_len || ebx_bit >= 7 {
            return false;
        }
        (self.event_unavailable_mask & (1u8 << ebx_bit)) == 0
    }
}

/// Encode a negative 32-bit reload value for `MSR_IA32_PMC0` (`0x0C1`).
///
/// Guarantees bits 63:32 are strictly zero (avoiding `#GP(0)` on Intel PMU) and bit 31
/// is set (`period in 1..=0x7FFF_FFFF`) so hardware sign-extends to `bit_width`.
#[inline]
pub const fn encode_pmc0_reload(period: u64) -> u64 {
    let clamped = if period == 0 {
        1
    } else if period > PMC0_MAX_PERIOD {
        PMC0_MAX_PERIOD
    } else {
        period
    };
    (0u32.wrapping_sub(clamped as u32)) as u64
}

/// Active hardware configuration programmed into `IA32_PERFEVTSEL0` / `IA32_PMC0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PmuArmedConfig {
    evtsel: u64,
    reload_period: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PmuArmAction {
    /// First active event on this CPU: caller must program `IA32_PMC0`/`IA32_PERFEVTSEL0`.
    ProgramHardware,
    /// Identical `(evtsel, reload_period)` already armed: shared reference added.
    SharedExisting,
    /// Conflicting event type, privilege filters, or reload period (or refcount overflow).
    Conflict,
}

struct PmuSlotControl {
    active_count: u32,
    armed: Option<PmuArmedConfig>,
}

/// Per-CPU PMU arming state (each CPU owns its own `IA32_PMC0`, `IA32_PERFEVTSEL0`,
/// `IA32_PERF_GLOBAL_CTRL`, and `LAPIC LVT_PERF`).
///
/// `control` serializes `arm`/`disarm` transitions (always taken with local IRQs
/// disabled), while `active_count` and `reload_period` are mirrored lock-free so
/// `acknowledge_pmu_overflow()` never acquires a lock in hard-IRQ context.
struct PerCpuPmuState {
    control: Mutex<PmuSlotControl>,
    active_count: AtomicU32,
    reload_period: AtomicU64,
}

impl PerCpuPmuState {
    const fn new() -> Self {
        Self {
            control: Mutex::new(PmuSlotControl {
                active_count: 0,
                armed: None,
            }),
            active_count: AtomicU32::new(0),
            reload_period: AtomicU64::new(0),
        }
    }

    fn try_arm(&self, evtsel: u64, reload_period: u64) -> PmuArmAction {
        let mut ctrl = self.control.lock();
        let requested = PmuArmedConfig {
            evtsel,
            reload_period,
        };
        if ctrl.active_count == 0 {
            ctrl.active_count = 1;
            ctrl.armed = Some(requested);
            self.reload_period.store(reload_period, Ordering::Release);
            self.active_count.store(1, Ordering::Release);
            return PmuArmAction::ProgramHardware;
        }
        if ctrl.armed != Some(requested) {
            return PmuArmAction::Conflict;
        }
        let Some(next) = ctrl.active_count.checked_add(1) else {
            return PmuArmAction::Conflict;
        };
        ctrl.active_count = next;
        self.active_count.store(next, Ordering::Release);
        PmuArmAction::SharedExisting
    }

    /// Release one armed reference. Returns `true` iff this call dropped
    /// `active_count` from `1` to `0`.
    fn disarm(&self) -> bool {
        let mut ctrl = self.control.lock();
        let Some(next) = ctrl.active_count.checked_sub(1) else {
            return false;
        };
        ctrl.active_count = next;
        self.active_count.store(next, Ordering::Release);
        if next == 0 {
            ctrl.armed = None;
            self.reload_period.store(0, Ordering::Release);
            true
        } else {
            false
        }
    }
}

#[inline]
const fn encode_perfevtsel(
    event_sel: u8,
    umask: u8,
    exclude_user: bool,
    exclude_kernel: bool,
) -> u64 {
    let mut evtsel = (event_sel as u64) | ((umask as u64) << 8) | PERFEVTSEL_INT | PERFEVTSEL_EN;
    if !exclude_user {
        evtsel |= PERFEVTSEL_USR;
    }
    if !exclude_kernel {
        evtsel |= PERFEVTSEL_OS;
    }
    evtsel
}

static PMU_CAPS: [Once<PmuCapabilities>; cpu_local::MAX_CPUS] =
    [const { Once::new() }; cpu_local::MAX_CPUS];
static PER_CPU_PMU: [PerCpuPmuState; cpu_local::MAX_CPUS] =
    [const { PerCpuPmuState::new() }; cpu_local::MAX_CPUS];

#[cfg(target_arch = "x86_64")]
fn probe_pmu(cpuid: impl Fn(u32) -> core::arch::x86_64::CpuidResult) -> PmuCapabilities {
    let root = cpuid(0);
    // Leaf 0Ah alone does not authorize Intel's architectural PMU MSRs.
    if root.ebx != u32::from_le_bytes(*b"Genu")
        || root.edx != u32::from_le_bytes(*b"ineI")
        || root.ecx != u32::from_le_bytes(*b"ntel")
        || root.eax < 0x0a
    {
        return PmuCapabilities::default();
    }
    let res = cpuid(0x0a);
    PmuCapabilities {
        version: res.eax as u8,
        num_gp_counters: (res.eax >> 8) as u8,
        bit_width: (res.eax >> 16) as u8,
        event_mask_len: (res.eax >> 24) as u8,
        num_fixed_counters: (res.edx & 0x1f) as u8,
        event_unavailable_mask: (res.ebx & 0x7f) as u8,
    }
}

fn probe_current_cpu() -> PmuCapabilities {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: CPUID is always available on x86-64.
        probe_pmu(|leaf| unsafe { core::arch::x86_64::__cpuid(leaf) })
    }
    #[cfg(not(target_arch = "x86_64"))]
    PmuCapabilities::default()
}

fn cached_capabilities(
    cache: &[Once<PmuCapabilities>],
    cpu: usize,
    probe: impl FnOnce() -> PmuCapabilities,
) -> PmuCapabilities {
    *cache[cpu].call_once(probe)
}

/// Keep discovery and publication on the same logical CPU. Hybrid cores may
/// expose different counter counts, widths and architectural event masks.
pub fn pmu_capabilities() -> PmuCapabilities {
    let get = || cached_capabilities(&PMU_CAPS, cpu_local::current_cpu_id(), probe_current_cpu);
    #[cfg(target_os = "none")]
    return interrupts::without_interrupts(get);
    #[cfg(not(target_os = "none"))]
    get()
}

#[inline]
const fn pmc0_global_ctrl(current: u64, enable: bool) -> u64 {
    if enable {
        current | 1
    } else {
        current & !1
    }
}

/// # Safety
/// Requires Intel architectural PMU v2+ with PMC0 and local interrupts off.
unsafe fn set_pmc0_enabled(enable: bool) {
    let mut ctrl = Msr::new(MSR_IA32_PERF_GLOBAL_CTRL);
    // SAFETY: the caller owns PMC0. Preserve all other GP and fixed counters.
    unsafe { ctrl.write(pmc0_global_ctrl(ctrl.read(), enable)) };
}

/// # Safety
/// Final kexec handoff only, with local IRQs off. Stop *all* counters on
/// this CPU, even if clients still own references. A panic may interrupt
/// slot locking or Once initialization, so probe directly without waiting.
pub(crate) unsafe fn disarm_current_cpu_pmu() {
    let caps = probe_current_cpu();
    // SAFETY: only the Intel probe can return a nonzero PMU version.
    unsafe {
        if caps.version >= 2 {
            Msr::new(MSR_IA32_PERF_GLOBAL_CTRL).write(0);
        }
        if caps.version >= 1 && caps.num_gp_counters != 0 {
            Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
        }
    }
}

/// Map Linux `PERF_COUNT_HW_*` config to Intel architectural `(event_sel, umask, cpuid_ebx_bit)`.
pub const fn hw_event_encoding(hw_config: u64) -> Option<(u8, u8, u8)> {
    match hw_config {
        0 => Some((0x3C, 0x00, 0)), // PERF_COUNT_HW_CPU_CYCLES (Unhalted Core Cycles)
        1 => Some((0xC0, 0x00, 1)), // PERF_COUNT_HW_INSTRUCTIONS (Instruction Retired)
        2 => Some((0x2E, 0x4F, 3)), // PERF_COUNT_HW_CACHE_REFERENCES (LLC Reference)
        3 => Some((0x2E, 0x41, 4)), // PERF_COUNT_HW_CACHE_MISSES (LLC Miss)
        4 => Some((0xC4, 0x00, 5)), // PERF_COUNT_HW_BRANCH_INSTRUCTIONS
        5 => Some((0xC5, 0x00, 6)), // PERF_COUNT_HW_BRANCH_MISSES
        _ => None,
    }
}

/// Arm `IA32_PMC0` on the current CPU for hardware PMU overflow interrupts on
/// `PMU_OVERFLOW_VECTOR`. Returns `Some(cpu_id)` if armed on hardware PMU, or `None`
/// if the caller should use timer-tick fallback.
pub fn arm_pmu_overflow_irq(
    hw_config: u64,
    period: u64,
    exclude_user: bool,
    exclude_kernel: bool,
) -> Option<usize> {
    if (exclude_user && exclude_kernel) || period == 0 {
        return None;
    }
    let (event_sel, umask, ebx_bit) = hw_event_encoding(hw_config)?;
    let clamped = period.clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
    let initial = encode_pmc0_reload(clamped);
    let evtsel = encode_perfevtsel(event_sel, umask, exclude_user, exclude_kernel);

    interrupts::without_interrupts(|| {
        let cpu = cpu_local::current_cpu_id();
        let caps = cached_capabilities(&PMU_CAPS, cpu, probe_current_cpu);
        if !caps.supports_overflow_irq() || !caps.is_event_available(ebx_bit) {
            return None;
        }
        let slot = &PER_CPU_PMU[cpu];
        match slot.try_arm(evtsel, clamped) {
            PmuArmAction::ProgramHardware => {
                // SAFETY: local capabilities checked under IF=0, slot claimed.
                unsafe {
                    apic::lapic_write(apic::lapic::LVT_PERF, PMU_OVERFLOW_VECTOR as u32);
                    Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
                    Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
                    Msr::new(MSR_IA32_PMC0).write(initial);
                    Msr::new(MSR_IA32_PERFEVTSEL0).write(evtsel);
                    set_pmc0_enabled(true);
                }
                Some(cpu)
            }
            PmuArmAction::SharedExisting => Some(cpu),
            PmuArmAction::Conflict => None,
        }
    })
}

/// Decrement the per-CPU PMU reference count on `armed_cpu` and disarm `IA32_PMC0` / `LVT_PERF`
/// when the last armed event on that CPU is released. If called after task migration to a
/// different CPU, the reference count on `armed_cpu` drops to 0 and `acknowledge_pmu_overflow()`
/// lazily self-disarms `armed_cpu`'s MSRs and `LVT_PERF` on the next overflow (zero cross-CPU IPI).
pub fn disarm_pmu_overflow_irq(armed_cpu: usize) {
    // A migrated caller may now run on a core without a usable PMU.
    // It must still release the original core's reference.
    if armed_cpu >= cpu_local::MAX_CPUS {
        return;
    }
    interrupts::without_interrupts(|| {
        let current_cpu = cpu_local::current_cpu_id();
        let slot = &PER_CPU_PMU[armed_cpu];
        if slot.disarm() && current_cpu == armed_cpu {
            // SAFETY: a local final reference implies a verified PMU and IF=0.
            unsafe {
                Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
                set_pmc0_enabled(false);
                Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
                apic::lapic_write(apic::lapic::LVT_PERF, apic::lvt_bits::MASKED);
            }
        }
    });
}

/// Handle a PMU overflow interrupt on `PMU_OVERFLOW_VECTOR (0xF9)` on the current CPU:
/// reload `IA32_PMC0` with a safe 32-bit sign-extended value, clear ONLY counter 0's
/// overflow bit in `IA32_PERF_GLOBAL_OVF_CTRL`, and unmask `LVT_PERF`.
pub fn acknowledge_pmu_overflow() -> bool {
    let caps = pmu_capabilities();
    if !caps.supports_overflow_irq() {
        return false;
    }
    let cpu = cpu_local::current_cpu_id();
    let slot = &PER_CPU_PMU[cpu];
    if slot.active_count.load(Ordering::Acquire) == 0 {
        // Lazy self-disarm after a cross-CPU `disarm_pmu_overflow_irq(cpu)` call
        // decremented this CPU's active count to 0.
        // SAFETY: local PMU capabilities checked above in hard IRQ context.
        unsafe {
            Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
            set_pmc0_enabled(false);
            Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
            apic::lapic_write(apic::lapic::LVT_PERF, apic::lvt_bits::MASKED);
        }
        return false;
    }
    let overflowed = unsafe {
        let status = Msr::new(MSR_IA32_PERF_GLOBAL_STATUS).read();
        let pmc0_overflowed = (status & 1) != 0;
        if pmc0_overflowed {
            let period = slot
                .reload_period
                .load(Ordering::Acquire)
                .clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
            let reload = encode_pmc0_reload(period);
            Msr::new(MSR_IA32_PMC0).write(reload);
            // Clear ONLY bit 0 (PMC0 overflow) — never write reserved/read-only upper bits.
            Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
        }
        // Intel SDM: LAPIC automatically sets the mask bit on LVT_PERF upon delivery.
        apic::lapic_write(apic::lapic::LVT_PERF, PMU_OVERFLOW_VECTOR as u32);
        pmc0_overflowed
    };
    overflowed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pmu_probes_leaf_a_only_on_intel_with_sufficient_max_leaf() {
        use core::arch::x86_64::CpuidResult;
        let root = CpuidResult {
            eax: 0x1f,
            ebx: u32::from_le_bytes(*b"Genu"),
            edx: u32::from_le_bytes(*b"ineI"),
            ecx: u32::from_le_bytes(*b"ntel"),
        };
        for rejected in [
            CpuidResult { eax: 9, ..root },
            CpuidResult {
                ebx: u32::from_le_bytes(*b"Auth"),
                edx: u32::from_le_bytes(*b"enti"),
                ecx: u32::from_le_bytes(*b"cAMD"),
                ..root
            },
            CpuidResult { edx: 0, ..root },
            CpuidResult { ecx: 0, ..root },
            CpuidResult { ebx: 0, ..root },
        ] {
            assert_eq!(
                probe_pmu(|leaf| {
                    assert_eq!(leaf, 0);
                    rejected
                }),
                PmuCapabilities::default()
            );
        }
        let caps = probe_pmu(|leaf| match leaf {
            0 => root,
            0x0a => CpuidResult {
                eax: 0x0730_0805,
                ebx: 2,
                ecx: 0,
                edx: 3,
            },
            _ => panic!("unexpected CPUID leaf"),
        });
        assert!(caps.supports_overflow_irq());
        assert_eq!(
            (
                caps.num_gp_counters,
                caps.bit_width,
                caps.num_fixed_counters
            ),
            (8, 48, 3)
        );
        assert!(!caps.is_event_available(1));
    }

    #[test]
    fn pmu_hybrid_capabilities_are_cached_by_logical_cpu() {
        let cache = [Once::new(), Once::new()];
        let big = PmuCapabilities {
            version: 5,
            num_gp_counters: 8,
            bit_width: 48,
            ..Default::default()
        };
        let small = PmuCapabilities {
            num_gp_counters: 4,
            bit_width: 40,
            ..big
        };
        assert_eq!(cached_capabilities(&cache, 0, || big), big);
        assert_eq!(cached_capabilities(&cache, 1, || small), small);
        assert_eq!(cached_capabilities(&cache, 1, || panic!("reprobed")), small);
        assert_eq!(cached_capabilities(&cache, 0, || panic!("reprobed")), big);
    }

    #[test]
    fn pmc0_toggle_preserves_other_general_and_fixed_counters() {
        let others = (7u64 << 32) | 0xfe;
        for current in [others, others | 1] {
            assert_eq!(pmc0_global_ctrl(current, true), others | 1);
            assert_eq!(pmc0_global_ctrl(current, false), others);
        }
    }

    #[test]
    fn pmu_rejects_inert_filter_before_claiming_a_slot() {
        assert_eq!(arm_pmu_overflow_irq(0, PMC0_MIN_PERIOD, true, true), None);
    }

    #[test]
    fn pmu_event_encodings_and_masks() {
        assert_eq!(hw_event_encoding(0), Some((0x3C, 0x00, 0)));
        assert_eq!(hw_event_encoding(1), Some((0xC0, 0x00, 1)));
        assert_eq!(hw_event_encoding(2), Some((0x2E, 0x4F, 3)));
        assert_eq!(hw_event_encoding(3), Some((0x2E, 0x41, 4)));
        assert_eq!(hw_event_encoding(4), Some((0xC4, 0x00, 5)));
        assert_eq!(hw_event_encoding(5), Some((0xC5, 0x00, 6)));
        assert_eq!(hw_event_encoding(99), None);

        let caps = PmuCapabilities {
            version: 4,
            num_gp_counters: 4,
            bit_width: 48,
            event_mask_len: 7,
            num_fixed_counters: 3,
            event_unavailable_mask: 0b0000_0010, // bit 1 (instructions) unavailable
        };
        assert!(caps.supports_overflow_irq());
        assert_eq!(caps.counter_mask(), (1u64 << 48) - 1);
        assert!(caps.is_event_available(0));
        assert!(!caps.is_event_available(1));
        assert!(caps.is_event_available(5));

        // Verify PMC0 reload never sets bits 63:32 (prevents #GP(0) on IA32_PMC0).
        let r = encode_pmc0_reload(100_000);
        assert_eq!(r >> 32, 0);
        assert_eq!(r, (0u32.wrapping_sub(100_000)) as u64);
        let r_max = encode_pmc0_reload(u64::MAX);
        assert_eq!(r_max >> 32, 0);
        assert_eq!(r_max, 0x8000_0001);
    }

    #[test]
    fn pmu_min_period_enforced() {
        assert!(PMC0_MIN_PERIOD >= 10_000);
        let clamped_low = 1u64.clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
        assert_eq!(clamped_low, PMC0_MIN_PERIOD);
        let reload = encode_pmc0_reload(clamped_low);
        assert_eq!(reload >> 32, 0);
        assert_eq!(reload, (0u32.wrapping_sub(PMC0_MIN_PERIOD as u32)) as u64);
    }

    #[test]
    fn pmu_rejects_conflicting_second_event_without_clobbering_period() {
        let slot = PerCpuPmuState::new();
        let (cyc_sel, cyc_umask, _) = hw_event_encoding(0).expect("cycles");
        let (miss_sel, miss_umask, _) = hw_event_encoding(3).expect("cache misses");

        let evtsel_cycles_both = encode_perfevtsel(cyc_sel, cyc_umask, false, false);
        let evtsel_cycles_user_only = encode_perfevtsel(cyc_sel, cyc_umask, false, true);
        let evtsel_misses_both = encode_perfevtsel(miss_sel, miss_umask, false, false);

        // First event programs PMC0 with cycles + 100_000 period.
        assert_eq!(
            slot.try_arm(evtsel_cycles_both, 100_000),
            PmuArmAction::ProgramHardware
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);

        // Second event with different hardware config must fail and preserve period.
        assert_eq!(
            slot.try_arm(evtsel_misses_both, 50_000),
            PmuArmAction::Conflict
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);

        // Different privilege filter (exclude_kernel) must also fail without clobbering.
        assert_eq!(
            slot.try_arm(evtsel_cycles_user_only, 100_000),
            PmuArmAction::Conflict
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);

        // Different reload period for the same event must also fail without clobbering.
        assert_eq!(
            slot.try_arm(evtsel_cycles_both, 25_000),
            PmuArmAction::Conflict
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);

        // Identical config + filter + period can safely share PMC0.
        assert_eq!(
            slot.try_arm(evtsel_cycles_both, 100_000),
            PmuArmAction::SharedExisting
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 2);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);

        // Disarming one shared event keeps PMC0 armed and preserves its period.
        assert!(!slot.disarm());
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 100_000);
        assert_eq!(
            slot.try_arm(evtsel_misses_both, 50_000),
            PmuArmAction::Conflict
        );

        // Disarming the last active event frees PMC0 so the new config can program hardware.
        assert!(slot.disarm());
        assert_eq!(slot.active_count.load(Ordering::Acquire), 0);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 0);
        assert!(!slot.disarm());

        assert_eq!(
            slot.try_arm(evtsel_misses_both, 50_000),
            PmuArmAction::ProgramHardware
        );
        assert_eq!(slot.active_count.load(Ordering::Acquire), 1);
        assert_eq!(slot.reload_period.load(Ordering::Acquire), 50_000);
    }
}
