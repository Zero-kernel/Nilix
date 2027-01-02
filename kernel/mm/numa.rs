//! Multi-Node NUMA Topology — ACPI `SRAT` & `SLIT` Parsers and Policy Placement
//!
//! Parses standard ACPI System Resource Affinity Table (`SRAT`) and System
//! Locality Information Table (`SLIT`) tables to construct a multi-node NUMA
//! topology map:
//! - Processor Local APIC Affinity (SRAT type 0) & Local x2APIC Affinity (type 2)
//! - Memory Affinity (SRAT type 1) physical address ranges `[base, end) -> node`
//! - `SLIT` N×N relative inter-node distance matrix (`LOCAL_DISTANCE = 10`)
//! - NUMA allocation policy node selection (`MPOL_DEFAULT`, `MPOL_PREFERRED`,
//!   `MPOL_BIND`, `MPOL_INTERLEAVE`, `MPOL_LOCAL`)
//!
//! Defaults cleanly to a single online node (node 0) on single-socket / QEMU
//! machines without ACPI SRAT/SLIT tables.

use core::sync::atomic::{AtomicU64, Ordering};
use spin::RwLock;

/// Maximum NUMA proximity domains tracked in bitmasks.
pub const MAX_ACPI_NUMA_NODES: usize = 16;
/// Maximum physical memory affinity ranges recorded from ACPI SRAT.
pub const MAX_NUMA_MEM_RANGES: usize = 64;
/// Maximum CPU APIC -> NUMA node mappings recorded from ACPI SRAT.
pub const MAX_NUMA_CPUS: usize = 64;

/// Standard ACPI SLIT local-node distance.
pub const LOCAL_DISTANCE: u8 = 10;
/// Standard fallback remote-node distance when SLIT is absent.
pub const REMOTE_DISTANCE: u8 = 20;

/// Linux `mbind`/`set_mempolicy` modes.
pub const MPOL_DEFAULT: u32 = 0;
pub const MPOL_PREFERRED: u32 = 1;
pub const MPOL_BIND: u32 = 2;
pub const MPOL_INTERLEAVE: u32 = 3;
pub const MPOL_LOCAL: u32 = 4;

/// Sentinel indicating no explicit `set_mempolicy_home_node(450)` home node is configured.
pub const MPOL_HOME_NODE_UNSET: i16 = -1;

/// A physical memory range belonging to a NUMA node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumaMemRange {
    pub base: u64,
    pub end: u64,
    pub node: u16,
    pub hotpluggable: bool,
}

/// CPU APIC ID to NUMA node affinity record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumaCpuAffinity {
    pub apic_id: u32,
    pub node: u16,
}

/// Complete parsed ACPI SRAT/SLIT NUMA topology.
#[derive(Debug, Clone)]
pub struct NumaTopology {
    pub online_nodes_mask: u64,
    pub mem_ranges: [Option<NumaMemRange>; MAX_NUMA_MEM_RANGES],
    pub mem_range_count: usize,
    pub cpu_affinities: [Option<NumaCpuAffinity>; MAX_NUMA_CPUS],
    pub cpu_count: usize,
    pub distances: [[u8; MAX_ACPI_NUMA_NODES]; MAX_ACPI_NUMA_NODES],
    pub has_slit: bool,
}

impl NumaTopology {
    pub const fn single_node_default() -> Self {
        let mut distances = [[REMOTE_DISTANCE; MAX_ACPI_NUMA_NODES]; MAX_ACPI_NUMA_NODES];
        let mut i = 0;
        while i < MAX_ACPI_NUMA_NODES {
            distances[i][i] = LOCAL_DISTANCE;
            i += 1;
        }
        Self {
            online_nodes_mask: 1,
            mem_ranges: [None; MAX_NUMA_MEM_RANGES],
            mem_range_count: 0,
            cpu_affinities: [None; MAX_NUMA_CPUS],
            cpu_count: 0,
            distances,
            has_slit: false,
        }
    }

    /// Look up the NUMA node owning physical address `phys_addr` (defaults to 0).
    pub fn node_for_phys_addr(&self, phys_addr: u64) -> u16 {
        for r in self.mem_ranges[..self.mem_range_count].iter().flatten() {
            if phys_addr >= r.base && phys_addr < r.end {
                return r.node;
            }
        }
        0
    }

    /// Look up the NUMA node owning `apic_id` (defaults to 0).
    pub fn node_for_apic(&self, apic_id: u32) -> u16 {
        for c in self.cpu_affinities[..self.cpu_count].iter().flatten() {
            if c.apic_id == apic_id {
                return c.node;
            }
        }
        0
    }

    /// Relative SLIT distance between `from_node` and `to_node`.
    pub fn distance(&self, from_node: u16, to_node: u16) -> u8 {
        let f = from_node as usize;
        let t = to_node as usize;
        if f < MAX_ACPI_NUMA_NODES && t < MAX_ACPI_NUMA_NODES {
            self.distances[f][t]
        } else if from_node == to_node {
            LOCAL_DISTANCE
        } else {
            REMOTE_DISTANCE
        }
    }

    /// Select target NUMA node according to Linux memory policy (`MPOL_*`),
    /// caller's `nodemask`, `local_node`, and `interleave_cursor`.
    pub fn select_node(
        &self,
        policy: u32,
        nodemask: u64,
        local_node: u16,
        interleave_cursor: u64,
    ) -> u16 {
        let online = self.online_nodes_mask.max(1);
        let allowed = if nodemask == 0 {
            online
        } else {
            online & nodemask
        };
        let local_bit = if (local_node as usize) < 64 {
            1u64 << local_node
        } else {
            1
        };

        match policy {
            MPOL_DEFAULT | MPOL_LOCAL => {
                if (online & local_bit) != 0 {
                    local_node
                } else {
                    online.trailing_zeros() as u16
                }
            }
            MPOL_PREFERRED => {
                if nodemask != 0 && allowed != 0 {
                    allowed.trailing_zeros() as u16
                } else if (online & local_bit) != 0 {
                    local_node
                } else {
                    online.trailing_zeros() as u16
                }
            }
            MPOL_BIND => {
                if allowed == 0 {
                    return online.trailing_zeros() as u16;
                }
                if (allowed & local_bit) != 0 {
                    return local_node;
                }
                // Pick the closest allowed node by SLIT distance from `local_node`.
                let mut best_node = allowed.trailing_zeros() as u16;
                let mut best_dist = u8::MAX;
                let mut rem = allowed;
                while rem != 0 {
                    let n = rem.trailing_zeros() as u16;
                    rem &= rem - 1;
                    let d = self.distance(local_node, n);
                    if d < best_dist {
                        best_dist = d;
                        best_node = n;
                    }
                }
                best_node
            }
            MPOL_INTERLEAVE => {
                let pool = if allowed != 0 { allowed } else { online };
                let count = pool.count_ones() as u64;
                if count == 0 {
                    return 0;
                }
                let mut target_idx = (interleave_cursor % count) as u32;
                let mut rem = pool;
                while rem != 0 {
                    let n = rem.trailing_zeros() as u16;
                    rem &= rem - 1;
                    if target_idx == 0 {
                        return n;
                    }
                    target_idx -= 1;
                }
                pool.trailing_zeros() as u16
            }
            _ => local_node,
        }
    }

    /// Collect all ACPI SRAT physical memory affinity ranges `[base, end)` belonging to `node`.
    /// Returns the number of ranges written into `out`.
    pub fn phys_ranges_for_node(
        &self,
        node: u16,
        out: &mut [(u64, u64); MAX_NUMA_MEM_RANGES],
    ) -> usize {
        let mut count = 0usize;
        for r in self.mem_ranges[..self.mem_range_count].iter().flatten() {
            if r.node == node && r.end > r.base && count < MAX_NUMA_MEM_RANGES {
                out[count] = (r.base, r.end);
                count += 1;
            }
        }
        count
    }

    /// Pick the online node in `target_mask` with the smallest SLIT distance from `from_node`.
    pub fn closest_node_in_mask(&self, from_node: u16, target_mask: u64) -> Option<u16> {
        let online = self.online_nodes_mask.max(1);
        let pool = online & target_mask;
        if pool == 0 {
            return None;
        }
        let mut best_node = pool.trailing_zeros() as u16;
        let mut best_dist = u8::MAX;
        let mut rem = pool;
        while rem != 0 {
            let n = rem.trailing_zeros() as u16;
            rem &= rem - 1;
            let d = self.distance(from_node, n);
            if d < best_dist || (d == best_dist && n < best_node) {
                best_dist = d;
                best_node = n;
            }
        }
        Some(best_node)
    }

    /// Build a SLIT-distance-ordered fallback zonelist in `out` according to Linux
    /// memory policy semantics (`MPOL_DEFAULT`, `MPOL_LOCAL`, `MPOL_PREFERRED`,
    /// `MPOL_BIND`, `MPOL_INTERLEAVE`) and optional `home_node` (`>= 0`).
    ///
    /// - `MPOL_BIND` strictly restricts the zonelist to `online & nodemask` (no
    ///   fallback to nodes outside the bind mask).
    /// - `MPOL_PREFERRED` puts the preferred node first, then falls back across all
    ///   remaining online nodes sorted by SLIT distance.
    /// - `MPOL_INTERLEAVE` puts the round-robin interleaved node first, then falls
    ///   back across the remaining allowed nodes, then remaining online nodes.
    /// - `MPOL_DEFAULT` / `MPOL_LOCAL` start at `local_node` (or `home_node` if set)
    ///   and fall back across all online nodes sorted by SLIT distance.
    pub fn build_zonelist_order(
        &self,
        policy: u32,
        nodemask: u64,
        local_node: u16,
        home_node: i16,
        interleave_cursor: u64,
        out: &mut [u16; MAX_ACPI_NUMA_NODES],
    ) -> usize {
        let online = self.online_nodes_mask.max(1);
        let allowed = if nodemask == 0 {
            online
        } else {
            online & nodemask
        };
        let local_online = if (local_node as usize) < MAX_ACPI_NUMA_NODES
            && (online & (1u64 << local_node)) != 0
        {
            local_node
        } else {
            online.trailing_zeros() as u16
        };
        let origin = if home_node >= 0
            && (home_node as usize) < MAX_ACPI_NUMA_NODES
            && (online & (1u64 << home_node)) != 0
        {
            home_node as u16
        } else {
            local_online
        };

        let mut len = 0usize;
        let append_sorted_mask = |this: &Self,
                                  ref_node: u16,
                                  mut mask: u64,
                                  out: &mut [u16; MAX_ACPI_NUMA_NODES],
                                  len: &mut usize| {
            // Limit to nodes addressable in MAX_ACPI_NUMA_NODES.
            if MAX_ACPI_NUMA_NODES < 64 {
                mask &= (1u64 << MAX_ACPI_NUMA_NODES) - 1;
            }
            while mask != 0 && *len < MAX_ACPI_NUMA_NODES {
                let mut best_node = mask.trailing_zeros() as u16;
                let mut best_dist = u8::MAX;
                let mut rem = mask;
                while rem != 0 {
                    let n = rem.trailing_zeros() as u16;
                    rem &= rem - 1;
                    let d = this.distance(ref_node, n);
                    if d < best_dist || (d == best_dist && n < best_node) {
                        best_dist = d;
                        best_node = n;
                    }
                }
                out[*len] = best_node;
                *len += 1;
                mask &= !(1u64 << best_node);
            }
        };

        match policy {
            MPOL_BIND => {
                if allowed == 0 {
                    return 0;
                }
                append_sorted_mask(self, origin, allowed, out, &mut len);
            }
            MPOL_PREFERRED => {
                let primary = if nodemask != 0 && allowed != 0 {
                    allowed.trailing_zeros() as u16
                } else {
                    origin
                };
                out[0] = primary;
                len = 1;
                let rest = online & !(1u64 << primary);
                append_sorted_mask(self, primary, rest, out, &mut len);
            }
            MPOL_INTERLEAVE => {
                let primary =
                    self.select_node(MPOL_INTERLEAVE, nodemask, local_online, interleave_cursor);
                out[0] = primary;
                len = 1;
                let pool = if allowed != 0 { allowed } else { online };
                let rest_pool = pool & !(1u64 << primary);
                append_sorted_mask(self, primary, rest_pool, out, &mut len);
                let rest_online = online & !pool & !(1u64 << primary);
                append_sorted_mask(self, primary, rest_online, out, &mut len);
            }
            _ => {
                out[0] = origin;
                len = 1;
                let rest = online & !(1u64 << origin);
                append_sorted_mask(self, origin, rest, out, &mut len);
            }
        }

        len
    }
}

/// Snapshot of per-node NUMA allocation and migration telemetry (matching Linux `numastat`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NumaNodeStats {
    pub numa_hit: u64,
    /// Allocations on this node that preferred a different node.
    pub numa_miss: u64,
    /// Allocations that preferred this node but succeeded elsewhere.
    pub numa_foreign: u64,
    pub interleave_hit: u64,
    pub local_node: u64,
    pub other_node: u64,
    pub migrated_in: u64,
    pub migrated_out: u64,
}

struct NumaNodeCounters {
    numa_hit: AtomicU64,
    numa_miss: AtomicU64,
    numa_foreign: AtomicU64,
    interleave_hit: AtomicU64,
    local_node: AtomicU64,
    other_node: AtomicU64,
    migrated_in: AtomicU64,
    migrated_out: AtomicU64,
}

impl NumaNodeCounters {
    const fn new() -> Self {
        Self {
            numa_hit: AtomicU64::new(0),
            numa_miss: AtomicU64::new(0),
            numa_foreign: AtomicU64::new(0),
            interleave_hit: AtomicU64::new(0),
            local_node: AtomicU64::new(0),
            other_node: AtomicU64::new(0),
            migrated_in: AtomicU64::new(0),
            migrated_out: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> NumaNodeStats {
        NumaNodeStats {
            numa_hit: self.numa_hit.load(Ordering::Relaxed),
            numa_miss: self.numa_miss.load(Ordering::Relaxed),
            numa_foreign: self.numa_foreign.load(Ordering::Relaxed),
            interleave_hit: self.interleave_hit.load(Ordering::Relaxed),
            local_node: self.local_node.load(Ordering::Relaxed),
            other_node: self.other_node.load(Ordering::Relaxed),
            migrated_in: self.migrated_in.load(Ordering::Relaxed),
            migrated_out: self.migrated_out.load(Ordering::Relaxed),
        }
    }
}

static NUMA_NODE_STATS: [NumaNodeCounters; MAX_ACPI_NUMA_NODES] =
    [const { NumaNodeCounters::new() }; MAX_ACPI_NUMA_NODES];

/// Record a completed NUMA allocation for `/sys/devices/system/node/nodeN/numastat`.
#[inline]
pub fn record_numa_alloc(
    allocated_node: u16,
    preferred_node: u16,
    local_node: u16,
    is_interleave: bool,
) {
    let alloc_idx = allocated_node as usize;
    let pref_idx = preferred_node as usize;
    if alloc_idx < MAX_ACPI_NUMA_NODES {
        if allocated_node == preferred_node {
            // lint-fetch-add: allow (NUMA telemetry counter)
            NUMA_NODE_STATS[alloc_idx]
                .numa_hit
                .fetch_add(1, Ordering::Relaxed);
            if is_interleave {
                // lint-fetch-add: allow (NUMA telemetry counter)
                NUMA_NODE_STATS[alloc_idx]
                    .interleave_hit
                    .fetch_add(1, Ordering::Relaxed);
            }
        } else {
            // lint-fetch-add: allow (NUMA telemetry counter)
            NUMA_NODE_STATS[alloc_idx]
                .numa_miss
                .fetch_add(1, Ordering::Relaxed);
            if pref_idx < MAX_ACPI_NUMA_NODES {
                // lint-fetch-add: allow (NUMA telemetry counter)
                NUMA_NODE_STATS[pref_idx]
                    .numa_foreign
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        if allocated_node == local_node {
            // lint-fetch-add: allow (NUMA telemetry counter)
            NUMA_NODE_STATS[alloc_idx]
                .local_node
                .fetch_add(1, Ordering::Relaxed);
        } else {
            // lint-fetch-add: allow (NUMA telemetry counter)
            NUMA_NODE_STATS[alloc_idx]
                .other_node
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Record a completed cross-node page migration.
#[inline]
pub fn record_numa_migration(from_node: u16, to_node: u16) {
    let from_idx = from_node as usize;
    let to_idx = to_node as usize;
    if from_idx < MAX_ACPI_NUMA_NODES {
        // lint-fetch-add: allow (NUMA telemetry counter)
        NUMA_NODE_STATS[from_idx]
            .migrated_out
            .fetch_add(1, Ordering::Relaxed);
    }
    if to_idx < MAX_ACPI_NUMA_NODES {
        // lint-fetch-add: allow (NUMA telemetry counter)
        NUMA_NODE_STATS[to_idx]
            .migrated_in
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Return a snapshot of per-node NUMA allocation and migration counters.
pub fn node_stats_snapshot(node: u16) -> NumaNodeStats {
    let idx = node as usize;
    if idx < MAX_ACPI_NUMA_NODES {
        NUMA_NODE_STATS[idx].snapshot()
    } else {
        NumaNodeStats::default()
    }
}

static ONLINE_NODES_MASK_FAST: AtomicU64 = AtomicU64::new(1);
// SRAT is installed after CPU registration. Cache by logical CPU so arbitrary
// x2APIC IDs never index an array on rseq IRQ return. The high word tags the
// node with its full LAPIC ID to reject stale entries after reassignment.
static NODE_BY_CPU: [AtomicU64; cpu_local::MAX_CPUS] =
    [const { AtomicU64::new(0) }; cpu_local::MAX_CPUS];
static NUMA_TOPOLOGY: RwLock<NumaTopology> = RwLock::new(NumaTopology::single_node_default());

/// Resolve a bounded batch against one coherent set of ranges and online
/// nodes. Do not acquire other locks or allocate in the callback.
pub(crate) fn with_numa_topology<R>(f: impl FnOnce(&NumaTopology) -> R) -> R {
    f(&NUMA_TOPOLOGY.read())
}

/// Fast lock-free bitmask of online NUMA nodes (bit 0 always set at minimum).
#[inline]
pub fn online_nodes_mask() -> u64 {
    ONLINE_NODES_MASK_FAST.load(Ordering::Acquire).max(1)
}

/// Number of online NUMA nodes.
#[inline]
pub fn online_node_count() -> usize {
    (online_nodes_mask().count_ones() as usize).max(1)
}

#[inline]
pub fn node_for_phys_addr(phys_addr: u64) -> u16 {
    if online_nodes_mask() == 1 {
        return 0;
    }
    NUMA_TOPOLOGY.read().node_for_phys_addr(phys_addr)
}

#[inline]
pub fn node_for_apic(apic_id: u32) -> u16 {
    if online_nodes_mask() == 1 {
        return 0;
    }
    NUMA_TOPOLOGY.read().node_for_apic(apic_id)
}

#[inline]
pub fn node_distance(from_node: u16, to_node: u16) -> u8 {
    if online_nodes_mask() == 1 {
        return if from_node == to_node {
            LOCAL_DISTANCE
        } else {
            REMOTE_DISTANCE
        };
    }
    NUMA_TOPOLOGY.read().distance(from_node, to_node)
}

#[inline]
pub fn select_policy_node(
    policy: u32,
    nodemask: u64,
    local_node: u16,
    interleave_cursor: u64,
) -> u16 {
    NUMA_TOPOLOGY
        .read()
        .select_node(policy, nodemask, local_node, interleave_cursor)
}

/// Return the NUMA node owning the currently executing CPU (O(1) fast path on single-node).
#[inline]
pub fn current_cpu_numa_node() -> u16 {
    if online_nodes_mask() == 1 {
        return 0;
    }
    node_for_cpu(cpu_local::current_cpu_id())
}

/// Resolve a sampled CPU without sampling the current CPU again after migration.
pub fn node_for_cpu(cpu: usize) -> u16 {
    if online_nodes_mask() == 1 {
        return 0;
    }
    let Some(apic_id) = cpu_local::lapic_id_for_cpu(cpu) else {
        return 0;
    };
    let cached = NODE_BY_CPU[cpu].load(Ordering::Relaxed);
    if cached >> 32 == u64::from(apic_id) {
        cached as u16
    } else {
        0
    }
}

/// Collect physical address affinity ranges `[base, end)` for `node`.
pub fn phys_ranges_for_node(node: u16, out: &mut [(u64, u64); MAX_NUMA_MEM_RANGES]) -> usize {
    if online_nodes_mask() == 1 {
        return 0;
    }
    NUMA_TOPOLOGY.read().phys_ranges_for_node(node, out)
}

/// Return `true` when the active multi-node NUMA topology defines explicit ACPI
/// SRAT memory affinity ranges (in which case a node with zero ranges is truly
/// memoryless and must never wildcard onto another node's frames).
#[inline]
pub fn has_mem_ranges() -> bool {
    if online_nodes_mask() == 1 {
        return false;
    }
    NUMA_TOPOLOGY.read().mem_range_count > 0
}

/// Build the SLIT-distance-ordered zonelist for a memory policy.
pub fn build_policy_zonelist(
    policy: u32,
    nodemask: u64,
    local_node: u16,
    home_node: i16,
    interleave_cursor: u64,
    out: &mut [u16; MAX_ACPI_NUMA_NODES],
) -> usize {
    if online_nodes_mask() == 1 {
        if policy == MPOL_BIND && nodemask != 0 && (nodemask & 1) == 0 {
            return 0;
        }
        out[0] = 0;
        return 1;
    }
    NUMA_TOPOLOGY.read().build_zonelist_order(
        policy,
        nodemask,
        local_node,
        home_node,
        interleave_cursor,
        out,
    )
}

/// Find the closest online NUMA node in `target_mask` relative to `from_node`.
pub fn closest_node_in_mask(from_node: u16, target_mask: u64) -> Option<u16> {
    if online_nodes_mask() == 1 {
        return ((target_mask & 1) != 0).then_some(0);
    }
    NUMA_TOPOLOGY
        .read()
        .closest_node_in_mask(from_node, target_mask)
}

/// Return the bitmask of online logical CPUs belonging to NUMA `node`.
pub fn cpu_mask_for_node(node: u16, online_cpu_mask: u64) -> u64 {
    if online_nodes_mask() == 1 {
        return if node == 0 { online_cpu_mask } else { 0 };
    }
    let topo = NUMA_TOPOLOGY.read();
    let mut out = 0u64;
    let mut rem = online_cpu_mask;
    while rem != 0 {
        let cpu = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let cpu_node = cpu_local::lapic_id_for_cpu(cpu)
            .map(|apic| topo.node_for_apic(apic))
            .unwrap_or(0);
        if cpu_node == node {
            out |= 1u64 << cpu;
        }
    }
    out
}

fn verify_acpi_checksum(table: &[u8]) -> bool {
    let mut sum: u8 = 0;
    for &b in table {
        sum = sum.wrapping_add(b);
    }
    sum == 0
}

/// Parse an ACPI `SRAT` table into [`NumaTopology`].
///
/// Supports:
/// - Type 0: Processor Local APIC/SAPIC Affinity (16 bytes)
/// - Type 1: Memory Affinity (40 bytes)
/// - Type 2: Processor Local x2APIC Affinity (24 bytes)
pub fn parse_acpi_srat(table: &[u8]) -> Result<NumaTopology, ()> {
    // ACPI SDT header (36B) + SRAT reserved (12B) = 48 bytes minimum.
    if table.len() < 48 || &table[0..4] != b"SRAT" {
        return Err(());
    }
    let declared_len = u32::from_le_bytes([table[4], table[5], table[6], table[7]]) as usize;
    if declared_len < 48 || declared_len > table.len() {
        return Err(());
    }
    if !verify_acpi_checksum(&table[..declared_len]) {
        return Err(());
    }

    let mut topo = NumaTopology::single_node_default();
    let mut nodes_mask = 0u64;
    let mut off = 48usize;

    while off + 2 <= declared_len {
        let entry_type = table[off];
        let entry_len = table[off + 1] as usize;
        if entry_len < 2 || off + entry_len > declared_len {
            return Err(());
        }
        let e = &table[off..off + entry_len];
        match entry_type {
            // Type 0: Processor Local APIC Affinity (16 bytes)
            0 if entry_len >= 16 => {
                let flags = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
                if (flags & 1) != 0 {
                    let dom_lo = e[2] as u32;
                    let dom_hi = u32::from_le_bytes([0, e[9], e[10], e[11]]);
                    let domain = dom_lo | dom_hi;
                    let apic_id = e[3] as u32;
                    if (domain as usize) < MAX_ACPI_NUMA_NODES {
                        nodes_mask |= 1u64 << domain;
                        if topo.cpu_count < MAX_NUMA_CPUS {
                            topo.cpu_affinities[topo.cpu_count] = Some(NumaCpuAffinity {
                                apic_id,
                                node: domain as u16,
                            });
                            topo.cpu_count += 1;
                        }
                    }
                }
            }
            // Type 1: Memory Affinity (40 bytes)
            1 if entry_len >= 40 => {
                let flags = u32::from_le_bytes([e[28], e[29], e[30], e[31]]);
                if (flags & 1) != 0 {
                    let domain = u32::from_le_bytes([e[2], e[3], e[4], e[5]]);
                    let base = u64::from_le_bytes(e[8..16].try_into().unwrap());
                    let length = u64::from_le_bytes(e[16..24].try_into().unwrap());
                    if length > 0 && (domain as usize) < MAX_ACPI_NUMA_NODES {
                        if let Some(end) = base.checked_add(length) {
                            nodes_mask |= 1u64 << domain;
                            if topo.mem_range_count < MAX_NUMA_MEM_RANGES {
                                topo.mem_ranges[topo.mem_range_count] = Some(NumaMemRange {
                                    base,
                                    end,
                                    node: domain as u16,
                                    hotpluggable: (flags & 2) != 0,
                                });
                                topo.mem_range_count += 1;
                            }
                        }
                    }
                }
            }
            // Type 2: Processor Local x2APIC Affinity (24 bytes)
            2 if entry_len >= 24 => {
                let flags = u32::from_le_bytes([e[12], e[13], e[14], e[15]]);
                if (flags & 1) != 0 {
                    let domain = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
                    let x2apic_id = u32::from_le_bytes([e[8], e[9], e[10], e[11]]);
                    if (domain as usize) < MAX_ACPI_NUMA_NODES {
                        nodes_mask |= 1u64 << domain;
                        if topo.cpu_count < MAX_NUMA_CPUS {
                            topo.cpu_affinities[topo.cpu_count] = Some(NumaCpuAffinity {
                                apic_id: x2apic_id,
                                node: domain as u16,
                            });
                            topo.cpu_count += 1;
                        }
                    }
                }
            }
            _ => {}
        }
        off += entry_len;
    }

    topo.online_nodes_mask = if nodes_mask == 0 { 1 } else { nodes_mask };
    Ok(topo)
}

/// Parse an ACPI `SLIT` distance matrix and merge it into `topo`.
pub fn parse_acpi_slit_into(table: &[u8], topo: &mut NumaTopology) -> Result<usize, ()> {
    // ACPI SDT header (36B) + locality_count (8B) = 44 bytes minimum.
    if table.len() < 44 || &table[0..4] != b"SLIT" {
        return Err(());
    }
    let declared_len = u32::from_le_bytes([table[4], table[5], table[6], table[7]]) as usize;
    if declared_len < 44 || declared_len > table.len() {
        return Err(());
    }
    if !verify_acpi_checksum(&table[..declared_len]) {
        return Err(());
    }
    let count = u64::from_le_bytes(table[36..44].try_into().unwrap()) as usize;
    if count == 0 || count > MAX_ACPI_NUMA_NODES {
        return Err(());
    }
    let matrix_bytes = count.checked_mul(count).ok_or(())?;
    if 44usize
        .checked_add(matrix_bytes)
        .is_none_or(|n| n > declared_len)
    {
        return Err(());
    }
    for i in 0..count {
        for j in 0..count {
            let d = table[44 + i * count + j];
            if d < LOCAL_DISTANCE || (i == j && d != LOCAL_DISTANCE) {
                return Err(());
            }
            topo.distances[i][j] = d;
        }
    }
    topo.has_slit = true;
    Ok(count)
}

/// Install a parsed [`NumaTopology`] as the active system NUMA topology.
pub fn install_numa_topology(topo: NumaTopology) {
    let mask = topo.online_nodes_mask.max(1);
    for (cpu, node) in NODE_BY_CPU.iter().enumerate() {
        let cached = cpu_local::lapic_id_for_cpu(cpu).map_or(0, |id| {
            (u64::from(id) << 32) | u64::from(topo.node_for_apic(id))
        });
        node.store(cached, Ordering::Relaxed);
    }
    // Hold `NUMA_TOPOLOGY.write()` across `on_numa_topology_installed()` and
    // topology publication so `AnonBatch::snapshot` (under `NUMA_TOPOLOGY.read()`)
    // is strictly serialized against `NUMA_TOPOLOGY_GEN` increments.
    {
        let mut guard = NUMA_TOPOLOGY.write();
        crate::reclaim::on_numa_topology_installed();
        *guard = topo;
        ONLINE_NODES_MASK_FAST.store(mask, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn finalize_acpi(mut buf: Vec<u8>) -> Vec<u8> {
        let len = buf.len() as u32;
        buf[4..8].copy_from_slice(&len.to_le_bytes());
        buf[9] = 0;
        let sum: u8 = buf.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        buf[9] = 0u8.wrapping_sub(sum);
        buf
    }

    #[test]
    fn numastat_hit_and_fallback_preserve_per_node_totals() {
        // Use dedicated counter slots without changing the shared ACPI topology.
        const PREFERRED: u16 = 14;
        const FALLBACK: u16 = 15;
        let mut preferred = node_stats_snapshot(PREFERRED);
        let mut fallback = node_stats_snapshot(FALLBACK);

        // Hitting the interleave target can still be remote to the CPU.
        record_numa_alloc(PREFERRED, PREFERRED, FALLBACK, true);
        preferred.numa_hit = preferred.numa_hit.wrapping_add(1);
        preferred.interleave_hit = preferred.interleave_hit.wrapping_add(1);
        preferred.other_node = preferred.other_node.wrapping_add(1);
        assert_eq!(node_stats_snapshot(PREFERRED), preferred);
        assert_eq!(node_stats_snapshot(FALLBACK), fallback);

        // The same policy can fall back to CPU-local memory. Only the
        // allocating node gains a page, paired with one foreign request.
        record_numa_alloc(FALLBACK, PREFERRED, FALLBACK, true);
        fallback.numa_miss = fallback.numa_miss.wrapping_add(1);
        fallback.local_node = fallback.local_node.wrapping_add(1);
        preferred.numa_foreign = preferred.numa_foreign.wrapping_add(1);
        assert_eq!(node_stats_snapshot(FALLBACK), fallback);
        assert_eq!(node_stats_snapshot(PREFERRED), preferred);
    }

    #[test]
    fn acpi_srat_slit_parse_and_policy_selection() {
        // Build a valid 2-node SRAT (2 CPUs + 2 memory ranges).
        let mut srat = alloc::vec![0u8; 48];
        srat[0..4].copy_from_slice(b"SRAT");
        // Type 0: APIC 0 -> node 0
        let mut cpu0 = [0u8; 16];
        cpu0[0] = 0;
        cpu0[1] = 16;
        cpu0[2] = 0;
        cpu0[3] = 0;
        cpu0[4..8].copy_from_slice(&1u32.to_le_bytes());
        srat.extend_from_slice(&cpu0);
        // Type 2: x2APIC 4 -> node 1
        let mut cpu1 = [0u8; 24];
        cpu1[0] = 2;
        cpu1[1] = 24;
        cpu1[4..8].copy_from_slice(&1u32.to_le_bytes());
        cpu1[8..12].copy_from_slice(&4u32.to_le_bytes());
        cpu1[12..16].copy_from_slice(&1u32.to_le_bytes());
        srat.extend_from_slice(&cpu1);
        // Type 1: Memory [0, 1GiB) -> node 0
        let mut mem0 = [0u8; 40];
        mem0[0] = 1;
        mem0[1] = 40;
        mem0[2..6].copy_from_slice(&0u32.to_le_bytes());
        mem0[8..16].copy_from_slice(&0u64.to_le_bytes());
        mem0[16..24].copy_from_slice(&(1u64 << 30).to_le_bytes());
        mem0[28..32].copy_from_slice(&1u32.to_le_bytes());
        srat.extend_from_slice(&mem0);
        // Type 1: Memory [1GiB, 2GiB) -> node 1
        let mut mem1 = [0u8; 40];
        mem1[0] = 1;
        mem1[1] = 40;
        mem1[2..6].copy_from_slice(&1u32.to_le_bytes());
        mem1[8..16].copy_from_slice(&(1u64 << 30).to_le_bytes());
        mem1[16..24].copy_from_slice(&(1u64 << 30).to_le_bytes());
        mem1[28..32].copy_from_slice(&3u32.to_le_bytes()); // enabled + hotpluggable
        srat.extend_from_slice(&mem1);
        let srat = finalize_acpi(srat);

        let mut topo = parse_acpi_srat(&srat).expect("parse SRAT");
        assert_eq!(topo.online_nodes_mask, 0b11);
        assert_eq!(topo.node_for_apic(0), 0);
        assert_eq!(topo.node_for_apic(4), 1);
        assert_eq!(topo.node_for_phys_addr(0x1000), 0);
        assert_eq!(topo.node_for_phys_addr((1u64 << 30) + 0x1000), 1);

        // Build a valid 2x2 SLIT (distance 0<->1 = 24).
        let mut slit = alloc::vec![0u8; 44];
        slit[0..4].copy_from_slice(b"SLIT");
        slit[36..44].copy_from_slice(&2u64.to_le_bytes());
        slit.extend_from_slice(&[10, 24, 24, 10]);
        let slit = finalize_acpi(slit);
        assert_eq!(parse_acpi_slit_into(&slit, &mut topo), Ok(2));
        assert_eq!(topo.distance(0, 1), 24);
        assert_eq!(topo.distance(1, 1), 10);

        // Policy selection: MPOL_INTERLEAVE alternates between node 0 and node 1.
        assert_eq!(topo.select_node(MPOL_INTERLEAVE, 0b11, 0, 0), 0);
        assert_eq!(topo.select_node(MPOL_INTERLEAVE, 0b11, 0, 1), 1);
        assert_eq!(topo.select_node(MPOL_BIND, 0b10, 0, 0), 1);
    }

    #[test]
    fn zonelist_slit_ordering_bind_strictness_and_home_node() {
        // 3-node topology with asymmetric SLIT distances:
        // node 0: d(0,0)=10, d(0,1)=25, d(0,2)=15
        // node 1: d(1,0)=25, d(1,1)=10, d(1,2)=18
        // node 2: d(2,0)=15, d(2,1)=18, d(2,2)=10
        let mut topo = NumaTopology::single_node_default();
        topo.online_nodes_mask = 0b111;
        topo.has_slit = true;
        topo.distances[0][0] = 10;
        topo.distances[0][1] = 25;
        topo.distances[0][2] = 15;
        topo.distances[1][0] = 25;
        topo.distances[1][1] = 10;
        topo.distances[1][2] = 18;
        topo.distances[2][0] = 15;
        topo.distances[2][1] = 18;
        topo.distances[2][2] = 10;
        topo.mem_ranges[0] = Some(NumaMemRange {
            base: 0,
            end: 0x4000_0000,
            node: 0,
            hotpluggable: false,
        });
        topo.mem_ranges[1] = Some(NumaMemRange {
            base: 0x4000_0000,
            end: 0x8000_0000,
            node: 1,
            hotpluggable: false,
        });
        topo.mem_ranges[2] = Some(NumaMemRange {
            base: 0x8000_0000,
            end: 0xc000_0000,
            node: 2,
            hotpluggable: false,
        });
        topo.mem_range_count = 3;

        let mut zl = [0u16; MAX_ACPI_NUMA_NODES];

        // Default on local node 0: 0 (d=10) -> 2 (d=15) -> 1 (d=25).
        let n = topo.build_zonelist_order(MPOL_DEFAULT, 0, 0, MPOL_HOME_NODE_UNSET, 0, &mut zl);
        assert_eq!(&zl[..n], &[0, 2, 1]);

        // MPOL_BIND to {1, 2} from local node 0: strictly excludes node 0, closest first (2 then 1).
        let n = topo.build_zonelist_order(MPOL_BIND, 0b110, 0, MPOL_HOME_NODE_UNSET, 0, &mut zl);
        assert_eq!(&zl[..n], &[2, 1]);

        // MPOL_BIND to {1, 2} with explicit home_node = 1: starts at home_node 1, then 2.
        let n = topo.build_zonelist_order(MPOL_BIND, 0b110, 0, 1, 0, &mut zl);
        assert_eq!(&zl[..n], &[1, 2]);

        // MPOL_BIND to offline node 3 returns empty zonelist (fail-closed).
        let n = topo.build_zonelist_order(MPOL_BIND, 0b1000, 0, MPOL_HOME_NODE_UNSET, 0, &mut zl);
        assert_eq!(n, 0);

        // MPOL_PREFERRED to node 1: prefers 1, falls back by SLIT distance from 1 -> 2 (18), then 0 (25).
        let n =
            topo.build_zonelist_order(MPOL_PREFERRED, 0b010, 0, MPOL_HOME_NODE_UNSET, 0, &mut zl);
        assert_eq!(&zl[..n], &[1, 2, 0]);

        // MPOL_PREFERRED with empty nodemask (0) means local placement on calling CPU's node (node 1).
        assert_eq!(topo.select_node(MPOL_PREFERRED, 0, 1, 0), 1);
        let n = topo.build_zonelist_order(MPOL_PREFERRED, 0, 1, MPOL_HOME_NODE_UNSET, 0, &mut zl);
        assert_eq!(&zl[..n], &[1, 2, 0]);

        // MPOL_INTERLEAVE across {0, 1}: cursor 1 selects node 1, fallback to 0 (in pool), then 2 (online).
        let n =
            topo.build_zonelist_order(MPOL_INTERLEAVE, 0b011, 0, MPOL_HOME_NODE_UNSET, 1, &mut zl);
        assert_eq!(&zl[..n], &[1, 0, 2]);

        // Closest node in {1, 2} from node 0 is node 2 (dist 15 vs 25).
        assert_eq!(topo.closest_node_in_mask(0, 0b110), Some(2));

        // SRAT phys ranges lookup.
        let mut ranges = [(0u64, 0u64); MAX_NUMA_MEM_RANGES];
        let rc = topo.phys_ranges_for_node(1, &mut ranges);
        assert_eq!(rc, 1);
        assert_eq!(ranges[0], (0x4000_0000, 0x8000_0000));
    }
}
