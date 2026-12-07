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
                if allowed != 0 {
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
}

static ONLINE_NODES_MASK_FAST: AtomicU64 = AtomicU64::new(1);
static NUMA_TOPOLOGY: RwLock<NumaTopology> = RwLock::new(NumaTopology::single_node_default());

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
    *NUMA_TOPOLOGY.write() = topo;
    ONLINE_NODES_MASK_FAST.store(mask, Ordering::Release);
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
}
