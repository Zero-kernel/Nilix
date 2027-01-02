//! Cgroup v2 Filesystem (cgroupfs)
//!
//! Provides /sys/fs/cgroup virtual filesystem for cgroup management:
//! - Directory hierarchy mirrors cgroup tree
//! - mkdir/rmdir create/delete cgroups
//! - Control files for limits and statistics
//!
//! # Control Files
//!
//! - `cgroup.procs` - List/migrate task PIDs
//! - `cgroup.controllers` - Available controllers (read-only)
//! - `cgroup.subtree_control` - Controllers enabled for children
//! - `cpu.weight` - CPU scheduling weight (1-10000)
//! - `cpu.max` - CPU quota (quota period)
//! - `memory.max` - Memory hard limit
//! - `memory.high` - Memory soft limit
//! - `memory.current` - Current memory usage (read-only)
//! - `memory.swap.current` - Current swap usage (read-only)
//! - `pids.max` - Maximum PIDs
//! - `pids.current` - Current PID count (read-only)
//! - `io.max` - I/O bandwidth/IOPS limits
//! - `io.stat` - I/O statistics (read-only)

use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, Stat, TimeSpec};
use alloc::string::String;
use alloc::sync::Arc;
#[cfg(test)]
use alloc::{format, string::ToString, vec::Vec};
use core::any::Any;
use core::convert::TryFrom;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::cgroup::{
    self, CgroupArc, CgroupControllers, CgroupError, CgroupId, CgroupLimits,
};
use kernel_core::process::ProcessState;
use kernel_core::{process, FileDescriptor};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedString, AdmittedVec, HeapCharge,
    HeapClass,
};
use spin::Mutex;

/// Maximum tracked named cgroup directory mappings.
const MAX_CGROUP_NAMES: usize = 4096;

// Child IDs are globally unique. Index the existing names by ID so readdir
// and procfs can resolve one alias without scanning unrelated cgroups.
static CGROUP_NAMES: Mutex<AdmittedMap<CgroupId, (CgroupId, AdmittedString)>> =
    Mutex::new(AdmittedMap::new(HeapClass::Cgroup));

fn online_cpu_mask() -> u64 {
    let raw = kernel_core::online_cpu_mask();
    if raw == 0 {
        1
    } else {
        raw
    }
}

fn parse_cpulist(input: &str) -> Result<u64, FsError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    let mut mask = 0u64;
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(FsError::Invalid);
        }
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start: u32 = start_s.trim().parse().map_err(|_| FsError::Invalid)?;
            let end: u32 = end_s.trim().parse().map_err(|_| FsError::Invalid)?;
            if start > end || end >= 64 {
                return Err(FsError::Invalid);
            }
            for bit in start..=end {
                mask |= 1u64 << bit;
            }
        } else {
            let bit: u32 = part.parse().map_err(|_| FsError::Invalid)?;
            if bit >= 64 {
                return Err(FsError::Invalid);
            }
            mask |= 1u64 << bit;
        }
    }
    Ok(mask)
}

/// Parse a Linux cgroup v2 `memory.reclaim` byte count (`"4096"`, `"64K"`, `"2M"`, `"1G"`).
fn parse_memory_reclaim_bytes(input: &str) -> Result<u64, FsError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(FsError::Invalid);
    }
    let bytes = trimmed.as_bytes();
    let (num_str, mult): (&str, u64) = match bytes[bytes.len() - 1] {
        b'K' | b'k' => (&trimmed[..trimmed.len() - 1], 1024),
        b'M' | b'm' => (&trimmed[..trimmed.len() - 1], 1024 * 1024),
        b'G' | b'g' => (&trimmed[..trimmed.len() - 1], 1024 * 1024 * 1024),
        _ => (trimmed, 1),
    };
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(FsError::Invalid);
    }
    let val: u64 = num_str.parse().map_err(|_| FsError::Invalid)?;
    val.checked_mul(mult).ok_or(FsError::Invalid)
}

#[cfg(test)]
fn format_cpulist(mask: u64) -> Result<AdmittedString, FsError> {
    let mut out = AdmittedString::new(HeapClass::Cgroup);
    write_cpulist(&mut out, mask)?;
    Ok(out)
}

/// Append a Linux CPU list and newline to a stack or admitted buffer.
pub(crate) fn write_cpulist(out: &mut impl core::fmt::Write, mask: u64) -> Result<(), FsError> {
    let mut first = true;
    let mut bit = 0u32;
    while bit < 64 {
        if (mask & (1u64 << bit)) == 0 {
            bit += 1;
            continue;
        }
        let start = bit;
        while bit + 1 < 64 && (mask & (1u64 << (bit + 1))) != 0 {
            bit += 1;
        }
        let end = bit;
        if !first {
            out.write_str(",").map_err(|_| FsError::NoMem)?;
        }
        first = false;
        if start == end {
            write!(out, "{}", start).map_err(|_| FsError::NoMem)?;
        } else {
            write!(out, "{}-{}", start, end).map_err(|_| FsError::NoMem)?;
        }
        bit += 1;
    }
    out.write_str("\n").map_err(|_| FsError::NoMem)?;
    Ok(())
}

fn register_cgroup_name(
    parent_id: CgroupId,
    child_id: CgroupId,
    name: &str,
) -> Result<(), FsError> {
    let mut owned = AdmittedString::new(HeapClass::Cgroup);
    owned.try_push_str(name).map_err(|_| FsError::NoMem)?;
    let mut map = CGROUP_NAMES.lock();
    // Prune stale entries whose cgroup no longer exists.
    map.retain(|cid, _| cgroup::lookup_cgroup(*cid).is_some());
    if map.len() >= MAX_CGROUP_NAMES {
        return Err(FsError::NoSpace);
    }
    map.try_insert(child_id, (parent_id, owned))
        .map(|_| ())
        .map_err(|_| FsError::NoMem)
}

fn unregister_cgroup_name(child_id: CgroupId) {
    CGROUP_NAMES.lock().remove(&child_id);
}

fn find_named_child(parent_id: CgroupId, name: &str) -> Option<CgroupId> {
    CGROUP_NAMES
        .lock()
        .iter()
        .find_map(|(&cid, (pid, n))| (*pid == parent_id && n.as_str() == name).then_some(cid))
}

/// Numeric fallback accepts exactly the spelling emitted by readdir.
fn parse_canonical_cgroup_id(name: &str) -> Option<CgroupId> {
    if name.is_empty()
        || (name.len() > 1 && name.starts_with('0'))
        || !name.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    name.parse().ok()
}

/// A registered name replaces the numeric pseudo-name. Keep lookup, mkdir
/// collision detection and unlink on the same namespace rules.
fn child_id_by_name(parent: &CgroupArc, name: &str) -> Option<CgroupId> {
    if let Some(id) = find_named_child(parent.id(), name).filter(|&id| parent.has_child(id)) {
        return Some(id);
    }
    let id = parse_canonical_cgroup_id(name)?;
    (parent.has_child(id) && !CGROUP_NAMES.lock().contains_key(&id)).then_some(id)
}

/// Look up the registered directory name for `cgroup_id` (if created with a name via `cgroupfs`).
pub(crate) fn lookup_cgroup_name(cgroup_id: CgroupId) -> Result<Option<AdmittedString>, FsError> {
    let map = CGROUP_NAMES.lock();
    let Some((_, name)) = map.get(&cgroup_id) else {
        return Ok(None);
    };
    let mut copy = AdmittedString::new(HeapClass::Procfs);
    copy.try_push_str(name.as_str())
        .map_err(|_| FsError::NoMem)?;
    Ok(Some(copy))
}

/// Copy the alias directly into the dirent, without an intermediate procfs string.
fn child_dirent_name(child_id: CgroupId) -> Result<String, FsError> {
    if let Some((_, alias)) = CGROUP_NAMES.lock().get(&child_id) {
        return crate::types::try_dirent_name(alias.as_str());
    }
    crate::types::try_dirent_name_from_u64(child_id)
}

/// Runtime cgroupfs inode construction must participate in the fallible heap
/// admission contract. The charge is embedded in each inode payload so it
/// remains live exactly as long as the Arc.
fn try_new_cgroupfs_arc<T>(build: impl FnOnce(HeapCharge) -> T) -> Result<Arc<T>, FsError> {
    let bytes = arc_charge_bytes::<T>().map_err(|_| FsError::NoMem)?;
    let reservation = try_reserve_heap(HeapClass::Cgroup, bytes).map_err(|_| FsError::NoMem)?;
    let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
    Arc::try_new(build(charge)).map_err(|_| FsError::NoMem)
}

/// Deterministic inode computation replaces unstable NEXT_INO counter.
/// Inode = (cgroup_id + 1) * STRIDE + file_offset.
/// J2-SHARED-CORE: STRIDE widened 16 → 64 (1 dir + up to 63 control files). The
/// previous 16 left only 3 spare slots; the J.2 items 7-10 add per-cgroup control
/// files (files.max/current, ports.max/current, vfs_dir.max/current, …) which
/// would push ctrl_index+1 ≥ 16 and ALIAS (cgroup_id+2)*16 = the next cgroup's dir
/// inode. The arithmetic below is stride-parametric, so widening before any file is
/// appended preserves R154-2 determinism and keeps inodes for files at the same
/// CtrlKind index stable.
/// file_offset: 0 = directory, 1..=63 = control files (CtrlKind::all() index + 1).
const CGROUPFS_INO_STRIDE: u64 = 64;

/// Compute deterministic inode for a cgroup directory.
fn cgroup_dir_ino(cgroup_id: CgroupId) -> u64 {
    (cgroup_id + 1) * CGROUPFS_INO_STRIDE
}

/// Compute deterministic inode for a cgroup control file.
/// `ctrl_index` is the 0-based index into CtrlKind::all().
fn cgroup_ctrl_ino(cgroup_id: CgroupId, ctrl_index: usize) -> u64 {
    (cgroup_id + 1) * CGROUPFS_INO_STRIDE + (ctrl_index as u64) + 1
}

// ============================================================================
// Control File Types
// ============================================================================

/// Types of control files in cgroupfs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CtrlKind {
    /// cgroup.procs - List/migrate tasks
    Procs,
    /// cgroup.controllers - Available controllers (read-only)
    Controllers,
    /// cgroup.subtree_control - Controllers for children
    SubtreeControl,
    /// cpu.weight - CPU scheduling weight
    CpuWeight,
    /// cpu.max - CPU quota
    CpuMax,
    /// memory.max - Memory hard limit
    MemoryMax,
    /// memory.high - Memory soft limit
    MemoryHigh,
    /// memory.current - Current memory usage (read-only)
    MemoryCurrent,
    /// pids.max - Maximum PIDs
    PidsMax,
    /// pids.current - Current PID count (read-only)
    PidsCurrent,
    /// io.max - I/O bandwidth/IOPS limits
    IoMax,
    /// io.stat - I/O statistics (read-only)
    IoStat,
    // J.2 items 7/8/10: per-cgroup FD / ephemeral-port / VFS-dir control files.
    // APPENDED here AND in all() — the order is load-bearing: index() drives the
    // deterministic inode, so a control file's inode stays stable only if
    // new kinds are added at the END. (kmem — item 9 — is intentionally NOT
    // exposed: its counter is not yet wired, see the StatsBuf note in syscall.rs.)
    /// Files.max - Maximum open file descriptors (FILES controller)
    FilesMax,
    /// Files.current - Current open FD count (read-only)
    FilesCurrent,
    /// Ports.max - Maximum ephemeral ports (NET controller)
    PortsMax,
    /// Ports.current - Current ephemeral-port count (read-only)
    PortsCurrent,
    /// vfs_dir.max - Maximum per-tenant VFS dir-enumeration bytes (MEMORY controller)
    VfsDirMax,
    /// vfs_dir.current - Current in-flight dir-enumeration bytes (read-only)
    VfsDirCurrent,
    /// cpu.stat - Hierarchical CPU usage and quota throttle statistics (read-only)
    CpuStat,
    /// cgroup.threads - List/migrate threads
    Threads,
    /// cgroup.events - Populated / frozen state (read-only)
    Events,
    /// cgroup.freeze - Freeze / thaw cgroup (0 or 1)
    Freeze,
    /// cgroup.type - Cgroup domain type (read-only)
    Type,
    /// memory.events - Memory controller event counters (read-only)
    MemoryEvents,
    /// pids.events - PIDs controller event counters (read-only)
    PidsEvents,
    /// cpuset.cpus - Configured CPU affinity list
    CpusetCpus,
    /// cpuset.cpus.effective - Effective online CPU list (read-only)
    CpusetCpusEffective,
    /// cpuset.mems - Configured memory node list
    CpusetMems,
    /// cpuset.mems.effective - Effective memory node list (read-only)
    CpusetMemsEffective,
    // Module 5 — cgroup v2 PSI, cgroup.kill, cgroup.stat, memory/pids peaks & stats,
    // memory.min/low/oom.group, and cpu.weight.nice. Appended last for inode stability.
    /// cgroup.kill - Send SIGKILL to all tasks in subtree (write-only "1")
    Kill,
    /// cgroup.stat - Subtree descendant counts (read-only)
    Stat,
    /// cpu.pressure - CPU PSI metrics & trigger validation
    CpuPressure,
    /// memory.pressure - Memory PSI metrics & trigger validation
    MemoryPressure,
    /// io.pressure - I/O PSI metrics & trigger validation
    IoPressure,
    /// memory.stat - Detailed memory controller breakdown (read-only)
    MemoryStat,
    /// memory.peak - Peak memory usage watermark (reset on write)
    MemoryPeak,
    /// memory.min - Hard memory reclaim protection floor
    MemoryMin,
    /// memory.low - Best-effort memory reclaim protection floor
    MemoryLow,
    /// memory.oom.group - Group OOM kill toggle (0 or 1)
    MemoryOomGroup,
    /// pids.peak - Peak PID count watermark (reset on write)
    PidsPeak,
    /// cpu.weight.nice - CPU weight expressed as nice value (-20..=19)
    CpuWeightNice,
    /// memory.reclaim - Proactive hierarchical memory reclaim (write-only byte count)
    MemoryReclaim,
    /// memory.swap.current - Current swap usage (read-only)
    MemorySwapCurrent,
}

impl CtrlKind {
    /// Get the filename for this control file
    fn filename(&self) -> &'static str {
        match self {
            CtrlKind::Procs => "cgroup.procs",
            CtrlKind::Controllers => "cgroup.controllers",
            CtrlKind::SubtreeControl => "cgroup.subtree_control",
            CtrlKind::CpuWeight => "cpu.weight",
            CtrlKind::CpuMax => "cpu.max",
            CtrlKind::MemoryMax => "memory.max",
            CtrlKind::MemoryHigh => "memory.high",
            CtrlKind::MemoryCurrent => "memory.current",
            CtrlKind::MemorySwapCurrent => "memory.swap.current",
            CtrlKind::PidsMax => "pids.max",
            CtrlKind::PidsCurrent => "pids.current",
            CtrlKind::IoMax => "io.max",
            CtrlKind::IoStat => "io.stat",
            CtrlKind::FilesMax => "files.max",
            CtrlKind::FilesCurrent => "files.current",
            CtrlKind::PortsMax => "ports.max",
            CtrlKind::PortsCurrent => "ports.current",
            CtrlKind::VfsDirMax => "vfs_dir.max",
            CtrlKind::VfsDirCurrent => "vfs_dir.current",
            CtrlKind::CpuStat => "cpu.stat",
            CtrlKind::Threads => "cgroup.threads",
            CtrlKind::Events => "cgroup.events",
            CtrlKind::Freeze => "cgroup.freeze",
            CtrlKind::Type => "cgroup.type",
            CtrlKind::MemoryEvents => "memory.events",
            CtrlKind::PidsEvents => "pids.events",
            CtrlKind::CpusetCpus => "cpuset.cpus",
            CtrlKind::CpusetCpusEffective => "cpuset.cpus.effective",
            CtrlKind::CpusetMems => "cpuset.mems",
            CtrlKind::CpusetMemsEffective => "cpuset.mems.effective",
            CtrlKind::Kill => "cgroup.kill",
            CtrlKind::Stat => "cgroup.stat",
            CtrlKind::CpuPressure => "cpu.pressure",
            CtrlKind::MemoryPressure => "memory.pressure",
            CtrlKind::IoPressure => "io.pressure",
            CtrlKind::MemoryStat => "memory.stat",
            CtrlKind::MemoryPeak => "memory.peak",
            CtrlKind::MemoryMin => "memory.min",
            CtrlKind::MemoryLow => "memory.low",
            CtrlKind::MemoryOomGroup => "memory.oom.group",
            CtrlKind::PidsPeak => "pids.peak",
            CtrlKind::CpuWeightNice => "cpu.weight.nice",
            CtrlKind::MemoryReclaim => "memory.reclaim",
        }
    }

    /// These files describe resources granted by the parent. Membership
    /// and subtree management still follow the node's own delegation.
    fn parent_controlled(&self) -> bool {
        matches!(
            self,
            Self::CpuWeight
                | Self::CpuWeightNice
                | Self::CpuMax
                | Self::MemoryMax
                | Self::MemoryHigh
                | Self::MemoryMin
                | Self::MemoryLow
                | Self::PidsMax
                | Self::IoMax
                | Self::FilesMax
                | Self::PortsMax
                | Self::VfsDirMax
                | Self::Freeze
                | Self::CpusetCpus
                | Self::CpusetMems
        )
    }

    /// Check if this control file is read-only
    fn is_readonly(&self) -> bool {
        matches!(
            self,
            CtrlKind::Controllers
                | CtrlKind::SubtreeControl
                | CtrlKind::MemoryCurrent
                | CtrlKind::MemorySwapCurrent
                | CtrlKind::PidsCurrent
                | CtrlKind::IoStat
                | CtrlKind::FilesCurrent
                | CtrlKind::PortsCurrent
                | CtrlKind::VfsDirCurrent
                | CtrlKind::CpuStat
                | CtrlKind::Events
                | CtrlKind::Type
                | CtrlKind::MemoryEvents
                | CtrlKind::PidsEvents
                | CtrlKind::CpusetCpusEffective
                | CtrlKind::CpusetMemsEffective
                | CtrlKind::Stat
                | CtrlKind::MemoryStat
        )
    }

    /// Check if this control file is write-only (mode `0o200`, e.g. `cgroup.kill`, `memory.reclaim`).
    fn is_writeonly(&self) -> bool {
        matches!(self, CtrlKind::Kill | CtrlKind::MemoryReclaim)
    }

    /// Check if this control requires a specific controller to be enabled
    fn required_controller(&self) -> Option<CgroupControllers> {
        match self {
            CtrlKind::CpuWeight
            | CtrlKind::CpuWeightNice
            | CtrlKind::CpuMax
            | CtrlKind::CpuStat => Some(CgroupControllers::CPU),
            CtrlKind::MemoryMax
            | CtrlKind::MemoryHigh
            | CtrlKind::MemoryMin
            | CtrlKind::MemoryLow
            | CtrlKind::MemoryOomGroup
            | CtrlKind::MemoryCurrent
            | CtrlKind::MemorySwapCurrent
            | CtrlKind::MemoryPeak
            | CtrlKind::MemoryStat
            | CtrlKind::MemoryEvents
            | CtrlKind::MemoryReclaim => Some(CgroupControllers::MEMORY),
            CtrlKind::PidsMax
            | CtrlKind::PidsCurrent
            | CtrlKind::PidsPeak
            | CtrlKind::PidsEvents => Some(CgroupControllers::PIDS),
            CtrlKind::IoMax | CtrlKind::IoStat => Some(CgroupControllers::IO),
            CtrlKind::FilesMax | CtrlKind::FilesCurrent => Some(CgroupControllers::FILES),
            CtrlKind::PortsMax | CtrlKind::PortsCurrent => Some(CgroupControllers::NET),
            CtrlKind::VfsDirMax | CtrlKind::VfsDirCurrent => Some(CgroupControllers::MEMORY),
            _ => None,
        }
    }

    /// Get all control file types
    fn all() -> &'static [CtrlKind] {
        &[
            CtrlKind::Procs,
            CtrlKind::Controllers,
            CtrlKind::SubtreeControl,
            CtrlKind::CpuWeight,
            CtrlKind::CpuMax,
            CtrlKind::MemoryMax,
            CtrlKind::MemoryHigh,
            CtrlKind::MemoryCurrent,
            CtrlKind::PidsMax,
            CtrlKind::PidsCurrent,
            CtrlKind::IoMax,
            CtrlKind::IoStat,
            // J.2 — appended last (inode stability, see CtrlKind doc).
            CtrlKind::FilesMax,
            CtrlKind::FilesCurrent,
            CtrlKind::PortsMax,
            CtrlKind::PortsCurrent,
            CtrlKind::VfsDirMax,
            CtrlKind::VfsDirCurrent,
            CtrlKind::CpuStat,
            // OCI / runc cgroup v2 standard files — appended last for inode stability.
            CtrlKind::Threads,
            CtrlKind::Events,
            CtrlKind::Freeze,
            CtrlKind::Type,
            CtrlKind::MemoryEvents,
            CtrlKind::PidsEvents,
            CtrlKind::CpusetCpus,
            CtrlKind::CpusetCpusEffective,
            CtrlKind::CpusetMems,
            CtrlKind::CpusetMemsEffective,
            // Module 5 — appended last for inode stability.
            CtrlKind::Kill,
            CtrlKind::Stat,
            CtrlKind::CpuPressure,
            CtrlKind::MemoryPressure,
            CtrlKind::IoPressure,
            CtrlKind::MemoryStat,
            CtrlKind::MemoryPeak,
            CtrlKind::MemoryMin,
            CtrlKind::MemoryLow,
            CtrlKind::MemoryOomGroup,
            CtrlKind::PidsPeak,
            CtrlKind::CpuWeightNice,
            CtrlKind::MemoryReclaim,
            CtrlKind::MemorySwapCurrent,
        ]
    }

    /// Get 0-based index of this control kind in all().
    fn index(&self) -> usize {
        CtrlKind::all().iter().position(|k| k == self).unwrap_or(0)
    }

    /// Parse filename to control kind
    fn from_filename(name: &str) -> Option<CtrlKind> {
        match name {
            "cgroup.procs" => Some(CtrlKind::Procs),
            "cgroup.controllers" => Some(CtrlKind::Controllers),
            "cgroup.subtree_control" => Some(CtrlKind::SubtreeControl),
            "cpu.weight" => Some(CtrlKind::CpuWeight),
            "cpu.max" => Some(CtrlKind::CpuMax),
            "memory.max" => Some(CtrlKind::MemoryMax),
            "memory.high" => Some(CtrlKind::MemoryHigh),
            "memory.current" => Some(CtrlKind::MemoryCurrent),
            "memory.swap.current" => Some(CtrlKind::MemorySwapCurrent),
            "pids.max" => Some(CtrlKind::PidsMax),
            "pids.current" => Some(CtrlKind::PidsCurrent),
            "io.max" => Some(CtrlKind::IoMax),
            "io.stat" => Some(CtrlKind::IoStat),
            "files.max" => Some(CtrlKind::FilesMax),
            "files.current" => Some(CtrlKind::FilesCurrent),
            "ports.max" => Some(CtrlKind::PortsMax),
            "ports.current" => Some(CtrlKind::PortsCurrent),
            "vfs_dir.max" => Some(CtrlKind::VfsDirMax),
            "vfs_dir.current" => Some(CtrlKind::VfsDirCurrent),
            "cpu.stat" => Some(CtrlKind::CpuStat),
            "cgroup.threads" => Some(CtrlKind::Threads),
            "cgroup.events" => Some(CtrlKind::Events),
            "cgroup.freeze" => Some(CtrlKind::Freeze),
            "cgroup.type" => Some(CtrlKind::Type),
            "memory.events" => Some(CtrlKind::MemoryEvents),
            "pids.events" => Some(CtrlKind::PidsEvents),
            "cpuset.cpus" => Some(CtrlKind::CpusetCpus),
            "cpuset.cpus.effective" => Some(CtrlKind::CpusetCpusEffective),
            "cpuset.mems" => Some(CtrlKind::CpusetMems),
            "cpuset.mems.effective" => Some(CtrlKind::CpusetMemsEffective),
            "cgroup.kill" => Some(CtrlKind::Kill),
            "cgroup.stat" => Some(CtrlKind::Stat),
            "cpu.pressure" => Some(CtrlKind::CpuPressure),
            "memory.pressure" => Some(CtrlKind::MemoryPressure),
            "io.pressure" => Some(CtrlKind::IoPressure),
            "memory.stat" => Some(CtrlKind::MemoryStat),
            "memory.peak" => Some(CtrlKind::MemoryPeak),
            "memory.min" => Some(CtrlKind::MemoryMin),
            "memory.low" => Some(CtrlKind::MemoryLow),
            "memory.oom.group" => Some(CtrlKind::MemoryOomGroup),
            "pids.peak" => Some(CtrlKind::PidsPeak),
            "cpu.weight.nice" => Some(CtrlKind::CpuWeightNice),
            "memory.reclaim" => Some(CtrlKind::MemoryReclaim),
            _ => None,
        }
    }
}

// ============================================================================
// CgroupFs
// ============================================================================

/// Cgroup v2 filesystem
pub struct CgroupFs {
    fs_id: u64,
    root: Arc<CgroupDirInode>,
}

impl CgroupFs {
    /// Create a new cgroupfs mounted at root cgroup (fallible, for `mount(2)`).
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        let fs_id = crate::identity::allocate_fs_id()?;
        let root_charge = mm::try_reserve_heap(
            HeapClass::Vfs,
            mm::arc_charge_bytes::<CgroupDirInode>().map_err(|_| FsError::NoMem)?,
        )
        .map_err(|_| FsError::NoMem)?
        .commit()
        .map_err(|_| FsError::NoMem)?;
        let root = Arc::try_new(CgroupDirInode {
            fs_id,
            ino: cgroup_dir_ino(0),
            cgroup_id: 0,
            _heap_charge: Some(root_charge),
        })
        .map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self { fs_id, root }).map_err(|_| FsError::NoMem)
    }

    /// Create a new cgroupfs mounted at root cgroup
    pub fn new() -> Arc<Self> {
        // overflow-safe ID allocation (standardized per R105-5 pattern)
        let fs_id = crate::identity::allocate_fs_id().expect("cgroupfs: filesystem IDs exhausted");

        // Root directory maps to root cgroup (id=0)
        // Deterministic inode computation
        // lint-fallible: BOUNDED(one root inode per cgroupfs mount; fixed)
        let root = Arc::new(CgroupDirInode {
            fs_id,
            ino: cgroup_dir_ino(0),
            cgroup_id: 0,
            _heap_charge: None,
        });

        // lint-fallible: BOUNDED(one CgroupFs object per mount; fixed)
        Arc::new(Self { fs_id, root })
    }
}

impl FileSystem for CgroupFs {
    /// Synthetic and volatile; success says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn enforces_rlimit_fsize(&self) -> bool {
        false
    }

    fn directory_parent(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let directory = inode
            .as_any()
            .downcast_ref::<CgroupDirInode>()
            .ok_or(FsError::NotDir)?;
        let cgroup = cgroup::lookup_cgroup(directory.cgroup_id).ok_or(FsError::NotFound)?;
        let Some(parent) = cgroup.parent() else {
            return Ok(None);
        };
        let parent_id = parent.id();
        let parent_inode = try_new_cgroupfs_arc(|charge| CgroupDirInode {
            fs_id: self.fs_id,
            ino: cgroup_dir_ino(parent_id),
            cgroup_id: parent_id,
            _heap_charge: Some(charge),
        })?;
        Ok(Some(crate::traits::DirectoryParent {
            inode: parent_inode,
            name: child_dirent_name(directory.cgroup_id)?,
            attached: true,
        }))
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "cgroup2"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        // Downcast to CgroupDirInode
        let dir = parent
            .as_any()
            .downcast_ref::<CgroupDirInode>()
            .ok_or(FsError::NotDir)?;

        dir.lookup_child(self.fs_id, name)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        // Only directories (cgroups) can be created
        if !mode.is_dir() {
            return Err(FsError::NotSupported);
        }

        let dir = parent
            .as_any()
            .downcast_ref::<CgroupDirInode>()
            .ok_or(FsError::NotDir)?;

        // Require root-ns CAP_SYS_ADMIN / CapRights::ADMIN or delegated subtree owner
        let Some(mapped_uid) = context.mapped_uid() else {
            return Err(FsError::PermDenied);
        };
        if !is_privileged_or_delegate(dir.cgroup_id, mapped_uid) {
            return Err(FsError::PermDenied);
        }

        let parent_cgroup = cgroup::lookup_cgroup(dir.cgroup_id).ok_or(FsError::NotFound)?;
        // A decimal name must not hide an unnamed kernel-created sibling.
        if CtrlKind::from_filename(name).is_some()
            || child_id_by_name(&parent_cgroup, name).is_some()
        {
            return Err(FsError::Exists);
        }
        let controllers = parent_cgroup.controllers();

        // Create child cgroup
        match cgroup::create_cgroup(dir.cgroup_id, controllers) {
            Ok(child) => {
                if let Err(err) = register_cgroup_name(dir.cgroup_id, child.id(), name) {
                    let _ = cgroup::delete_cgroup(child.id());
                    return Err(err);
                }
                // Deterministic inode from cgroup_id
                let ino = cgroup_dir_ino(child.id());
                // lint-fallible: BOUNDED(one inode per mkdir; live cgroup count is pids-controller bounded)
                match try_new_cgroupfs_arc(|charge| CgroupDirInode {
                    fs_id: self.fs_id,
                    ino,
                    cgroup_id: child.id(),
                    _heap_charge: Some(charge),
                }) {
                    Ok(inode) => Ok(inode as Arc<dyn Inode>),
                    Err(error) => {
                        unregister_cgroup_name(child.id());
                        // The cgroup is published before its directory inode
                        // can be admitted.  Roll it back on inode OOM so a
                        // failed mkdir cannot strand an empty cgroup/count
                        // entry that later blocks deletion.
                        if let Err(cleanup) = cgroup::delete_cgroup(child.id()) {
                            klog::kprintln!(
                                "[cgroupfs] inode admission rollback for cgroup {} failed: {:?}",
                                child.id(),
                                cleanup
                            );
                        }
                        Err(error)
                    }
                }
            }
            Err(CgroupError::DepthLimit) => Err(FsError::NoSpace),
            Err(CgroupError::CgroupLimit) => Err(FsError::NoSpace),
            Err(CgroupError::OutOfMemory) => Err(FsError::NoMem),
            Err(CgroupError::ControllerDisabled) => Err(FsError::Invalid),
            Err(_) => Err(FsError::Invalid),
        }
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<CgroupDirInode>()
            .ok_or(FsError::NotDir)?;

        // A cgroupfs control file (cgroup.procs, etc.) is never a directory
        // and is not a removable entry. The cgroup-dir-only scan below would report it as
        // ENOENT, but the POSIX type gate must see it as a NON-directory: rmdir(2) on it is
        // ENOTDIR — the fidelity the deleted syscall-layer stat() used to provide. Control-file
        // names and the numeric child-cgroup pseudo-names are disjoint, so this branch is exact;
        // unlink(2) and other cases stay ENOENT (control files are not removable).
        if CtrlKind::from_filename(name).is_some() {
            if must_be_dir == Some(true) {
                return Err(FsError::NotDir);
            }
            return Err(FsError::NotFound);
        }

        // Require root-ns CAP_SYS_ADMIN / CapRights::ADMIN or delegated subtree owner
        let Some(mapped_uid) = context.mapped_uid() else {
            return Err(FsError::PermDenied);
        };
        if !is_privileged_or_delegate(dir.cgroup_id, mapped_uid) {
            return Err(FsError::PermDenied);
        }

        // Find child cgroup by name
        let parent_cgroup = cgroup::lookup_cgroup(dir.cgroup_id).ok_or(FsError::NotFound)?;

        let child_id = child_id_by_name(&parent_cgroup, name).ok_or(FsError::NotFound)?;

        // bind the delete to the exact inode the manager revalidated (the
        // cgroup dir's deterministic ino) and honor the POSIX type gate. A cgroup is ALWAYS a
        // directory, so unlink(2) (must_be_dir == Some(false)) must refuse it with EISDIR
        // instead of silently deleting it; rmdir(2) (Some(true)) and None proceed.
        if cgroup_dir_ino(child_id) != expected_ino {
            return Err(FsError::PermDenied);
        }
        if must_be_dir == Some(false) {
            return Err(FsError::IsDir);
        }

        // Delete the cgroup
        match cgroup::delete_cgroup(child_id) {
            Ok(()) => {
                unregister_cgroup_name(child_id);
                Ok(())
            }
            // Cgroup rmdir of a non-empty cgroup is EBUSY in Linux (NOT
            // ENOTEMPTY). Map via FsError::Busy so the global FsError::NotEmpty=>ENOTEMPTY
            // errno-fidelity fix (for real-fs rmdir/rename) does not mis-report cgroup rmdir.
            Err(CgroupError::NotEmpty) => Err(FsError::Busy),
            Err(CgroupError::NotFound) => Err(FsError::NotFound),
            Err(CgroupError::PermissionDenied) => Err(FsError::PermDenied),
            Err(_) => Err(FsError::Invalid),
        }
    }
}

// ============================================================================
// CgroupDirInode
// ============================================================================

/// Directory inode representing a cgroup
pub(crate) struct CgroupDirInode {
    fs_id: u64,
    ino: u64,
    cgroup_id: CgroupId,
    _heap_charge: Option<HeapCharge>,
}

impl CgroupDirInode {
    #[inline]
    pub(crate) fn cgroup_id(&self) -> CgroupId {
        self.cgroup_id
    }
    /// Look up a child by name (control file or child cgroup directory)
    fn lookup_child(&self, fs_id: u64, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        // First, check if it's a control file
        if let Some(kind) = CtrlKind::from_filename(name) {
            // Linux CFTYPE_NOT_ON_ROOT: these control files do not exist on root cgroup.
            if self.cgroup_id == 0
                && matches!(
                    kind,
                    CtrlKind::Kill
                        | CtrlKind::MemoryMin
                        | CtrlKind::MemoryLow
                        | CtrlKind::MemoryOomGroup
                        | CtrlKind::IoMax
                )
            {
                return Err(FsError::NotFound);
            }
            // Check if the required controller is enabled
            if let Some(required) = kind.required_controller() {
                let cgroup = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
                if !cgroup.controllers().contains(required) {
                    return Err(FsError::NotFound);
                }
            }

            // Deterministic inode from cgroup_id + control index
            let ino = cgroup_ctrl_ino(self.cgroup_id, kind.index());
            // lint-fallible: BOUNDED(one inode per control-file lookup)
            return try_new_cgroupfs_arc(|charge| CgroupCtrlInode {
                fs_id,
                ino,
                cgroup_id: self.cgroup_id,
                kind,
                _heap_charge: Some(charge),
            })
            .map(|inode| inode as Arc<dyn Inode>);
        }

        let parent = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
        let child_id = child_id_by_name(&parent, name).ok_or(FsError::NotFound)?;
        try_new_cgroupfs_arc(|charge| CgroupDirInode {
            fs_id,
            ino: cgroup_dir_ino(child_id),
            cgroup_id: child_id,
            _heap_charge: Some(charge),
        })
        .map(|inode| inode as Arc<dyn Inode>)
    }

    /// Select one visible control file and count the complete fixed enum set
    /// without allocating. RF186-5: `readdir` must remain operational under
    /// heap exhaustion; even a bounded `collect()` can invoke the OOM handler.
    fn available_ctrl_file_at(&self, target: usize) -> Result<(Option<CtrlKind>, usize), FsError> {
        let cgroup = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
        let controllers = cgroup.controllers();
        let mut selected = None;
        let mut visible = 0usize;
        for kind in CtrlKind::all().iter().copied() {
            if self.cgroup_id == 0
                && matches!(
                    kind,
                    CtrlKind::Kill
                        | CtrlKind::MemoryMin
                        | CtrlKind::MemoryLow
                        | CtrlKind::MemoryOomGroup
                        | CtrlKind::IoMax
                )
            {
                continue;
            }
            let enabled = kind
                .required_controller()
                .map_or(true, |required| controllers.contains(required));
            if !enabled {
                continue;
            }
            if visible == target {
                selected = Some(kind);
            }
            visible += 1;
        }
        Ok((selected, visible))
    }
}

impl Inode for CgroupDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // Reflect delegated owner in DAC metadata so non-root
        // delegated managers pass VFS permission checks.
        let owner = effective_owner(self.cgroup_id, false);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: owner,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let (ctrl_file, ctrl_count) = self.available_ctrl_file_at(offset)?;

        // First, list control files
        if let Some(kind) = ctrl_file {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    // Was annotated BOUNDED and left infallible. The bound
                    // is real but irrelevant — a 32-byte allocation still aborts
                    // the kernel on an exhausted heap, and unprivileged directory
                    // enumeration must return ENOMEM instead.
                    name: crate::types::try_dirent_name(kind.filename())?,
                    // Deterministic inode
                    ino: cgroup_ctrl_ino(self.cgroup_id, kind.index()),
                    file_type: FileType::Regular,
                },
            )));
        }

        // The cookie is a live ordinal. Reuse the parent's sorted index so a
        // retry, seek or EOF probe never copies a whole directory. The child
        // lock is released before taking the name lock or allocating a name.
        let parent = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
        let Some(child_id) = parent.child_id_at(offset - ctrl_count) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: child_dirent_name(child_id)?,
                ino: cgroup_dir_ino(child_id),
                file_type: FileType::Directory,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// CgroupCtrlInode
// ============================================================================

const CONTROL_STACK_BYTES: usize = 2048;
// At most 64 two-digit indices, each with a separator or final newline.
const _: () = assert!(64 * 3 <= CONTROL_STACK_BYTES);
// Two decimal u32 device numbers and four decimal u64 rates ("max" is shorter).
// The entire io.max snapshot fits even if every rule uses every digit.
const IO_MAX_ROW_BYTES: usize = 2 * 10 + 4 * 20 + ": rbps= wbps= riops= wiops=\n".len();
const _: () = assert!(cgroup::MAX_IO_DEVICE_LIMITS * IO_MAX_ROW_BYTES <= CONTROL_STACK_BYTES);

/// Control file inode for cgroup settings
struct CgroupCtrlInode {
    fs_id: u64,
    ino: u64,
    cgroup_id: CgroupId,
    kind: CtrlKind,
    _heap_charge: Option<HeapCharge>,
}

impl CgroupCtrlInode {
    /// Apply the same host-root / ADMIN / delegation boundary as cgroup stats
    /// syscalls. Recheck on every read, including inherited or already-open FDs.
    fn authorized_cgroup(&self) -> Result<CgroupArc, FsError> {
        let cgroup = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
        let Some(auth) =
            kernel_core::process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
        else {
            return Err(FsError::PermDenied);
        };
        if !can_access_control(
            &cgroup,
            auth.host_euid,
            auth.is_host_root,
            auth.has_cap_rights,
        ) {
            return Err(FsError::PermDenied);
        }
        Ok(cgroup)
    }

    /// Check both endpoints and the target identity before reporting transient
    /// task state. Repeat on the PCB guard held through migration, since both
    /// the source and the credentials can change after preflight.
    fn authorize_migration_target(
        &self,
        target: &process::Process,
        auth: &process::CgroupGovernanceAuth,
    ) -> Result<(), FsError> {
        cgroup::authorize_cgroup_migrate(
            target.cgroup_id,
            self.cgroup_id,
            auth.host_euid,
            auth.is_host_root,
            auth.has_cap_rights,
        )
        .map_err(|err| match err {
            CgroupError::NotFound => FsError::NotFound,
            _ => FsError::PermDenied,
        })?;

        if !auth.is_host_root && target.pid != auth.pid {
            // Delegation alone grants no authority over another user's tasks.
            // Honor inherited UID origins and never match two unmapped IDs.
            let euid = auth.host_euid.ok_or(FsError::PermDenied)?;
            let shared = target.shared_credentials();
            let creds = shared.try_read().ok_or(FsError::PermDenied)?;
            let real = creds.host_real_ids(&target.user_ns).0;
            let saved = creds.host_saved_ids(&target.user_ns).0;
            if real != Some(euid) && saved != Some(euid) {
                return Err(FsError::PermDenied);
            }
        }
        if target.procfs_unpublished || target.state == ProcessState::Provisioning {
            return Err(FsError::Busy);
        }
        if matches!(
            target.state,
            ProcessState::Zombie | ProcessState::Terminated
        ) {
            return Err(FsError::NotFound);
        }
        Ok(())
    }

    fn caller_pid_namespace() -> Result<kernel_core::PidNamespaceArc, FsError> {
        let pid = process::current_pid().ok_or(FsError::NotFound)?;
        process::with_process_ref(pid, |caller| {
            kernel_core::owning_namespace(&caller.lock().pid_ns_chain)
        })
        .flatten()
        .ok_or(FsError::NotFound)
    }

    fn pid_in_chain(
        chain: &[kernel_core::pid_namespace::PidNamespaceMembership],
        viewer: &kernel_core::PidNamespaceArc,
    ) -> Option<usize> {
        chain
            .iter()
            .find(|member| Arc::ptr_eq(&member.ns, viewer))
            .map(|member| member.pid)
    }

    /// Snapshot directly attached members of `cgroup` and translate them into
    /// `viewer` while holding `PROCESS_TABLE.read()`.
    ///
    /// Reading `pid_ns_chain` directly under the PCB lock avoids acquiring PID
    /// namespace map locks under PCB locks and eliminates PID-recycling TOCTOU
    /// between snapshot collection and namespace translation.
    fn format_members(
        &self,
        cgroup: &CgroupArc,
        viewer: &kernel_core::PidNamespaceArc,
    ) -> Result<AdmittedString, FsError> {
        use core::fmt::Write;

        let attached = cgroup.snapshot_tasks().map_err(|_| FsError::NoMem)?;
        if attached.is_empty() {
            return Ok(AdmittedString::new(HeapClass::Cgroup));
        }

        let mut entries: AdmittedVec<(usize, usize)> = AdmittedVec::new(HeapClass::Cgroup);
        entries
            .try_reserve_exact(attached.len())
            .map_err(|_| FsError::NoMem)?;

        {
            let table = process::PROCESS_TABLE.read();
            for &raw_tid in attached.as_slice() {
                let Ok(pid) = usize::try_from(raw_tid) else {
                    continue;
                };
                let Some(Some(task_arc)) = table.get(pid) else {
                    continue;
                };

                let entry = {
                    let task = task_arc.lock();
                    if task.is_kthread
                        || task.procfs_unpublished
                        || task.cgroup_id != self.cgroup_id
                        || matches!(
                            task.state,
                            ProcessState::Provisioning
                                | ProcessState::Zombie
                                | ProcessState::Terminated
                        )
                    {
                        continue;
                    }

                    if self.kind == CtrlKind::Threads || task.pid == task.tgid {
                        let global_id = if self.kind == CtrlKind::Procs {
                            task.tgid
                        } else {
                            task.pid
                        };
                        let local_id = Self::pid_in_chain(&task.pid_ns_chain, viewer).unwrap_or(0);
                        Some((global_id, local_id))
                    } else {
                        // Non-leader thread in `cgroup.procs`: resolve the
                        // thread-group leader's local PID in `viewer` without
                        // holding two PCB locks simultaneously.
                        let tgid = task.tgid;
                        let group = Arc::clone(&task.thread_group);
                        let owned_by_viewer = task
                            .pid_ns_chain
                            .last()
                            .is_some_and(|member| Arc::ptr_eq(&member.ns, viewer));
                        let cached_ns_tgid = task.ns_tgid;
                        let visible_in_viewer =
                            Self::pid_in_chain(&task.pid_ns_chain, viewer).is_some();
                        drop(task);

                        let local_id = if !visible_in_viewer {
                            0
                        } else {
                            let from_leader = table
                                .get(tgid)
                                .and_then(|slot| slot.as_ref())
                                .and_then(|leader_arc| {
                                    let leader = leader_arc.lock();
                                    if !Arc::ptr_eq(&leader.thread_group, &group) {
                                        return None;
                                    }
                                    Self::pid_in_chain(&leader.pid_ns_chain, viewer)
                                });
                            from_leader
                                .or_else(|| {
                                    (owned_by_viewer && cached_ns_tgid != 0)
                                        .then_some(cached_ns_tgid)
                                })
                                .unwrap_or(0)
                        };
                        Some((tgid, local_id))
                    }
                };

                if let Some(pair) = entry {
                    entries.push_reserved(pair).map_err(|_| FsError::NoMem)?;
                }
            }
        }
        drop(attached);

        // Deduplicate by global ID before sorting by local ID so each distinct
        // hidden group retains its own `0` while multiple threads of one group
        // collapse into a single entry in `cgroup.procs`.
        entries.sort_unstable_by_key(|&(global_id, local_id)| {
            (global_id, core::cmp::Reverse(local_id))
        });
        let mut previous = None;
        entries.retain(|&(global_id, _)| previous.replace(global_id) != Some(global_id));
        entries.sort_unstable_by_key(|&(_, local_id)| local_id);

        let mut out = AdmittedString::new(HeapClass::Cgroup);
        for &(_, local_id) in entries.as_slice() {
            writeln!(&mut out, "{local_id}").map_err(|_| FsError::NoMem)?;
        }
        Ok(out)
    }

    /// Format bounded control files directly into a fixed stack buffer without
    /// any heap allocation (fail-safe under OOM). Returns `Some(len)` if handled
    /// without overflowing the stack buffer. Membership and io.stat use separate readers.
    fn format_control_stack(
        &self,
        cgroup: &CgroupArc,
        out: &mut [u8; CONTROL_STACK_BYTES],
    ) -> Option<usize> {
        struct StackWriter<'a> {
            buf: &'a mut [u8],
            len: usize,
            overflowed: bool,
        }
        impl core::fmt::Write for StackWriter<'_> {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                let bytes = s.as_bytes();
                let avail = self.buf.len().saturating_sub(self.len);
                if bytes.len() > avail {
                    self.overflowed = true;
                }
                let n = bytes.len().min(avail);
                self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
                self.len += n;
                Ok(())
            }
        }
        impl StackWriter<'_> {
            fn cpulist(&mut self, mask: u64) -> Option<usize> {
                write_cpulist(self, mask).ok()?;
                (!self.overflowed).then_some(self.len)
            }
        }
        let mut w = StackWriter {
            buf: out,
            len: 0,
            overflowed: false,
        };
        match self.kind {
            CtrlKind::CpuStat => {
                let stats = cgroup.get_stats();
                // Export independently accumulated user/system counters directly
                // so sub-microsecond system growth never makes `user_usec`
                // decrease (M4-01).
                let usage_usec = stats.cpu_time_ns / 1_000;
                let user_usec = stats.cpu_user_ns / 1_000;
                let system_usec = stats.cpu_system_ns / 1_000;
                let throttled_usec = stats.cpu_throttled_ns / 1_000;
                let _ = core::fmt::write(
                    &mut w,
                    format_args!(
                        "usage_usec {}\nuser_usec {}\nsystem_usec {}\nnr_periods {}\nnr_throttled {}\nthrottled_usec {}\n",
                        usage_usec,
                        user_usec,
                        system_usec,
                        stats.cpu_nr_periods,
                        stats.cpu_nr_throttled,
                        throttled_usec
                    ),
                );
                Some(w.len)
            }
            CtrlKind::Events => {
                let stats = cgroup.get_stats();
                let populated = usize::from(stats.pids_current > 0);
                let frozen = usize::from(cgroup.is_effectively_frozen());
                let _ = core::fmt::write(
                    &mut w,
                    format_args!("populated {}\nfrozen {}\n", populated, frozen),
                );
                Some(w.len)
            }
            CtrlKind::Freeze => {
                let _ = core::fmt::write(
                    &mut w,
                    format_args!("{}\n", usize::from(cgroup.is_self_frozen())),
                );
                Some(w.len)
            }
            CtrlKind::Type => {
                let _ = core::fmt::write(&mut w, format_args!("domain\n"));
                Some(w.len)
            }
            CtrlKind::MemoryEvents => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(
                    &mut w,
                    format_args!(
                        "low {}\nhigh {}\nmax {}\noom {}\noom_kill {}\n",
                        stats.memory_events_low,
                        stats.memory_events_high,
                        stats.memory_events_max,
                        stats.memory_events_max,
                        stats.memory_events_oom_kill
                    ),
                );
                Some(w.len)
            }
            CtrlKind::PidsEvents => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("max {}\n", stats.pids_events_max));
                Some(w.len)
            }
            CtrlKind::Stat => {
                let nr_desc = cgroup.count_descendants();
                let _ = core::fmt::write(
                    &mut w,
                    format_args!("nr_descendants {}\nnr_dying_descendants 0\n", nr_desc),
                );
                Some(w.len)
            }
            CtrlKind::CpuPressure => {
                let snap = cgroup.psi_snapshot(cgroup::PsiResource::Cpu);
                // Linux 6.1+ PSI ABI emits a zero-valued compatibility `full` line
                // on root `cpu.pressure` while still rejecting `full` trigger writes.
                if self.cgroup_id == 0 {
                    let mut root_snap = snap;
                    root_snap.full_avg10 = (0, 0);
                    root_snap.full_avg60 = (0, 0);
                    root_snap.full_avg300 = (0, 0);
                    root_snap.full_total_us = 0;
                    write_psi_to(&mut w, &root_snap, true);
                } else {
                    write_psi_to(&mut w, &snap, true);
                }
                Some(w.len)
            }
            CtrlKind::MemoryPressure => {
                let snap = cgroup.psi_snapshot(cgroup::PsiResource::Memory);
                write_psi_to(&mut w, &snap, true);
                Some(w.len)
            }
            CtrlKind::IoPressure => {
                let snap = cgroup.psi_snapshot(cgroup::PsiResource::Io);
                write_psi_to(&mut w, &snap, true);
                Some(w.len)
            }
            CtrlKind::MemoryStat => {
                let stats = cgroup.get_stats();
                let anon = stats.memory_current.saturating_sub(stats.kmem_current);
                let kernel = stats.kmem_current.saturating_add(stats.vfs_dir_current);
                let _ = core::fmt::write(
                    &mut w,
                    format_args!(
                        "anon {}\nfile 0\nkernel {}\nkernel_stack 0\npagetables 0\nsock 0\nslab {}\ninactive_anon {}\nactive_anon 0\ninactive_file 0\nactive_file 0\nunevictable 0\npgfault 0\npgmajfault 0\n",
                        anon, kernel, stats.vfs_dir_current, anon
                    ),
                );
                Some(w.len)
            }
            CtrlKind::MemoryPeak => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.memory_peak));
                Some(w.len)
            }
            CtrlKind::MemoryMin => {
                let limits = cgroup.limits();
                match limits.memory_min {
                    Some(v) if v == u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("max\n"));
                    }
                    Some(v) => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", v));
                    }
                    None => {
                        let _ = core::fmt::write(&mut w, format_args!("0\n"));
                    }
                }
                Some(w.len)
            }
            CtrlKind::MemoryLow => {
                let limits = cgroup.limits();
                match limits.memory_low {
                    Some(v) if v == u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("max\n"));
                    }
                    Some(v) => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", v));
                    }
                    None => {
                        let _ = core::fmt::write(&mut w, format_args!("0\n"));
                    }
                }
                Some(w.len)
            }
            CtrlKind::MemoryOomGroup => {
                let limits = cgroup.limits();
                let _ = core::fmt::write(
                    &mut w,
                    format_args!(
                        "{}\n",
                        usize::from(limits.memory_oom_group.unwrap_or(false))
                    ),
                );
                Some(w.len)
            }
            CtrlKind::PidsPeak => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.pids_peak));
                Some(w.len)
            }
            CtrlKind::CpuWeightNice => {
                let limits = cgroup.limits();
                let weight = limits.cpu_weight.unwrap_or(100);
                let _ = core::fmt::write(
                    &mut w,
                    format_args!("{}\n", cgroup::nice_from_cpu_weight(weight)),
                );
                Some(w.len)
            }
            CtrlKind::Controllers | CtrlKind::SubtreeControl => {
                let controllers = cgroup.controllers();
                let mut first = true;
                for (flag, name) in [
                    (CgroupControllers::CPU, "cpu"),
                    (CgroupControllers::MEMORY, "memory"),
                    (CgroupControllers::PIDS, "pids"),
                    (CgroupControllers::IO, "io"),
                    (CgroupControllers::FILES, "files"),
                    (CgroupControllers::NET, "net"),
                ] {
                    if controllers.contains(flag) {
                        if !first {
                            let _ = core::fmt::Write::write_str(&mut w, " ");
                        }
                        let _ = core::fmt::Write::write_str(&mut w, name);
                        first = false;
                    }
                }
                let _ = core::fmt::Write::write_str(&mut w, "\n");
                Some(w.len)
            }
            CtrlKind::CpuWeight => {
                let limits = cgroup.limits();
                let weight = limits.cpu_weight.unwrap_or(100);
                let _ = core::fmt::write(&mut w, format_args!("{}\n", weight));
                Some(w.len)
            }
            CtrlKind::CpuMax => {
                let limits = cgroup.limits();
                match limits.cpu_max {
                    Some((quota, period)) if quota == u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("max {}\n", period));
                    }
                    Some((quota, period)) => {
                        let _ = core::fmt::write(&mut w, format_args!("{} {}\n", quota, period));
                    }
                    None => {
                        let _ = core::fmt::Write::write_str(&mut w, "max 100000\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::MemoryMax => {
                let limits = cgroup.limits();
                match limits.memory_max {
                    Some(max) if max != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", max));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::MemoryHigh => {
                let limits = cgroup.limits();
                match limits.memory_high {
                    Some(high) if high != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", high));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::MemorySwapCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.memory_swap_current));
                Some(w.len)
            }
            CtrlKind::MemoryCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.memory_current));
                Some(w.len)
            }
            CtrlKind::PidsMax => {
                let limits = cgroup.limits();
                match limits.pids_max {
                    Some(max) if max != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", max));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::PidsCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.pids_current));
                Some(w.len)
            }
            CtrlKind::IoMax => {
                // Emit only real per-device `<MAJ>:<MIN>` rules so `io.max` output
                // is always valid Linux cgroup v2 syntax and round-trips through write().
                let write_opt = |w: &mut StackWriter<'_>, key: &str, val: Option<u64>| match val
                    .filter(|&v| v != u64::MAX)
                {
                    Some(v) => {
                        let _ = core::fmt::write(w, format_args!(" {}={}", key, v));
                    }
                    None => {
                        let _ = core::fmt::write(w, format_args!(" {}=max", key));
                    }
                };
                for rule in cgroup.io_max_device_rules().into_iter().flatten() {
                    let _ = core::fmt::write(
                        &mut w,
                        format_args!("{}:{}", rule.dev.major, rule.dev.minor),
                    );
                    write_opt(&mut w, "rbps", rule.rbps);
                    write_opt(&mut w, "wbps", rule.wbps);
                    write_opt(&mut w, "riops", rule.riops);
                    write_opt(&mut w, "wiops", rule.wiops);
                    let _ = core::fmt::Write::write_str(&mut w, "\n");
                }
                (!w.overflowed).then_some(w.len)
            }
            CtrlKind::FilesMax => {
                let limits = cgroup.limits();
                match limits.fds_max {
                    Some(max) if max != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", max));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::FilesCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.fds_current));
                Some(w.len)
            }
            CtrlKind::PortsMax => {
                let limits = cgroup.limits();
                match limits.ports_max {
                    Some(max) if max != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", max));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::PortsCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.ports_current));
                Some(w.len)
            }
            CtrlKind::VfsDirMax => {
                let limits = cgroup.limits();
                match limits.vfs_dir_max {
                    Some(max) if max != u64::MAX => {
                        let _ = core::fmt::write(&mut w, format_args!("{}\n", max));
                    }
                    _ => {
                        let _ = core::fmt::Write::write_str(&mut w, "max\n");
                    }
                }
                Some(w.len)
            }
            CtrlKind::VfsDirCurrent => {
                let stats = cgroup.get_stats();
                let _ = core::fmt::write(&mut w, format_args!("{}\n", stats.vfs_dir_current));
                Some(w.len)
            }
            CtrlKind::CpusetCpus => w.cpulist(match cgroup.cpuset_cpus_configured() {
                0 if self.cgroup_id == 0 => online_cpu_mask(),
                mask => mask,
            }),
            CtrlKind::CpusetCpusEffective => {
                w.cpulist(cgroup.effective_cpuset_cpus_mask(online_cpu_mask()))
            }
            CtrlKind::CpusetMems => w.cpulist(match cgroup.cpuset_mems_configured() {
                0 if self.cgroup_id == 0 => 1,
                mask => mask,
            }),
            CtrlKind::CpusetMemsEffective => w.cpulist(cgroup.effective_cpuset_mems_mask()),
            CtrlKind::Kill | CtrlKind::MemoryReclaim => Some(0),
            CtrlKind::Procs | CtrlKind::Threads | CtrlKind::IoStat => None,
        }
    }

    /// Callers must authorize the cgroup before exposing any of these bytes.
    fn read_control_at(
        &self,
        cgroup: &CgroupArc,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FsError> {
        match self.kind {
            CtrlKind::Procs | CtrlKind::Threads => {
                let viewer = Self::caller_pid_namespace()?;
                let content = self.format_members(cgroup, &viewer)?;
                Ok(copy_bytes_at(content.as_bytes(), offset, buf))
            }
            CtrlKind::IoStat => Ok(stream_io_stat_at(cgroup, offset, buf)),
            _ => {
                let mut stack_buf = [0u8; CONTROL_STACK_BYTES];
                let len = self
                    .format_control_stack(cgroup, &mut stack_buf)
                    .ok_or(FsError::Overflow)?;
                Ok(copy_bytes_at(&stack_buf[..len], offset, buf))
            }
        }
    }

    /// Write control file content
    #[inline]
    fn settle_and_flush_source_cgroup_for_procs_locked(
        proc_guard: &mut kernel_core::process::Process,
        pid: usize,
        sample_exec_clock: &mut impl FnMut() -> (u64, u64),
        sample_flush_clock: &mut impl FnMut() -> u64,
    ) -> (
        bool,
        Option<kernel_core::sched_policy::RemoteSettleOutcome>,
        Option<u64>,
    ) {
        let is_self = kernel_core::process::current_pid() == Some(pid);
        let (now_mono_ns, now_budget_ns) = sample_exec_clock();
        let remote_outcome =
            kernel_core::process::settle_exec_for_cgroup_migrate_locked_at_with_outcome(
                proc_guard,
                now_mono_ns,
                now_budget_ns,
            );
        let debts = kernel_core::process::take_cgroup_debts_locked(proc_guard);
        let flush_now_ns = sample_flush_clock();
        let source_throttled =
            kernel_core::process::flush_cgroup_debt_snapshot_with_throttle(debts, flush_now_ns);
        (is_self, remote_outcome, source_throttled)
    }

    fn write_content(&self, data: &str) -> Result<(), FsError> {
        self.write_content_with_clock(
            data,
            || {
                (
                    kernel_core::time::monotonic_ns(),
                    kernel_core::time::get_ticks().saturating_mul(1_000_000),
                )
            },
            || kernel_core::current_timestamp_ms().saturating_mul(1_000_000),
        )
    }

    /// Deterministic-clock core of [`write_content`] so `cgroup.procs`
    /// active-execution settlement and rollback regressions execute the exact
    /// production transaction with clocks sampled INSIDE the locked PCB
    /// critical section after destination precharging (B4-01 / C4-M2).
    fn write_content_with_clock<FExec, FFlush>(
        &self,
        data: &str,
        mut sample_exec_clock: FExec,
        mut sample_flush_clock: FFlush,
    ) -> Result<(), FsError>
    where
        FExec: FnMut() -> (u64, u64),
        FFlush: FnMut() -> u64,
    {
        if self.kind.is_readonly() {
            return Err(FsError::PermDenied);
        }

        // Determine caller identity and delegation status.
        // N-5: Cgroup governance requires root-ns CAP_SYS_ADMIN or root-ns
        // CapRights::ADMIN, never bare host euid == 0 without capabilities.
        let Some(auth) =
            kernel_core::process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
        else {
            return Err(FsError::PermDenied);
        };
        let euid = auth.host_euid;
        let has_governance = auth.is_host_root;
        let has_cap_admin = auth.has_cap_rights;
        let cgroup = cgroup::lookup_cgroup(self.cgroup_id).ok_or(FsError::NotFound)?;
        let is_delegate = !has_governance && !has_cap_admin;
        if is_delegate {
            let uid = euid.ok_or(FsError::PermDenied)?;
            let allowed = if self.kind.parent_controlled() {
                cgroup.is_delegated_by_ancestor(uid)
            } else {
                cgroup.is_delegated_to(uid)
            };
            if !allowed {
                return Err(FsError::PermDenied);
            }
        }

        let raw_len = data.len();
        let data = data.trim();

        match self.kind {
            CtrlKind::Procs | CtrlKind::Threads => {
                if raw_len > 64 || data.is_empty() || !data.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(FsError::Invalid);
                }
                let local_pid: usize = data.parse().map_err(|_| FsError::Invalid)?;
                let writer = Self::caller_pid_namespace()?;
                let pid = if local_pid == 0 {
                    process::current_pid()
                } else {
                    kernel_core::resolve_pid_in_namespace(&writer, local_pid)
                }
                .ok_or(FsError::NotFound)?;
                let proc = process::get_process(pid).ok_or(FsError::NotFound)?;
                let (target_generation, memory_space, mm_sole_owner) = {
                    let proc_guard = proc.lock();
                    // A global slot may have been recycled since the namespace lookup.
                    if local_pid != 0
                        && !proc_guard.pid_ns_chain.iter().any(|member| {
                            Arc::ptr_eq(&member.ns, &writer) && member.pid == local_pid
                        })
                    {
                        return Err(FsError::NotFound);
                    }
                    self.authorize_migration_target(&proc_guard, &auth)?;
                    (
                        proc_guard.generation,
                        proc_guard.memory_space,
                        Arc::strong_count(&proc_guard.mm) == 1,
                    )
                };

                // Block migration for tasks with CLONE_VM shared
                // address spaces. Migrating one sibling transfers ALL memory
                // charges but leaves other siblings in the source cgroup with
                // physical memory still mapped, enabling memory.max bypass.
                // Note: must NOT hold proc.lock() when calling
                // address_space_share_count (it acquires PROCESS_TABLE and
                // iterates locking Process::inner — holding our Process::inner
                // first inverts the documented Level 5 ordering).
                //
                // This lock-free read is only the cheap PREFLIGHT. A
                // CLONE_VM in the check->lock gap adds a sibling without
                // changing memory_space, so the authoritative gate is the
                // fail-closed try_lock re-count under the held Process lock
                // below (mirrors the R180-3 preflight-auth + under-lock
                // re-auth shape).
                if memory_space != 0
                    && !mm_sole_owner
                    && process::address_space_share_count(memory_space) > 1
                {
                    return Err(FsError::Busy);
                }

                // SLICE-1 + R181-3 FIX: hold the Process lock across
                // the ENTIRE migration window, retrying bounded transient
                // `try_address_space_share_count_holding` contention with
                // `proc_guard` dropped between attempts while re-verifying
                // `generation`, `state`, and `memory_space` on every iteration.
                let mut proc_guard = {
                    let mut attempt = 0usize;
                    loop {
                        let guard = proc.lock();
                        // The Arc captured above can outlive table removal.
                        // Reject a reaped identity before calling raw-PID migrate_task;
                        // while this live PCB lock remains held, the reaper cannot take
                        // the slot and publish a successor until the migration finishes.
                        if guard.generation != target_generation {
                            return Err(FsError::NotFound);
                        }
                        self.authorize_migration_target(&guard, &auth)?;
                        // Re-verify memory_space under the held lock — exec/clone could have
                        // changed it between the share-count check (lock-free) and here.
                        if guard.memory_space != memory_space {
                            return Err(FsError::Busy);
                        }
                        // Authoritative recount under the held lock via the
                        // fail-closed try_lock variant (never ABBA-inverting Level-5
                        // PROCESS_TABLE -> Process::inner). Genuine sharing (count > 1)
                        // rejects immediately; transient lock contention drops `guard`
                        // and performs bounded spin-only backoff (never yielding, since
                        // `FileHandle::write` holds `offset.lock()` across `write_at`).
                        if memory_space != 0 && alloc::sync::Arc::strong_count(&guard.mm) > 1 {
                            match process::try_address_space_share_count_holding(memory_space, pid)
                            {
                                Some(count) if count <= 1 => break guard,
                                Some(_) => return Err(FsError::Busy),
                                None => {
                                    drop(guard);
                                    if attempt + 1 >= process::CGROUP_MIGRATE_SPIN_RETRIES {
                                        return Err(FsError::Busy);
                                    }
                                    process::cgroup_migrate_spin_backoff(attempt);
                                    attempt += 1;
                                    continue;
                                }
                            }
                        }
                        break guard;
                    }
                };
                // Refuse to re-home a task mid-`sys_exec`. Its load_elf
                // charge (to the exec-time snapshot cgroup, Process lock dropped) must
                // not race this membership move. Bounded exec window → retry.
                // NOTE: cgroupfs surfaces transient migration retries as EBUSY
                // while `sys_cgroup_attach` uses EAGAIN.
                if proc_guard.exec_in_progress {
                    return Err(FsError::Busy);
                }
                {
                    let mm_txn = proc_guard.mm.lock();
                    if mm_txn.fork_in_progress || mm_txn.stack_grow_in_progress {
                        return Err(FsError::Busy);
                    }
                }

                let from_id = proc_guard.cgroup_id;
                if from_id == self.cgroup_id {
                    return Ok(());
                }
                if proc_guard.has_unmovable_fd_reservations() {
                    return Err(FsError::Busy);
                }

                let (total_charged_bytes, swapped_bytes) =
                    process::compute_cgroup_charges(&proc_guard);
                let fd_count = proc_guard.total_fd_charge_count();

                // Precharge destination FD + memory accounting before
                // membership publication. Failure rolls back only saturating
                // destination uncharges; no retryable reverse migration remains.
                // installed FD charges and in-flight reservations move as
                // one transaction under the held Process lock.
                if let Err(error) = cgroup::try_charge_fds(self.cgroup_id, fd_count) {
                    drop(proc_guard);
                    return Err(match error {
                        CgroupError::NotFound => FsError::NotFound,
                        CgroupError::FdsLimitExceeded => FsError::NoSpace,
                        CgroupError::OutOfMemory => FsError::NoMem,
                        _ => FsError::Invalid,
                    });
                }
                if let Err(error) =
                    cgroup::try_charge_memory_precharge(self.cgroup_id, total_charged_bytes)
                {
                    cgroup::uncharge_fds(self.cgroup_id, fd_count);
                    drop(proc_guard);
                    return Err(match error {
                        CgroupError::MemoryLimitExceeded | CgroupError::OutOfMemory => {
                            FsError::NoMem
                        }
                        CgroupError::NotFound => FsError::NotFound,
                        _ => FsError::Invalid,
                    });
                }

                // Settle any active local or remote execution interval and
                // synchronously flush deferred source debt BEFORE `migrate_task`
                // releases `from_id`'s membership freeze so a concurrent rmdir
                // cannot drop the source cgroup before its cpuacct/quota debt lands.
                let (is_self, remote_outcome, source_throttled) =
                    Self::settle_and_flush_source_cgroup_for_procs_locked(
                        &mut proc_guard,
                        pid,
                        &mut sample_exec_clock,
                        &mut sample_flush_clock,
                    );

                let task_is_runnable =
                    proc_guard.reconcile_runnable_for_migration_locked(kernel_core::get_ticks());
                if let Err(error) = cgroup::migrate_task_with_runnable(
                    pid as u64,
                    from_id,
                    self.cgroup_id,
                    Some(task_is_runnable),
                ) {
                    cgroup::uncharge_memory(self.cgroup_id, total_charged_bytes);
                    cgroup::uncharge_fds(self.cgroup_id, fd_count);
                    drop(proc_guard);
                    // Deliver any already-committed rescheduling obligation from
                    // pre-migration settlement or source-cgroup debt flush even
                    // though `migrate_task` failed (A8-MAJOR-05).
                    if is_self {
                        if source_throttled.is_some() {
                            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                        }
                    } else if let Some(out) = remote_outcome {
                        if let Some(until) = source_throttled {
                            cgroup::note_throttle_expiry_on_cpu(out.owner_cpu, until);
                        }
                        if out.need_kick || source_throttled.is_some() {
                            if out.owner_cpu < 64 {
                                kernel_core::process::notify_cpuset_kick_cpus(
                                    1u64 << out.owner_cpu,
                                );
                            }
                            kernel_core::scheduler_hook::notify_sched_param_changed(pid);
                        }
                    }
                    return Err(match error {
                        CgroupError::Busy => FsError::Busy,
                        CgroupError::PidsLimitExceeded => FsError::NoSpace,
                        CgroupError::OutOfMemory => FsError::NoMem,
                        CgroupError::TaskNotAttached => FsError::Invalid,
                        CgroupError::NotFound => FsError::NotFound,
                        _ => FsError::Invalid,
                    });
                }

                // Membership is committed; release source copies FIRST so shared
                // ancestors settle before updating destination `memory.peak` (no 2x spike).
                cgroup::uncharge_memory(from_id, total_charged_bytes);
                cgroup::move_swap_charge(from_id, self.cgroup_id, swapped_bytes);
                cgroup::commit_memory_peak(self.cgroup_id);
                cgroup::uncharge_fds(from_id, fd_count);

                // Update process's cgroup_id in PCB to keep state synchronized.
                // Still under process lock — no window for concurrent memory ops
                // to charge against the wrong cgroup.
                proc_guard.set_cgroup_id(self.cgroup_id);
                drop(proc_guard);
                if is_self {
                    // Revalidate the destination cgroup's quota/throttle state
                    // before returning to userspace, persisting across transient
                    // scheduler lock contention.
                    kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                } else if let Some(out) = remote_outcome {
                    if out.need_kick && out.owner_cpu < 64 {
                        kernel_core::process::notify_cpuset_kick_cpus(1u64 << out.owner_cpu);
                    }
                    kernel_core::scheduler_hook::notify_sched_param_changed(pid);
                }
                cgroup::notify_task_migrated_cpuset(self.cgroup_id, is_self);
                Ok(())
            }
            CtrlKind::SubtreeControl => {
                // This kernel does not yet maintain a
                // subtree-controller mask.  Never report success for a write
                // that had no effect; the file is also classified read-only
                // above so normal VFS callers fail before reaching here.
                Err(FsError::PermDenied)
            }
            // P1-3 NOTE: All limit-setting branches below use `apply_limit`,
            // which enforces delegation boundary checks when `is_delegate`.
            CtrlKind::CpuWeight => {
                let weight: u32 = data.parse().map_err(|_| FsError::Invalid)?;
                let limits = CgroupLimits {
                    cpu_weight: Some(weight),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::CpuMax => {
                // Parse exactly two tokens without materializing a
                // user-sized Vec<&str>. Collecting tiny tokens amplified a bounded
                // write into an infallible kernel allocation.
                let mut tokens = data.split_whitespace();
                let quota_token = tokens.next().ok_or(FsError::Invalid)?;
                let period_token = tokens.next().ok_or(FsError::Invalid)?;
                if tokens.next().is_some() {
                    return Err(FsError::Invalid);
                }
                let quota = if quota_token == "max" {
                    u64::MAX
                } else {
                    quota_token.parse().map_err(|_| FsError::Invalid)?
                };
                let period: u64 = period_token.parse().map_err(|_| FsError::Invalid)?;
                let limits = CgroupLimits {
                    cpu_max: Some((quota, period)),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::MemoryMax => {
                // CF-3 FIX: "max" means unlimited - use u64::MAX to properly clear limit
                let max = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    memory_max: Some(max),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::MemoryHigh => {
                // CF-3 FIX: "max" means unlimited - use u64::MAX to properly clear limit
                let high = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    memory_high: Some(high),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::PidsMax => {
                // CF-3 FIX: "max" means unlimited - use u64::MAX to properly clear limit
                let max = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    pids_max: Some(max),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::IoMax => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let spec = parse_io_max_device_spec(data)?;
                let Some(dev) = block::get_device_by_major_minor(spec.dev.major, spec.dev.minor)
                else {
                    return Err(FsError::NoSuchDevice);
                };
                // Linux `blkg_conf_open_bdev()` rejects partitions for block cgroup limits;
                // limits must be configured on the parent whole disk.
                if dev.as_partition_device().is_some() {
                    return Err(FsError::NoSuchDevice);
                }
                if is_delegate {
                    cgroup
                        .check_io_max_device_boundary(
                            spec.dev, spec.rbps, spec.wbps, spec.riops, spec.wiops,
                        )
                        .map_err(|e| match e {
                            CgroupError::PermissionDenied => FsError::PermDenied,
                            CgroupError::OutOfMemory => FsError::NoMem,
                            _ => FsError::Invalid,
                        })?;
                }
                cgroup
                    .set_io_max_device_limit(spec.dev, spec.rbps, spec.wbps, spec.riops, spec.wiops)
                    .map_err(|e| match e {
                        CgroupError::PermissionDenied => FsError::PermDenied,
                        CgroupError::OutOfMemory => FsError::NoMem,
                        _ => FsError::Invalid,
                    })?;
                Ok(())
            }
            // Files.max — "max" clears the limit (u64::MAX). apply_limit
            // enforces the FILES controller + delegation boundary.
            CtrlKind::FilesMax => {
                let max = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    fds_max: Some(max),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            // Ports.max — "max" clears the limit (u64::MAX). apply_limit
            // enforces the NET controller + delegation boundary.
            CtrlKind::PortsMax => {
                let max = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    ports_max: Some(max),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            // vfs_dir.max — "max" clears the limit (u64::MAX). apply_limit
            // enforces the MEMORY controller + delegation boundary.
            CtrlKind::VfsDirMax => {
                let max = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    vfs_dir_max: Some(max),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::Freeze => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let freeze = match data {
                    "0" => false,
                    "1" => true,
                    _ => return Err(FsError::Invalid),
                };
                cgroup.set_frozen(freeze).map_err(|e| match e {
                    CgroupError::NotFound => FsError::NotFound,
                    CgroupError::PermissionDenied => FsError::PermDenied,
                    _ => FsError::Invalid,
                })
            }
            CtrlKind::Kill => {
                if self.cgroup_id == 0 || data != "1" {
                    return Err(FsError::Invalid);
                }
                cgroup.kill_subtree().map(|_| ()).map_err(|e| match e {
                    CgroupError::OutOfMemory => FsError::NoMem,
                    CgroupError::PermissionDenied => FsError::PermDenied,
                    CgroupError::NotFound => FsError::NotFound,
                    _ => FsError::Invalid,
                })
            }
            CtrlKind::CpuPressure | CtrlKind::MemoryPressure | CtrlKind::IoPressure => {
                // Direct unowned control-inode writes validate syntax and privilege
                // rules only; actual trigger registration and drop-time cleanup are
                // exclusively owned by per-open `CgroupPsiOpenInode` descriptions.
                let _ = self.validate_psi_trigger_spec(data, !is_delegate)?;
                Ok(())
            }
            CtrlKind::MemoryPeak => {
                cgroup.reset_memory_peak();
                Ok(())
            }
            CtrlKind::PidsPeak => {
                cgroup.reset_pids_peak();
                Ok(())
            }
            CtrlKind::MemoryMin => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let min = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    memory_min: Some(min),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::MemoryLow => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let low = if data == "max" {
                    u64::MAX
                } else {
                    data.parse().map_err(|_| FsError::Invalid)?
                };
                let limits = CgroupLimits {
                    memory_low: Some(low),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::MemoryReclaim => {
                let target_bytes = parse_memory_reclaim_bytes(data)?;
                let reclaimed = cgroup::reclaim_cgroup_memory(self.cgroup_id, target_bytes)
                    .map_err(|e| match e {
                        CgroupError::NotFound => FsError::NotFound,
                        CgroupError::PermissionDenied => FsError::PermDenied,
                        CgroupError::OutOfMemory => FsError::NoMem,
                        _ => FsError::Invalid,
                    })?;
                if target_bytes > 0 && reclaimed < target_bytes {
                    return Err(FsError::Again);
                }
                Ok(())
            }
            CtrlKind::MemoryOomGroup => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let enable = match data {
                    "0" => false,
                    "1" => true,
                    _ => return Err(FsError::Invalid),
                };
                let limits = CgroupLimits {
                    memory_oom_group: Some(enable),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::CpuWeightNice => {
                let nice: i32 = data.parse().map_err(|_| FsError::Invalid)?;
                let weight = cgroup::cpu_weight_from_nice(nice).map_err(|_| FsError::Range)?;
                let limits = CgroupLimits {
                    cpu_weight: Some(weight),
                    ..Default::default()
                };
                apply_limit(&cgroup, &limits, is_delegate)?;
                Ok(())
            }
            CtrlKind::CpusetCpus => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let mask = parse_cpulist(data)?;
                cgroup::set_cpuset_cpus(self.cgroup_id, mask, online_cpu_mask()).map_err(
                    |e| match e {
                        CgroupError::NotFound => FsError::NotFound,
                        CgroupError::PermissionDenied => FsError::PermDenied,
                        _ => FsError::Invalid,
                    },
                )
            }
            CtrlKind::CpusetMems => {
                if self.cgroup_id == 0 {
                    return Err(FsError::Invalid);
                }
                let mask = parse_cpulist(data)?;
                cgroup::set_cpuset_mems(self.cgroup_id, mask).map_err(|e| match e {
                    CgroupError::NotFound => FsError::NotFound,
                    CgroupError::PermissionDenied => FsError::PermDenied,
                    _ => FsError::Invalid,
                })
            }
            _ => Err(FsError::NotSupported),
        }
    }

    /// Validate a PSI trigger specification for `self.kind`, enforcing root
    /// `cpu.pressure full` rejection and Linux's unprivileged 2-second-multiple
    /// window rule without mutating the cgroup trigger table.
    fn validate_psi_trigger_spec(
        &self,
        data: &str,
        is_privileged: bool,
    ) -> Result<(cgroup::PsiResource, bool, u64, u64), FsError> {
        let data = data.trim();
        if data.is_empty() || data.len() > 64 {
            return Err(FsError::Invalid);
        }
        let (is_full, stall_us, window_us) =
            cgroup::parse_psi_trigger(data).map_err(|_| FsError::Invalid)?;
        if self.kind == CtrlKind::CpuPressure && self.cgroup_id == 0 && is_full {
            return Err(FsError::Invalid);
        }
        if !is_privileged && (window_us % 2_000_000 != 0) {
            return Err(FsError::Invalid);
        }
        let res = self.psi_resource().ok_or(FsError::Invalid)?;
        Ok((res, is_full, stall_us, window_us))
    }

    /// Validate and register a PSI trigger for `self.kind`, enforcing Linux's
    /// unprivileged 2-second-multiple window rule under caller-owned `trigger_id`.
    fn register_psi_trigger_with_id_checked(
        &self,
        trigger_id: u64,
        data: &str,
        cgroup: &CgroupArc,
        is_privileged: bool,
    ) -> Result<(), FsError> {
        let (res, is_full, stall_us, window_us) =
            self.validate_psi_trigger_spec(data, is_privileged)?;
        cgroup
            .register_psi_trigger_with_id(res, trigger_id, is_full, stall_us, window_us)
            .map_err(|e| match e {
                CgroupError::OutOfMemory => FsError::NoMem,
                CgroupError::Busy => FsError::Busy,
                CgroupError::WouldBlock => FsError::Again,
                CgroupError::NotFound => FsError::NotFound,
                _ => FsError::Invalid,
            })
    }

    fn psi_resource(&self) -> Option<cgroup::PsiResource> {
        match self.kind {
            CtrlKind::CpuPressure => Some(cgroup::PsiResource::Cpu),
            CtrlKind::MemoryPressure => Some(cgroup::PsiResource::Memory),
            CtrlKind::IoPressure => Some(cgroup::PsiResource::Io),
            _ => None,
        }
    }
}

impl Inode for CgroupCtrlInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // Reflect the read boundary in DAC metadata as well. The operation
        // checks remain authoritative if credentials or delegation change.
        let mode = if self.authorized_cgroup().is_err() {
            FileMode::regular(0)
        } else if self.kind.is_writeonly() {
            FileMode::regular(0o200)
        } else if self.kind.is_readonly() {
            FileMode::regular(0o444)
        } else {
            FileMode::regular(0o644)
        };

        // Reflect delegated owner in DAC metadata so non-root
        // delegated managers pass VFS permission checks on control files.
        let owner = effective_owner(self.cgroup_id, self.kind.parent_controlled());

        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode,
            nlink: 1,
            uid: owner,
            gid: 0,
            rdev: 0,
            size: 0, // Dynamic content
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Check write permission for read-only files and read permission for write-only files.
        if flags.is_writable() && self.kind.is_readonly() {
            return Err(FsError::PermDenied);
        }
        if flags.is_readable() && self.kind.is_writeonly() {
            return Err(FsError::PermDenied);
        }

        self.authorized_cgroup()?;
        let inode: Arc<dyn Inode> =
            if flags.is_readable() && matches!(self.kind, CtrlKind::Procs | CtrlKind::Threads) {
                try_new_cgroupfs_arc(|charge| CgroupMembersOpenInode {
                    inner: self,
                    cache: Mutex::new(CgroupMembersCache {
                        generation: 0,
                        snapshot: None,
                    }),
                    _heap_charge: Some(charge),
                })?
            } else if matches!(
                self.kind,
                CtrlKind::CpuPressure | CtrlKind::MemoryPressure | CtrlKind::IoPressure
            ) {
                let open_id = cgroup::alloc_psi_open_id().map_err(|_| FsError::NoMem)?;
                try_new_cgroupfs_arc(|charge| CgroupPsiOpenInode {
                    inner: self,
                    open_id,
                    registered: core::sync::atomic::AtomicU8::new(0),
                    _heap_charge: Some(charge),
                })?
            } else {
                self
            };
        Ok(prepared.finalize(inode, flags, true))
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.kind.is_writeonly() {
            return Err(FsError::PermDenied);
        }
        let cgroup = self.authorized_cgroup()?;
        self.read_control_at(&cgroup, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if matches!(
            self.kind,
            CtrlKind::Kill
                | CtrlKind::MemoryReclaim
                | CtrlKind::CpuPressure
                | CtrlKind::MemoryPressure
                | CtrlKind::IoPressure
        ) && offset != 0
        {
            return Err(FsError::Invalid);
        }
        if matches!(
            self.kind,
            CtrlKind::CpuPressure | CtrlKind::MemoryPressure | CtrlKind::IoPressure
        ) && (data.is_empty() || data.len() > 64)
        {
            return Err(FsError::Invalid);
        }
        // Convert to string and write
        let content = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        self.write_content(content)?;
        Ok(data.len())
    }

    fn cgroup_psi_poll_arm(&self) -> Option<kernel_core::poll::PollArm> {
        let resource = self.psi_resource()?;
        Some(kernel_core::poll::PollArm::CgroupPsi {
            cgroup_id: self.cgroup_id,
            resource,
            trigger_id: 0,
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct CgroupMembersSnapshot {
    viewer_ns_id: u64,
    content: AdmittedString,
}

struct CgroupMembersCache {
    generation: u64,
    snapshot: Option<CgroupMembersSnapshot>,
}

/// Per-open handle wrapper for `cgroup.procs` and `cgroup.threads`.
///
/// Retains the formatted membership snapshot across sequential partial reads
/// so concurrent membership changes cannot splice digits from two different
/// listings, while rechecking live authorization on every read and refreshing
/// whenever enumeration restarts at offset 0 or the caller PID namespace
/// changes.
struct CgroupMembersOpenInode {
    inner: Arc<CgroupCtrlInode>,
    cache: Mutex<CgroupMembersCache>,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for CgroupMembersOpenInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        self.inner.clone().open(flags, prepared)
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let cgroup = self.inner.authorized_cgroup()?;
        let viewer = CgroupCtrlInode::caller_pid_namespace()?;
        let viewer_ns_id = viewer.id().raw();

        let start_gen = {
            let guard = self.cache.lock();
            if offset != 0 {
                if let Some(snap) = guard.snapshot.as_ref() {
                    if snap.viewer_ns_id == viewer_ns_id {
                        return Ok(copy_bytes_at(snap.content.as_bytes(), offset, buf));
                    }
                }
            }
            guard.generation
        };

        let content = self.inner.format_members(&cgroup, &viewer)?;
        let len = copy_bytes_at(content.as_bytes(), offset, buf);
        // Do not publish a stale snapshot if a concurrent write invalidated the
        // handle while `format_members` was running.
        let discarded = {
            let mut guard = self.cache.lock();
            if guard.generation == start_gen {
                guard.snapshot.replace(CgroupMembersSnapshot {
                    viewer_ns_id,
                    content,
                })
            } else {
                Some(CgroupMembersSnapshot {
                    viewer_ns_id,
                    content,
                })
            }
        };
        drop(discarded);
        Ok(len)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let written = self.inner.write_at(offset, data)?;
        let old = {
            let mut guard = self.cache.lock();
            guard.generation = guard.generation.wrapping_add(1);
            guard.snapshot.take()
        };
        drop(old);
        Ok(written)
    }

    fn cgroup_psi_poll_arm(&self) -> Option<kernel_core::poll::PollArm> {
        self.inner.cgroup_psi_poll_arm()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open handle wrapper for `cpu.pressure`, `memory.pressure`, and `io.pressure`.
///
/// Enforces Linux's one-trigger-per-open-FD lifecycle:
/// - First `write()` registers a trigger and binds its unique `trigger_id` to this open FD.
/// - Subsequent `write()` calls on the same open FD fail with `EBUSY`.
/// - `poll()`/`epoll()` observe only this FD's `trigger_id` via `WaitKey::CgroupPsi(trigger_id)`.
/// - Closing the last reference to this open FD unregisters the trigger and detaches epoll watches.
struct CgroupPsiOpenInode {
    inner: Arc<CgroupCtrlInode>,
    /// Stable nonzero per-open identity allocated at `open()` time so epoll/poll
    /// watches installed before trigger registration observe the same `WaitKey`
    /// before, during, and after registration and detach cleanly on final drop.
    open_id: u64,
    /// Registration state: `0` = unregistered, `1` = registering, `2` = registered.
    registered: core::sync::atomic::AtomicU8,
    _heap_charge: Option<HeapCharge>,
}

impl Drop for CgroupPsiOpenInode {
    fn drop(&mut self) {
        let was_registered = self.registered.swap(0, Ordering::AcqRel) == 2;
        if was_registered {
            if let Some(res) = self.inner.psi_resource() {
                if let Some(cg) = cgroup::lookup_cgroup(self.inner.cgroup_id) {
                    cg.unregister_psi_trigger(res, self.open_id);
                }
            }
        }
        // Always detach any epoll watches bound to this open description's
        // stable `open_id`, even if no trigger was ever registered.
        kernel_core::epoll::detach_watches_for_psi_trigger(self.open_id);
    }
}

impl Inode for CgroupPsiOpenInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        self.inner.clone().open(flags, prepared)
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // Check existing registration BEFORE offset validation so a second
        // ordinary `write()` (whose file handle offset advanced after the first
        // write) returns `EBUSY` rather than `EINVAL` (matching Linux PSI).
        if self.registered.load(Ordering::Acquire) != 0 {
            return Err(FsError::Busy);
        }
        if offset != 0 || data.is_empty() || data.len() > 64 {
            return Err(FsError::Invalid);
        }
        let content = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;

        // Authorize before claiming the per-open trigger slot so an unauthorized
        // write returns EACCES rather than transiently blocking another thread.
        let Some(auth) =
            kernel_core::process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
        else {
            return Err(FsError::PermDenied);
        };
        let cgroup = cgroup::lookup_cgroup(self.inner.cgroup_id).ok_or(FsError::NotFound)?;
        let is_privileged = auth.is_host_root || auth.has_cap_rights;
        if !is_privileged {
            let uid = auth.host_euid.ok_or(FsError::PermDenied)?;
            if !cgroup.is_delegated_to(uid) {
                return Err(FsError::PermDenied);
            }
        }

        if self
            .registered
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(FsError::Busy);
        }

        match self.inner.register_psi_trigger_with_id_checked(
            self.open_id,
            content,
            &cgroup,
            is_privileged,
        ) {
            Ok(()) => {
                self.registered.store(2, Ordering::Release);
                Ok(data.len())
            }
            Err(err) => {
                self.registered.store(0, Ordering::Release);
                Err(err)
            }
        }
    }

    fn cgroup_psi_poll_arm(&self) -> Option<kernel_core::poll::PollArm> {
        let resource = self.inner.psi_resource()?;
        Some(kernel_core::poll::PollArm::CgroupPsi {
            cgroup_id: self.inner.cgroup_id,
            resource,
            trigger_id: self.open_id,
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn copy_bytes_at(bytes: &[u8], offset: u64, buf: &mut [u8]) -> usize {
    let Ok(start) = usize::try_from(offset) else {
        return 0;
    };
    let remaining = bytes.get(start..).unwrap_or_default();
    let len = remaining.len().min(buf.len());
    buf[..len].copy_from_slice(&remaining[..len]);
    len
}

// ============================================================================
// Helper Functions
// ============================================================================

fn write_psi_to<W: core::fmt::Write>(w: &mut W, snap: &cgroup::PsiSnapshot, include_full: bool) {
    let _ = core::fmt::write(
        w,
        format_args!(
            "some avg10={}.{:02} avg60={}.{:02} avg300={}.{:02} total={}\n",
            snap.some_avg10.0,
            snap.some_avg10.1,
            snap.some_avg60.0,
            snap.some_avg60.1,
            snap.some_avg300.0,
            snap.some_avg300.1,
            snap.some_total_us,
        ),
    );
    if include_full {
        let _ = core::fmt::write(
            w,
            format_args!(
                "full avg10={}.{:02} avg60={}.{:02} avg300={}.{:02} total={}\n",
                snap.full_avg10.0,
                snap.full_avg10.1,
                snap.full_avg60.0,
                snap.full_avg60.1,
                snap.full_avg300.0,
                snap.full_avg300.1,
                snap.full_total_us,
            ),
        );
    }
}

fn can_access_control(
    cgroup: &CgroupArc,
    host_euid: Option<u32>,
    has_governance: bool,
    has_cap_admin: bool,
) -> bool {
    has_governance || has_cap_admin || host_euid.is_some_and(|uid| cgroup.is_delegated_to(uid))
}

/// Resolve the effective owner UID for a cgroup inode.
///
/// Manager-owned files start at the parent, so a nested delegation
/// retains the outer manager as owner of the granted resource limits.
fn effective_owner(cgroup_id: CgroupId, parent_controlled: bool) -> u32 {
    if let Some(cg) = cgroup::lookup_cgroup(cgroup_id) {
        if !parent_controlled {
            if let Some(uid) = cg.delegate_uid() {
                return uid;
            }
        }
        // Bound the ancestor walk by MAX_CGROUP_DEPTH (mirrors the
        // other cgroup ancestor walks) so a corrupted/cyclic parent chain cannot
        // spin forever. Depth-capped at create time, so legitimate chains fit.
        let mut depth: u32 = 0;
        let mut cursor = cg.parent();
        while let Some(node) = cursor {
            if let Some(uid) = node.delegate_uid() {
                return uid;
            }
            if depth >= cgroup::MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = node.parent();
        }
    }
    0
}

/// Check if current process holds root-ns `CAP_SYS_ADMIN` / `CapRights::ADMIN`
/// OR owns the delegated subtree containing `cgroup_id` (N-5).
fn is_privileged_or_delegate(cgroup_id: CgroupId, uid: u32) -> bool {
    if let Some(auth) =
        kernel_core::process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
    {
        if auth.is_host_root || auth.has_cap_rights {
            return true;
        }
        return auth
            .host_euid
            .and_then(|host_uid| {
                cgroup::lookup_cgroup(cgroup_id).map(|cg| cg.is_delegated_to(host_uid))
            })
            .unwrap_or(false);
    }
    // Kernel/init context without a current process: fall back to uid delegation.
    cgroup::lookup_cgroup(cgroup_id)
        .map(|cg| cg.is_delegated_to(uid))
        .unwrap_or(false)
}

/// Apply a resource limit to a cgroup, enforcing delegation boundaries.
///
/// When `is_delegate` is true the caller is a non-root delegated manager.
/// In that case we first verify that the requested limits do not exceed
/// the effective ancestor limits (via `check_limit_boundary`, which walks
/// the full ancestor chain), preventing privilege escalation through the
/// delegation mechanism.
fn apply_limit(
    cgroup: &CgroupArc,
    limits: &CgroupLimits,
    is_delegate: bool,
) -> Result<(), FsError> {
    if is_delegate {
        cgroup.check_limit_boundary(limits).map_err(|e| match e {
            CgroupError::PermissionDenied => FsError::PermDenied,
            CgroupError::InvalidLimit => FsError::Invalid,
            CgroupError::OutOfMemory => FsError::NoMem,
            _ => FsError::Invalid,
        })?;
    }
    cgroup.set_limit(limits.clone()).map_err(|e| match e {
        CgroupError::ControllerDisabled => FsError::Invalid,
        CgroupError::InvalidLimit => FsError::Invalid,
        CgroupError::PermissionDenied => FsError::PermDenied,
        CgroupError::OutOfMemory => FsError::NoMem,
        _ => FsError::Invalid,
    })
}

/// Render the cgroup-v2 controller-name list shared by `cgroup.controllers` and
/// `cgroup.subtree_control`.
///
/// J.2 NOTE: the advertised set MUST stay in lockstep with
/// `CtrlKind::required_controller()` — every controller that gates a control
/// file's visibility is advertised here, otherwise `files.max`/`ports.max`/
/// `vfs_dir.max` would appear in a directory whose controller is unlisted.
// lint-fallible-fn: BOUNDED(<=6 static controller names + one join; CgroupControllers is a fixed bitflag set)
/// J.2 cgroupfs ABI self-test (wired into the kernel boot integration suite).
///
/// Verifies the control-file surface exposing the FILES / NET / MEMORY-vfs_dir
/// enforcement that J.2 items 7/8/10 landed: filename round-trip, read-only
/// classification, controller-gated visibility, append-only inode safety, and
/// formatting (numeric, unlimited="max", and *.current gauges).
///
/// Boot has no caller credentials. Exercise the private formatter here;
/// cgroup_access hosted integration tests drive the authorized inode operations
/// with real process identities and namespace mappings.
///
/// Any failure panics — detected by `make test` / `make boot-check`.
pub fn run_cgroupfs_abi_self_test() {
    // 1. Pure-function invariants over EVERY kind (catches an append-only slip).
    for kind in CtrlKind::all() {
        assert_eq!(
            CtrlKind::from_filename(kind.filename()),
            Some(*kind),
            "cgroupfs: filename<->from_filename round-trip broken"
        );
    }
    // Append-only inode safety: ctrl_index + 1 must stay within the stride or a
    // file's inode would alias the next cgroup's directory.
    assert!(
        (CtrlKind::all().len() as u64) < CGROUPFS_INO_STRIDE,
        "cgroupfs: control-file count exceeds inode stride (aliasing risk)"
    );
    assert!(
        CtrlKind::FilesCurrent.is_readonly()
            && CtrlKind::PortsCurrent.is_readonly()
            && CtrlKind::VfsDirCurrent.is_readonly(),
        "cgroupfs: *.current must be read-only"
    );
    assert!(
        !CtrlKind::FilesMax.is_readonly()
            && !CtrlKind::PortsMax.is_readonly()
            && !CtrlKind::VfsDirMax.is_readonly(),
        "cgroupfs: *.max must be writable"
    );

    // 2. Read/format path on a real cgroup carrying FILES | NET | MEMORY.
    let cg = cgroup::create_cgroup(
        0,
        CgroupControllers::FILES | CgroupControllers::NET | CgroupControllers::MEMORY,
    )
    .expect("cgroupfs self-test: create cgroup");
    let cg_id = cg.id();
    cg.set_limit(CgroupLimits {
        fds_max: Some(7),
        ports_max: Some(11),
        vfs_dir_max: Some(4096),
        ..Default::default()
    })
    .expect("cgroupfs self-test: set limits");

    let check = |group: &CgroupArc, kind: CtrlKind, expected: &[u8]| {
        let inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(group.id(), kind.index()),
            cgroup_id: group.id(),
            kind,
            _heap_charge: None,
        };
        let mut buf = [0; 32];
        let n = inode
            .read_control_at(group, 0, &mut buf)
            .expect("read cgroup limit");
        assert_eq!(&buf[..n], expected);
    };
    check(&cg, CtrlKind::FilesMax, b"7\n");
    check(&cg, CtrlKind::PortsMax, b"11\n");
    check(&cg, CtrlKind::VfsDirMax, b"4096\n");
    // The task-less cgroup has no current charges.
    check(&cg, CtrlKind::FilesCurrent, b"0\n");
    check(&cg, CtrlKind::PortsCurrent, b"0\n");
    check(&cg, CtrlKind::VfsDirCurrent, b"0\n");

    // 3. Unlimited (unset) limit renders as "max".
    let cg2 =
        cgroup::create_cgroup(0, CgroupControllers::FILES).expect("cgroupfs self-test: create cg2");
    let cg2_id = cg2.id();
    check(&cg2, CtrlKind::FilesMax, b"max\n");

    // 4. Controller-gated visibility.
    let dir = CgroupDirInode {
        fs_id: 0,
        ino: cgroup_dir_ino(cg2_id),
        cgroup_id: cg2_id,
        _heap_charge: None,
    };
    let has_visible = |wanted| {
        (0..CtrlKind::all().len()).any(|index| {
            dir.available_ctrl_file_at(index)
                .ok()
                .and_then(|(kind, _)| kind)
                == Some(wanted)
        })
    };
    assert!(
        has_visible(CtrlKind::FilesMax),
        "cgroupfs: files.max must be visible under the FILES controller"
    );
    // ports.max must be hidden when the NET controller is absent (robust to
    // whatever controller set create_cgroup grants the child).
    if !cg2.controllers().contains(CgroupControllers::NET) {
        assert!(
            !has_visible(CtrlKind::PortsMax),
            "cgroupfs: ports.max must be hidden without the NET controller"
        );
    }

    // Cleanup (leaf, task-less ⇒ deletable).
    let _ = cgroup::delete_cgroup(cg_id);
    let _ = cgroup::delete_cgroup(cg2_id);
}

// ============================================================================
// Tests
// ============================================================================

/// Parsed Linux cgroup v2 `io.max` line (`<MAJ>:<MIN> [rbps=N|max] [wbps=N|max] [riops=N|max] [wiops=N|max]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedIoMaxDeviceSpec {
    dev: cgroup::IoDeviceKey,
    rbps: Option<Option<u64>>,
    wbps: Option<Option<u64>>,
    riops: Option<Option<u64>>,
    wiops: Option<Option<u64>>,
}

/// Parse Linux cgroup v2 `io.max` device-qualified directional specification:
/// `<MAJ>:<MIN> [rbps=N|max] [wbps=N|max] [riops=N|max] [wiops=N|max]`.
/// Rejects missing device ID, wildcard `0:0`, zero rates, `"default"`, unknown
/// keys, empty input, and conflicting duplicate keys in the same write.
/// Zero-allocation offset-aware streaming formatter for `io.stat`.
///
/// Formats each per-device row (up to 16 explicit devices + guaranteed `0:0`
/// overflow row) into a fixed 256-byte stack line buffer and copies only the
/// byte slice overlapping `[offset, offset + buf.len())` directly into `buf`.
/// Never truncates, never allocates heap memory, and never returns spurious OOM.
fn stream_io_stat_at(cgroup: &CgroupArc, offset: u64, buf: &mut [u8]) -> usize {
    use core::fmt::Write as _;
    struct StackBufWriter<'a> {
        buf: &'a mut [u8],
        pos: usize,
    }
    impl<'a> StackBufWriter<'a> {
        fn new(buf: &'a mut [u8]) -> Self {
            Self { buf, pos: 0 }
        }
        fn as_bytes(&self) -> &[u8] {
            &self.buf[..self.pos]
        }
    }
    impl core::fmt::Write for StackBufWriter<'_> {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let bytes = s.as_bytes();
            let avail = self.buf.len().saturating_sub(self.pos);
            let take = bytes.len().min(avail);
            self.buf[self.pos..self.pos + take].copy_from_slice(&bytes[..take]);
            self.pos += take;
            Ok(())
        }
    }
    let mut cursor = 0u64;
    let mut written = 0usize;
    let mut emit_line = |line: &[u8]| {
        let line_len = line.len() as u64;
        let line_end = cursor.saturating_add(line_len);
        if written < buf.len() && line_end > offset {
            let skip = offset.saturating_sub(cursor) as usize;
            let avail = line.len().saturating_sub(skip);
            let take = avail.min(buf.len() - written);
            buf[written..written + take].copy_from_slice(&line[skip..skip + take]);
            written += take;
        }
        cursor = line_end;
    };
    let dev_stats = cgroup.io_device_stats_snapshot();
    let mut emitted = false;
    let mut row = [0u8; 256];
    for entry in dev_stats.into_iter().flatten() {
        let mut w = StackBufWriter::new(&mut row);
        let _ = writeln!(
            &mut w,
            "{}:{} rbytes={} wbytes={} rios={} wios={} dbytes={} dios={}",
            entry.dev.major,
            entry.dev.minor,
            entry.rbytes,
            entry.wbytes,
            entry.rios,
            entry.wios,
            entry.dbytes,
            entry.dios
        );
        emit_line(w.as_bytes());
        emitted = true;
    }
    if !emitted {
        let stats = cgroup.get_stats();
        if stats.io_read_bytes != 0
            || stats.io_write_bytes != 0
            || stats.io_read_ios != 0
            || stats.io_write_ios != 0
        {
            let mut w = StackBufWriter::new(&mut row);
            let _ = writeln!(
                &mut w,
                "0:0 rbytes={} wbytes={} rios={} wios={} dbytes=0 dios=0",
                stats.io_read_bytes, stats.io_write_bytes, stats.io_read_ios, stats.io_write_ios
            );
            emit_line(w.as_bytes());
        }
    }
    written
}

fn parse_io_max_device_spec(data: &str) -> Result<ParsedIoMaxDeviceSpec, FsError> {
    let parse_bps_val = |val: &str| -> Result<Option<u64>, FsError> {
        if val == "max" {
            Ok(None)
        } else {
            let parsed: u64 = val.parse().map_err(|_| FsError::Invalid)?;
            if parsed == 0 {
                return Err(FsError::Range);
            }
            if parsed == u64::MAX {
                return Ok(None);
            }
            Ok(Some(parsed))
        }
    };
    let parse_iops_val = |val: &str| -> Result<Option<u64>, FsError> {
        if val == "max" {
            Ok(None)
        } else {
            let parsed: u64 = val.parse().map_err(|_| FsError::Invalid)?;
            if parsed == 0 {
                return Err(FsError::Range);
            }
            if parsed >= u32::MAX as u64 {
                return Ok(None);
            }
            Ok(Some(parsed))
        }
    };
    let mut parts = data.split_whitespace();
    let dev_tok = parts.next().ok_or(FsError::Invalid)?;
    let (maj_s, min_s) = dev_tok.split_once(':').ok_or(FsError::Invalid)?;
    let major: u32 = maj_s.parse().map_err(|_| FsError::Invalid)?;
    let minor: u32 = min_s.parse().map_err(|_| FsError::Invalid)?;
    let dev = cgroup::IoDeviceKey::new(major, minor);
    if dev == cgroup::IoDeviceKey::WILDCARD {
        return Err(FsError::Invalid);
    }

    let mut rbps: Option<Option<u64>> = None;
    let mut wbps: Option<Option<u64>> = None;
    let mut riops: Option<Option<u64>> = None;
    let mut wiops: Option<Option<u64>> = None;
    let mut seen = false;

    for part in parts {
        if let Some(val) = part.strip_prefix("rbps=") {
            let parsed = parse_bps_val(val)?;
            if rbps.is_some_and(|prev| prev != parsed) {
                return Err(FsError::Invalid);
            }
            rbps = Some(parsed);
            seen = true;
        } else if let Some(val) = part.strip_prefix("wbps=") {
            let parsed = parse_bps_val(val)?;
            if wbps.is_some_and(|prev| prev != parsed) {
                return Err(FsError::Invalid);
            }
            wbps = Some(parsed);
            seen = true;
        } else if let Some(val) = part.strip_prefix("riops=") {
            let parsed = parse_iops_val(val)?;
            if riops.is_some_and(|prev| prev != parsed) {
                return Err(FsError::Invalid);
            }
            riops = Some(parsed);
            seen = true;
        } else if let Some(val) = part.strip_prefix("wiops=") {
            let parsed = parse_iops_val(val)?;
            if wiops.is_some_and(|prev| prev != parsed) {
                return Err(FsError::Invalid);
            }
            wiops = Some(parsed);
            seen = true;
        } else {
            return Err(FsError::Invalid);
        }
    }

    if !seen {
        return Err(FsError::Invalid);
    }

    Ok(ParsedIoMaxDeviceSpec {
        dev,
        rbps,
        wbps,
        riops,
        wiops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    impl CgroupCtrlInode {
        fn control_text(&self, group: &CgroupArc) -> String {
            let mut text = String::new();
            let mut buf = [0; CONTROL_STACK_BYTES];
            loop {
                let n = self
                    .read_control_at(group, text.len() as u64, &mut buf)
                    .unwrap();
                text.try_reserve(n).unwrap();
                text.push_str(core::str::from_utf8(&buf[..n]).unwrap());
                if n < buf.len() {
                    return text;
                }
            }
        }
    }

    #[cfg(feature = "host_harness")]
    struct PidNsCgroupFixture {
        saved_pid: Option<usize>,
        saved_mandatory_desched: bool,
        saved_need_resched: bool,
        pids: Vec<usize>,
        cgroups: Vec<CgroupId>,
    }

    #[cfg(feature = "host_harness")]
    impl PidNsCgroupFixture {
        fn new() -> Self {
            mm::publish_heap_budgets();
            process::force_init_current_pid();
            Self {
                saved_pid: process::current_pid(),
                saved_mandatory_desched: kernel_core::scheduler_hook::is_mandatory_desched_pending(
                ),
                saved_need_resched: kernel_core::scheduler_hook::is_need_resched_pending(),
                pids: Vec::new(),
                cgroups: Vec::new(),
            }
        }

        fn reserve_pids(&mut self, count: usize) -> usize {
            let base = process::PROCESS_TABLE.read().len().max(64);
            let end = base + count;
            // Reserve outside Level-5 PROCESS_TABLE lock so Level-4 heap admission
            // never runs while holding the table lock.
            loop {
                let cap = process::PROCESS_TABLE.read().capacity();
                if cap < end {
                    let prepared =
                        mm::PreparedAdmittedVecCapacity::try_new(HeapClass::CoreProcess, end)
                            .unwrap();
                    let (retired, unused) = {
                        let mut table = process::PROCESS_TABLE.lock();
                        if table.capacity() < end {
                            (
                                Some(table.install_prepared_deferred(prepared).unwrap()),
                                None,
                            )
                        } else {
                            (None, Some(prepared))
                        }
                    };
                    drop(retired);
                    drop(unused);
                }
                let mut table = process::PROCESS_TABLE.lock();
                if table.capacity() < end {
                    continue;
                }
                while table.len() < end {
                    table.push_reserved(None).unwrap();
                }
                break;
            }
            base
        }

        fn create_cgroup(&mut self, parent: CgroupId) -> CgroupArc {
            let cg = cgroup::create_cgroup(parent, CgroupControllers::all()).unwrap();
            // lint-fallible: INFALLIBLE-OK(hosted unit test fixture)
            self.cgroups.push(cg.id());
            cg
        }

        fn spawn_task(
            &mut self,
            pid: usize,
            ns: Option<(kernel_core::PidNamespaceArc, usize)>,
            group: Option<&CgroupArc>,
        ) -> process::ProcessArc {
            use kernel_core::pid_namespace::assign_pid_chain_with_requested;
            use process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

            let task = Process::try_new_pcb(
                pid,
                0,
                ProcessNameSnapshot::from_parts("cgroup-procs", ""),
                120,
            )
            .unwrap();
            let chain = ns.map(|(ns, requested)| {
                assign_pid_chain_with_requested(ns, pid, &[requested]).unwrap()
            });
            {
                let mut pcb = task.lock();
                pcb.state = ProcessState::Ready;
                if let Some(chain) = chain {
                    pcb.pid_ns_chain = chain;
                }
            }
            // Publish into PROCESS_TABLE and register with RAII cleanup BEFORE
            // attaching to the cgroup so any attach failure still detaches the
            // PID namespace chain on unwind.
            PROCESS_TABLE.lock()[pid] = Some(task.clone());
            // lint-fallible: INFALLIBLE-OK(hosted unit test fixture)
            self.pids.push(pid);
            if let Some(group) = group {
                group.attach_task(pid as u64).unwrap();
                task.lock().set_cgroup_id(group.id());
            }
            task
        }
    }

    #[cfg(feature = "host_harness")]
    impl Drop for PidNsCgroupFixture {
        fn drop(&mut self) {
            process::set_current_pid(self.saved_pid);
            if self.saved_mandatory_desched {
                kernel_core::scheduler_hook::mark_mandatory_desched_retry();
            } else {
                kernel_core::scheduler_hook::clear_mandatory_desched_retry();
            }
            kernel_core::scheduler_hook::restore_need_resched(self.saved_need_resched);
            for &pid in self.pids.iter().rev() {
                let task = process::PROCESS_TABLE
                    .lock()
                    .get_mut(pid)
                    .and_then(Option::take);
                if let Some(task) = task {
                    let (chain, cgid) = {
                        let mut pcb = task.lock();
                        let chain = core::mem::replace(
                            &mut pcb.pid_ns_chain,
                            AdmittedVec::new(HeapClass::CoreProcess),
                        );
                        (chain, pcb.cgroup_id)
                    };
                    kernel_core::detach_pid_chain(&chain, pid);
                    cgroup::detach_task_by_id(cgid, pid as u64);
                }
            }
            for &cg_id in self.cgroups.iter().rev() {
                let _ = cgroup::delete_cgroup(cg_id);
            }
            cgroup::reset_throttle_tracker_on_cpu_for_test(0);
            cgroup::reset_throttle_tracker_on_cpu_for_test(1);
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_readdir_resumes_and_rewinds_over_live_children() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let parent = fx.create_cgroup(0).id();
        let dir = CgroupDirInode {
            fs_id: 0,
            ino: cgroup_dir_ino(parent),
            cgroup_id: parent,
            _heap_charge: None,
        };
        let mut offset = 0;
        for kind in CtrlKind::all() {
            let (next, entry) = dir.readdir(offset).unwrap().unwrap();
            assert_eq!(next, offset + 1);
            assert_eq!(entry.name, kind.filename());
            assert_eq!(entry.ino, cgroup_ctrl_ino(parent, kind.index()));
            assert_eq!(entry.file_type, FileType::Regular);
            offset = next;
        }
        assert!(dir.readdir(offset).unwrap().is_none());

        let first = fx.create_cgroup(parent).id();
        let removed = fx.create_cgroup(parent).id();
        let last = fx.create_cgroup(parent).id();
        // Registration order need not match publication order.
        register_cgroup_name(parent, last, "later").unwrap();
        register_cgroup_name(parent, first, "first").unwrap();
        let (resume, entry) = dir.readdir(offset).unwrap().unwrap();
        assert_eq!(resume, offset + 1);
        assert_eq!(entry.file_type, FileType::Directory);
        assert_eq!(entry.name, "first");
        assert_eq!(entry.ino, cgroup_dir_ino(first));
        assert_eq!(dir.lookup_child(0, "first").unwrap().ino(), entry.ino);
        assert_eq!(find_named_child(0, "first"), None);
        // A short buffer retries the same ordinal. No read-ahead is committed.
        assert_eq!(dir.readdir(offset).unwrap().unwrap().1.ino, entry.ino);

        cgroup::delete_cgroup(removed).unwrap();
        unregister_cgroup_name(last);
        register_cgroup_name(parent, last, "updated").unwrap();
        let appended = fx.create_cgroup(parent).id();
        let (next, entry) = dir.readdir(resume).unwrap().unwrap();
        assert_eq!(entry.name, "updated");
        assert_eq!(entry.ino, cgroup_dir_ino(last));
        assert_eq!(
            lookup_cgroup_name(last).unwrap().unwrap().as_str(),
            "updated"
        );
        assert_eq!(find_named_child(parent, "later"), None);
        let (end, entry) = dir.readdir(next).unwrap().unwrap();
        assert_eq!(entry.name, appended.to_string());
        assert_eq!(entry.ino, cgroup_dir_ino(appended));
        assert!(dir.readdir(end).unwrap().is_none());
        assert!(dir.readdir(usize::MAX).unwrap().is_none());

        unregister_cgroup_name(first);
        cgroup::delete_cgroup(first).unwrap();
        assert_eq!(dir.readdir(0).unwrap().unwrap().1.name, "cgroup.procs");
        assert_eq!(dir.readdir(offset).unwrap().unwrap().1.name, "updated");
        unregister_cgroup_name(last);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_readdir_allocates_only_returned_names() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let parent = fx.create_cgroup(0).id();
        let dir = CgroupDirInode {
            fs_id: 0,
            ino: cgroup_dir_ino(parent),
            cgroup_id: parent,
            _heap_charge: None,
        };
        let start = CtrlKind::all().len();
        let named = fx.create_cgroup(parent).id();
        register_cgroup_name(parent, named, "named").unwrap();
        let mut count = 1;
        for size in [1, 2, 4] {
            while count < size {
                fx.create_cgroup(parent);
                count += 1;
            }
            // One allocation per name, with no child vector or alias copy.
            crate::allocation_probe::begin_counting();
            for index in 0..size {
                let (next, _) = dir.readdir(start + index).unwrap().unwrap();
                assert_eq!(next, start + index + 1);
            }
            assert!(dir.readdir(start + size).unwrap().is_none());
            assert_eq!(crate::allocation_probe::end_counting(), size);
        }

        crate::allocation_probe::fail_allocations_from(0);
        let result = dir.readdir(start);
        assert!(crate::allocation_probe::finish_failure());
        assert!(matches!(result, Err(FsError::NoMem)));
        assert_eq!(dir.readdir(start).unwrap().unwrap().1.name, "named");
        unregister_cgroup_name(named);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn issue_910_cgroup_migration_checks_real_or_saved_uid_before_busy() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let source = fx.create_cgroup(0);
        let dest = fx.create_cgroup(source.id());
        cgroup::delegate_cgroup(source.id(), Some(65534), true).unwrap();
        let caller = fx.reserve_pids(2);
        let pid = caller + 1;
        let ns = kernel_core::ROOT_PID_NAMESPACE.clone();
        fx.spawn_task(caller, Some((ns.clone(), caller)), Some(&source));
        let target = fx.spawn_task(pid, Some((ns, pid)), Some(&source));
        process::set_current_pid(Some(caller));
        let auth = process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN).unwrap();
        assert_eq!(auth.host_euid, Some(65534));
        assert!(!auth.is_host_root);
        let fs = CgroupFs::new();
        let src = fs
            .lookup(&fs.root_inode(), &source.id().to_string())
            .unwrap();
        let dst = fs.lookup(&src, &dest.id().to_string()).unwrap();
        let text = pid.to_string();
        let set_ids = |uid, suid| {
            let creds = target.lock().shared_credentials();
            creds.hosted_mutate_credentials(|c| {
                c.uid = uid;
                c.euid = 65534;
                c.suid = suid;
            });
        };
        for control in ["cgroup.procs", "cgroup.threads"] {
            let to_dest = fs.lookup(&dst, control).unwrap();
            let to_source = fs.lookup(&src, control).unwrap();
            let migrate = |file: &Arc<dyn Inode>| file.write_at(0, text.as_bytes());

            // Matching only the target's effective UID confers no authority.
            set_ids(1000, 1001);
            assert_eq!(migrate(&to_dest), Err(FsError::PermDenied));
            target.lock().procfs_unpublished = true;
            assert_eq!(migrate(&to_dest), Err(FsError::PermDenied));
            {
                let mut task = target.lock();
                task.procfs_unpublished = false;
                task.state = ProcessState::Provisioning;
            }
            assert_eq!(migrate(&to_dest), Err(FsError::PermDenied));
            set_ids(1000, 65534);
            assert_eq!(migrate(&to_dest), Err(FsError::Busy));
            assert!(source.has_task(pid as u64));
            assert!(!dest.has_task(pid as u64));

            target.lock().state = ProcessState::Ready;
            assert_eq!(migrate(&to_dest), Ok(text.len()));
            assert!(dest.has_task(pid as u64));
            // A namespace-local match with no mapping must fail closed.
            let original = target.lock().user_ns.clone();
            let unmapped = kernel_core::UserNamespace::new_child(original.clone()).unwrap();
            target.lock().user_ns = unmapped;
            assert_eq!(migrate(&to_source), Err(FsError::PermDenied));
            target.lock().user_ns = original;
            set_ids(65534, 1001);
            assert_eq!(migrate(&to_source), Ok(text.len()));
            assert!(source.has_task(pid as u64));
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn issue_910_cgroup_names_are_unique_for_lookup_parent_and_unlink() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        process::set_current_pid(None);
        let parent = fx.create_cgroup(0);
        cgroup::delegate_cgroup(parent.id(), Some(1000), true).unwrap();
        let unnamed = fx.create_cgroup(parent.id());
        let fs = CgroupFs::new();
        let dir = fs
            .lookup(&fs.root_inode(), &parent.id().to_string())
            .unwrap();
        let numeric = unnamed.id().to_string();
        let topology = crate::topology::write();
        let ctx = topology.setup(1000, 1000);
        let mkdir = |name| fs.create(&dir, name, FileMode::directory(0o755), &ctx);
        assert_eq!(mkdir(&numeric).err(), Some(FsError::Exists));
        assert_eq!(
            fs.lookup(&dir, &numeric).unwrap().ino(),
            cgroup_dir_ino(unnamed.id())
        );
        for bad in [
            format!("0{numeric}"),
            format!("+{numeric}"),
            format!(" {numeric}"),
        ] {
            assert_eq!(fs.lookup(&dir, &bad).err(), Some(FsError::NotFound));
        }
        let named = mkdir("service").unwrap();
        let id = named
            .as_any()
            .downcast_ref::<CgroupDirInode>()
            .unwrap()
            .cgroup_id;
        let alias = id.to_string();
        let up = fs.directory_parent(&named).unwrap().unwrap();
        assert_eq!((up.inode.ino(), up.name.as_str()), (dir.ino(), "service"));
        assert_eq!(fs.lookup(&dir, "service").unwrap().ino(), named.ino());
        assert_eq!(fs.lookup(&dir, &alias).err(), Some(FsError::NotFound));
        assert_eq!(
            fs.unlink(&dir, &alias, named.ino(), Some(true), &ctx),
            Err(FsError::NotFound)
        );
        assert!(parent.has_child(id));
        // A decimal registered name is valid when no unnamed entry uses it.
        let other = mkdir(&alias).unwrap();
        assert_eq!(fs.lookup(&dir, &alias).unwrap().ino(), other.ino());
        assert_ne!(other.ino(), named.ino());
        fs.unlink(&dir, &alias, other.ino(), Some(true), &ctx)
            .unwrap();
        fs.unlink(&dir, "service", named.ino(), Some(true), &ctx)
            .unwrap();
        fs.unlink(
            &dir,
            &numeric,
            cgroup_dir_ino(unnamed.id()),
            Some(true),
            &ctx,
        )
        .unwrap();
        assert!(!parent.has_child(unnamed.id()));
        assert_eq!(parse_canonical_cgroup_id("0"), Some(0));
        assert_eq!(
            parse_canonical_cgroup_id("18446744073709551615"),
            Some(u64::MAX)
        );
        assert_eq!(parse_canonical_cgroup_id("18446744073709551616"), None);
        assert_eq!(parse_canonical_cgroup_id(""), None);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn issue_910_cpuset_controls_format_without_allocation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let cg = fx.create_cgroup(0);
        let check = |kind: CtrlKind, expected: &[u8]| {
            let ctrl = CgroupCtrlInode {
                fs_id: 0,
                ino: cgroup_ctrl_ino(cg.id(), kind.index()),
                cgroup_id: cg.id(),
                kind,
                _heap_charge: None,
            };
            let mut buf = [0; CONTROL_STACK_BYTES];
            crate::allocation_probe::begin_counting();
            let len = ctrl.format_control_stack(&cg, &mut buf);
            assert_eq!(crate::allocation_probe::end_counting(), 0);
            assert_eq!(&buf[..len.unwrap()], expected);
        };
        check(CtrlKind::CpusetCpus, b"\n");
        check(CtrlKind::CpusetMems, b"\n");
        cgroup::set_cpuset_cpus(cg.id(), 1, online_cpu_mask()).unwrap();
        cgroup::set_cpuset_mems(cg.id(), 1).unwrap();
        for kind in [
            CtrlKind::CpusetCpus,
            CtrlKind::CpusetCpusEffective,
            CtrlKind::CpusetMems,
            CtrlKind::CpusetMemsEffective,
        ] {
            check(kind, b"0\n");
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_procs_uses_caller_pid_namespace() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let child =
            kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone()).unwrap();
        let source = fx.create_cgroup(0);
        let dest = fx.create_cgroup(source.id());
        cgroup::delegate_cgroup(source.id(), Some(65534), true).unwrap();

        let base = fx.reserve_pids(5);
        let unrelated = base;
        let worker = base + 1;
        let caller = base + 2;
        let thread = base + 3;
        let no_ns = base + 4;

        // The worker's local PID names an unrelated, equally migratable host task.
        fx.spawn_task(caller, Some((child.clone(), 1)), Some(&source));
        let worker_arc = fx.spawn_task(worker, Some((child.clone(), unrelated)), Some(&source));
        fx.spawn_task(
            unrelated,
            Some((kernel_core::ROOT_PID_NAMESPACE.clone(), unrelated)),
            Some(&source),
        );
        let thread_arc = fx.spawn_task(thread, Some((child.clone(), 2)), Some(&dest));
        {
            let worker_group = Arc::clone(&worker_arc.lock().thread_group);
            let mut pcb = thread_arc.lock();
            pcb.tgid = worker;
            pcb.ns_tgid = unrelated;
            pcb.thread_group = worker_group;
        }
        fx.spawn_task(no_ns, None, Some(&source));

        process::set_current_pid(Some(caller));
        let ctrl = |group: &CgroupArc, kind: CtrlKind| CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(group.id(), kind.index()),
            cgroup_id: group.id(),
            kind,
            _heap_charge: None,
        };
        let target_procs = ctrl(&dest, CtrlKind::Procs);
        let target_threads = ctrl(&dest, CtrlKind::Threads);
        let local = format!("{unrelated}\n");

        // Strict decimal parsing rejects signed/empty/oversized writes.
        assert_eq!(target_procs.write_at(0, b"+1\n"), Err(FsError::Invalid));
        assert_eq!(target_procs.write_at(0, b"-1\n"), Err(FsError::Invalid));
        assert_eq!(target_procs.write_at(0, b"   \n"), Err(FsError::Invalid));
        let mut oversized = [b' '; 66];
        oversized[64] = b'1';
        oversized[65] = b'\n';
        assert_eq!(target_procs.write_at(0, &oversized), Err(FsError::Invalid));

        assert_eq!(target_procs.write_at(0, local.as_bytes()), Ok(local.len()));
        assert!(dest.has_task(worker as u64));
        assert!(source.has_task(unrelated as u64));
        assert_eq!(
            process::get_process(worker).unwrap().lock().cgroup_id,
            dest.id()
        );
        // Host/global PID of caller is not valid inside the child PID namespace.
        assert_eq!(
            target_procs.write_at(0, caller.to_string().as_bytes()),
            Err(FsError::NotFound)
        );

        let mut buf = [0; 64];
        // Source contains: caller (local 1), unrelated (hidden -> 0), no_ns (hidden -> 0).
        let n = ctrl(&source, CtrlKind::Procs).read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"0\n0\n1\n");
        // Dest contains worker (tgid=worker, local=unrelated) + thread (tgid=worker, local=2):
        // cgroup.procs deduplicates to one TGID; cgroup.threads lists both local TIDs.
        let n = target_procs.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], local.as_bytes());
        let n = target_threads.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], format!("2\n{local}").as_bytes());

        // Writing 0 migrates caller itself into dest and arms mandatory desched retry.
        kernel_core::scheduler_hook::clear_mandatory_desched_retry();
        assert_eq!(target_procs.write_at(0, b"0\n"), Ok(2));
        assert!(
            kernel_core::scheduler_hook::is_mandatory_desched_pending(),
            "self-migration via cgroup.procs must arm mandatory desched retry"
        );
        let n = target_procs.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], format!("1\n{local}").as_bytes());
        let n = target_procs.read_at(2, &mut buf).unwrap();
        assert_eq!(&buf[..n], local.as_bytes());

        // The same inode is read relative to the new caller on each access.
        process::set_current_pid(Some(unrelated));
        let n = target_procs.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], format!("{worker}\n{caller}\n").as_bytes());
        let n = target_threads.read_at(0, &mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            format!("{worker}\n{caller}\n{thread}\n").as_bytes()
        );

        // A caller without an owning PID namespace fails closed (no global fallback).
        process::set_current_pid(Some(no_ns));
        assert_eq!(target_procs.read_at(0, &mut buf), Err(FsError::NotFound));
        assert_eq!(target_procs.write_at(0, b"0\n"), Err(FsError::NotFound));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_members_exclude_unpublished_and_unattached_tasks() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let source = fx.create_cgroup(0);
        let dest = fx.create_cgroup(source.id());
        cgroup::delegate_cgroup(source.id(), Some(65534), true).unwrap();

        let base = fx.reserve_pids(3);
        let caller = base;
        let unpub = base + 1;
        let kthread = base + 2;

        let root_ns = kernel_core::ROOT_PID_NAMESPACE.clone();
        fx.spawn_task(caller, Some((root_ns.clone(), caller)), Some(&source));
        let unpub_arc = fx.spawn_task(unpub, Some((root_ns.clone(), unpub)), Some(&source));
        unpub_arc.lock().procfs_unpublished = true;
        // Unattached kernel thread with default cgroup_id = 0.
        let kthread_arc = fx.spawn_task(kthread, Some((root_ns.clone(), kthread)), None);
        kthread_arc.lock().is_kthread = true;

        process::set_current_pid(Some(caller));
        let ctrl = |cg_id: CgroupId, kind: CtrlKind| CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg_id, kind.index()),
            cgroup_id: cg_id,
            kind,
            _heap_charge: None,
        };

        let mut buf = [0; 64];
        // Unpublished Ready child must not appear in cgroup.procs or cgroup.threads.
        let n = ctrl(source.id(), CtrlKind::Procs)
            .read_at(0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], format!("{caller}\n").as_bytes());
        let n = ctrl(source.id(), CtrlKind::Threads)
            .read_at(0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], format!("{caller}\n").as_bytes());
        // Unpublished child must also be rejected for migration with Busy.
        assert_eq!(
            ctrl(dest.id(), CtrlKind::Procs).write_at(0, unpub.to_string().as_bytes()),
            Err(FsError::Busy)
        );

        // Once published, it becomes visible and migratable.
        unpub_arc.lock().procfs_unpublished = false;
        let n = ctrl(source.id(), CtrlKind::Procs)
            .read_at(0, &mut buf)
            .unwrap();
        assert_eq!(&buf[..n], format!("{caller}\n{unpub}\n").as_bytes());
        assert!(ctrl(dest.id(), CtrlKind::Procs)
            .write_at(0, unpub.to_string().as_bytes())
            .is_ok());

        // Root cgroup listing must not include unattached kernel-thread PCBs.
        let root_cg = cgroup::lookup_cgroup(0).unwrap();
        let root_procs = ctrl(0, CtrlKind::Procs)
            .format_members(&root_cg, &root_ns)
            .unwrap();
        let kthread_line = format!("{kthread}");
        assert!(
            !root_procs.as_str().lines().any(|line| line == kthread_line),
            "unattached task {kthread} must not appear in root cgroup.procs: {:?}",
            root_procs.as_str()
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_members_zombie_leader_and_hidden_group_dedup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let child_ns =
            kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone()).unwrap();
        let sibling_ns =
            kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone()).unwrap();
        let group = fx.create_cgroup(0);
        cgroup::delegate_cgroup(group.id(), Some(65534), true).unwrap();

        let base = fx.reserve_pids(6);
        let viewer_child = base;
        let leader = base + 1;
        let live_thread = base + 2;
        let hidden_a1 = base + 3;
        let hidden_a2 = base + 4;
        let hidden_b = base + 5;

        fx.spawn_task(viewer_child, Some((child_ns.clone(), 1)), None);
        // Zombie leader (retained pid_ns_chain, detached from cgroup) with a live sibling thread.
        let leader_arc = fx.spawn_task(leader, Some((child_ns.clone(), 10)), None);
        leader_arc.lock().state = ProcessState::Zombie;
        let live_arc = fx.spawn_task(live_thread, Some((child_ns.clone(), 11)), Some(&group));
        {
            let tg = Arc::clone(&leader_arc.lock().thread_group);
            let mut pcb = live_arc.lock();
            pcb.tgid = leader;
            pcb.ns_tgid = 10;
            pcb.thread_group = tg;
        }

        // Two threads of hidden process A in sibling_ns + one thread of hidden process B.
        // The first task in a fresh child PID namespace receives local PID 1 (init).
        let hidden_a1_arc = fx.spawn_task(hidden_a1, Some((sibling_ns.clone(), 1)), Some(&group));
        let hidden_a2_arc = fx.spawn_task(hidden_a2, Some((sibling_ns.clone(), 2)), Some(&group));
        {
            let tg = Arc::clone(&hidden_a1_arc.lock().thread_group);
            let mut pcb = hidden_a2_arc.lock();
            pcb.tgid = hidden_a1;
            pcb.ns_tgid = 1;
            pcb.thread_group = tg;
        }
        fx.spawn_task(hidden_b, Some((sibling_ns.clone(), 3)), Some(&group));

        let ctrl = |kind: CtrlKind| CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(group.id(), kind.index()),
            cgroup_id: group.id(),
            kind,
            _heap_charge: None,
        };

        // From child_ns: two distinct hidden groups (A deduplicated + B) => "0\n0\n",
        // plus zombie leader's retained local TGID 10 => "0\n0\n10\n".
        process::set_current_pid(Some(viewer_child));
        let mut buf = [0; 64];
        let n = ctrl(CtrlKind::Procs).read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"0\n0\n10\n");
        // cgroup.threads lists all 3 hidden threads as 0 plus live_thread's local TID 11.
        let n = ctrl(CtrlKind::Threads).read_at(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"0\n0\n0\n11\n");

        // From root PID namespace (ancestor): leader's global TGID is resolved directly
        // from leader's retained pid_ns_chain without using ns_tgid.
        let root_viewer = fx.reserve_pids(1);
        fx.spawn_task(
            root_viewer,
            Some((kernel_core::ROOT_PID_NAMESPACE.clone(), root_viewer)),
            None,
        );
        process::set_current_pid(Some(root_viewer));
        let n = ctrl(CtrlKind::Procs).read_at(0, &mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            format!("{leader}\n{hidden_a1}\n{hidden_b}\n").as_bytes()
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_members_open_handle_partial_reads_consistent_and_ns_isolated() {
        use crate::traits::FileHandle;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let child_ns =
            kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone()).unwrap();
        let cg = fx.create_cgroup(0);
        let other = fx.create_cgroup(cg.id());
        cgroup::delegate_cgroup(cg.id(), Some(65534), true).unwrap();

        let base = fx.reserve_pids(4);
        let child_caller = base;
        let root_caller = base + 1;
        let task_a = base + 2;
        let task_b = base + 3;

        fx.spawn_task(child_caller, Some((child_ns.clone(), 1)), None);
        fx.spawn_task(
            root_caller,
            Some((kernel_core::ROOT_PID_NAMESPACE.clone(), root_caller)),
            None,
        );
        fx.spawn_task(task_a, Some((child_ns.clone(), 12)), Some(&cg));
        fx.spawn_task(task_b, Some((child_ns.clone(), 34)), Some(&other));

        let fs = CgroupFs::new();
        let dir = fs.lookup(&fs.root_inode(), &cg.id().to_string()).unwrap();
        let procs_inode = fs.lookup(&dir, "cgroup.procs").unwrap();

        process::set_current_pid(Some(child_caller));
        let fd = procs_inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .unwrap()
                    .bind_filesystem(fs.clone()),
            )
            .unwrap();
        let handle = fd.as_any().downcast_ref::<FileHandle>().unwrap();

        // Read 1 byte ("1" of "12\n"), then swap cgroup membership to "34\n".
        let mut first = [0u8; 1];
        assert_eq!(handle.read(&mut first), Ok(1));
        assert_eq!(&first, b"1");

        // Move task_a out to `other` and task_b in to `cg`.
        let other_dir = fs.lookup(&dir, &other.id().to_string()).unwrap();
        let other_procs = fs.lookup(&other_dir, "cgroup.procs").unwrap();
        assert_eq!(other_procs.write_at(0, b"12\n"), Ok(3));
        assert_eq!(procs_inode.write_at(0, b"34\n"), Ok(3));

        // Continuing the open handle must finish the original snapshot ("2\n"),
        // never splicing "1" + "4\n" into a nonexistent PID "14".
        let mut rest = [0u8; 16];
        let n = handle.read(&mut rest).unwrap();
        assert_eq!(&rest[..n], b"2\n");
        assert_eq!(handle.read(&mut rest), Ok(0));

        // Seeking back to offset 0 refreshes to the new membership ("34\n").
        assert_eq!(handle.seek(0, crate::types::SeekWhence::Set), Ok(0));
        let n = handle.read(&mut rest).unwrap();
        assert_eq!(&rest[..n], b"34\n");

        // Passing the handle across PID namespaces mid-read must refresh for the
        // new viewer namespace rather than serving the old namespace's cached PIDs.
        assert_eq!(handle.seek(0, crate::types::SeekWhence::Set), Ok(0));
        assert_eq!(handle.read(&mut first), Ok(1));
        assert_eq!(&first, b"3");
        process::set_current_pid(Some(root_caller));
        let root_expected = format!("{task_b}\n");
        let n = handle.read(&mut rest).unwrap();
        assert_eq!(&rest[..n], &root_expected.as_bytes()[1..]);

        // Writing through an open O_RDWR handle invalidates its cached snapshot
        // so a subsequent non-zero-offset read refreshes from live membership.
        process::set_current_pid(Some(child_caller));
        let rw_fd = procs_inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR),
                PreparedFileHandle::try_new()
                    .unwrap()
                    .bind_filesystem(fs.clone()),
            )
            .unwrap();
        let rw_handle = rw_fd.as_any().downcast_ref::<FileHandle>().unwrap();
        assert_eq!(rw_handle.read(&mut first), Ok(1));
        assert_eq!(&first, b"3");
        assert_eq!(rw_handle.write(b"12\n"), Ok(3));
        // Now `cg` contains both local 12 and local 34 => "12\n34\n".
        // Seek to offset 1 (non-zero) and read: cache was invalidated by write(),
        // so it must serve from the fresh "12\n34\n" listing ("2\n34\n").
        assert_eq!(rw_handle.seek(1, crate::types::SeekWhence::Set), Ok(1));
        let n = rw_handle.read(&mut rest).unwrap();
        assert_eq!(&rest[..n], b"2\n34\n");

        // Revoking delegation immediately denies further reads on the open handle.
        cgroup::delegate_cgroup(cg.id(), None, true).unwrap();
        assert_eq!(handle.read(&mut rest), Err(FsError::PermDenied));
    }

    #[test]
    fn test_ctrl_kind_filename() {
        assert_eq!(CtrlKind::Procs.filename(), "cgroup.procs");
        assert_eq!(CtrlKind::CpuWeight.filename(), "cpu.weight");
        assert_eq!(CtrlKind::MemoryCurrent.filename(), "memory.current");
        assert_eq!(
            CtrlKind::MemorySwapCurrent.filename(),
            "memory.swap.current"
        );
        assert_eq!(
            CtrlKind::from_filename("memory.swap.current"),
            Some(CtrlKind::MemorySwapCurrent)
        );
        assert_eq!(
            CtrlKind::MemorySwapCurrent.required_controller(),
            Some(CgroupControllers::MEMORY)
        );
        assert_eq!(
            CtrlKind::MemorySwapCurrent.index(),
            CtrlKind::MemoryReclaim.index() + 1
        );
        // J.2 control files.
        assert_eq!(CtrlKind::FilesMax.filename(), "files.max");
        assert_eq!(CtrlKind::PortsMax.filename(), "ports.max");
        assert_eq!(CtrlKind::VfsDirCurrent.filename(), "vfs_dir.current");
        assert_eq!(CtrlKind::CpuStat.filename(), "cpu.stat");
    }

    #[test]
    fn test_ctrl_kind_readonly() {
        assert!(!CtrlKind::Procs.is_readonly());
        assert!(CtrlKind::Controllers.is_readonly());
        assert!(CtrlKind::MemoryCurrent.is_readonly());
        assert!(CtrlKind::MemorySwapCurrent.is_readonly());
        assert!(CtrlKind::PidsCurrent.is_readonly());
        assert!(CtrlKind::IoStat.is_readonly());
        assert!(CtrlKind::CpuStat.is_readonly());
        // J.2: *.max writable, *.current read-only.
        assert!(!CtrlKind::FilesMax.is_readonly());
        assert!(!CtrlKind::PortsMax.is_readonly());
        assert!(!CtrlKind::VfsDirMax.is_readonly());
        assert!(CtrlKind::FilesCurrent.is_readonly());
        assert!(CtrlKind::PortsCurrent.is_readonly());
        assert!(CtrlKind::VfsDirCurrent.is_readonly());
    }

    #[test]
    fn test_ctrl_kind_from_filename() {
        assert_eq!(
            CtrlKind::from_filename("cgroup.procs"),
            Some(CtrlKind::Procs)
        );
        assert_eq!(
            CtrlKind::from_filename("cpu.weight"),
            Some(CtrlKind::CpuWeight)
        );
        assert_eq!(CtrlKind::from_filename("invalid"), None);
        // J.2 round-trip.
        assert_eq!(
            CtrlKind::from_filename("files.current"),
            Some(CtrlKind::FilesCurrent)
        );
        assert_eq!(
            CtrlKind::from_filename("ports.max"),
            Some(CtrlKind::PortsMax)
        );
        assert_eq!(
            CtrlKind::from_filename("vfs_dir.max"),
            Some(CtrlKind::VfsDirMax)
        );
        assert_eq!(CtrlKind::from_filename("cpu.stat"), Some(CtrlKind::CpuStat));
    }

    #[test]
    fn test_ctrl_kind_required_controller() {
        assert_eq!(
            CtrlKind::CpuStat.required_controller(),
            Some(CgroupControllers::CPU)
        );
        assert_eq!(
            CtrlKind::FilesMax.required_controller(),
            Some(CgroupControllers::FILES)
        );
        assert_eq!(
            CtrlKind::PortsCurrent.required_controller(),
            Some(CgroupControllers::NET)
        );
        assert_eq!(
            CtrlKind::VfsDirMax.required_controller(),
            Some(CgroupControllers::MEMORY)
        );
    }

    #[test]
    fn test_ctrl_index_within_inode_stride() {
        // Append-only inode safety (mirrors the boot self-test guard).
        assert!((CtrlKind::all().len() as u64) < CGROUPFS_INO_STRIDE);
    }

    #[test]
    fn test_cpuset_parse_format_and_ctrl_metadata() {
        assert_eq!(parse_cpulist("").unwrap(), 0);
        assert_eq!(parse_cpulist("0").unwrap(), 0b1);
        assert_eq!(parse_cpulist("0-3").unwrap(), 0b1111);
        assert_eq!(
            parse_cpulist("0,2-3,5").unwrap(),
            (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5)
        );
        assert!(parse_cpulist("3-1").is_err());
        assert!(parse_cpulist("64").is_err());

        assert_eq!(format_cpulist(0).unwrap().as_str(), "\n");
        assert_eq!(format_cpulist(0b1).unwrap().as_str(), "0\n");
        assert_eq!(format_cpulist(0b1111).unwrap().as_str(), "0-3\n");
        assert_eq!(
            format_cpulist((1 << 0) | (1 << 2) | (1 << 3) | (1 << 5))
                .unwrap()
                .as_str(),
            "0,2-3,5\n"
        );

        assert_eq!(
            CtrlKind::from_filename("cpuset.cpus"),
            Some(CtrlKind::CpusetCpus)
        );
        assert_eq!(
            CtrlKind::from_filename("cpuset.cpus.effective"),
            Some(CtrlKind::CpusetCpusEffective)
        );
        assert!(!CtrlKind::CpusetCpus.is_readonly());
        assert!(CtrlKind::CpusetCpusEffective.is_readonly());
        assert!(!CtrlKind::CpusetMems.is_readonly());
        assert!(CtrlKind::CpusetMemsEffective.is_readonly());
    }

    #[test]
    fn test_memory_reclaim_parse_and_ctrl_metadata() {
        assert_eq!(
            CtrlKind::from_filename("memory.reclaim"),
            Some(CtrlKind::MemoryReclaim)
        );
        assert!(CtrlKind::MemoryReclaim.is_writeonly());
        assert!(!CtrlKind::MemoryReclaim.is_readonly());
        assert_eq!(
            CtrlKind::MemoryReclaim.required_controller(),
            Some(CgroupControllers::MEMORY)
        );
        assert_eq!(parse_memory_reclaim_bytes("0").unwrap(), 0);
        assert_eq!(parse_memory_reclaim_bytes("4096").unwrap(), 4096);
        assert_eq!(parse_memory_reclaim_bytes("64K").unwrap(), 64 * 1024);
        assert_eq!(parse_memory_reclaim_bytes("2M").unwrap(), 2 * 1024 * 1024);
        assert_eq!(
            parse_memory_reclaim_bytes("1G").unwrap(),
            1024 * 1024 * 1024
        );
        assert!(parse_memory_reclaim_bytes("").is_err());
        assert!(parse_memory_reclaim_bytes("-4096").is_err());
        assert!(parse_memory_reclaim_bytes("12X").is_err());
    }

    #[test]
    fn test_io_max_parse_accepts_max_and_rejects_conflicting_directions() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        // Linux cgroup v2 `<MAJ>:<MIN> rbps=.. wbps=.. riops=.. wiops=..` parsing:
        assert_eq!(
            parse_io_max_device_spec("8:16 rbps=4096 wbps=8192"),
            Ok(ParsedIoMaxDeviceSpec {
                dev: cgroup::IoDeviceKey::new(8, 16),
                rbps: Some(Some(4096)),
                wbps: Some(Some(8192)),
                riops: None,
                wiops: None,
            })
        );
        assert_eq!(
            parse_io_max_device_spec("8:16 rbps=max riops=10 wiops=20"),
            Ok(ParsedIoMaxDeviceSpec {
                dev: cgroup::IoDeviceKey::new(8, 16),
                rbps: Some(None),
                wbps: None,
                riops: Some(Some(10)),
                wiops: Some(Some(20)),
            })
        );
        // Missing MAJ:MIN, wildcard 0:0, zero rate, conflicting duplicate keys, default, empty:
        assert_eq!(parse_io_max_device_spec("rbps=4096"), Err(FsError::Invalid));
        assert_eq!(
            parse_io_max_device_spec("0:0 rbps=4096"),
            Err(FsError::Invalid)
        );
        assert_eq!(parse_io_max_device_spec("8:16 rbps=0"), Err(FsError::Range));
        assert_eq!(
            parse_io_max_device_spec("8:16 riops=0"),
            Err(FsError::Range)
        );
        assert_eq!(
            parse_io_max_device_spec("8:16 rbps=4096 rbps=8192"),
            Err(FsError::Invalid)
        );
        assert_eq!(parse_io_max_device_spec("default"), Err(FsError::Invalid));
        assert_eq!(parse_io_max_device_spec(""), Err(FsError::Invalid));
        assert_eq!(
            parse_io_max_device_spec("8:16 bogus=1"),
            Err(FsError::Invalid)
        );

        // Root cgroup hides `io.max` from lookup/readdir and rejects root updates (CFTYPE_NOT_ON_ROOT).
        let root_dir = CgroupDirInode {
            fs_id: 0,
            ino: cgroup_dir_ino(0),
            cgroup_id: 0,
            _heap_charge: None,
        };
        assert_eq!(
            root_dir.lookup_child(0, "io.max").err(),
            Some(FsError::NotFound)
        );
        let root_has_io_max = (0..CtrlKind::all().len()).any(|idx| {
            root_dir
                .available_ctrl_file_at(idx)
                .ok()
                .and_then(|(k, _)| k)
                == Some(CtrlKind::IoMax)
        });
        assert!(!root_has_io_max, "root cgroup readdir must omit io.max");
        assert_eq!(
            cgroup::root_cgroup().set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(4096),
                ..Default::default()
            }),
            Err(CgroupError::InvalidLimit)
        );

        // Real per-device partial updates, independent direction clearing, and Linux readback:
        let cg = cgroup::create_cgroup(0, CgroupControllers::IO).expect("create io cg");
        let io_max_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoMax.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoMax,
            _heap_charge: None,
        };
        let io_stat_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoStat.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoStat,
            _heap_charge: None,
        };
        assert_eq!(io_max_inode.control_text(&cg), "");
        cg.set_io_max_device_limit(
            cgroup::IoDeviceKey::new(8, 16),
            Some(Some(4096)),
            Some(Some(8192)),
            None,
            None,
        )
        .expect("set 8:16 rbps/wbps");
        assert_eq!(
            io_max_inode.control_text(&cg),
            "8:16 rbps=4096 wbps=8192 riops=max wiops=max\n"
        );
        // Clearing only wbps preserves rbps=4096:
        cg.set_io_max_device_limit(
            cgroup::IoDeviceKey::new(8, 16),
            None,
            Some(None),
            Some(Some(10)),
            None,
        )
        .expect("clear wbps, set riops");
        assert_eq!(
            io_max_inode.control_text(&cg),
            "8:16 rbps=4096 wbps=max riops=10 wiops=max\n"
        );
        // Clearing remaining limits removes the line completely:
        cg.set_io_max_device_limit(
            cgroup::IoDeviceKey::new(8, 16),
            Some(None),
            None,
            Some(None),
            None,
        )
        .expect("clear all");
        assert_eq!(io_max_inode.control_text(&cg), "");

        // Per-device io.stat formatting including discard counters:
        cgroup::record_io_discard(cg.id(), cgroup::IoDeviceKey::new(8, 16), 4096);
        assert_eq!(
            io_stat_inode.control_text(&cg),
            "8:16 rbytes=0 wbytes=0 rios=0 wios=0 dbytes=4096 dios=1\n"
        );

        // PSI trigger registration + poll arm verification:
        let io_psi_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoPressure.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoPressure,
            _heap_charge: None,
        };
        assert!(matches!(
            io_psi_inode.cgroup_psi_poll_arm(),
            Some(kernel_core::poll::PollArm::CgroupPsi {
                cgroup_id,
                resource: cgroup::PsiResource::Io,
                trigger_id: 0,
            }) if cgroup_id == cg.id()
        ));
        cg.set_limit(cgroup::CgroupLimits {
            io_max_bytes_per_sec: Some(10),
            ..Default::default()
        })
        .expect("set io limit for psi trigger");
        cg.register_psi_trigger(cgroup::PsiResource::Io, false, 1000, 1_000_000)
            .expect("register io PSI trigger");
        assert!(!cg.has_fired_psi_trigger(cgroup::PsiResource::Io));
        let now_ns = kernel_core::time::monotonic_ns().max(1);
        assert_eq!(
            cgroup::charge_io(cg.id(), 40, cgroup::IoDirection::Read, now_ns),
            cgroup::IoThrottleStatus::Allowed
        );
        let mut res = cgroup::AsyncIoReservation::new(20, cgroup::IoDirection::Read);
        assert!(matches!(
            res.try_advance_at(cg.id(), now_ns),
            cgroup::AsyncIoStep::Pending { .. }
        ));
        res.begin_stall_at(now_ns);
        res.end_stall_at(now_ns + 2_000_000);
        drop(res);
        assert!(cg.has_fired_psi_trigger(cgroup::PsiResource::Io));

        let cg_id = cg.id();
        drop(cg);
        let _ = cgroup::delete_cgroup(cg_id);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_max_full_width_snapshot_fits_and_reads_without_truncation() {
        use core::fmt::Write as _;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fixture = PidNsCgroupFixture::new();
        let cg = fixture.create_cgroup(0);
        cgroup::delegate_cgroup(cg.id(), Some(65534), true).unwrap();
        let pid = fixture.reserve_pids(1);
        let _caller = fixture.spawn_task(pid, None, Some(&cg));
        process::set_current_pid(Some(pid));
        let inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoMax.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoMax,
            _heap_charge: None,
        };

        // The controller accepts full-width IOPS even though the file parser
        // normalizes large IOPS to "max". Insert in reverse device order.
        let first_minor = u32::MAX - (cgroup::MAX_IO_DEVICE_LIMITS as u32 - 1);
        for minor in (first_minor..=u32::MAX).rev() {
            cg.set_io_max_device_limit(
                cgroup::IoDeviceKey::new(u32::MAX, minor),
                Some(Some(u64::MAX - 1)),
                Some(Some(u64::MAX - 2)),
                Some(Some(u64::MAX - 3)),
                Some(Some(u64::MAX - 4)),
            )
            .unwrap();
        }
        let mut expected = String::new();
        let bytes = cgroup::MAX_IO_DEVICE_LIMITS * IO_MAX_ROW_BYTES;
        expected.try_reserve_exact(bytes).unwrap();
        for minor in first_minor..=u32::MAX {
            writeln!(
                expected,
                "4294967295:{minor} rbps=18446744073709551614 wbps=18446744073709551613 \
                 riops=18446744073709551612 wiops=18446744073709551611"
            )
            .unwrap();
        }
        assert_eq!(expected.len(), bytes);
        let mut stack = [0u8; CONTROL_STACK_BYTES];
        assert_eq!(inode.format_control_stack(&cg, &mut stack), Some(bytes));
        assert_eq!(&stack[..bytes], expected.as_bytes());
        assert_eq!(inode.control_text(&cg), expected);

        // Cross row boundaries and leave a short final read.
        let mut chunk = [0u8; IO_MAX_ROW_BYTES - 1];
        let mut offset = 0;
        for want in expected.as_bytes().chunks(chunk.len()) {
            let n = inode.read_at(offset, &mut chunk).unwrap();
            assert_eq!(&chunk[..n], want);
            offset += n as u64;
        }
        assert_eq!(inode.read_at(offset, &mut chunk), Ok(0));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn test_cgroupfs_round2_io_max_validation_io_stat_overflow_and_per_open_psi() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fixture = PidNsCgroupFixture::new();
        let parent = fixture.create_cgroup(0);
        let cg = fixture.create_cgroup(parent.id());
        cgroup::delegate_cgroup(parent.id(), Some(65534), true).expect("delegate parent");
        let caller_pid = fixture.reserve_pids(1);
        let _caller_task = fixture.spawn_task(caller_pid, None, Some(&parent));
        process::set_current_pid(Some(caller_pid));

        // 1. [C-m5] Numeric u64::MAX for bps and >= u32::MAX for iops normalize to `None` (`max`).
        assert_eq!(
            parse_io_max_device_spec(&format!(
                "8:16 rbps={} wbps={} riops={} wiops={}",
                u64::MAX,
                u64::MAX,
                u32::MAX,
                u64::MAX
            )),
            Ok(ParsedIoMaxDeviceSpec {
                dev: cgroup::IoDeviceKey::new(8, 16),
                rbps: Some(None),
                wbps: Some(None),
                riops: Some(None),
                wiops: Some(None),
            })
        );

        let io_max_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoMax.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoMax,
            _heap_charge: None,
        };
        let io_stat_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoStat.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoStat,
            _heap_charge: None,
        };

        // 2. [C-m4] Legacy aggregate `0:0` limit must NOT be emitted in `io.max` readback.
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(4096),
            ..Default::default()
        })
        .expect("set aggregate limit");
        assert_eq!(
            io_max_inode.control_text(&cg),
            "",
            "io.max readback must omit legacy 0:0 aggregate limits"
        );

        // 3. [C-M6] Writing `io.max` for a nonexistent block device returns ENODEV (`NoSuchDevice`).
        assert_eq!(
            io_max_inode.write_content("250:99 rbps=4096"),
            Err(FsError::NoSuchDevice)
        );

        // 4. [C-m3 / C-m4 / C12-m2 / C12-m3] Empty cgroup emits empty `io.stat` (no fabricated
        //    0:0 row); 17 full-width `io.stat` rows (>2048 B stack buf) stream completely with
        //    exact counter fidelity across arbitrary chunk sizes without truncation.
        assert_eq!(
            io_stat_inode.control_text(&cg),
            "",
            "empty cgroup with zero recorded I/O must emit empty io.stat"
        );
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(u64::MAX),
            ..Default::default()
        })
        .expect("clear aggregate limit");
        let mut expected = String::new();
        let mut ov_rbytes = 0u64;
        let mut ov_wbytes = 0u64;
        let mut ov_rios = 0u64;
        let mut ov_wios = 0u64;
        let mut ov_dbytes = 0u64;
        let mut ov_dios = 0u64;
        for (idx, minor) in ((u32::MAX - 16)..=u32::MAX).enumerate() {
            let dev = cgroup::IoDeviceKey::new(u32::MAX, minor);
            let r_bytes = 1_000_000_000_000_000_000u64 + (idx as u64) * 17 + 1;
            let w_bytes = 2_000_000_000_000_000_000u64 + (idx as u64) * 31 + 2;
            let d_bytes = 3_000_000_000_000_000_000u64 + (idx as u64) * 43 + 3;
            let r_lease = cgroup::try_acquire_io_lease_nonblocking_for_device(
                cg.id(),
                dev,
                r_bytes,
                cgroup::IoDirection::Read,
            )
            .expect("unlimited read lease");
            r_lease.finish(r_bytes);
            let w_lease = cgroup::try_acquire_io_lease_nonblocking_for_device(
                cg.id(),
                dev,
                w_bytes,
                cgroup::IoDirection::Write,
            )
            .expect("unlimited write lease");
            w_lease.finish(w_bytes);
            cgroup::record_io_discard(cg.id(), dev, d_bytes);
            if idx < cgroup::MAX_IO_DEVICE_STATS {
                // lint-fallible: BOUNDED(test-only expected io.stat buffer)
                let _ = core::fmt::write(
                    &mut expected,
                    format_args!(
                        "{}:{} rbytes={} wbytes={} rios=1 wios=1 dbytes={} dios=1\n",
                        dev.major, dev.minor, r_bytes, w_bytes, d_bytes
                    ),
                );
            } else {
                ov_rbytes = ov_rbytes.saturating_add(r_bytes);
                ov_wbytes = ov_wbytes.saturating_add(w_bytes);
                ov_rios = ov_rios.saturating_add(1);
                ov_wios = ov_wios.saturating_add(1);
                ov_dbytes = ov_dbytes.saturating_add(d_bytes);
                ov_dios = ov_dios.saturating_add(1);
            }
        }
        // lint-fallible: BOUNDED(test-only expected io.stat overflow row)
        let _ = core::fmt::write(
            &mut expected,
            format_args!(
                "0:0 rbytes={} wbytes={} rios={} wios={} dbytes={} dios={}\n",
                ov_rbytes, ov_wbytes, ov_rios, ov_wios, ov_dbytes, ov_dios
            ),
        );
        assert!(
            expected.len() > 2048,
            "full-width io.stat must exceed 2048B (got {})",
            expected.len()
        );
        for chunk_size in [1usize, 17, 257, 4096] {
            let mut streamed = alloc::vec::Vec::new();
            let mut off = 0u64;
            // lint-fallible: BOUNDED(test-only chunk buffer <= 4096 B)
            let mut chunk = alloc::vec![0u8; chunk_size];
            loop {
                let n = io_stat_inode
                    .read_at(off, &mut chunk)
                    .expect("streamed io.stat read");
                if n == 0 {
                    break;
                }
                // lint-fallible: BOUNDED(test-only streamed io.stat output)
                streamed.extend_from_slice(&chunk[..n]);
                off = off.saturating_add(n as u64);
            }
            let stat_text = core::str::from_utf8(&streamed).expect("utf8 io.stat");
            assert_eq!(
                stat_text, expected,
                "streamed io.stat must match exact expected rows for chunk_size={chunk_size}"
            );
        }

        // 5. [A-M6 / A-m9 / B-M8 / C-M2 / C-M3 / C-M8 / C-m1 / C-m6] Per-open `CgroupPsiOpenInode`:
        //    - `FileHandle::try_poll_ready_fast` returns `None` for PSI FDs.
        //    - Stable nonzero `open_id` is assigned at `open()` BEFORE trigger registration
        //      and stays identical after registration (so early epoll watches stay valid).
        //    - Second ordinary `FileHandle::write()` (after offset advances) returns `EBUSY`.
        //    - Unprivileged non-2s-multiple window returns `FsError::Invalid`.
        //    - Dropping the open FD unregisters the trigger (12 sequential cycles succeed).
        let cgfs: Arc<dyn FileSystem> = CgroupFs::new();
        // lint-fallible: BOUNDED(test-only fixture)
        let ctrl_psi = Arc::new(CgroupCtrlInode {
            fs_id: cgfs.fs_id(),
            ino: cgroup_ctrl_ino(cg.id(), CtrlKind::IoPressure.index()),
            cgroup_id: cg.id(),
            kind: CtrlKind::IoPressure,
            _heap_charge: None,
        });
        assert_eq!(
            ctrl_psi.validate_psi_trigger_spec("some 1000 1000000", false),
            Err(FsError::Invalid),
            "unprivileged PSI trigger window must be a multiple of 2 seconds"
        );
        // [C12-m1] Direct raw control-inode writes validate syntax only and must
        // NEVER orphan triggers into the bounded 8-slot per-resource trigger table:
        // 10 raw writes followed by 8 simultaneous owned open FDs must all succeed.
        for _ in 0..10 {
            assert!(ctrl_psi.write_content("some 1000 2000000\n").is_ok());
        }
        {
            let mut owned_fds = alloc::vec::Vec::new();
            for _ in 0..8 {
                let fd = ctrl_psi
                    .clone()
                    .open(
                        OpenFlags::new(OpenFlags::O_RDWR),
                        PreparedFileHandle::try_new()
                            .expect("prep psi fd")
                            .bind_filesystem(Arc::clone(&cgfs)),
                    )
                    .expect("open io.pressure");
                let fh = fd
                    .as_any()
                    .downcast_ref::<crate::traits::FileHandle>()
                    .expect("psi FileHandle");
                assert!(
                    fh.write(b"some 1000 2000000\n").is_ok(),
                    "C12-m1: all 8 trigger table slots must remain free after 10 raw writes"
                );
                // lint-fallible: BOUNDED(test-only 8-element Vec)
                owned_fds.push(fd);
            }
        }
        for _ in 0..12 {
            let fd = ctrl_psi
                .clone()
                .open(
                    OpenFlags::new(OpenFlags::O_RDWR),
                    PreparedFileHandle::try_new()
                        .expect("prep psi fd")
                        .bind_filesystem(Arc::clone(&cgfs)),
                )
                .expect("open io.pressure");
            assert_eq!(
                fd.try_poll_ready_fast(kernel_core::poll::POLLPRI as u16),
                None,
                "try_poll_ready_fast must return None for PSI FDs"
            );
            let fh = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .expect("psi FileHandle");
            let pre_open_id = match fh.inode().cgroup_psi_poll_arm() {
                Some(kernel_core::poll::PollArm::CgroupPsi {
                    cgroup_id,
                    resource: cgroup::PsiResource::Io,
                    trigger_id,
                }) if cgroup_id == cg.id() && trigger_id != 0 => trigger_id,
                _ => {
                    panic!("expected stable nonzero open_id before registration")
                }
            };
            let spec_bad_win = b"some 1000 1000000";
            assert_eq!(
                fh.write(spec_bad_win),
                Err(FsError::Invalid),
                "unprivileged delegate PSI trigger must reject non-2s-multiple window"
            );
            let spec = b"some 1000 2000000";
            assert_eq!(fh.write(spec), Ok(spec.len()));
            // Second ordinary `FileHandle::write()` (offset > 0) MUST return EBUSY, NOT EINVAL!
            assert_eq!(
                fh.write(spec),
                Err(FsError::Busy),
                "second ordinary FileHandle::write() on same PSI FD must return EBUSY"
            );
            let post_open_id = match fh.inode().cgroup_psi_poll_arm() {
                Some(kernel_core::poll::PollArm::CgroupPsi {
                    cgroup_id,
                    resource: cgroup::PsiResource::Io,
                    trigger_id,
                }) if cgroup_id == cg.id() => trigger_id,
                _ => panic!("expected matching PollArm after registration"),
            };
            assert_eq!(
                pre_open_id, post_open_id,
                "PSI open_id must remain stable across trigger registration"
            );
            // Drop closes FD -> unregisters trigger slot!
            drop(fd);

            // [C8-m3] Root `cpu.pressure` emits Linux 6.1+ zero-valued compatibility `full` line
            // while still rejecting `full` trigger writes.
            let root_cpu = CgroupCtrlInode {
                fs_id: 0,
                ino: cgroup_ctrl_ino(0, CtrlKind::CpuPressure.index()),
                cgroup_id: 0,
                kind: CtrlKind::CpuPressure,
                _heap_charge: None,
            };
            let root_cpu_txt = root_cpu.control_text(&cgroup::root_cgroup());
            assert!(root_cpu_txt.contains("some avg10="));
            assert!(
                root_cpu_txt.contains("full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"),
                "root cpu.pressure must emit zero-valued Linux compatibility full line, got: {}",
                root_cpu_txt
            );
        }
    }

    #[test]
    fn test_cgroupfs_cpuset_enforces_parent_mask_and_cleans_up_on_delete() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let before = cgroup::active_cpuset_override_count();
        let cg = cgroup::create_cgroup(0, CgroupControllers::all()).expect("create cgroup");
        let cg_id = cg.id();
        let cpus_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg_id, CtrlKind::CpusetCpus.index()),
            cgroup_id: cg_id,
            kind: CtrlKind::CpusetCpus,
            _heap_charge: None,
        };
        let cpus_eff_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg_id, CtrlKind::CpusetCpusEffective.index()),
            cgroup_id: cg_id,
            kind: CtrlKind::CpusetCpusEffective,
            _heap_charge: None,
        };
        let mems_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg_id, CtrlKind::CpusetMems.index()),
            cgroup_id: cg_id,
            kind: CtrlKind::CpusetMems,
            _heap_charge: None,
        };
        let mems_eff_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(cg_id, CtrlKind::CpusetMemsEffective.index()),
            cgroup_id: cg_id,
            kind: CtrlKind::CpusetMemsEffective,
            _heap_charge: None,
        };

        // Updating cpuset.cpus on CgroupNode updates effective mask and cgroupfs formatting.
        cgroup::set_cpuset_cpus(cg_id, 1, online_cpu_mask()).expect("set cpuset.cpus=0");
        assert_eq!(cgroup::effective_cpuset_cpus(cg_id, online_cpu_mask()), 1);
        assert_eq!(cgroup::active_cpuset_override_count(), before + 1);
        assert_eq!(cpus_inode.control_text(&cg), "0\n");
        assert_eq!(cpus_eff_inode.control_text(&cg), "0\n");

        // Writing a CPU mask with no online CPU in common with parent must fail.
        assert_eq!(
            cgroup::set_cpuset_cpus(cg_id, 1u64 << 63, online_cpu_mask()),
            Err(CgroupError::InvalidLimit)
        );

        // cpuset.mems accepts node 0 and rejects offline node 1.
        cgroup::set_cpuset_mems(cg_id, 1).expect("set cpuset.mems=0");
        assert_eq!(mems_inode.control_text(&cg), "0\n");
        assert_eq!(mems_eff_inode.control_text(&cg), "0\n");
        assert_eq!(
            cgroup::set_cpuset_mems(cg_id, 0b10),
            Err(CgroupError::InvalidLimit)
        );

        // Syscall-style delete_cgroup cleans up override state with zero leakage (vfs-pseudofs-8).
        drop(cg);
        cgroup::delete_cgroup(cg_id).expect("delete cgroup");
        assert_eq!(cgroup::active_cpuset_override_count(), before);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn cgroup_procs_remote_exec_migration_settles_active_delta_and_separates_usage_debt() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut fx = PidNsCgroupFixture::new();
        let parent = fx.create_cgroup(0);
        cgroup::delegate_cgroup(parent.id(), Some(65534), true).expect("delegate parent");
        let src = fx.create_cgroup(parent.id());
        let dst = fx.create_cgroup(parent.id());
        // Set a 300 us quota (< 400 us historical usage-only debt): if usage-only
        // debt were wrongly billed against quota, `src` would immediately throttle!
        src.set_limit(CgroupLimits {
            cpu_max: Some((300, 100_000)),
            ..Default::default()
        })
        .expect("set finite source quota");

        let base = fx.reserve_pids(2);
        let caller = base;
        let worker = base + 1;
        fx.spawn_task(
            caller,
            Some((kernel_core::ROOT_PID_NAMESPACE.clone(), caller)),
            Some(&src),
        );
        let worker_arc = fx.spawn_task(
            worker,
            Some((kernel_core::ROOT_PID_NAMESPACE.clone(), worker)),
            Some(&src),
        );

        // Put `worker` in remote active execution on CPU 1 with BOTH historical
        // usage-only debt (400 us, including 160 us kernel) AND quota-bearing
        // debt (150 us, including 60 us kernel), plus a deterministic 50 us
        // active execution interval `[10_000_000, 10_050_000]`.
        {
            let mut pcb = worker_arc.lock();
            pcb.state = ProcessState::Running;
            pcb.last_cpu = 1;
            pcb.on_cpu
                .store(true, core::sync::atomic::Ordering::Release);
            pcb.cpu_quota_debt_cgid = src.id();
            {
                let ext = pcb.exec_ext_mut();
                ext.cpu_usage_debt_ns = 400_000;
                ext.cpu_usage_sys_debt_ns = 160_000;
                ext.cpu_quota_sys_debt_ns = 60_000;
            }
            pcb.cpu_quota_debt_ns = 150_000;
            pcb.eevdf.arm_exec(10_000_000);
        }

        process::set_current_pid(Some(caller));
        let dst_procs = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(dst.id(), CtrlKind::Procs.index()),
            cgroup_id: dst.id(),
            kind: CtrlKind::Procs,
            _heap_charge: None,
        };
        // Early rejection before PCB lock (non-existent PID): settlement and
        // flush clocks MUST NOT be sampled (C5-m4).
        let mut rejected_exec_samples = 0usize;
        let mut rejected_flush_samples = 0usize;
        assert!(dst_procs
            .write_content_with_clock(
                "9999999\n",
                || {
                    rejected_exec_samples += 1;
                    (10_050_000, 10_000_000)
                },
                || {
                    rejected_flush_samples += 1;
                    10_000_000
                },
            )
            .is_err());
        assert_eq!(rejected_exec_samples, 0);
        assert_eq!(rejected_flush_samples, 0);

        let pid_text = alloc::format!("{worker}\n");
        let mut exec_samples = 0usize;
        let mut flush_samples = 0usize;
        dst_procs
            .write_content_with_clock(
                &pid_text,
                || {
                    exec_samples += 1;
                    // Prove settlement clock is sampled STRICTLY INSIDE the
                    // target PCB lock boundary (C5-m4).
                    assert!(
                        worker_arc.try_lock().is_none(),
                        "settlement clock must be sampled while worker PCB lock is held"
                    );
                    (10_050_000, 10_000_000)
                },
                || {
                    flush_samples += 1;
                    10_000_000
                },
            )
            .expect("remote worker migration via cgroup.procs must succeed");
        assert_eq!(exec_samples, 1);
        assert_eq!(flush_samples, 1);

        // Exact accounting check (C-M6): 400 us usage-only + 150 us quota debt
        // + 50 us active execution == EXACTLY 600,000 ns (fails if remote active
        // settlement were removed!). Mode split preserves 220 us system + 380 us user.
        let src_stats = src.get_stats();
        assert_eq!(
            src_stats.cpu_time_ns, 600_000,
            "source cgroup must receive exact 400 us usage + 150 us quota + 50 us active delta"
        );
        assert_eq!(src_stats.cpu_system_ns, 220_000);
        assert_eq!(src_stats.cpu_user_ns, 380_000);
        assert_eq!(dst.get_stats().cpu_time_ns, 0);

        // Verify `cpu.stat` renders exact `usage_usec`, `user_usec`, and `system_usec` (B-M3-02).
        let src_stat_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(src.id(), CtrlKind::CpuStat.index()),
            cgroup_id: src.id(),
            kind: CtrlKind::CpuStat,
            _heap_charge: None,
        };
        let mut stat_buf = [0u8; 256];
        let stat_len = src_stat_inode
            .read_at(0, &mut stat_buf)
            .expect("read src cpu.stat");
        let stat_str = core::str::from_utf8(&stat_buf[..stat_len]).expect("utf8 cpu.stat");
        assert!(
            stat_str.contains("usage_usec 600\nuser_usec 380\nsystem_usec 220\n"),
            "cpu.stat must expose exact mode split, got:\n{stat_str}"
        );

        // Both PCB debt fields are cleared and membership moved to `dst`.
        {
            let pcb = worker_arc.lock();
            assert_eq!(pcb.cgroup_id, dst.id());
            assert_eq!(pcb.cpu_quota_debt_ns, 0);
            assert_eq!(pcb.exec_ext().cpu_quota_sys_debt_ns, 0);
            assert_eq!(pcb.exec_ext().cpu_usage_debt_ns, 0);
            assert_eq!(pcb.exec_ext().cpu_usage_sys_debt_ns, 0);
            assert_eq!(pcb.eevdf.exec_start_ns, 10_050_000);
        }
        // Historical 400 us usage-only debt must NOT have been charged against
        // source's 300 us finite quota window: only 150 us + 50 us = 200 us (< 300 us)
        // hit the finite quota, so `src` remains unthrottled (`cpu_nr_throttled == 0`).
        assert_eq!(
            src_stats.cpu_nr_throttled, 0,
            "400 us usage-only debt must never trip the 300 us finite quota"
        );
        // Confirming quota window holds exactly 200 us: charging 150 us more trips 300 us quota!
        assert!(matches!(
            cgroup::charge_cgroup_exec(src.id(), 150_000, 10_000_000),
            cgroup::CpuQuotaStatus::Throttled(_)
        ));
        assert_eq!(src.get_stats().cpu_nr_throttled, 1);

        // Migration failure rollback: target `pids.max = 0` rejects moving worker
        // into `blocked_dst`. Install a tight 20 us finite quota on `dst` so
        // settling `+30 us` active execution (`10_080_000`) trips `dst`'s quota
        // BEFORE `migrate_task` fails — verifying BOTH exact stats (`150,000 ns`)
        // AND failure-path remote throttle-expiry notification on CPU 1 (C9-m2)!
        dst.set_limit(CgroupLimits {
            cpu_max: Some((20, 100_000)),
            ..Default::default()
        })
        .expect("set 20us quota on dst for rollback throttle check");
        let blocked_dst = fx.create_cgroup(parent.id());
        blocked_dst
            .set_limit(CgroupLimits {
                pids_max: Some(0),
                ..Default::default()
            })
            .expect("set pids.max=0");
        {
            let mut pcb = worker_arc.lock();
            pcb.cpu_quota_debt_cgid = dst.id();
            {
                let ext = pcb.exec_ext_mut();
                ext.cpu_usage_debt_ns = 120_000;
                ext.cpu_usage_sys_debt_ns = 50_000;
            }
        }
        // Clear both CPU 0 and CPU 1 throttle trackers before testing the
        // rollback notification and verify CPU 1 starts strictly empty (C10-M1).
        cgroup::reset_throttle_tracker_on_cpu_for_test(0);
        cgroup::reset_throttle_tracker_on_cpu_for_test(1);
        assert!(
            cgroup::earliest_throttle_expiry_ns(1).is_none(),
            "remote CPU 1 throttle tracker must start empty before rollback check (C10-M1)"
        );
        let blocked_procs = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(blocked_dst.id(), CtrlKind::Procs.index()),
            cgroup_id: blocked_dst.id(),
            kind: CtrlKind::Procs,
            _heap_charge: None,
        };
        assert_eq!(
            blocked_procs.write_content_with_clock(
                &pid_text,
                || (10_080_000, 10_000_000),
                || 10_000_000,
            ),
            Err(FsError::NoSpace)
        );
        assert_eq!(worker_arc.lock().cgroup_id, dst.id());
        assert_eq!(dst.get_stats().cpu_time_ns, 150_000);
        assert_eq!(dst.get_stats().cpu_system_ns, 50_000);
        assert_eq!(dst.get_stats().cpu_user_ns, 100_000);
        assert_eq!(
            dst.get_stats().cpu_nr_throttled,
            1,
            "failed migration must still commit source quota throttle (C9-m2)"
        );
        assert!(
            cgroup::earliest_throttle_expiry_ns(1).is_some(),
            "failed remote migration must propagate source throttle expiry to remote owner CPU 1 (A8-MAJOR-05 / C9-m2)"
        );
        assert_eq!(blocked_dst.get_stats().cpu_time_ns, 0);
        // Restore dst to unlimited so teardown leaves host clean.
        dst.set_limit(CgroupLimits {
            cpu_max: Some((u64::MAX, 100_000)),
            ..Default::default()
        })
        .expect("restore dst unlimited");

        // M4-01: Sub-microsecond system growth MUST NEVER decrease exported `user_usec`!
        let mono_cg = fx.create_cgroup(parent.id());
        let mono_stat_inode = CgroupCtrlInode {
            fs_id: 0,
            ino: cgroup_ctrl_ino(mono_cg.id(), CtrlKind::CpuStat.index()),
            cgroup_id: mono_cg.id(),
            kind: CtrlKind::CpuStat,
            _heap_charge: None,
        };
        assert!(cgroup::try_charge_cgroup_usage_only_split(
            mono_cg.id(),
            1_100,
            200
        )); // user = 900 ns (0 us), sys = 200 ns (0 us), total = 1100 ns (1 us)
        let mut sbuf = [0u8; 256];
        let slen1 = mono_stat_inode.read_at(0, &mut sbuf).expect("cpu.stat 1");
        let s1 = core::str::from_utf8(&sbuf[..slen1]).expect("utf8 1");
        assert!(
            s1.contains("usage_usec 1\nuser_usec 0\nsystem_usec 0\n"),
            "got:\n{s1}"
        );
        assert!(cgroup::try_charge_cgroup_usage_only_split(
            mono_cg.id(),
            800,
            800
        )); // user = 900 ns (0 us), sys = 1000 ns (1 us), total = 1900 ns (1 us)
        let slen2 = mono_stat_inode.read_at(0, &mut sbuf).expect("cpu.stat 2");
        let s2 = core::str::from_utf8(&sbuf[..slen2]).expect("utf8 2");
        assert!(
            s2.contains("usage_usec 1\nuser_usec 0\nsystem_usec 1\n"),
            "got:\n{s2}"
        );
    }
}
