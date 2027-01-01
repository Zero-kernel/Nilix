//! FAT32 (`vfat`) read-write filesystem over [`block::BlockDevice`].
//!
//! Supports standard FAT32 volumes (UEFI ESPs, removable media, and loop-backed
//! disk images) with:
//! - Validated BPB and FSInfo parsing with exclusive [`BlockMountLease`] protection.
//! - Read/write 28-bit FAT table management with mirror synchronization across
//!   all FAT copies and cycle-guarded cluster-chain traversal.
//! - 8.3 short-name and VFAT Long File Name (UCS-2 / UTF-16LE) directory entries,
//!   case-insensitive lookup, and collision-safe short-name generation.
//! - Regular file I/O (`read_at`, `write_at`, `append_write`, `truncate`, `setattr`),
//!   directories (`mkdir`, `rmdir`, `readdir`), `unlink` (with deferred cluster
//!   reclaim for open-unlinked files), and atomic same-/cross-directory `rename`.

use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use block::{BlockDevice, BlockError, DurabilityGuarantee};
use kernel_core::process::FileDescriptor;
use mm::fallible_map::FallibleOrderedMap;
use spin::{Mutex, RwLock};

use crate::ext2::BlockMountLease;
use crate::topology::MutationContext;
use crate::traits::{DirectoryParent, FileSystem, Inode, PreparedFileHandle};
use crate::types::{
    try_dirent_name, DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat,
    TimeSpec,
};

/// Linux `MSDOS_SUPER_MAGIC` (`statfs(2)`).
pub const MSDOS_SUPER_MAGIC: i64 = 0x4d44;

const ROOT_INO: u64 = 1;
const DIR_ENTRY_SIZE: usize = 32;
const MAX_LFN_CHARS: usize = 255;
const MAX_LFN_ENTRIES: usize = 20;
const MAX_CLUSTER_SIZE: usize = 65536;

const FAT32_MASK: u32 = 0x0FFF_FFFF;
const FAT32_FREE: u32 = 0x0000_0000;
const FAT32_BAD: u32 = 0x0FFF_FFF7;
const FAT32_EOC_MIN: u32 = 0x0FFF_FFF8;
const FAT32_EOC_WRITE: u32 = 0x0FFF_FFFF;

const ATTR_READ_ONLY: u8 = 0x01;
const ATTR_HIDDEN: u8 = 0x02;
const ATTR_SYSTEM: u8 = 0x04;
const ATTR_VOLUME_ID: u8 = 0x08;
const ATTR_DIRECTORY: u8 = 0x10;
const ATTR_ARCHIVE: u8 = 0x20;
const ATTR_LFN: u8 = ATTR_READ_ONLY | ATTR_HIDDEN | ATTR_SYSTEM | ATTR_VOLUME_ID;

const NT_RES_LOWER_BASE: u8 = 0x08;
const NT_RES_LOWER_EXT: u8 = 0x10;

const FSINFO_LEAD_SIG: u32 = 0x4161_5252;
const FSINFO_STRUCT_SIG: u32 = 0x6141_7272;
const FSINFO_TRAIL_SIG: u32 = 0xAA55_0000;
const FSINFO_UNKNOWN: u32 = 0xFFFF_FFFF;

/// Mount options for `vfat` / `fat32`.
#[derive(Debug, Clone, Copy)]
pub struct Fat32MountOptions {
    pub uid: u32,
    pub gid: u32,
    pub fmask: u16,
    pub dmask: u16,
    pub readonly: bool,
}

impl Default for Fat32MountOptions {
    fn default() -> Self {
        Self {
            uid: 0,
            gid: 0,
            fmask: 0o022,
            dmask: 0o022,
            readonly: false,
        }
    }
}

/// Validated FAT32 volume geometry parsed from the Boot Parameter Block (BPB).
#[derive(Debug, Clone, Copy)]
struct Fat32Geometry {
    dev_sector_size: u64,
    bytes_per_sector: u32,
    sectors_per_cluster: u32,
    cluster_size: usize,
    reserved_sectors: u32,
    num_fats: u32,
    fat_size_sectors: u32,
    total_sectors: u32,
    first_data_sector: u64,
    data_clusters: u32,
    root_cluster: u32,
    fs_info_sector: Option<u32>,
    volume_bytes: u64,
}

impl Fat32Geometry {
    #[inline]
    fn max_cluster(&self) -> u32 {
        // Guaranteed not to overflow because `data_clusters <= 0x0FFF_FFF5`.
        self.data_clusters + 2
    }

    #[inline]
    fn is_valid_cluster(&self, cluster: u32) -> bool {
        cluster >= 2 && cluster < self.max_cluster()
    }

    #[inline]
    fn cluster_byte_offset(&self, cluster: u32) -> Result<u64, FsError> {
        if !self.is_valid_cluster(cluster) {
            return Err(FsError::Io);
        }
        let cluster_rel = u64::from(cluster - 2);
        let sector = self
            .first_data_sector
            .checked_add(
                cluster_rel
                    .checked_mul(u64::from(self.sectors_per_cluster))
                    .ok_or(FsError::Io)?,
            )
            .ok_or(FsError::Io)?;
        sector
            .checked_mul(u64::from(self.bytes_per_sector))
            .ok_or(FsError::Io)
    }

    #[inline]
    fn fat_entry_offset(&self, fat_idx: u32, cluster: u32) -> Result<u64, FsError> {
        if !self.is_valid_cluster(cluster) || fat_idx >= self.num_fats {
            return Err(FsError::Io);
        }
        let fat_start_sector = u64::from(self.reserved_sectors)
            .checked_add(
                u64::from(fat_idx)
                    .checked_mul(u64::from(self.fat_size_sectors))
                    .ok_or(FsError::Io)?,
            )
            .ok_or(FsError::Io)?;
        let fat_start_byte = fat_start_sector
            .checked_mul(u64::from(self.bytes_per_sector))
            .ok_or(FsError::Io)?;
        fat_start_byte
            .checked_add(u64::from(cluster) * 4)
            .ok_or(FsError::Io)
    }
}

/// Location of a directory entry on disk (parent directory's first cluster and
/// 32-byte slot indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DirEntryLoc {
    parent_cluster: u32,
    short_slot: usize,
}

/// Number of FAT table sectors cached per FAT32 mount (16 KiB..128 KiB max).
const FAT_CACHE_SLOTS: usize = 32;
/// Maximum bytes merged into a single contiguous cluster data I/O request.
const MAX_CLUSTER_IO_BATCH: usize = 256 * 1024;

struct FatCacheSlot {
    fat_sector: u64,
    last_use: u64,
    data: mm::AdmittedVec<u8>,
}

/// Bounded per-mount LRU cache of FAT0 sectors (write-through on FAT updates).
/// Strictly a leaf lock — never held across block-device I/O.
struct FatSectorCache {
    clock: u64,
    /// Monotonic write epoch incremented BEFORE and AFTER every FAT0 write so
    /// an out-of-lock miss-read that raced with a FAT mutation can never refill
    /// a stale sector snapshot into the cache.
    write_epoch: u64,
    slots: [Option<FatCacheSlot>; FAT_CACHE_SLOTS],
}

impl FatSectorCache {
    const fn new() -> Self {
        Self {
            clock: 0,
            write_epoch: 0,
            slots: [const { None }; FAT_CACHE_SLOTS],
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    #[inline]
    fn bump_write_epoch(&mut self) {
        self.write_epoch = self.write_epoch.wrapping_add(1);
    }

    fn lookup_entry(&mut self, fat_sector: u64, off_in_sec: usize) -> Result<u32, u64> {
        let tick = self.next_tick();
        for slot in self.slots.iter_mut().flatten() {
            if slot.fat_sector == fat_sector && off_in_sec + 4 <= slot.data.len() {
                slot.last_use = tick;
                return Ok(read_u32_le(&slot.data, off_in_sec));
            }
        }
        Err(self.write_epoch)
    }

    fn copy_sector(&mut self, fat_sector: u64, out: &mut [u8]) -> Result<(), u64> {
        let tick = self.next_tick();
        for slot in self.slots.iter_mut().flatten() {
            if slot.fat_sector == fat_sector && slot.data.len() == out.len() {
                slot.last_use = tick;
                out.copy_from_slice(&slot.data);
                return Ok(());
            }
        }
        Err(self.write_epoch)
    }

    fn update_entry_and_bump_epoch(&mut self, fat_sector: u64, off_in_sec: usize, raw_val: u32) {
        self.bump_write_epoch();
        let tick = self.next_tick();
        for slot in self.slots.iter_mut().flatten() {
            if slot.fat_sector == fat_sector && off_in_sec + 4 <= slot.data.len() {
                slot.last_use = tick;
                write_u32_le(&mut slot.data, off_in_sec, raw_val);
                return;
            }
        }
    }

    fn invalidate_sector(&mut self, fat_sector: u64) {
        self.bump_write_epoch();
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|e| e.fat_sector == fat_sector) {
                *slot = None;
                return;
            }
        }
    }

    #[cfg(test)]
    fn invalidate_all(&mut self) {
        self.bump_write_epoch();
        for slot in self.slots.iter_mut() {
            *slot = None;
        }
    }

    fn cache_sector_if_epoch(&mut self, fat_sector: u64, sector_data: &[u8], expected_epoch: u64) {
        if self.write_epoch != expected_epoch {
            return;
        }
        let tick = self.next_tick();
        let mut free_idx = None;
        let mut lru_idx = 0usize;
        let mut lru_tick = u64::MAX;

        for (i, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Some(entry) => {
                    if entry.fat_sector == fat_sector {
                        if entry.data.len() == sector_data.len() {
                            entry.data.copy_from_slice(sector_data);
                            entry.last_use = tick;
                        }
                        return;
                    }
                    if entry.last_use < lru_tick {
                        lru_tick = entry.last_use;
                        lru_idx = i;
                    }
                }
                None => {
                    if free_idx.is_none() {
                        free_idx = Some(i);
                    }
                }
            }
        }

        if let Some(idx) = free_idx {
            if let Ok(mut buf) = alloc_zero_vec(sector_data.len()) {
                buf.copy_from_slice(sector_data);
                self.slots[idx] = Some(FatCacheSlot {
                    fat_sector,
                    last_use: tick,
                    data: buf,
                });
            }
        } else if let Some(victim) = self.slots[lru_idx].as_mut() {
            if victim.data.len() == sector_data.len() {
                victim.fat_sector = fat_sector;
                victim.last_use = tick;
                victim.data.copy_from_slice(sector_data);
            } else if let Ok(mut buf) = alloc_zero_vec(sector_data.len()) {
                buf.copy_from_slice(sector_data);
                victim.fat_sector = fat_sector;
                victim.last_use = tick;
                victim.data = buf;
            }
        }
    }

    /// Strict zero-allocation cache update for scratch-backed FAT rollback
    /// reads: only refreshes a matching slot or reuses an already-allocated
    /// LRU slot of matching length, never calling `alloc_zero_vec()`.
    fn cache_sector_if_epoch_noalloc(
        &mut self,
        fat_sector: u64,
        sector_data: &[u8],
        expected_epoch: u64,
    ) {
        if self.write_epoch != expected_epoch {
            return;
        }
        let tick = self.next_tick();
        let mut lru_idx: Option<usize> = None;
        let mut lru_tick = u64::MAX;

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot.as_mut() {
                if entry.fat_sector == fat_sector {
                    if entry.data.len() == sector_data.len() {
                        entry.data.copy_from_slice(sector_data);
                        entry.last_use = tick;
                    }
                    return;
                }
                if entry.data.len() == sector_data.len() && entry.last_use < lru_tick {
                    lru_tick = entry.last_use;
                    lru_idx = Some(i);
                }
            }
        }

        if let Some(idx) = lru_idx {
            if let Some(victim) = self.slots[idx].as_mut() {
                victim.fat_sector = fat_sector;
                victim.last_use = tick;
                victim.data.copy_from_slice(sector_data);
            }
        }
    }
}

/// Persistent per-inode FAT chain cursor carrying Brent cycle-detection state
/// so sequential single-cluster reads stay O(1) while still detecting cyclic
/// chains (e.g. `A -> B -> A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClusterCursor {
    idx: usize,
    cluster: u32,
    /// Floyd's hare pointer (at logical index `2 * idx` while `!hare_eoc`).
    /// Guarantees any rho-shaped cycle `mu + lambda` meets `cluster == hare`
    /// at step `k <= mu + lambda - 1`, strictly before any duplicate cluster
    /// can ever be returned.
    hare: u32,
    hare_eoc: bool,
}

/// Live in-memory metadata for an active or cached FAT32 inode.
#[derive(Clone)]
struct Fat32InodeMeta {
    ino: u64,
    is_root: bool,
    is_dir: bool,
    attr: u8,
    first_cluster: u32,
    size: u32,
    parent_cluster: u32,
    first_slot: usize,
    short_slot: usize,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
    unlinked: bool,
    /// Preserved last display name for an unlinked directory so `/proc/<pid>/cwd`
    /// renders `<parent>/<name> (deleted)` instead of dropping the final component.
    /// Stored behind `Arc<String>` so `Fat32InodeMeta::clone()` never allocates.
    deleted_name: Option<Arc<String>>,
    /// Preserved parent directory inode for an unlinked directory so ancestry
    /// reconstruction remains stable even if the parent is subsequently removed
    /// and its clusters are reused. Always dropped outside `Fat32Fs::state` and
    /// unwound iteratively in `Fat32Inode::drop`.
    deleted_parent: Option<Arc<Fat32Inode>>,
    /// Last resolved cluster + Floyd cycle-detection state for O(1) sequential access.
    cluster_cursor: Option<ClusterCursor>,
    /// Cached `(tail_cluster_index, tail_disk_cluster)` for extends and block counts.
    /// Invalidate before a change can leave the length uncertain.
    tail_cluster: Option<(usize, u32)>,
    /// Cached disk cluster containing `short_slot` in `parent_cluster`.
    parent_slot_cluster: Option<u32>,
}

/// Persistent parent/slot metadata for every visited non-root directory,
/// keyed by its `first_cluster`, so `..` and `directory_parent` remain accurate
/// at arbitrary depth even after intermediate `Arc<Fat32Inode>` handles drop.
#[derive(Debug, Clone)]
struct DirParentInfo {
    parent_cluster: u32,
    first_slot: usize,
    short_slot: usize,
    ino: u64,
    attr: u8,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
}

struct Fat32State {
    free_clusters: Option<u32>,
    next_free_hint: u32,
    fsinfo_dirty: bool,
    inodes: FallibleOrderedMap<u64, Weak<Fat32Inode>>,
    metas: FallibleOrderedMap<u64, Fat32InodeMeta>,
    loc_to_ino: FallibleOrderedMap<DirEntryLoc, u64>,
    /// 1:1 reverse index of `loc_to_ino` so `allocate_noncolliding_ino_locked`
    /// never hands out an inode number still reserved by a retired renamed or
    /// dynamic-ino entry in `loc_to_ino`.
    ino_to_loc: FallibleOrderedMap<u64, DirEntryLoc>,
    dir_info: FallibleOrderedMap<u32, DirParentInfo>,
    /// Bounded 1-directory `readdir` snapshot `(dir_cluster, entries)` sorted by
    /// `short_slot`, invalidated on every directory mutation (`insert_dir_slots`
    /// and `mark_slots_deleted`) so sequential `readdir` is O(N) instead of O(N^2).
    dir_cache: Option<(u32, Vec<ParsedDirEntry>)>,
}

impl Fat32State {
    // Reserve the entire publication before creating a new inode. The
    // exclusive state guard prevents a concurrent insert using this space.
    fn reserve_inode(
        &mut self,
        ino: u64,
        loc: &DirEntryLoc,
        cluster: Option<u32>,
    ) -> Result<(), FsError> {
        if !self.metas.contains_key(&ino) {
            self.metas.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if !self.loc_to_ino.contains_key(loc) {
            self.loc_to_ino.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if !self.ino_to_loc.contains_key(&ino) {
            self.ino_to_loc.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if !self.inodes.contains_key(&ino) {
            self.inodes.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if cluster.is_some_and(|c| !self.dir_info.contains_key(&c)) {
            self.dir_info.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        Ok(())
    }

    fn bind_loc_ino(&mut self, loc: DirEntryLoc, ino: u64) -> Result<(), FsError> {
        if !self.loc_to_ino.contains_key(&loc) {
            self.loc_to_ino.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if !self.ino_to_loc.contains_key(&ino) {
            self.ino_to_loc.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if let Some(&prev_ino) = self.loc_to_ino.get(&loc) {
            if prev_ino != ino && self.ino_to_loc.get(&prev_ino) == Some(&loc) {
                self.ino_to_loc.remove(&prev_ino);
            }
        }
        if let Some(&prev_loc) = self.ino_to_loc.get(&ino) {
            if prev_loc != loc && self.loc_to_ino.get(&prev_loc) == Some(&ino) {
                self.loc_to_ino.remove(&prev_loc);
            }
        }
        self.loc_to_ino
            .try_insert(loc, ino)
            .map_err(|_| FsError::NoMem)?;
        self.ino_to_loc
            .try_insert(ino, loc)
            .map_err(|_| FsError::NoMem)?;
        Ok(())
    }

    fn unbind_loc(&mut self, loc: &DirEntryLoc) -> Option<u64> {
        let ino = self.loc_to_ino.remove(loc)?;
        if self.ino_to_loc.get(&ino) == Some(loc) {
            self.ino_to_loc.remove(&ino);
        }
        Some(ino)
    }

    fn ino_is_reserved(&self, ino: u64) -> bool {
        self.metas.contains_key(&ino)
            || self.inodes.contains_key(&ino)
            || self.ino_to_loc.contains_key(&ino)
    }
}

/// Pre-admitted mount-time scratch buffers guarded by `Fat32Fs::rmw_lock`.
///
/// Retaining both a physical-sector scratch buffer (`dev_sec`) and a logical
/// FAT-sector scratch buffer (`fat_sec`) guarantees that FAT entry updates and
/// detached-chain rollback (`free_chain_slice`) perform zero fresh
/// `HeapClass::FilesystemIo` heap admission even on a cold FAT cache miss or
/// when `bytes_per_sector < dev_sector_size`.
struct Fat32RmwScratch {
    dev_sec: mm::AdmittedVec<u8>,
    fat_sec: mm::AdmittedVec<u8>,
}

/// Mounted FAT32 (`vfat`) filesystem instance.
pub struct Fat32Fs {
    fs_id: u64,
    dev: Arc<dyn BlockDevice>,
    geom: Fat32Geometry,
    opts: Fat32MountOptions,
    state: Mutex<Fat32State>,
    /// Serializes leading/trailing sub-sector read-modify-write operations and
    /// allocation-free FAT entry updates/rollbacks across concurrent inodes.
    /// Ordered strictly inside `io_lock` and `state`, and strictly outside
    /// `fat_cache`.
    rmw_lock: Mutex<Fat32RmwScratch>,
    fat_cache: Mutex<FatSectorCache>,
    #[cfg(test)]
    fat_entry_lookups: core::sync::atomic::AtomicUsize,
    self_ref: Mutex<Option<Weak<Fat32Fs>>>,
    root_inode: Mutex<Option<Arc<Fat32Inode>>>,
    next_dynamic_ino: AtomicU64,
    /// Set irreversibly when an unverified or partially persisted on-disk
    /// mutation leaves slot/cluster ownership indeterminate, or when preceding
    /// LFN cleanup fails after a confirmed short-slot deletion. Rejects all
    /// subsequent mutations, metadata writebacks, slot reuses, and cluster
    /// allocations fail-closed with `FsError::Io`.
    io_faulted: AtomicBool,
    /// Set irreversibly ONLY when on-disk ownership is genuinely indeterminate
    /// (`SlotDeleteOutcome::Unknown`, unrestorable `..`/rollback failure, or
    /// corrupt FAT links). When `io_faulted` is set solely for an LFN-only
    /// cleanup error (`indeterminate_disk_fault == false`), confirmed detached
    /// unlinked inodes may still safely reclaim their cluster chains on final
    /// drop while all other mutations remain frozen fail-closed.
    indeterminate_disk_fault: AtomicBool,
    /// Set when a confirmed-detach reclamation failed before submitting any
    /// destructive FAT0 write (so FAT0 remains known-intact rather than
    /// indeterminate, yet detached clusters remain unreclaimed on disk).
    /// Prevents `sync()` / `shutdown_sync()` from reporting clean durability
    /// while preserving known-intact reclamation for other detached inodes.
    pending_reclaim_err: AtomicBool,
    _mount_lease: BlockMountLease,
}

/// An open or referenced FAT32 file or directory inode.
pub struct Fat32Inode {
    // Arc::try_new drops its argument on allocation failure. The destructor
    // must not enter the filesystem until publication has succeeded.
    published: AtomicBool,
    fs: Weak<Fat32Fs>,
    fs_id: u64,
    ino: u64,
    is_dir: bool,
    /// Per-inode data I/O lock (ordered strictly outside `Fat32Fs::state`) so
    /// file data reads, writes, and zero-fills run without holding `fs.state`.
    io_lock: RwLock<()>,
}

#[derive(Debug, Clone)]
struct ParsedDirEntry {
    name: String,
    short_name: [u8; 11],
    attr: u8,
    first_cluster: u32,
    size: u32,
    first_slot: usize,
    short_slot: usize,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
}

impl ParsedDirEntry {
    fn matches_name(&self, name: &str) -> bool {
        fat_name_eq(&self.name, name)
            || (self.first_slot != self.short_slot && short_name_eq(&self.short_name, name))
    }

    /// Both spellings reserve the same case-insensitive namespace. A mixed-case
    /// LFN can itself look like a generated 8.3 alias.
    fn reserves_short_name(&self, short: &[u8; 11]) -> bool {
        self.short_name.eq_ignore_ascii_case(short)
            || (self.first_slot != self.short_slot && short_name_eq(short, &self.name))
    }
}

#[inline]
fn map_block_error(err: BlockError) -> FsError {
    match err {
        BlockError::ReadOnly => FsError::ReadOnly,
        BlockError::NoMem => FsError::NoMem,
        BlockError::Invalid | BlockError::TooLarge => FsError::Invalid,
        BlockError::NotSupported => FsError::NotSupported,
        BlockError::PermissionDenied => FsError::PermDenied,
        BlockError::Busy | BlockError::Suspended => FsError::Busy,
        BlockError::NotFound => FsError::NotFound,
        BlockError::Io | BlockError::Offline | BlockError::MediaError => FsError::Io,
    }
}

#[inline]
fn make_slot_ino(parent_cluster: u32, short_slot: usize) -> u64 {
    // Root is always 1. Non-root directories have `parent_cluster >= 2`, so
    // `(parent_cluster << 20)` is always >= 2 MiB, never colliding with ROOT_INO.
    // If a directory ever exceeds 2^20 entries, fall back to mixing the high bits.
    let slot_lo = (short_slot as u64) & 0xF_FFFF;
    let slot_hi = (short_slot as u64) >> 20;
    ((u64::from(parent_cluster) ^ (slot_hi.wrapping_mul(0x9E37))) << 20) | (slot_lo + 2)
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[cfg(test)]
static FAT32_ALLOC_ZERO_VEC_CALLS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

fn alloc_zero_vec(len: usize) -> Result<mm::AdmittedVec<u8>, FsError> {
    #[cfg(test)]
    {
        // lint-fetch-add: allow (test-only allocation-attempt counter)
        FAT32_ALLOC_ZERO_VEC_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    mm::AdmittedVec::try_zeroed(mm::HeapClass::FilesystemIo, len).map_err(|_| FsError::NoMem)
}

fn try_clone_str(s: &str) -> Result<String, FsError> {
    let mut out = String::new();
    out.try_reserve_exact(s.len()).map_err(|_| FsError::NoMem)?;
    out.push_str(s);
    Ok(out)
}

fn read_raw_bytes(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    out: &mut [u8],
) -> Result<(), FsError> {
    read_raw_bytes_with_scratch(dev, dev_sector_size, volume_bytes, byte_off, out, None)
}

fn read_raw_bytes_with_scratch(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    out: &mut [u8],
    mut dev_scratch: Option<&mut [u8]>,
) -> Result<(), FsError> {
    if out.is_empty() {
        return Ok(());
    }
    let end = byte_off.checked_add(out.len() as u64).ok_or(FsError::Io)?;
    if end > volume_bytes {
        return Err(FsError::Io);
    }

    let sec_sz = dev_sector_size as usize;
    let max_bytes = (dev.max_sectors_per_bio() as usize)
        .saturating_mul(sec_sz)
        .max(sec_sz);
    let mut cur_off = byte_off;
    let mut written = 0usize;

    let mut owned_scratch: Option<mm::AdmittedVec<u8>> = None;

    // 1. Unaligned leading partial sector (at most one sector read).
    let lead_in_sec = (cur_off % dev_sector_size) as usize;
    if lead_in_sec != 0 {
        let sector = cur_off / dev_sector_size;
        let take = (out.len() - written).min(sec_sz - lead_in_sec);
        let buf: &mut [u8] = if let Some(ref mut s) = dev_scratch {
            &mut s[..sec_sz]
        } else {
            owned_scratch
                .get_or_insert(alloc_zero_vec(sec_sz)?)
                .as_mut_slice()
        };
        let n = dev.read_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
        out[written..written + take].copy_from_slice(&buf[lead_in_sec..lead_in_sec + take]);
        cur_off += take as u64;
        written += take;
    }

    // 2. Sector-aligned middle span: issue batched multi-sector reads directly
    //    into `out` without extra scratch copies or 1-sector-at-a-time loops.
    while out.len() - written >= sec_sz {
        let aligned = ((out.len() - written) / sec_sz) * sec_sz;
        let chunk = aligned.min(max_bytes);
        let chunk = (chunk / sec_sz) * sec_sz;
        let sector = cur_off / dev_sector_size;
        let n = dev
            .read_sync(sector, &mut out[written..written + chunk])
            .map_err(map_block_error)?;
        if n < chunk {
            return Err(FsError::Io);
        }
        cur_off += chunk as u64;
        written += chunk;
    }

    // 3. Trailing partial sector (at most one sector read).
    if written < out.len() {
        let sector = cur_off / dev_sector_size;
        let take = out.len() - written;
        let buf: &mut [u8] = if let Some(ref mut s) = dev_scratch {
            &mut s[..sec_sz]
        } else {
            if owned_scratch.is_none() {
                owned_scratch = Some(alloc_zero_vec(sec_sz)?);
            }
            owned_scratch
                .as_mut()
                .expect("scratch allocated")
                .as_mut_slice()
        };
        let n = dev.read_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
        out[written..written + take].copy_from_slice(&buf[..take]);
    }
    Ok(())
}

fn write_raw_bytes(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    data: &[u8],
    rmw_lock: Option<&Mutex<Fat32RmwScratch>>,
) -> Result<(), FsError> {
    write_raw_bytes_inner(
        dev,
        dev_sector_size,
        volume_bytes,
        byte_off,
        data,
        rmw_lock,
        None,
        None,
    )
}

fn write_raw_bytes_with_scratch(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    data: &[u8],
    dev_scratch: &mut [u8],
) -> Result<(), FsError> {
    write_raw_bytes_inner(
        dev,
        dev_sector_size,
        volume_bytes,
        byte_off,
        data,
        None,
        Some(dev_scratch),
        None,
    )
}

fn write_raw_bytes_with_scratch_tracked(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    data: &[u8],
    dev_scratch: &mut [u8],
    write_submitted: &mut bool,
) -> Result<(), FsError> {
    write_raw_bytes_inner(
        dev,
        dev_sector_size,
        volume_bytes,
        byte_off,
        data,
        None,
        Some(dev_scratch),
        Some(write_submitted),
    )
}

#[allow(clippy::too_many_arguments)]
fn write_raw_bytes_inner(
    dev: &dyn BlockDevice,
    dev_sector_size: u64,
    volume_bytes: u64,
    byte_off: u64,
    data: &[u8],
    rmw_lock: Option<&Mutex<Fat32RmwScratch>>,
    mut dev_scratch: Option<&mut [u8]>,
    mut write_submitted: Option<&mut bool>,
) -> Result<(), FsError> {
    if data.is_empty() {
        return Ok(());
    }
    if dev.is_read_only() {
        return Err(FsError::ReadOnly);
    }
    let end = byte_off.checked_add(data.len() as u64).ok_or(FsError::Io)?;
    if end > volume_bytes {
        return Err(FsError::Io);
    }

    let sec_sz = dev_sector_size as usize;
    let max_bytes = (dev.max_sectors_per_bio() as usize)
        .saturating_mul(sec_sz)
        .max(sec_sz);
    let mut cur_off = byte_off;
    let mut consumed = 0usize;
    let needs_scratch = (byte_off % dev_sector_size) != 0 || (end % dev_sector_size) != 0;
    let mut fallback_scratch: Option<mm::AdmittedVec<u8>> =
        if needs_scratch && rmw_lock.is_none() && dev_scratch.is_none() {
            Some(alloc_zero_vec(sec_sz)?)
        } else {
            None
        };

    // 1. Unaligned leading partial sector (at most one sector RMW, serialized
    //    via `rmw_lock` using its pre-admitted scratch buffer so rollback never
    //    fails on heap admission).
    let lead_in_sec = (cur_off % dev_sector_size) as usize;
    if lead_in_sec != 0 {
        let sector = cur_off / dev_sector_size;
        let take = (data.len() - consumed).min(sec_sz - lead_in_sec);
        let mut rmw_guard = rmw_lock.map(Mutex::lock);
        let buf: &mut [u8] = if let Some(ref mut g) = rmw_guard {
            &mut g.dev_sec[..sec_sz]
        } else if let Some(ref mut s) = dev_scratch {
            &mut s[..sec_sz]
        } else {
            fallback_scratch
                .as_mut()
                .expect("fallback scratch pre-allocated")
                .as_mut_slice()
        };
        let n = dev.read_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
        buf[lead_in_sec..lead_in_sec + take].copy_from_slice(&data[consumed..consumed + take]);
        if let Some(ref mut submitted) = write_submitted {
            **submitted = true;
        }
        let n = dev.write_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
        drop(rmw_guard);
        cur_off += take as u64;
        consumed += take;
    }

    // 2. Sector-aligned middle span: issue batched multi-sector writes directly.
    while data.len() - consumed >= sec_sz {
        let aligned = ((data.len() - consumed) / sec_sz) * sec_sz;
        let chunk = aligned.min(max_bytes);
        let chunk = (chunk / sec_sz) * sec_sz;
        let sector = cur_off / dev_sector_size;
        if let Some(ref mut submitted) = write_submitted {
            **submitted = true;
        }
        let n = dev
            .write_sync(sector, &data[consumed..consumed + chunk])
            .map_err(map_block_error)?;
        if n < chunk {
            return Err(FsError::Io);
        }
        cur_off += chunk as u64;
        consumed += chunk;
    }

    // 3. Trailing partial sector (at most one sector RMW, serialized via `rmw_lock`).
    if consumed < data.len() {
        let sector = cur_off / dev_sector_size;
        let take = data.len() - consumed;
        let mut rmw_guard = rmw_lock.map(Mutex::lock);
        let buf: &mut [u8] = if let Some(ref mut g) = rmw_guard {
            &mut g.dev_sec[..sec_sz]
        } else if let Some(ref mut s) = dev_scratch {
            &mut s[..sec_sz]
        } else {
            fallback_scratch
                .as_mut()
                .expect("fallback scratch pre-allocated")
                .as_mut_slice()
        };
        let n = dev.read_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
        buf[..take].copy_from_slice(&data[consumed..consumed + take]);
        if let Some(ref mut submitted) = write_submitted {
            **submitted = true;
        }
        let n = dev.write_sync(sector, buf).map_err(map_block_error)?;
        if n < sec_sz {
            return Err(FsError::Io);
        }
    }
    Ok(())
}

/// Convert DOS date + time + 10ms tenths into a POSIX [`TimeSpec`].
fn dos_to_timespec(date: u16, time: u16, tenths: u8) -> TimeSpec {
    if date == 0 {
        return TimeSpec::new(0, 0);
    }
    let year = 1980i64 + i64::from((date >> 9) & 0x7F);
    let month = ((date >> 5) & 0x0F).clamp(1, 12) as i64;
    let day = (date & 0x1F).clamp(1, 31) as i64;
    let hour = i64::from((time >> 11) & 0x1F).min(23);
    let min = i64::from((time >> 5) & 0x3F).min(59);
    let sec = (i64::from(time & 0x1F) * 2 + i64::from(tenths / 100)).min(59);
    let nsec = i64::from(tenths % 100) * 10_000_000;

    // Civil-to-days algorithm (Howard Hinnant), epoch 1970-01-01.
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    let total_sec = days * 86_400 + hour * 3_600 + min * 60 + sec;
    TimeSpec::new(total_sec.max(0), nsec)
}

/// Convert a POSIX [`TimeSpec`] into DOS `(date, time, tenths)`.
fn timespec_to_dos(ts: TimeSpec) -> (u16, u16, u8) {
    let sec = ts.sec.max(315_532_800); // clamp to 1980-01-01
    let days = sec.div_euclid(86_400);
    let sod = sec.rem_euclid(86_400);

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u16;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u16;
    let year = (y + if month <= 2 { 1 } else { 0 }).clamp(1980, 2107) as u16;

    let hour = (sod / 3600) as u16;
    let min = ((sod % 3600) / 60) as u16;
    let s = (sod % 60) as u16;
    let tenths =
        ((s % 2) as u8) * 100 + ((ts.nsec.clamp(0, 999_999_999) / 10_000_000) as u8).min(99);

    let dos_date = ((year - 1980) << 9) | (month << 5) | day;
    let dos_time = (hour << 11) | (min << 5) | (s / 2);
    (dos_date, dos_time, tenths)
}

/// Compute the VFAT 8-bit checksum over an 11-byte 8.3 directory name.
fn short_name_checksum(short: &[u8; 11]) -> u8 {
    let mut sum: u8 = 0;
    for &b in short {
        sum = sum.rotate_right(1).wrapping_add(b);
    }
    sum
}

/// Case-insensitive ASCII filename comparison (Linux `vfat` default semantics).
fn fat_name_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn is_valid_short_char(b: u8) -> bool {
    matches!(
        b,
        b'A'..=b'Z'
            | b'0'..=b'9'
            | b'$'
            | b'%'
            | b'\''
            | b'-'
            | b'_'
            | b'@'
            | b'~'
            | b'`'
            | b'!'
            | b'('
            | b')'
            | b'{'
            | b'}'
            | b'^'
            | b'#'
            | b'&'
    )
}

fn is_forbidden_lfn_char(c: char) -> bool {
    (c as u32) < 0x20 || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
}

/// Validate a FAT32/VFAT filename for creation or rename.
fn validate_fat_filename(name: &str) -> Result<(), FsError> {
    if name.is_empty() || name == "." || name == ".." {
        return Err(FsError::Invalid);
    }
    if name.ends_with(' ') || name.ends_with('.') {
        return Err(FsError::Invalid);
    }
    let mut utf16_len = 0usize;
    for c in name.chars() {
        if is_forbidden_lfn_char(c) {
            return Err(FsError::Invalid);
        }
        utf16_len += c.len_utf16();
        if utf16_len > MAX_LFN_CHARS {
            return Err(FsError::NameTooLong);
        }
    }
    Ok(())
}

/// Attempt to encode `name` as an exact 8.3 entry (with optional NT lowercase
/// flags) without needing VFAT LFN slots.
fn try_encode_pure_short_name(name: &str) -> Option<([u8; 11], u8)> {
    if !name.is_ascii() {
        return None;
    }
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0] == b'.' || bytes[0] == b' ' {
        return None;
    }
    let mut dot_pos = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'.' {
            if dot_pos.is_some() {
                return None;
            }
            dot_pos = Some(i);
        }
    }
    let (base, ext) = match dot_pos {
        Some(pos) => (&bytes[..pos], &bytes[pos + 1..]),
        None => (bytes, &[][..]),
    };
    if base.is_empty() || base.len() > 8 || ext.len() > 3 {
        return None;
    }

    let mut short = [b' '; 11];
    let mut base_has_upper = false;
    let mut base_has_lower = false;
    for (i, &b) in base.iter().enumerate() {
        if b.is_ascii_lowercase() {
            base_has_lower = true;
        } else if b.is_ascii_uppercase() {
            base_has_upper = true;
        }
        let up = b.to_ascii_uppercase();
        if !is_valid_short_char(up) {
            return None;
        }
        short[i] = up;
    }
    if base_has_upper && base_has_lower {
        return None;
    }

    let mut ext_has_upper = false;
    let mut ext_has_lower = false;
    for (i, &b) in ext.iter().enumerate() {
        if b.is_ascii_lowercase() {
            ext_has_lower = true;
        } else if b.is_ascii_uppercase() {
            ext_has_upper = true;
        }
        let up = b.to_ascii_uppercase();
        if !is_valid_short_char(up) {
            return None;
        }
        short[8 + i] = up;
    }
    if ext_has_upper && ext_has_lower {
        return None;
    }

    let mut nt_res = 0u8;
    if base_has_lower {
        nt_res |= NT_RES_LOWER_BASE;
    }
    if ext_has_lower {
        nt_res |= NT_RES_LOWER_EXT;
    }
    Some((short, nt_res))
}

fn short_name_in_use(
    short: &[u8; 11],
    existing: &[ParsedDirEntry],
    ignore_short_slots: &[usize],
) -> bool {
    existing
        .iter()
        .any(|e| !ignore_short_slots.contains(&e.short_slot) && e.reserves_short_name(short))
}

/// Extract a possible numeric tail from either spelling. Generated bases start
/// with a nonempty, tilde-free prefix, leaving room for at most six digits.
/// The caller verifies the complete candidate, including padding and extension.
fn short_name_tail(spelling: &[u8]) -> Option<usize> {
    let base = &spelling[..spelling.len().min(8)];
    let tilde = base.iter().position(|&b| b == b'~')?;
    if tilde == 0 {
        return None;
    }
    let mut number = 0;
    for &b in &base[tilde + 1..] {
        if !b.is_ascii_digit() {
            break;
        }
        number = number * 10 + usize::from(b - b'0');
    }
    (number != 0).then_some(number)
}

/// Generate a collision-free 8.3 short name (`BASENA~N.EXT`) for an LFN entry.
fn generate_unique_short_name<'a>(
    name: &str,
    existing: impl ExactSizeIterator<Item = &'a ParsedDirEntry>,
    ignore_short_slots: &[usize],
) -> Result<[u8; 11], FsError> {
    let mut base_chars = [b' '; 8];
    let mut base_len = 0usize;
    let mut ext_chars = [b' '; 3];
    let mut ext_len = 0usize;

    let last_dot = name.rfind('.').filter(|&pos| pos > 0);
    let (base_str, ext_str) = match last_dot {
        Some(pos) => (&name[..pos], &name[pos + 1..]),
        None => (name, ""),
    };

    for b in base_str.bytes() {
        let up = b.to_ascii_uppercase();
        if is_valid_short_char(up) && up != b'~' {
            if base_len < 8 {
                base_chars[base_len] = up;
                base_len += 1;
            }
        }
    }
    if base_len == 0 {
        base_chars[0] = b'_';
        base_len = 1;
    }
    for b in ext_str.bytes() {
        let up = b.to_ascii_uppercase();
        if is_valid_short_char(up) && up != b'~' {
            if ext_len < 3 {
                ext_chars[ext_len] = up;
                ext_len += 1;
            }
        }
    }

    let candidate_for = |num: usize| {
        let mut digits = [0u8; 8];
        let mut dlen = 0usize;
        let mut n = num;
        while n > 0 {
            digits[dlen] = b'0' + (n % 10) as u8;
            n /= 10;
            dlen += 1;
        }
        let suffix_len = 1 + dlen; // '~' + digits
        let prefix_len = base_len.min(8usize.saturating_sub(suffix_len));
        let mut candidate = [b' '; 11];
        candidate[..prefix_len].copy_from_slice(&base_chars[..prefix_len]);
        candidate[prefix_len] = b'~';
        for j in 0..dlen {
            candidate[prefix_len + 1 + j] = digits[dlen - 1 - j];
        }
        candidate[8..8 + ext_len].copy_from_slice(&ext_chars[..ext_len]);
        candidate
    };

    // Each entry can reserve at most two tails. The first free number must
    // therefore be within 2N + 1 unless the six-digit namespace is exhausted.
    // Index by tail directly (bit zero unused), at most 125,000 bytes.
    let limit = existing
        .len()
        .saturating_mul(2)
        .saturating_add(1)
        .min(999_999);
    let bytes = limit / 8 + 1;
    let mut inline = [0u8; 16];
    let mut heap;
    let used = if bytes <= inline.len() {
        &mut inline[..bytes]
    } else {
        heap = alloc_zero_vec(bytes)?;
        heap.as_mut_slice()
    };

    for entry in existing {
        if ignore_short_slots.contains(&entry.short_slot) {
            continue;
        }
        let short = short_name_tail(&entry.short_name);
        let long = if entry.first_slot != entry.short_slot {
            short_name_tail(entry.name.as_bytes())
        } else {
            None
        };
        for num in [short, long].into_iter().flatten() {
            // Rebuild using this number's digit width. A different prefix,
            // extension or noncanonical tail (e.g. ~01) cannot claim a bit.
            if num <= limit && entry.reserves_short_name(&candidate_for(num)) {
                used[num / 8] |= 1 << (num % 8);
            }
        }
    }

    for num in 1..=limit {
        if used[num / 8] & (1 << (num % 8)) == 0 {
            return Ok(candidate_for(num));
        }
    }
    Err(FsError::NoSpace)
}

/// Share the on-disk spelling rules with lookup without allocating per alias.
fn short_name_chars(short: &[u8; 11], nt_res: u8) -> impl Iterator<Item = char> + '_ {
    let base_end = short[..8]
        .iter()
        .rposition(|&b| b != b' ')
        .map_or(0, |p| p + 1);
    let ext_end = short[8..11]
        .iter()
        .rposition(|&b| b != b' ')
        .map_or(0, |p| p + 1);

    let lower_base = (nt_res & NT_RES_LOWER_BASE) != 0;
    let lower_ext = (nt_res & NT_RES_LOWER_EXT) != 0;

    let base = short[..base_end].iter().enumerate().map(move |(i, &raw)| {
        let b = if i == 0 && raw == 0x05 { 0xE5 } else { raw };
        char::from(if lower_base {
            b.to_ascii_lowercase()
        } else {
            b
        })
    });
    let ext = short[8..8 + ext_end]
        .iter()
        .map(move |&b| char::from(if lower_ext { b.to_ascii_lowercase() } else { b }));
    base.chain((ext_end != 0).then_some('.')).chain(ext)
}

fn short_name_eq(short: &[u8; 11], name: &str) -> bool {
    // NT lowercase flags only affect ASCII case, which lookup folds anyway.
    short_name_chars(short, 0)
        .map(|c| c.to_ascii_uppercase())
        .eq(name.chars().map(|c| c.to_ascii_uppercase()))
}

fn decode_short_name(short: &[u8; 11], nt_res: u8) -> Result<String, FsError> {
    let mut out = String::new();
    // Up to eleven two-byte OEM characters and one ASCII dot.
    out.try_reserve_exact(11 * 2 + 1)
        .map_err(|_| FsError::NoMem)?;
    out.extend(short_name_chars(short, nt_res));
    Ok(out)
}

/// Decode accumulated UTF-16LE LFN code units into a UTF-8 [`String`].
fn decode_lfn_utf16(units: &[u16]) -> Result<String, FsError> {
    let len = units
        .iter()
        .position(|&u| u == 0x0000 || u == 0xFFFF)
        .unwrap_or(units.len());
    let slice = &units[..len];

    let mut out = String::new();
    out.try_reserve(slice.len()).map_err(|_| FsError::NoMem)?;
    for decoded in char::decode_utf16(slice.iter().copied()) {
        let c = decoded.unwrap_or('\u{FFFD}');
        out.try_reserve(c.len_utf8()).map_err(|_| FsError::NoMem)?;
        out.push(c);
    }
    Ok(out)
}

/// Extract the 13 UTF-16LE code units from a single 32-byte LFN directory entry.
fn extract_lfn_units(raw: &[u8; 32]) -> [u16; 13] {
    let mut u = [0u16; 13];
    for i in 0..5 {
        u[i] = read_u16_le(raw, 1 + i * 2);
    }
    for i in 0..6 {
        u[5 + i] = read_u16_le(raw, 14 + i * 2);
    }
    for i in 0..2 {
        u[11 + i] = read_u16_le(raw, 28 + i * 2);
    }
    u
}

/// Encode a single 32-byte LFN directory entry.
fn encode_lfn_slot(seq_ord: u8, checksum: u8, units: &[u16; 13]) -> [u8; 32] {
    let mut raw = [0u8; 32];
    raw[0] = seq_ord;
    for i in 0..5 {
        write_u16_le(&mut raw, 1 + i * 2, units[i]);
    }
    raw[11] = ATTR_LFN;
    raw[12] = 0;
    raw[13] = checksum;
    for i in 0..6 {
        write_u16_le(&mut raw, 14 + i * 2, units[5 + i]);
    }
    raw[26] = 0;
    raw[27] = 0;
    for i in 0..2 {
        write_u16_le(&mut raw, 28 + i * 2, units[11 + i]);
    }
    raw
}

/// Encode a 32-byte standard 8.3 directory entry.
fn encode_short_slot(
    short_name: &[u8; 11],
    attr: u8,
    nt_res: u8,
    first_cluster: u32,
    size: u32,
    ctime: TimeSpec,
    mtime: TimeSpec,
    atime: TimeSpec,
) -> [u8; 32] {
    let mut raw = [0u8; 32];
    raw[..11].copy_from_slice(short_name);
    raw[11] = attr;
    raw[12] = nt_res;

    let (cdate, ctime_dos, ctenths) = timespec_to_dos(ctime);
    let (mdate, mtime_dos, _) = timespec_to_dos(mtime);
    let (adate, _, _) = timespec_to_dos(atime);

    raw[13] = ctenths;
    write_u16_le(&mut raw, 14, ctime_dos);
    write_u16_le(&mut raw, 16, cdate);
    write_u16_le(&mut raw, 18, adate);
    write_u16_le(&mut raw, 20, ((first_cluster >> 16) & 0x0FFF) as u16);
    write_u16_le(&mut raw, 22, mtime_dos);
    write_u16_le(&mut raw, 24, mdate);
    write_u16_le(&mut raw, 26, (first_cluster & 0xFFFF) as u16);
    write_u32_le(&mut raw, 28, size);
    raw
}

/// Build the full sequence of 32-byte directory slots (LFN slots if required,
/// followed by the 8.3 short-name slot) for a new or renamed entry.
fn build_dir_entry_slots(
    name: &str,
    attr: u8,
    first_cluster: u32,
    size: u32,
    ctime: TimeSpec,
    mtime: TimeSpec,
    atime: TimeSpec,
    existing: &[ParsedDirEntry],
    ignore_short_slots: &[usize],
) -> Result<Vec<[u8; 32]>, FsError> {
    build_dir_entry_slots_with_short(
        name,
        attr,
        first_cluster,
        size,
        ctime,
        mtime,
        atime,
        existing,
        ignore_short_slots,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_dir_entry_slots_with_short(
    name: &str,
    attr: u8,
    first_cluster: u32,
    size: u32,
    ctime: TimeSpec,
    mtime: TimeSpec,
    atime: TimeSpec,
    existing: &[ParsedDirEntry],
    ignore_short_slots: &[usize],
    preserved_short: Option<[u8; 11]>,
) -> Result<Vec<[u8; 32]>, FsError> {
    if preserved_short.is_none() {
        if let Some((short, nt_res)) = try_encode_pure_short_name(name) {
            if !short_name_in_use(&short, existing, ignore_short_slots) {
                let mut slots = Vec::new();
                slots.try_reserve_exact(1).map_err(|_| FsError::NoMem)?;
                slots.push(encode_short_slot(
                    &short,
                    attr,
                    nt_res,
                    first_cluster,
                    size,
                    ctime,
                    mtime,
                    atime,
                ));
                return Ok(slots);
            }
        }
    }

    let short = match preserved_short {
        Some(short) => short,
        None => generate_unique_short_name(name, existing.iter(), ignore_short_slots)?,
    };
    let cksum = short_name_checksum(&short);

    let mut utf16 = Vec::new();
    utf16.try_reserve(name.len()).map_err(|_| FsError::NoMem)?;
    for u in name.encode_utf16() {
        utf16.try_reserve(1).map_err(|_| FsError::NoMem)?;
        utf16.push(u);
    }
    if utf16.len() > MAX_LFN_CHARS {
        return Err(FsError::NameTooLong);
    }

    let lfn_count = utf16.len().div_ceil(13);
    if lfn_count == 0 || lfn_count > MAX_LFN_ENTRIES {
        return Err(FsError::NameTooLong);
    }

    let mut slots = Vec::new();
    slots
        .try_reserve_exact(lfn_count + 1)
        .map_err(|_| FsError::NoMem)?;

    for rev in (0..lfn_count).rev() {
        let start = rev * 13;
        let mut units = [0xFFFFu16; 13];
        for j in 0..13 {
            let idx = start + j;
            if idx < utf16.len() {
                units[j] = utf16[idx];
            } else if idx == utf16.len() {
                units[j] = 0x0000;
            }
        }
        let mut ord = (rev + 1) as u8;
        if rev + 1 == lfn_count {
            ord |= 0x40;
        }
        slots.push(encode_lfn_slot(ord, cksum, &units));
    }

    slots.push(encode_short_slot(
        &short,
        attr,
        0,
        first_cluster,
        size,
        ctime,
        mtime,
        atime,
    ));
    Ok(slots)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fat0WriteStatus {
    /// No destructive FAT0 write was submitted (validation or pre-write RMW read failed).
    NotSubmitted,
    /// A FAT0 write was submitted and failed/short-wrote; on-disk state must be verified.
    Uncertain,
    /// Authoritative FAT0 write succeeded on disk.
    Written,
}

#[derive(Clone, Copy, Debug)]
enum ExpectedOldFatEntry {
    /// Exact previous FAT0 link value (`next_raw`).
    Exact(u32),
    /// Previous FAT0 value must be an EOC marker (`>= FAT32_EOC_MIN`).
    Eoc,
    /// Previous value is unknown; any non-`FREE` post-write state is indeterminate.
    Any,
}

#[derive(Clone, Copy, Debug)]
enum ClusterFreeOutcome {
    /// FAT0 freed and all mirror FATs succeeded on the first attempt.
    FreedClean,
    /// FAT0 freed and a transient mirror error was repaired on retry — all FAT
    /// copies agree (volume NOT faulted), while preserving the original error.
    FreedRepaired(FsError),
    /// No destructive FAT0 write occurred (pre-write failure or FAT0 verified intact).
    Intact(FsError),
    /// FAT0 state is indeterminate or mirror reconciliation failed; volume faulted closed.
    Faulted(FsError),
}

impl Fat32Fs {
    /// Mount a FAT32 volume using the block device pointer as the exclusive mount lease key.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> Result<Arc<Self>, FsError> {
        let lease_key = Arc::as_ptr(&dev) as *const () as usize;
        Self::mount_with_options(dev, lease_key, Fat32MountOptions::default())
    }

    /// Mount a FAT32 volume with explicit lease key and mount options.
    pub fn mount_with_options(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
        opts: Fat32MountOptions,
    ) -> Result<Arc<Self>, FsError> {
        Self::mount_with_options_and_parent(dev, lease_key, 0, opts)
    }

    /// Mount a FAT32 volume with explicit device/parent lease keys and mount options.
    pub fn mount_with_options_and_parent(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
        parent_lease_key: usize,
        mut opts: Fat32MountOptions,
    ) -> Result<Arc<Self>, FsError> {
        let mount_lease = BlockMountLease::acquire_for_device(&dev, lease_key, parent_lease_key)?;

        let dev_geom = dev.geometry().map_err(map_block_error)?;
        let dev_sector_size = u64::from(dev_geom.sector_size());
        let dev_capacity = dev_geom.capacity_bytes();
        if dev_capacity < 512 {
            return Err(FsError::Invalid);
        }
        if dev.is_read_only() {
            opts.readonly = true;
        }

        // Read boot sector (first 512 bytes).
        let mut bpb = [0u8; 512];
        read_raw_bytes(dev.as_ref(), dev_sector_size, dev_capacity, 0, &mut bpb)?;

        if bpb[510] != 0x55 || bpb[511] != 0xAA {
            return Err(FsError::Invalid);
        }

        let bytes_per_sector = u32::from(read_u16_le(&bpb, 11));
        if !(512..=4096).contains(&bytes_per_sector) || !bytes_per_sector.is_power_of_two() {
            return Err(FsError::Invalid);
        }
        let sectors_per_cluster = u32::from(bpb[13]);
        if sectors_per_cluster == 0
            || sectors_per_cluster > 128
            || !sectors_per_cluster.is_power_of_two()
        {
            return Err(FsError::Invalid);
        }
        let cluster_size = (bytes_per_sector as usize)
            .checked_mul(sectors_per_cluster as usize)
            .ok_or(FsError::Invalid)?;
        if cluster_size == 0 || cluster_size > MAX_CLUSTER_SIZE {
            return Err(FsError::Invalid);
        }

        let reserved_sectors = u32::from(read_u16_le(&bpb, 14));
        let num_fats = u32::from(bpb[16]);
        let root_entry_count = read_u16_le(&bpb, 17);
        let total_sectors_16 = u32::from(read_u16_le(&bpb, 19));
        let fat_size_16 = read_u16_le(&bpb, 22);
        let total_sectors_32 = read_u32_le(&bpb, 32);
        let fat_size_32 = read_u32_le(&bpb, 36);
        let fs_version = read_u16_le(&bpb, 42);
        let root_cluster = read_u32_le(&bpb, 44);
        let fs_info_raw = read_u16_le(&bpb, 48);

        // Enforce FAT32 structural invariants.
        if reserved_sectors == 0
            || num_fats == 0
            || num_fats > 4
            || root_entry_count != 0
            || fat_size_16 != 0
            || fat_size_32 == 0
            || fs_version != 0
        {
            return Err(FsError::Invalid);
        }

        let total_sectors = if total_sectors_32 != 0 {
            total_sectors_32
        } else {
            total_sectors_16
        };
        if total_sectors == 0 {
            return Err(FsError::Invalid);
        }

        let volume_bytes = u64::from(total_sectors)
            .checked_mul(u64::from(bytes_per_sector))
            .ok_or(FsError::Invalid)?;
        if volume_bytes > dev_capacity {
            return Err(FsError::Invalid);
        }

        let fat_total_sectors = u64::from(num_fats)
            .checked_mul(u64::from(fat_size_32))
            .ok_or(FsError::Invalid)?;
        let first_data_sector = u64::from(reserved_sectors)
            .checked_add(fat_total_sectors)
            .ok_or(FsError::Invalid)?;
        if first_data_sector >= u64::from(total_sectors) {
            return Err(FsError::Invalid);
        }

        let data_sectors = u64::from(total_sectors) - first_data_sector;
        let data_clusters_u64 = data_sectors / u64::from(sectors_per_cluster);
        if data_clusters_u64 < 2 || data_clusters_u64 > 0x0FFF_FFF5 {
            return Err(FsError::Invalid);
        }
        let data_clusters = data_clusters_u64 as u32;

        // Verify the FAT table is large enough to index every data cluster.
        let fat_bytes = u64::from(fat_size_32)
            .checked_mul(u64::from(bytes_per_sector))
            .ok_or(FsError::Invalid)?;
        let fat_entries = fat_bytes / 4;
        if u64::from(data_clusters) + 2 > fat_entries {
            return Err(FsError::Invalid);
        }

        if root_cluster < 2 || root_cluster >= data_clusters + 2 {
            return Err(FsError::Invalid);
        }

        let fs_info_sector = if fs_info_raw != 0
            && fs_info_raw != 0xFFFF
            && u32::from(fs_info_raw) < reserved_sectors
        {
            Some(u32::from(fs_info_raw))
        } else {
            None
        };

        let geom = Fat32Geometry {
            dev_sector_size,
            bytes_per_sector,
            sectors_per_cluster,
            cluster_size,
            reserved_sectors,
            num_fats,
            fat_size_sectors: fat_size_32,
            total_sectors,
            first_data_sector,
            data_clusters,
            root_cluster,
            fs_info_sector,
            volume_bytes,
        };

        // Optionally read FSInfo free-cluster count & next-free hint.
        let mut free_clusters = None;
        let mut next_free_hint = 2u32;
        if let Some(fi_sec) = fs_info_sector {
            let mut fi = [0u8; 512];
            let fi_off = u64::from(fi_sec) * u64::from(bytes_per_sector);
            if read_raw_bytes(dev.as_ref(), dev_sector_size, volume_bytes, fi_off, &mut fi).is_ok()
                && read_u32_le(&fi, 0) == FSINFO_LEAD_SIG
                && read_u32_le(&fi, 484) == FSINFO_STRUCT_SIG
                && read_u32_le(&fi, 508) == FSINFO_TRAIL_SIG
            {
                let free = read_u32_le(&fi, 488);
                let hint = read_u32_le(&fi, 492);
                if free != FSINFO_UNKNOWN && free <= data_clusters {
                    free_clusters = Some(free);
                }
                if hint != FSINFO_UNKNOWN && geom.is_valid_cluster(hint) {
                    next_free_hint = hint;
                }
            }
        }

        let fs_id = crate::identity::allocate_fs_id()?;
        let now = TimeSpec::realtime_now();

        let mut metas = FallibleOrderedMap::new();
        metas
            .try_insert(
                ROOT_INO,
                Fat32InodeMeta {
                    ino: ROOT_INO,
                    is_root: true,
                    is_dir: true,
                    attr: ATTR_DIRECTORY,
                    first_cluster: root_cluster,
                    size: 0,
                    parent_cluster: root_cluster,
                    first_slot: 0,
                    short_slot: 0,
                    atime: now,
                    mtime: now,
                    ctime: now,
                    unlinked: false,
                    deleted_name: None,
                    deleted_parent: None,
                    cluster_cursor: None,
                    tail_cluster: None,
                    parent_slot_cluster: None,
                },
            )
            .map_err(|_| FsError::NoMem)?;

        let rmw_scratch = Fat32RmwScratch {
            dev_sec: alloc_zero_vec(geom.dev_sector_size as usize)?,
            fat_sec: alloc_zero_vec(geom.bytes_per_sector as usize)?,
        };
        let fs = Arc::try_new(Self {
            fs_id,
            dev,
            geom,
            opts,
            state: Mutex::new(Fat32State {
                free_clusters,
                next_free_hint,
                fsinfo_dirty: false,
                inodes: FallibleOrderedMap::new(),
                metas,
                loc_to_ino: FallibleOrderedMap::new(),
                ino_to_loc: FallibleOrderedMap::new(),
                dir_info: FallibleOrderedMap::new(),
                dir_cache: None,
            }),
            rmw_lock: Mutex::new(rmw_scratch),
            fat_cache: Mutex::new(FatSectorCache::new()),
            #[cfg(test)]
            fat_entry_lookups: core::sync::atomic::AtomicUsize::new(0),
            self_ref: Mutex::new(None),
            root_inode: Mutex::new(None),
            next_dynamic_ino: AtomicU64::new(1u64 << 52),
            io_faulted: AtomicBool::new(false),
            indeterminate_disk_fault: AtomicBool::new(false),
            pending_reclaim_err: AtomicBool::new(false),
            _mount_lease: mount_lease,
        })
        .map_err(|_| FsError::NoMem)?;

        let root = Arc::try_new(Fat32Inode {
            published: AtomicBool::new(true),
            fs: Arc::downgrade(&fs),
            fs_id,
            ino: ROOT_INO,
            is_dir: true,
            io_lock: RwLock::new(()),
        })
        .map_err(|_| FsError::NoMem)?;

        {
            let mut st = fs.state.lock();
            st.inodes
                .try_insert(ROOT_INO, Arc::downgrade(&root))
                .map_err(|_| FsError::NoMem)?;
        }
        *fs.self_ref.lock() = Some(Arc::downgrade(&fs));
        *fs.root_inode.lock() = Some(root);

        Ok(fs)
    }

    fn read_bytes(&self, byte_off: u64, out: &mut [u8]) -> Result<(), FsError> {
        read_raw_bytes(
            self.dev.as_ref(),
            self.geom.dev_sector_size,
            self.geom.volume_bytes,
            byte_off,
            out,
        )
    }

    /// Read raw bytes using the pre-admitted mount-time physical-sector scratch
    /// buffer so sub-sector reads during metadata/directory-entry rollback
    /// never depend on fresh `HeapClass::FilesystemIo` admission.
    fn read_bytes_noalloc(&self, byte_off: u64, out: &mut [u8]) -> Result<(), FsError> {
        let mut scratch = self.rmw_lock.lock();
        read_raw_bytes_with_scratch(
            self.dev.as_ref(),
            self.geom.dev_sector_size,
            self.geom.volume_bytes,
            byte_off,
            out,
            Some(scratch.dev_sec.as_mut_slice()),
        )
    }

    #[inline]
    fn is_io_faulted(&self) -> bool {
        self.io_faulted.load(Ordering::Acquire)
    }

    #[inline]
    fn mark_io_faulted(&self) {
        self.indeterminate_disk_fault.store(true, Ordering::Release);
        self.io_faulted.store(true, Ordering::Release);
    }

    #[inline]
    fn mark_lfn_cleanup_faulted(&self) {
        self.io_faulted.store(true, Ordering::Release);
    }

    #[inline]
    fn require_writable(&self) -> Result<(), FsError> {
        if self.is_inherently_readonly() {
            return Err(FsError::ReadOnly);
        }
        if self.is_io_faulted() {
            return Err(FsError::Io);
        }
        Ok(())
    }

    #[inline]
    fn require_reclaimable_for_confirmed_detach(&self) -> Result<(), FsError> {
        if self.is_inherently_readonly() {
            return Err(FsError::ReadOnly);
        }
        if self.indeterminate_disk_fault.load(Ordering::Acquire) {
            return Err(FsError::Io);
        }
        Ok(())
    }

    fn write_bytes(&self, byte_off: u64, data: &[u8]) -> Result<(), FsError> {
        self.require_writable()?;
        write_raw_bytes(
            self.dev.as_ref(),
            self.geom.dev_sector_size,
            self.geom.volume_bytes,
            byte_off,
            data,
            Some(&self.rmw_lock),
        )
    }

    #[inline]
    fn fat0_sector_and_offset(&self, cluster: u32) -> Result<(u64, usize), FsError> {
        if !self.geom.is_valid_cluster(cluster) {
            return Err(FsError::Io);
        }
        let bps = u64::from(self.geom.bytes_per_sector);
        let byte_in_fat = u64::from(cluster) * 4;
        Ok((byte_in_fat / bps, (byte_in_fat % bps) as usize))
    }

    fn read_fat_sector_cached(&self, fat_sector: u64, out: &mut [u8]) -> Result<(), FsError> {
        let epoch = match self.fat_cache.lock().copy_sector(fat_sector, out) {
            Ok(()) => return Ok(()),
            Err(ep) => ep,
        };
        let bps = u64::from(self.geom.bytes_per_sector);
        let fat_base = u64::from(self.geom.reserved_sectors) * bps;
        self.read_bytes(fat_base + fat_sector * bps, out)?;
        self.fat_cache
            .lock()
            .cache_sector_if_epoch(fat_sector, out, epoch);
        Ok(())
    }

    /// Read a raw 32-bit FAT0 entry using pre-admitted scratch buffers so
    /// FAT updates and detached-chain rollback (`free_chain_slice`) never
    /// depend on fresh `HeapClass::FilesystemIo` admission on a cache miss or
    /// sub-device-sector read.
    fn read_fat_entry_raw_with_scratch(
        &self,
        cluster: u32,
        scratch: &mut Fat32RmwScratch,
    ) -> Result<u32, FsError> {
        #[cfg(test)]
        {
            // lint-fetch-add: allow (test-only FAT lookup counter)
            self.fat_entry_lookups.fetch_add(1, Ordering::Relaxed);
        }
        let (fat_sec, off_in_sec) = self.fat0_sector_and_offset(cluster)?;
        let epoch = match self.fat_cache.lock().lookup_entry(fat_sec, off_in_sec) {
            Ok(raw) => return Ok(raw),
            Err(ep) => ep,
        };
        let bps = self.geom.bytes_per_sector as usize;
        let fat_base =
            u64::from(self.geom.reserved_sectors) * u64::from(self.geom.bytes_per_sector);
        read_raw_bytes_with_scratch(
            self.dev.as_ref(),
            self.geom.dev_sector_size,
            self.geom.volume_bytes,
            fat_base + fat_sec * (bps as u64),
            &mut scratch.fat_sec[..bps],
            Some(scratch.dev_sec.as_mut_slice()),
        )?;
        self.fat_cache.lock().cache_sector_if_epoch_noalloc(
            fat_sec,
            &scratch.fat_sec[..bps],
            epoch,
        );
        Ok(read_u32_le(&scratch.fat_sec[..bps], off_in_sec))
    }

    fn read_fat_entry_raw(&self, cluster: u32) -> Result<u32, FsError> {
        #[cfg(test)]
        {
            // lint-fetch-add: allow (test-only FAT lookup counter)
            self.fat_entry_lookups.fetch_add(1, Ordering::Relaxed);
        }
        let (fat_sec, off_in_sec) = self.fat0_sector_and_offset(cluster)?;
        let epoch = match self.fat_cache.lock().lookup_entry(fat_sec, off_in_sec) {
            Ok(raw) => return Ok(raw),
            Err(ep) => ep,
        };
        let bps = self.geom.bytes_per_sector as usize;
        let mut sec_buf = alloc_zero_vec(bps)?;
        let fat_base =
            u64::from(self.geom.reserved_sectors) * u64::from(self.geom.bytes_per_sector);
        self.read_bytes(fat_base + fat_sec * (bps as u64), &mut sec_buf)?;
        self.fat_cache
            .lock()
            .cache_sector_if_epoch(fat_sec, &sec_buf, epoch);
        Ok(read_u32_le(&sec_buf, off_in_sec))
    }

    fn read_fat_entry(&self, cluster: u32) -> Result<u32, FsError> {
        Ok(self.read_fat_entry_raw(cluster)? & FAT32_MASK)
    }

    fn read_fat_entry_noalloc(&self, cluster: u32) -> Result<u32, FsError> {
        let mut scratch = self.rmw_lock.lock();
        Ok(self.read_fat_entry_raw_with_scratch(cluster, &mut scratch)? & FAT32_MASK)
    }

    fn write_fat_entry_report_fat0(&self, cluster: u32, val28: u32) -> (bool, Result<(), FsError>) {
        let (status, res) = self.write_fat_entry_report_fat0_inner(cluster, val28, false);
        (status == Fat0WriteStatus::Written, res)
    }

    fn write_fat_entry_report_fat0_inner(
        &self,
        cluster: u32,
        val28: u32,
        allow_lfn_fault_reclaim: bool,
    ) -> (Fat0WriteStatus, Result<(), FsError>) {
        let gate = if allow_lfn_fault_reclaim {
            self.require_reclaimable_for_confirmed_detach()
        } else {
            self.require_writable()
        };
        if let Err(e) = gate {
            return (Fat0WriteStatus::NotSubmitted, Err(e));
        }
        let (fat_sec, off_in_sec) = match self.fat0_sector_and_offset(cluster) {
            Ok(v) => v,
            Err(e) => return (Fat0WriteStatus::NotSubmitted, Err(e)),
        };
        let mut scratch = self.rmw_lock.lock();
        let existing = match self.read_fat_entry_raw_with_scratch(cluster, &mut scratch) {
            Ok(v) => v,
            Err(e) => return (Fat0WriteStatus::NotSubmitted, Err(e)),
        };
        let new_raw = (existing & !FAT32_MASK) | (val28 & FAT32_MASK);
        let encoded = new_raw.to_le_bytes();

        // Bump `write_epoch` before modifying FAT0 so any concurrent miss-read
        // cannot refill an older snapshot into `fat_cache`.
        self.fat_cache.lock().bump_write_epoch();
        let mut fat0_status = Fat0WriteStatus::NotSubmitted;
        if self.geom.num_fats > 0 {
            let fat0_off = match self.geom.fat_entry_offset(0, cluster) {
                Ok(v) => v,
                Err(e) => return (Fat0WriteStatus::NotSubmitted, Err(e)),
            };
            let mut write_submitted = false;
            if let Err(e) = write_raw_bytes_with_scratch_tracked(
                self.dev.as_ref(),
                self.geom.dev_sector_size,
                self.geom.volume_bytes,
                fat0_off,
                &encoded,
                scratch.dev_sec.as_mut_slice(),
                &mut write_submitted,
            ) {
                if write_submitted {
                    // A short or partial FAT0 write may have modified the on-disk
                    // sector before returning an error; evict it from `fat_cache`
                    // so future reads re-fetch ground truth from disk.
                    self.fat_cache.lock().invalidate_sector(fat_sec);
                    return (Fat0WriteStatus::Uncertain, Err(e));
                }
                return (Fat0WriteStatus::NotSubmitted, Err(e));
            }
            fat0_status = Fat0WriteStatus::Written;
            // Update cached FAT0 entry immediately once authoritative FAT0
            // succeeds on disk, so a mirror FAT failure below cannot leave
            // `fat_cache` out of sync with FAT0.
            self.fat_cache
                .lock()
                .update_entry_and_bump_epoch(fat_sec, off_in_sec, new_raw);
        }
        for fat_idx in 1..self.geom.num_fats {
            let off = match self.geom.fat_entry_offset(fat_idx, cluster) {
                Ok(v) => v,
                Err(e) => return (fat0_status, Err(e)),
            };
            if let Err(e) = write_raw_bytes_with_scratch(
                self.dev.as_ref(),
                self.geom.dev_sector_size,
                self.geom.volume_bytes,
                off,
                &encoded,
                scratch.dev_sec.as_mut_slice(),
            ) {
                return (fat0_status, Err(e));
            }
        }
        (fat0_status, Ok(()))
    }

    fn write_fat_mirrors_only(
        &self,
        cluster: u32,
        val28: u32,
        allow_lfn_fault_reclaim: bool,
    ) -> Result<(), FsError> {
        if self.geom.num_fats <= 1 {
            return Ok(());
        }
        if allow_lfn_fault_reclaim {
            self.require_reclaimable_for_confirmed_detach()?;
        } else {
            self.require_writable()?;
        }
        let mut scratch = self.rmw_lock.lock();
        let existing = self.read_fat_entry_raw_with_scratch(cluster, &mut scratch)?;
        let new_raw = (existing & !FAT32_MASK) | (val28 & FAT32_MASK);
        let encoded = new_raw.to_le_bytes();
        for fat_idx in 1..self.geom.num_fats {
            let off = self.geom.fat_entry_offset(fat_idx, cluster)?;
            write_raw_bytes_with_scratch(
                self.dev.as_ref(),
                self.geom.dev_sector_size,
                self.geom.volume_bytes,
                off,
                &encoded,
                scratch.dev_sec.as_mut_slice(),
            )?;
        }
        Ok(())
    }

    fn write_fat_entry(&self, cluster: u32, val28: u32) -> Result<(), FsError> {
        self.write_fat_entry_report_fat0(cluster, val28).1
    }

    fn next_cluster(&self, cluster: u32) -> Result<Option<u32>, FsError> {
        let entry = self.read_fat_entry(cluster)?;
        if entry >= FAT32_EOC_MIN {
            Ok(None)
        } else if entry == FAT32_FREE || entry == FAT32_BAD || !self.geom.is_valid_cluster(entry) {
            Err(FsError::Io)
        } else {
            Ok(Some(entry))
        }
    }

    /// Resolve the contiguous logical cluster range `start_ci .. start_ci + count`,
    /// resuming from `cursor` (with persistent Floyd tortoise-and-hare state)
    /// when `cursor.idx <= start_ci`.
    fn resolve_cluster_range(
        &self,
        first_cluster: u32,
        cursor: Option<ClusterCursor>,
        start_ci: usize,
        count: usize,
    ) -> Result<(mm::AdmittedVec<u32>, Option<ClusterCursor>), FsError> {
        let mut out = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
        if first_cluster == 0 || count == 0 {
            return Ok((out, cursor));
        }
        let end_ci = start_ci.checked_add(count).ok_or(FsError::Io)?;
        let max_clusters = self.geom.data_clusters as usize;
        if end_ci > max_clusters {
            return Err(FsError::Io);
        }
        out.try_reserve_exact(count).map_err(|_| FsError::NoMem)?;

        let (mut cur_idx, mut cur, mut hare, mut hare_eoc) = match cursor {
            Some(c)
                if c.idx <= start_ci
                    && self.geom.is_valid_cluster(c.cluster)
                    && (c.hare_eoc || self.geom.is_valid_cluster(c.hare)) =>
            {
                (c.idx, c.cluster, c.hare, c.hare_eoc)
            }
            _ => (0usize, first_cluster, first_cluster, false),
        };

        loop {
            if !self.geom.is_valid_cluster(cur) || cur_idx >= max_clusters {
                return Err(FsError::Io);
            }
            if cur_idx >= start_ci {
                let _ = out.push_reserved(cur);
                if out.len() >= count {
                    return Ok((
                        out,
                        Some(ClusterCursor {
                            idx: cur_idx,
                            cluster: cur,
                            hare,
                            hare_eoc,
                        }),
                    ));
                }
            }
            match self.next_cluster(cur)? {
                Some(next) => {
                    if next == cur || next == first_cluster {
                        return Err(FsError::Io);
                    }
                    cur = next;
                    cur_idx += 1;
                    if !hare_eoc {
                        match self.next_cluster(hare)? {
                            Some(h1) => match self.next_cluster(h1)? {
                                Some(h2) => {
                                    hare = h2;
                                    if hare == cur {
                                        return Err(FsError::Io);
                                    }
                                }
                                None => {
                                    hare_eoc = true;
                                }
                            },
                            None => {
                                hare_eoc = true;
                            }
                        }
                    }
                }
                None => return Err(FsError::Io),
            }
        }
    }

    /// Find the tail `(tail_idx, tail_cluster)` of a non-empty chain, resuming from
    /// `hint` when available.
    fn find_chain_tail(
        &self,
        first_cluster: u32,
        hint: Option<(usize, u32)>,
    ) -> Result<(usize, u32), FsError> {
        if !self.geom.is_valid_cluster(first_cluster) {
            return Err(FsError::Io);
        }
        let max_clusters = self.geom.data_clusters as usize;
        let (mut cur_idx, mut cur) = match hint {
            Some((idx, c)) if self.geom.is_valid_cluster(c) => (idx, c),
            _ => (0usize, first_cluster),
        };
        let mut power = 1usize;
        let mut lam = 0usize;
        let mut tortoise = cur;

        loop {
            if cur_idx >= max_clusters {
                return Err(FsError::Io);
            }
            match self.next_cluster(cur)? {
                Some(next) => {
                    if next == cur || next == tortoise || next == first_cluster {
                        return Err(FsError::Io);
                    }
                    lam += 1;
                    if lam == power {
                        tortoise = next;
                        power = power.saturating_mul(2);
                        lam = 0;
                    }
                    cur = next;
                    cur_idx += 1;
                }
                None => return Ok((cur_idx, cur)),
            }
        }
    }

    /// Read data across `clusters` (starting at byte offset `first_in_c` inside
    /// `clusters[0]`), coalescing contiguous disk clusters into batched requests.
    fn read_clusters_coalesced(
        &self,
        clusters: &[u32],
        first_in_c: usize,
        buf: &mut [u8],
    ) -> Result<(), FsError> {
        let cs = self.geom.cluster_size;
        let mut done = 0usize;
        let mut idx = 0usize;
        let mut in_c = first_in_c;
        while done < buf.len() {
            let first_c = *clusters.get(idx).ok_or(FsError::Io)?;
            let mut take = (buf.len() - done).min(cs - in_c);
            let mut advance = 1usize;
            if in_c == 0 && take == cs {
                let mut prev_c = first_c;
                while done + take + cs <= buf.len() && take + cs <= MAX_CLUSTER_IO_BATCH {
                    let Some(&nc) = clusters.get(idx + advance) else {
                        break;
                    };
                    if nc != prev_c + 1 {
                        break;
                    }
                    take += cs;
                    prev_c = nc;
                    advance += 1;
                }
            }
            let disk_off = self.geom.cluster_byte_offset(first_c)? + in_c as u64;
            self.read_bytes(disk_off, &mut buf[done..done + take])?;
            done += take;
            idx += advance;
            in_c = 0;
        }
        Ok(())
    }

    /// Write data across `clusters` (starting at byte offset `first_in_c` inside
    /// `clusters[0]`), coalescing contiguous disk clusters into batched requests.
    fn write_clusters_coalesced(
        &self,
        clusters: &[u32],
        first_in_c: usize,
        data: &[u8],
    ) -> Result<(), FsError> {
        let cs = self.geom.cluster_size;
        let mut written = 0usize;
        let mut idx = 0usize;
        let mut in_c = first_in_c;
        while written < data.len() {
            let first_c = *clusters.get(idx).ok_or(FsError::Io)?;
            let mut take = (data.len() - written).min(cs - in_c);
            let mut advance = 1usize;
            if in_c == 0 && take == cs {
                let mut prev_c = first_c;
                while written + take + cs <= data.len() && take + cs <= MAX_CLUSTER_IO_BATCH {
                    let Some(&nc) = clusters.get(idx + advance) else {
                        break;
                    };
                    if nc != prev_c + 1 {
                        break;
                    }
                    take += cs;
                    prev_c = nc;
                    advance += 1;
                }
            }
            let disk_off = self.geom.cluster_byte_offset(first_c)? + in_c as u64;
            self.write_bytes(disk_off, &data[written..written + take])?;
            written += take;
            idx += advance;
            in_c = 0;
        }
        Ok(())
    }

    /// Zero-fill newly allocated clusters, coalescing adjacent disk clusters
    /// into batched writes (invoked outside `Fat32Fs::state`). Reuses an
    /// optional pre-admitted zero buffer so cluster-extending writes never hit
    /// `FilesystemIo` admission exhaustion after mutating the FAT.
    fn zero_fill_clusters_coalesced(&self, clusters: &[u32]) -> Result<(), FsError> {
        self.zero_fill_clusters_coalesced_with_buf(clusters, None)
    }

    fn zero_fill_clusters_coalesced_with_buf(
        &self,
        clusters: &[u32],
        preallocated: Option<&mut mm::AdmittedVec<u8>>,
    ) -> Result<(), FsError> {
        if clusters.is_empty() {
            return Ok(());
        }
        let cs = self.geom.cluster_size;
        let max_run = (MAX_CLUSTER_IO_BATCH / cs).max(1);
        let mut owned_buf = if preallocated.is_none() {
            Some(alloc_zero_vec(cs.min(MAX_CLUSTER_IO_BATCH))?)
        } else {
            None
        };
        let zero_buf = match preallocated {
            Some(buf) => buf,
            None => owned_buf.as_mut().expect("owned zero buf"),
        };
        let mut idx = 0usize;
        while idx < clusters.len() {
            let first_c = clusters[idx];
            let mut run = 1usize;
            while idx + run < clusters.len()
                && run < max_run
                && clusters[idx + run] == first_c + run as u32
            {
                run += 1;
            }
            let run_bytes = run * cs;
            if zero_buf.len() < run_bytes {
                // Grow reusable zero buffer fallibly; fall back to smaller
                // chunk size on memory pressure without failing the write.
                if let Ok(larger) = alloc_zero_vec(run_bytes) {
                    *zero_buf = larger;
                } else {
                    run = (zero_buf.len() / cs).max(1);
                }
            }
            let off = self.geom.cluster_byte_offset(first_c)?;
            self.write_bytes(off, &zero_buf[..run * cs])?;
            idx += run;
        }
        Ok(())
    }

    /// Follow a cluster chain with O(1) Brent cycle detection and optional prefix cap.
    fn collect_chain_bounded(
        &self,
        start: u32,
        max_clusters: Option<usize>,
    ) -> Result<Vec<u32>, FsError> {
        let mut chain = Vec::new();
        if start == 0 || max_clusters == Some(0) {
            return Ok(chain);
        }
        let mut cur = start;
        let max_len = match max_clusters {
            Some(cap) => cap.min(self.geom.data_clusters as usize),
            None => self.geom.data_clusters as usize,
        };
        let mut power = 1usize;
        let mut lam = 0usize;
        let mut tortoise = start;
        loop {
            if !self.geom.is_valid_cluster(cur) || chain.len() >= max_len {
                if max_clusters.is_some() && chain.len() >= max_len {
                    break;
                }
                return Err(FsError::Io);
            }
            chain.try_reserve(1).map_err(|_| FsError::NoMem)?;
            chain.push(cur);
            if max_clusters.is_some() && chain.len() >= max_len {
                break;
            }
            match self.next_cluster(cur)? {
                Some(next) => {
                    if next == cur || next == tortoise || next == start {
                        return Err(FsError::Io);
                    }
                    lam += 1;
                    if lam == power {
                        tortoise = next;
                        power = power.saturating_mul(2);
                        lam = 0;
                    }
                    cur = next;
                }
                None => break,
            }
        }
        Ok(chain)
    }

    /// Follow a full cluster chain with O(1) cycle and upper-bound protection.
    fn collect_chain(&self, start: u32) -> Result<Vec<u32>, FsError> {
        self.collect_chain_bounded(start, None)
    }

    fn count_free_clusters(&self, st: &mut Fat32State) -> Result<u32, FsError> {
        if let Some(c) = st.free_clusters {
            return Ok(c);
        }
        let mut free = 0u32;
        let max_cluster = self.geom.max_cluster();
        let bps = self.geom.bytes_per_sector as usize;
        let mut sec_buf = alloc_zero_vec(bps)?;

        let mut loaded_sec = u64::MAX;
        for c in 2..max_cluster {
            let byte_in_fat = u64::from(c) * 4;
            let sec = byte_in_fat / (bps as u64);
            if sec != loaded_sec {
                self.read_fat_sector_cached(sec, &mut sec_buf)?;
                loaded_sec = sec;
            }
            let off = (byte_in_fat % (bps as u64)) as usize;
            let val = read_u32_le(&sec_buf, off) & FAT32_MASK;
            if val == FAT32_FREE {
                free = free.saturating_add(1);
            }
        }
        st.free_clusters = Some(free);
        Ok(free)
    }

    fn alloc_cluster(&self, st: &mut Fat32State, zero_fill: bool) -> Result<u32, FsError> {
        self.require_writable()?;
        let max_cluster = self.geom.max_cluster();
        let start = if self.geom.is_valid_cluster(st.next_free_hint) {
            st.next_free_hint
        } else {
            2
        };

        let mut chosen = None;
        let bps = self.geom.bytes_per_sector as usize;
        let mut sec_buf = alloc_zero_vec(bps)?;
        let mut loaded_sec = u64::MAX;
        for pass in 0..2 {
            let (lo, hi) = if pass == 0 {
                (start, max_cluster)
            } else {
                (2, start)
            };
            for c in lo..hi {
                let byte_in_fat = u64::from(c) * 4;
                let sec = byte_in_fat / (bps as u64);
                if sec != loaded_sec {
                    self.read_fat_sector_cached(sec, &mut sec_buf)?;
                    loaded_sec = sec;
                }
                let off = (byte_in_fat % (bps as u64)) as usize;
                let val = read_u32_le(&sec_buf, off) & FAT32_MASK;
                if val == FAT32_FREE {
                    chosen = Some(c);
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let cluster = chosen.ok_or(FsError::NoSpace)?;

        if zero_fill {
            let zero_buf = alloc_zero_vec(self.geom.cluster_size)?;
            let off = self.geom.cluster_byte_offset(cluster)?;
            self.write_bytes(off, &zero_buf)?;
        }

        let (_fat0_ok, write_res) = self.write_fat_entry_report_fat0(cluster, FAT32_EOC_WRITE);
        if let Err(e) = write_res {
            // Even when `fat0_ok` is false (e.g. a short sector write may have
            // persisted EOC before failing), unconditionally attempt to return
            // `cluster` to FREE; if FAT0 cannot be confirmed free, clear the
            // cached free count so `statfs` recomputes exact free space.
            let (rb_fat0_ok, _) = self.write_fat_entry_report_fat0(cluster, FAT32_FREE);
            if !rb_fat0_ok {
                st.free_clusters = None;
                st.fsinfo_dirty = true;
            }
            return Err(e);
        }

        if let Some(ref mut free) = st.free_clusters {
            *free = free.saturating_sub(1);
        }
        st.next_free_hint = if cluster + 1 < max_cluster {
            cluster + 1
        } else {
            2
        };
        st.fsinfo_dirty = true;
        Ok(cluster)
    }

    /// Centralize freeing a single FAT cluster, free-space accounting, FAT0
    /// post-error verification, and secondary-FAT mirror reconciliation across
    /// all reclamation callers (`free_chain_noalloc_inner`, `free_chain_slice`,
    /// `trim_chain_tail_to_head_locked`, and truncate-to-zero).
    fn free_cluster_and_reconcile_locked(
        &self,
        st: &mut Fat32State,
        cluster: u32,
        expected_old: ExpectedOldFatEntry,
        allow_lfn_fault_reclaim: bool,
    ) -> ClusterFreeOutcome {
        let (fat0_status, res) =
            self.write_fat_entry_report_fat0_inner(cluster, FAT32_FREE, allow_lfn_fault_reclaim);
        match fat0_status {
            Fat0WriteStatus::Written => {
                if let Some(ref mut free) = st.free_clusters {
                    *free = (*free).saturating_add(1).min(self.geom.data_clusters);
                }
                if cluster < st.next_free_hint {
                    st.next_free_hint = cluster;
                }
                st.fsinfo_dirty = true;
                if let Err(e) = res {
                    // FAT0 freed the cluster, but a secondary FAT mirror failed.
                    // Retry mirror synchronization once; if it succeeds, all FAT
                    // copies agree cleanly (preserving `e` for callers that
                    // surface transient mirror I/O errors without faulting the
                    // volume). Otherwise fault closed so `shutdown_sync()` cannot
                    // report clean durability.
                    if self
                        .write_fat_mirrors_only(cluster, FAT32_FREE, allow_lfn_fault_reclaim)
                        .is_err()
                    {
                        self.mark_io_faulted();
                        return ClusterFreeOutcome::Faulted(e);
                    }
                    return ClusterFreeOutcome::FreedRepaired(e);
                }
                ClusterFreeOutcome::FreedClean
            }
            Fat0WriteStatus::NotSubmitted => {
                ClusterFreeOutcome::Intact(res.err().unwrap_or(FsError::Io))
            }
            Fat0WriteStatus::Uncertain => {
                let err = res.err().unwrap_or(FsError::Io);
                match self.read_fat_entry_noalloc(cluster) {
                    Ok(FAT32_FREE) => {
                        if let Some(ref mut free) = st.free_clusters {
                            *free = (*free).saturating_add(1).min(self.geom.data_clusters);
                        }
                        if cluster < st.next_free_hint {
                            st.next_free_hint = cluster;
                        }
                        st.fsinfo_dirty = true;
                        if self
                            .write_fat_mirrors_only(cluster, FAT32_FREE, allow_lfn_fault_reclaim)
                            .is_err()
                        {
                            self.mark_io_faulted();
                            return ClusterFreeOutcome::Faulted(err);
                        }
                        ClusterFreeOutcome::FreedRepaired(err)
                    }
                    Ok(v)
                        if match expected_old {
                            ExpectedOldFatEntry::Exact(expected) => v == expected,
                            ExpectedOldFatEntry::Eoc => v >= FAT32_EOC_MIN,
                            ExpectedOldFatEntry::Any => false,
                        } =>
                    {
                        ClusterFreeOutcome::Intact(err)
                    }
                    _ => {
                        st.free_clusters = None;
                        st.fsinfo_dirty = true;
                        self.mark_io_faulted();
                        ClusterFreeOutcome::Faulted(err)
                    }
                }
            }
        }
    }

    fn free_chain_slice(&self, st: &mut Fat32State, clusters: &[u32]) -> Result<(), FsError> {
        let mut first_err: Option<FsError> = None;
        for &c in clusters {
            let outcome =
                self.free_cluster_and_reconcile_locked(st, c, ExpectedOldFatEntry::Any, false);
            match outcome {
                ClusterFreeOutcome::FreedClean => {}
                ClusterFreeOutcome::FreedRepaired(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                ClusterFreeOutcome::Intact(e) | ClusterFreeOutcome::Faulted(e) => {
                    if matches!(outcome, ClusterFreeOutcome::Intact(_)) {
                        self.pending_reclaim_err.store(true, Ordering::Release);
                    }
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    // Predecessor `c` may still link to subsequent clusters on
                    // FAT0; stop here instead of freeing its successor and
                    // creating a dangling FAT link.
                    break;
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Allocation-free cluster chain reclamation using pre-admitted sector
    /// scratch buffers (`read_fat_entry_noalloc` + `write_fat_entry_report_fat0`)
    /// so unlink, overwrite, directory-expansion rollback, and final inode
    /// destruction never fail or leak clusters under heap OOM.
    ///
    /// Performs a read-only Pass 1 with Floyd's tortoise-and-hare cycle
    /// detection and strict cluster-marker validation (rejecting `FAT32_FREE`,
    /// `FAT32_BAD`, reserved cluster 1, out-of-range links, and any cycle)
    /// BEFORE modifying any FAT0 entry or `free_clusters` counter.
    fn free_chain_noalloc(&self, st: &mut Fat32State, start: u32) -> Result<(), FsError> {
        self.free_chain_noalloc_inner(st, start, false)
    }

    /// Reclaim a confirmed detached/unlinked inode's cluster chain even if
    /// `io_faulted` was triggered solely by an LFN-only cleanup fault
    /// (`indeterminate_disk_fault == false`), while still failing closed on
    /// readonly mounts or indeterminate on-disk ownership faults.
    fn free_chain_noalloc_for_confirmed_detach(
        &self,
        st: &mut Fat32State,
        start: u32,
    ) -> Result<(), FsError> {
        self.free_chain_noalloc_inner(st, start, true)
    }

    fn free_chain_noalloc_inner(
        &self,
        st: &mut Fat32State,
        start: u32,
        allow_lfn_fault_reclaim: bool,
    ) -> Result<(), FsError> {
        if start == 0 {
            return Ok(());
        }
        if allow_lfn_fault_reclaim {
            self.require_reclaimable_for_confirmed_detach()?;
        } else {
            self.require_writable()?;
        }
        if !self.geom.is_valid_cluster(start) {
            return Err(FsError::Io);
        }
        // Pass 1: allocation-free chain validation (cycle detection + marker check).
        let step_next = |cluster: u32| -> Result<Option<u32>, FsError> {
            let val = self.read_fat_entry_noalloc(cluster)?;
            if val >= FAT32_EOC_MIN {
                Ok(None)
            } else if val == FAT32_FREE || val == FAT32_BAD || !self.geom.is_valid_cluster(val) {
                Err(FsError::Io)
            } else {
                Ok(Some(val))
            }
        };
        let max_steps = self.geom.data_clusters as usize;
        let mut slow = start;
        let mut fast = start;
        let mut chain_len = 0usize;
        loop {
            chain_len += 1;
            if chain_len > max_steps {
                return Err(FsError::Io);
            }
            let Some(next_slow) = step_next(slow)? else {
                break;
            };
            slow = next_slow;
            if let Some(f1) = step_next(fast)? {
                if let Some(f2) = step_next(f1)? {
                    fast = f2;
                    if slow == fast {
                        return Err(FsError::Io);
                    }
                } else {
                    // Fast reached valid EOC; finish validating remaining tail on slow.
                    let mut tail = slow;
                    let mut rem = chain_len;
                    while let Some(n) = step_next(tail)? {
                        rem += 1;
                        if rem > max_steps {
                            return Err(FsError::Io);
                        }
                        tail = n;
                    }
                    break;
                }
            } else {
                break;
            }
        }

        // Pass 2: destructive reclamation over the validated acyclic chain.
        let mut cur = start;
        let mut first_err: Option<FsError> = None;
        for _ in 0..max_steps {
            let next_raw = match self.read_fat_entry_noalloc(cur) {
                Ok(v) => v,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    break;
                }
            };
            let next = if next_raw >= FAT32_EOC_MIN {
                None
            } else if self.geom.is_valid_cluster(next_raw) {
                Some(next_raw)
            } else {
                if first_err.is_none() {
                    first_err = Some(FsError::Io);
                }
                break;
            };
            let outcome = self.free_cluster_and_reconcile_locked(
                st,
                cur,
                ExpectedOldFatEntry::Exact(next_raw),
                allow_lfn_fault_reclaim,
            );
            match outcome {
                ClusterFreeOutcome::FreedClean | ClusterFreeOutcome::FreedRepaired(_) => {}
                ClusterFreeOutcome::Intact(e) | ClusterFreeOutcome::Faulted(e) => {
                    if matches!(outcome, ClusterFreeOutcome::Intact(_)) {
                        self.pending_reclaim_err.store(true, Ordering::Release);
                    }
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    break;
                }
            }
            match next {
                Some(n) => cur = n,
                None => break,
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn free_chain(&self, st: &mut Fat32State, start: u32) -> Result<(), FsError> {
        self.free_chain_noalloc(st, start)
    }

    fn flush_fsinfo_locked(&self, st: &mut Fat32State) -> Result<(), FsError> {
        if self.opts.readonly || !st.fsinfo_dirty {
            return Ok(());
        }
        // Allow reconciling FSInfo after confirmed-detach reclamation following
        // an LFN-only cleanup fault while still rejecting readonly volumes and
        // genuinely indeterminate on-disk ownership faults.
        self.require_reclaimable_for_confirmed_detach()?;
        let Some(fi_sec) = self.geom.fs_info_sector else {
            st.fsinfo_dirty = false;
            return Ok(());
        };
        let fi_off = u64::from(fi_sec) * u64::from(self.geom.bytes_per_sector);
        let mut fi = [0u8; 512];
        self.read_bytes(fi_off, &mut fi)?;
        if read_u32_le(&fi, 0) == FSINFO_LEAD_SIG
            && read_u32_le(&fi, 484) == FSINFO_STRUCT_SIG
            && read_u32_le(&fi, 508) == FSINFO_TRAIL_SIG
        {
            write_u32_le(&mut fi, 488, st.free_clusters.unwrap_or(FSINFO_UNKNOWN));
            write_u32_le(&mut fi, 492, st.next_free_hint);
            write_raw_bytes(
                self.dev.as_ref(),
                self.geom.dev_sector_size,
                self.geom.volume_bytes,
                fi_off,
                &fi,
                Some(&self.rmw_lock),
            )?;
        }
        st.fsinfo_dirty = false;
        Ok(())
    }

    fn read_dir_slot(&self, chain: &[u32], slot_idx: usize) -> Result<[u8; 32], FsError> {
        let slots_per_cluster = self.geom.cluster_size / DIR_ENTRY_SIZE;
        let ci = slot_idx / slots_per_cluster;
        let si = slot_idx % slots_per_cluster;
        let cluster = *chain.get(ci).ok_or(FsError::Io)?;
        let off = self.geom.cluster_byte_offset(cluster)? + (si * DIR_ENTRY_SIZE) as u64;
        let mut raw = [0u8; 32];
        self.read_bytes_noalloc(off, &mut raw)?;
        Ok(raw)
    }

    fn write_dir_slot(
        &self,
        chain: &[u32],
        slot_idx: usize,
        raw: &[u8; 32],
    ) -> Result<(), FsError> {
        let slots_per_cluster = self.geom.cluster_size / DIR_ENTRY_SIZE;
        let ci = slot_idx / slots_per_cluster;
        let si = slot_idx % slots_per_cluster;
        let cluster = *chain.get(ci).ok_or(FsError::Io)?;
        let off = self.geom.cluster_byte_offset(cluster)? + (si * DIR_ENTRY_SIZE) as u64;
        self.write_bytes(off, raw)
    }

    /// Scan all live directory entries in the directory starting at `dir_cluster`.
    fn scan_directory(&self, dir_cluster: u32) -> Result<Vec<ParsedDirEntry>, FsError> {
        let chain = self.collect_chain(dir_cluster)?;
        let slots_per_cluster = self.geom.cluster_size / DIR_ENTRY_SIZE;
        let mut cluster_buf = alloc_zero_vec(self.geom.cluster_size)?;
        let mut entries = Vec::new();

        let mut lfn_active = false;
        let mut lfn_expected_seq = 0u8;
        let mut lfn_checksum = 0u8;
        let mut lfn_first_slot = 0usize;
        let mut lfn_total_parts = 0usize;
        let mut lfn_parts = [[0xFFFFu16; 13]; MAX_LFN_ENTRIES];

        for (ci, &cluster) in chain.iter().enumerate() {
            let off = self.geom.cluster_byte_offset(cluster)?;
            self.read_bytes(off, &mut cluster_buf)?;

            for si in 0..slots_per_cluster {
                let slot_idx = ci * slots_per_cluster + si;
                let mut raw = [0u8; 32];
                raw.copy_from_slice(&cluster_buf[si * DIR_ENTRY_SIZE..(si + 1) * DIR_ENTRY_SIZE]);

                if raw[0] == 0x00 {
                    return Ok(entries);
                }
                if raw[0] == 0xE5 {
                    lfn_active = false;
                    continue;
                }

                let attr = raw[11];
                if attr == ATTR_LFN {
                    let ord = raw[0];
                    let seq = ord & 0x3F;
                    if (ord & 0x80) != 0
                        || raw[12] != 0
                        || raw[26] != 0
                        || raw[27] != 0
                        || seq == 0
                        || (seq as usize) > MAX_LFN_ENTRIES
                    {
                        lfn_active = false;
                        continue;
                    }
                    if (ord & 0x40) != 0 {
                        lfn_active = true;
                        lfn_total_parts = seq as usize;
                        lfn_expected_seq = seq;
                        lfn_checksum = raw[13];
                        lfn_first_slot = slot_idx;
                        lfn_parts[(seq - 1) as usize] = extract_lfn_units(&raw);
                        lfn_expected_seq -= 1;
                    } else if lfn_active && seq == lfn_expected_seq && raw[13] == lfn_checksum {
                        lfn_parts[(seq - 1) as usize] = extract_lfn_units(&raw);
                        lfn_expected_seq -= 1;
                    } else {
                        lfn_active = false;
                    }
                    continue;
                }

                // Skip volume label entries.
                if (attr & ATTR_VOLUME_ID) != 0 {
                    lfn_active = false;
                    continue;
                }

                let mut short_name = [0u8; 11];
                short_name.copy_from_slice(&raw[..11]);
                let nt_res = raw[12];

                let (name, first_slot) = if lfn_active
                    && lfn_expected_seq == 0
                    && short_name_checksum(&short_name) == lfn_checksum
                {
                    let mut utf16 = Vec::new();
                    utf16
                        .try_reserve_exact(lfn_total_parts * 13)
                        .map_err(|_| FsError::NoMem)?;
                    for part in &lfn_parts[..lfn_total_parts] {
                        utf16.extend_from_slice(part);
                    }
                    (decode_lfn_utf16(&utf16)?, lfn_first_slot)
                } else {
                    (decode_short_name(&short_name, nt_res)?, slot_idx)
                };
                lfn_active = false;

                let clus_hi = u32::from(read_u16_le(&raw, 20) & 0x0FFF);
                let clus_lo = u32::from(read_u16_le(&raw, 26));
                let first_cluster = (clus_hi << 16) | clus_lo;
                let size = read_u32_le(&raw, 28);

                if name.is_empty() || name.contains('/') || name.contains('\0') {
                    continue;
                }

                let ctime = dos_to_timespec(read_u16_le(&raw, 16), read_u16_le(&raw, 14), raw[13]);
                let mtime = dos_to_timespec(read_u16_le(&raw, 24), read_u16_le(&raw, 22), 0);
                let atime = dos_to_timespec(read_u16_le(&raw, 18), 0, 0);

                entries.try_reserve(1).map_err(|_| FsError::NoMem)?;
                entries.push(ParsedDirEntry {
                    name,
                    short_name,
                    attr,
                    first_cluster,
                    size,
                    first_slot,
                    short_slot: slot_idx,
                    atime,
                    mtime,
                    ctime,
                });
            }
        }
        Ok(entries)
    }

    /// Find or allocate contiguous free slots in `dir_ino`, extending
    /// the directory cluster chain if necessary, and write `slots` there.
    /// Returns `(first_slot, short_slot)`.
    fn insert_dir_slots(
        &self,
        st: &mut Fat32State,
        dir_ino: u64,
        slots: &[[u8; 32]],
    ) -> Result<(usize, usize), FsError> {
        st.dir_cache = None;
        let dir_cluster = st
            .metas
            .get(&dir_ino)
            .ok_or(FsError::NotFound)?
            .first_cluster;
        if !self.geom.is_valid_cluster(dir_cluster) || slots.is_empty() {
            return Err(FsError::Io);
        }
        let mut chain = self.collect_chain(dir_cluster)?;
        self.insert_dir_slots_with_chain(st, dir_ino, &mut chain, slots)
    }

    /// Like [`insert_dir_slots`], operating on a caller-owned directory cluster
    /// `chain` and updating `chain` in place if new clusters are appended so
    /// subsequent deletion/rollback steps can reuse `chain` with zero allocation.
    fn insert_dir_slots_with_chain(
        &self,
        st: &mut Fat32State,
        dir_ino: u64,
        chain: &mut Vec<u32>,
        slots: &[[u8; 32]],
    ) -> Result<(usize, usize), FsError> {
        st.dir_cache = None;
        if chain.is_empty() || slots.is_empty() {
            return Err(FsError::Io);
        }
        let needed = slots.len();
        let slots_per_cluster = self.geom.cluster_size / DIR_ENTRY_SIZE;
        let mut cluster_buf = alloc_zero_vec(self.geom.cluster_size)?;

        let mut run_start = 0usize;
        let mut run_len = 0usize;
        let mut found_start = None;
        let mut eod_slot: Option<usize> = None;
        let mut tainted_eod_slot: Option<usize> = None;
        // Track whether the immediately preceding directory slot across the
        // entire cluster chain is a live LFN record (`ATTR_LFN`). Never reuse
        // the slot immediately following an orphaned LFN sequence so a later
        // short-name creation (including after remount) can never inherit and
        // resurrect the orphaned LFN across a cluster or sector boundary.
        let mut prev_slot_was_lfn = false;

        'outer: for (ci, &cluster) in chain.iter().enumerate() {
            let off = self.geom.cluster_byte_offset(cluster)?;
            self.read_bytes(off, &mut cluster_buf)?;
            for si in 0..slots_per_cluster {
                let slot_idx = ci * slots_per_cluster + si;
                let lead = cluster_buf[si * DIR_ENTRY_SIZE];
                let attr = cluster_buf[si * DIR_ENTRY_SIZE + 11];
                let is_live_lfn = lead != 0x00 && lead != 0xE5 && attr == ATTR_LFN;
                if lead == 0x00 && eod_slot.is_none() {
                    eod_slot = Some(slot_idx);
                }
                if eod_slot.is_some() || lead == 0xE5 {
                    if prev_slot_was_lfn {
                        // Reserve this slot as a permanent `0xE5` separator
                        // after the preceding orphaned LFN slot.
                        if eod_slot == Some(slot_idx) {
                            tainted_eod_slot = Some(slot_idx);
                        }
                        run_len = 0;
                        prev_slot_was_lfn = false;
                        continue;
                    }
                    if run_len == 0 {
                        run_start = slot_idx;
                    }
                    run_len += 1;
                    if run_len >= needed {
                        found_start = Some(run_start);
                        break 'outer;
                    }
                    prev_slot_was_lfn = false;
                } else {
                    run_len = 0;
                    prev_slot_was_lfn = is_live_lfn;
                }
            }
        }

        let prev_tail = *chain.last().ok_or(FsError::Io)?;
        let mut first_new: Option<u32> = None;

        let start_slot = if let Some(s) = found_start {
            s
        } else {
            // Allocate enough new zeroed clusters at the tail of the directory,
            // pre-reserving `chain` and rolling back every newly allocated cluster
            // if ENOSPC/NoMem/Io occurs midway.
            let total_existing_slots = chain.len() * slots_per_cluster;
            let start = if run_len > 0 && run_start + run_len == total_existing_slots {
                run_start
            } else if prev_slot_was_lfn {
                // Final physical slot of the existing directory chain is a live
                // orphaned LFN record: reserve slot 0 of the newly appended
                // cluster as a permanent `0xE5` separator so `scan_directory`
                // cannot join the orphaned LFN across the cluster boundary onto
                // the newly inserted entry.
                tainted_eod_slot = Some(total_existing_slots);
                total_existing_slots + 1
            } else {
                total_existing_slots
            };
            let missing_slots = (start + needed).saturating_sub(total_existing_slots);
            let extra_clusters = missing_slots.div_ceil(slots_per_cluster);
            chain
                .try_reserve(extra_clusters)
                .map_err(|_| FsError::NoMem)?;

            if let Some(dir) = st.metas.get_mut(&dir_ino) {
                dir.tail_cluster = None;
            }
            for _ in 0..extra_clusters {
                let new_cluster = match self.alloc_cluster(st, true) {
                    Ok(c) => c,
                    Err(e) => {
                        let (fat0_ok, tail_res) =
                            self.write_fat_entry_report_fat0(prev_tail, FAT32_EOC_WRITE);
                        let tail_confirmed = tail_res.is_ok()
                            || fat0_ok
                            || self
                                .read_fat_entry_noalloc(prev_tail)
                                .is_ok_and(|v| v >= FAT32_EOC_MIN);
                        if tail_confirmed {
                            if let Some(first_c) = first_new {
                                if self.free_chain_noalloc(st, first_c).is_err() {
                                    self.mark_io_faulted();
                                }
                            }
                        } else {
                            self.mark_io_faulted();
                        }
                        return Err(e);
                    }
                };
                let last = *chain.last().ok_or(FsError::Io)?;
                if let Err(e) = self.write_fat_entry(last, new_cluster) {
                    // Restore `prev_tail` to EOC FIRST before reclaiming ANY
                    // newly allocated clusters so a partially linked cluster
                    // cannot remain referenced by the directory chain after free.
                    let (fat0_ok, tail_res) =
                        self.write_fat_entry_report_fat0(prev_tail, FAT32_EOC_WRITE);
                    let tail_confirmed = tail_res.is_ok()
                        || fat0_ok
                        || self
                            .read_fat_entry_noalloc(prev_tail)
                            .is_ok_and(|v| v >= FAT32_EOC_MIN);
                    if tail_confirmed {
                        let first_freed_ok = match first_new {
                            Some(first_c) => self.free_chain_noalloc(st, first_c).is_ok(),
                            None => true,
                        };
                        if !first_freed_ok {
                            // A failed predecessor in `first_new` may still reference
                            // `new_cluster`; do not free `new_cluster` independently.
                            self.mark_io_faulted();
                        } else {
                            // Free `new_cluster` only if not already freed via `first_new`.
                            match self.read_fat_entry_noalloc(new_cluster) {
                                Ok(v) if v == FAT32_FREE => {}
                                Ok(_) => {
                                    if self.free_chain_noalloc(st, new_cluster).is_err() {
                                        self.mark_io_faulted();
                                    }
                                }
                                Err(_) => {
                                    self.mark_io_faulted();
                                }
                            }
                        }
                    } else {
                        self.mark_io_faulted();
                    }
                    return Err(e);
                }
                if first_new.is_none() {
                    first_new = Some(new_cluster);
                }
                chain.push(new_cluster);
            }
            start
        };

        // If we are about to write at or past the old end-of-directory sentinel,
        // pre-zero ALL intervening slots `(old_eod + 1)..=last_prezero_slot`
        // (including `next_slot` when within the current chain) BEFORE modifying
        // `old_eod` or any live directory slots so stale records beyond `old_eod`
        // can NEVER become visible on crash or multi-slot LFN rollback. Any
        // write error preserves the error and rolls back appended clusters.
        let next_slot = start_slot + needed;
        if let Some(old_eod) = eod_slot {
            if next_slot > old_eod {
                let chain_slots = chain.len() * slots_per_cluster;
                let last_prezero = next_slot.min(chain_slots.saturating_sub(1));
                let zero_slot = [0u8; 32];
                for zslot in (old_eod + 1)..=last_prezero {
                    if let Err(e) = self.write_dir_slot(chain, zslot, &zero_slot) {
                        if let Some(first_c) = first_new {
                            let (fat0_ok, tail_res) =
                                self.write_fat_entry_report_fat0(prev_tail, FAT32_EOC_WRITE);
                            let tail_confirmed = tail_res.is_ok()
                                || fat0_ok
                                || self
                                    .read_fat_entry_noalloc(prev_tail)
                                    .is_ok_and(|v| v >= FAT32_EOC_MIN);
                            if !tail_confirmed || self.free_chain_noalloc(st, first_c).is_err() {
                                self.mark_io_faulted();
                            }
                        }
                        return Err(e);
                    }
                }
            }
        }

        if let Some(sep_slot) = tainted_eod_slot {
            if sep_slot < start_slot {
                let mut sep_bytes = [0u8; 32];
                sep_bytes[0] = 0xE5;
                if let Err(e) = self.write_dir_slot(chain, sep_slot, &sep_bytes) {
                    if let Some(first_c) = first_new {
                        let (fat0_ok, tail_res) =
                            self.write_fat_entry_report_fat0(prev_tail, FAT32_EOC_WRITE);
                        let tail_confirmed = tail_res.is_ok()
                            || fat0_ok
                            || self
                                .read_fat_entry_noalloc(prev_tail)
                                .is_ok_and(|v| v >= FAT32_EOC_MIN);
                        if !tail_confirmed || self.free_chain_noalloc(st, first_c).is_err() {
                            self.mark_io_faulted();
                        }
                    }
                    return Err(e);
                }
            }
        }

        // Write LFN entries first and the 8.3 entry last so crash readers never
        // observe a dangling 8.3 entry without its LFN. On any write error,
        // verify/tombstone the failing slot `i` AND `0..i` (restoring `0x00` if
        // the original end-of-directory sentinel was overwritten), restore
        // `prev_tail` before freeing any appended clusters, and transition the
        // filesystem into fail-closed `io_faulted` if ANY rollback confirmation
        // fails so callers never reclaim a cluster that could still be referenced.
        for (i, slot) in slots.iter().enumerate() {
            if let Err(e) = self.write_dir_slot(chain, start_slot + i, slot) {
                let mut rollback_confirmed = true;
                let restore_slot = |slot_pos: usize| -> bool {
                    let is_old_eod = eod_slot == Some(slot_pos);
                    if is_old_eod {
                        if self
                            .read_dir_slot(chain, slot_pos)
                            .is_ok_and(|v| v[0] == 0x00)
                        {
                            return true;
                        }
                        let zero = [0u8; 32];
                        self.write_dir_slot(chain, slot_pos, &zero).is_ok()
                            || self
                                .read_dir_slot(chain, slot_pos)
                                .is_ok_and(|v| v[0] == 0x00)
                    } else {
                        match self.read_dir_slot(chain, slot_pos) {
                            Ok(verify) if verify[0] == 0xE5 || verify[0] == 0x00 => true,
                            Ok(mut verify) => {
                                verify[0] = 0xE5;
                                self.write_dir_slot(chain, slot_pos, &verify).is_ok()
                                    || self
                                        .read_dir_slot(chain, slot_pos)
                                        .is_ok_and(|v| v[0] == 0xE5 || v[0] == 0x00)
                            }
                            Err(_) => {
                                let mut dead = [0u8; 32];
                                dead[0] = 0xE5;
                                self.write_dir_slot(chain, slot_pos, &dead).is_ok()
                                    || self
                                        .read_dir_slot(chain, slot_pos)
                                        .is_ok_and(|v| v[0] == 0xE5 || v[0] == 0x00)
                            }
                        }
                    }
                };
                if !restore_slot(start_slot + i) {
                    rollback_confirmed = false;
                }
                for j in (0..i).rev() {
                    if !restore_slot(start_slot + j) {
                        rollback_confirmed = false;
                    }
                }
                if let Some(first_c) = first_new {
                    let (fat0_ok, tail_res) =
                        self.write_fat_entry_report_fat0(prev_tail, FAT32_EOC_WRITE);
                    let tail_confirmed = tail_res.is_ok()
                        || fat0_ok
                        || self
                            .read_fat_entry_noalloc(prev_tail)
                            .is_ok_and(|v| v >= FAT32_EOC_MIN);
                    if tail_confirmed && rollback_confirmed {
                        if self.free_chain_noalloc(st, first_c).is_err() {
                            rollback_confirmed = false;
                        }
                    } else {
                        rollback_confirmed = false;
                    }
                }
                if !rollback_confirmed {
                    self.mark_io_faulted();
                }
                return Err(e);
            }
        }

        Ok((start_slot, start_slot + needed - 1))
    }

    /// Allocation-free deletion of directory slots `[first_slot..=short_slot]`
    /// using a pre-collected directory cluster `chain`.
    ///
    /// Returns `(short_slot_outcome, result)` with an explicit three-state
    /// outcome for the live 8.3 short slot:
    /// - `SlotDeleteOutcome::Intact`: confirmed live on disk (`slot[0] != 0xE5`).
    /// - `SlotDeleteOutcome::Deleted`: confirmed tombstoned (`0xE5`) on disk;
    ///   ONLY this state authorizes cluster reclamation and committed removal.
    /// - `SlotDeleteOutcome::Unknown`: short-slot write failed AND allocation-free
    ///   verification read also failed; callers MUST NOT free clusters or claim
    ///   definitive removal, and rename MUST NOT roll back the new destination.
    fn mark_slots_deleted_in_chain_tracked(
        &self,
        chain: &[u32],
        first_slot: usize,
        short_slot: usize,
    ) -> (SlotDeleteOutcome, Result<(), FsError>) {
        let mut short_outcome = SlotDeleteOutcome::Intact;
        // Delete the 8.3 slot first so the entry disappears atomically from
        // concurrent/crash readers before wiping LFN slots.
        for slot_idx in (first_slot..=short_slot).rev() {
            let mut raw = match self.read_dir_slot(chain, slot_idx) {
                Ok(r) => r,
                Err(e) => return (short_outcome, Err(e)),
            };
            raw[0] = 0xE5;
            if let Err(e) = self.write_dir_slot(chain, slot_idx, &raw) {
                if slot_idx == short_slot {
                    let verified = match self.read_dir_slot(chain, short_slot) {
                        Ok(v) if v[0] == 0xE5 => SlotDeleteOutcome::Deleted,
                        Ok(_) => SlotDeleteOutcome::Intact,
                        Err(_) => SlotDeleteOutcome::Unknown,
                    };
                    return (verified, Err(e));
                }
                return (short_outcome, Err(e));
            }
            if slot_idx == short_slot {
                short_outcome = SlotDeleteOutcome::Deleted;
            }
        }
        (short_outcome, Ok(()))
    }

    /// Persist updated metadata (`first_cluster`, `size`, `attr`, timestamps) to
    /// an inode's on-disk 8.3 directory entry, using the cached parent-slot
    /// cluster instead of re-walking the entire parent directory chain.
    fn write_back_dir_entry_report_disk(
        &self,
        meta: &mut Fat32InodeMeta,
    ) -> (bool, Result<(), FsError>) {
        if let Err(e) = self.require_writable() {
            return (false, Err(e));
        }
        if meta.is_root || meta.unlinked {
            return (false, Ok(()));
        }
        let slots_per_cluster = self.geom.cluster_size / DIR_ENTRY_SIZE;
        let slot_ci = meta.short_slot / slots_per_cluster;
        let in_cluster_off = (meta.short_slot % slots_per_cluster) * DIR_ENTRY_SIZE;
        let slot_cluster = match meta.parent_slot_cluster {
            Some(c) if self.geom.is_valid_cluster(c) => c,
            _ => {
                let resolved =
                    match self.resolve_cluster_range(meta.parent_cluster, None, slot_ci, 1) {
                        Ok((r, _)) => r,
                        Err(e) => return (false, Err(e)),
                    };
                let Some(&c) = resolved.first() else {
                    return (false, Err(FsError::Io));
                };
                meta.parent_slot_cluster = Some(c);
                c
            }
        };
        let off = match self.geom.cluster_byte_offset(slot_cluster) {
            Ok(base) => base + in_cluster_off as u64,
            Err(e) => return (false, Err(e)),
        };
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        if let Err(e) = self.read_bytes_noalloc(off, &mut raw) {
            return (false, Err(e));
        }
        raw[11] = meta.attr;
        let (cdate, ctime_dos, ctenths) = timespec_to_dos(meta.ctime);
        let (mdate, mtime_dos, _) = timespec_to_dos(meta.mtime);
        let (adate, _, _) = timespec_to_dos(meta.atime);
        raw[13] = ctenths;
        write_u16_le(&mut raw, 14, ctime_dos);
        write_u16_le(&mut raw, 16, cdate);
        write_u16_le(&mut raw, 18, adate);
        write_u16_le(&mut raw, 20, ((meta.first_cluster >> 16) & 0x0FFF) as u16);
        write_u16_le(&mut raw, 22, mtime_dos);
        write_u16_le(&mut raw, 24, mdate);
        write_u16_le(&mut raw, 26, (meta.first_cluster & 0xFFFF) as u16);
        write_u32_le(&mut raw, 28, if meta.is_dir { 0 } else { meta.size });
        let mut write_submitted = false;
        let res = {
            let mut scratch = self.rmw_lock.lock();
            write_raw_bytes_with_scratch_tracked(
                self.dev.as_ref(),
                self.geom.dev_sector_size,
                self.geom.volume_bytes,
                off,
                &raw,
                scratch.dev_sec.as_mut_slice(),
                &mut write_submitted,
            )
        };
        (write_submitted, res)
    }

    /// Centralize truncate directory-entry rollback when a metadata writeback or
    /// subsequent cluster-free fails, keeping cached metadata aligned with disk
    /// and recording `pending_reclaim_err` vs `mark_io_faulted()` accurately.
    fn restore_truncate_dir_entry(
        &self,
        meta: &mut Fat32InodeMeta,
        restore_size: u32,
        restore_first_cluster: u32,
        restore_mtime: TimeSpec,
        restore_ctime: TimeSpec,
        on_disk_first_cluster: u32,
        prev_write_submitted: bool,
    ) {
        let committed_mtime = meta.mtime;
        let committed_ctime = meta.ctime;
        meta.size = restore_size;
        meta.first_cluster = restore_first_cluster;
        meta.mtime = restore_mtime;
        meta.ctime = restore_ctime;
        if !prev_write_submitted {
            return;
        }
        let (restore_submitted, restore_res) = self.write_back_dir_entry_report_disk(meta);
        if restore_res.is_err() {
            if !restore_submitted && on_disk_first_cluster == 0 && restore_first_cluster != 0 {
                // On-disk directory entry still records 0 (with its committed
                // timestamps) while the chain head remains intact on FAT0; keep
                // cache aligned with disk and block clean shutdown.
                meta.first_cluster = 0;
                meta.mtime = committed_mtime;
                meta.ctime = committed_ctime;
                self.pending_reclaim_err.store(true, Ordering::Release);
            } else {
                // Disk may hold stale/modified metadata that could not be
                // restored cleanly; escalate fail-closed.
                self.mark_io_faulted();
            }
        }
    }

    /// Restore a predecessor FAT link `prev -> next` during truncate rollback,
    /// reconciling secondary FAT copies if FAT0 holds `next` or EOC, recording
    /// `pending_reclaim_err` if `prev` remains EOC (tail known-intact orphaned),
    /// or faulting closed on ambiguous/divergent mirror state.
    fn restore_fat_link_or_record_fault(&self, prev: u32, next: u32) {
        if self.write_fat_entry(prev, next).is_err() {
            match self.read_fat_entry_noalloc(prev) {
                Ok(v) if v == next => {
                    if self.write_fat_mirrors_only(prev, next, false).is_err() {
                        self.mark_io_faulted();
                    }
                }
                Ok(v) if v >= FAT32_EOC_MIN => {
                    if self.write_fat_mirrors_only(prev, v, false).is_err() {
                        self.mark_io_faulted();
                    }
                    self.pending_reclaim_err.store(true, Ordering::Release);
                }
                _ => {
                    self.mark_io_faulted();
                }
            }
        }
    }

    fn write_back_dir_entry(&self, meta: &mut Fat32InodeMeta) -> Result<(), FsError> {
        self.write_back_dir_entry_report_disk(meta).1
    }

    /// Resolve or instantiate an [`Arc<Fat32Inode>`] for a parsed directory entry.
    fn get_or_insert_inode_locked(
        &self,
        st: &mut Fat32State,
        parent_cluster: u32,
        entry: &ParsedDirEntry,
    ) -> Result<Arc<Fat32Inode>, FsError> {
        let loc = DirEntryLoc {
            parent_cluster,
            short_slot: entry.short_slot,
        };
        let ino = if let Some(&existing_ino) = st.loc_to_ino.get(&loc) {
            existing_ino
        } else {
            self.allocate_noncolliding_ino_locked(
                st,
                None,
                make_slot_ino(parent_cluster, entry.short_slot),
            )?
        };

        if let Some(weak) = st.inodes.get(&ino) {
            if let Some(arc) = weak.upgrade() {
                return Ok(arc);
            }
        }

        let is_dir = (entry.attr & ATTR_DIRECTORY) != 0;
        st.reserve_inode(
            ino,
            &loc,
            (is_dir && entry.first_cluster != 0).then_some(entry.first_cluster),
        )?;
        let weak_fs = self.self_ref.lock().clone().ok_or(FsError::Io)?;
        let inode = Arc::try_new(Fat32Inode {
            published: AtomicBool::new(false),
            fs: weak_fs,
            fs_id: self.fs_id,
            ino,
            is_dir,
            io_lock: RwLock::new(()),
        })
        .map_err(|_| FsError::NoMem)?;

        let meta = Fat32InodeMeta {
            ino,
            is_root: false,
            is_dir,
            attr: entry.attr,
            first_cluster: entry.first_cluster,
            size: if is_dir { 0 } else { entry.size },
            parent_cluster,
            first_slot: entry.first_slot,
            short_slot: entry.short_slot,
            atime: entry.atime,
            mtime: entry.mtime,
            ctime: entry.ctime,
            unlinked: false,
            deleted_name: None,
            deleted_parent: None,
            cluster_cursor: None,
            tail_cluster: None,
            parent_slot_cluster: None,
        };

        st.metas.try_insert(ino, meta).map_err(|_| FsError::NoMem)?;
        st.bind_loc_ino(loc, ino)?;
        st.inodes
            .try_insert(ino, Arc::downgrade(&inode))
            .map_err(|_| FsError::NoMem)?;
        if is_dir && entry.first_cluster != 0 {
            st.dir_info
                .try_insert(
                    entry.first_cluster,
                    DirParentInfo {
                        parent_cluster,
                        first_slot: entry.first_slot,
                        short_slot: entry.short_slot,
                        ino,
                        attr: entry.attr,
                        atime: entry.atime,
                        mtime: entry.mtime,
                        ctime: entry.ctime,
                    },
                )
                .map_err(|_| FsError::NoMem)?;
        }
        inode.published.store(true, Ordering::Release);
        Ok(inode)
    }

    /// Select an inode number that does not collide with any live, retiring,
    /// or `loc_to_ino`-preserved inode identity.
    fn allocate_noncolliding_ino_locked(
        &self,
        st: &Fat32State,
        preferred: Option<u64>,
        slot_candidate: u64,
    ) -> Result<u64, FsError> {
        if let Some(pref) = preferred {
            if !st.ino_is_reserved(pref) {
                return Ok(pref);
            }
        }
        if !st.ino_is_reserved(slot_candidate) {
            return Ok(slot_candidate);
        }
        loop {
            let dyn_ino = self
                .next_dynamic_ino
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
                .map_err(|_| FsError::NoMem)?;
            if !st.ino_is_reserved(dyn_ino) {
                return Ok(dyn_ino);
            }
        }
    }

    /// Resolve an [`Arc<Fat32Inode>`] for a directory identified by its
    /// `first_cluster`, reconstructing it from `dir_info` or grandparent scan
    /// even if intermediate `Arc<Fat32Inode>` handles were already dropped.
    fn resolve_dir_inode_by_cluster_locked(
        &self,
        st: &mut Fat32State,
        target_cluster: u32,
    ) -> Result<Arc<Fat32Inode>, FsError> {
        if target_cluster == 0 || target_cluster == self.geom.root_cluster {
            return self.root_inode.lock().as_ref().cloned().ok_or(FsError::Io);
        }
        if !self.geom.is_valid_cluster(target_cluster) {
            return Err(FsError::Io);
        }
        // Fast path: live cached inode.
        for (&ino, meta) in st.metas.iter() {
            if meta.is_dir && !meta.unlinked && meta.first_cluster == target_cluster {
                if let Some(weak) = st.inodes.get(&ino) {
                    if let Some(arc) = weak.upgrade() {
                        return Ok(arc);
                    }
                }
            }
        }
        // Reconstruct from remembered directory parent metadata when available.
        if let Some(info) = st.dir_info.get(&target_cluster).cloned() {
            let loc = DirEntryLoc {
                parent_cluster: info.parent_cluster,
                short_slot: info.short_slot,
            };
            let ino = if let Some(&existing) = st.loc_to_ino.get(&loc) {
                existing
            } else {
                self.allocate_noncolliding_ino_locked(
                    st,
                    Some(info.ino),
                    make_slot_ino(info.parent_cluster, info.short_slot),
                )?
            };
            st.reserve_inode(ino, &loc, None)?;
            let weak_fs = self.self_ref.lock().clone().ok_or(FsError::Io)?;
            let inode = Arc::try_new(Fat32Inode {
                published: AtomicBool::new(false),
                fs: weak_fs,
                fs_id: self.fs_id,
                ino,
                is_dir: true,
                io_lock: RwLock::new(()),
            })
            .map_err(|_| FsError::NoMem)?;
            let meta = Fat32InodeMeta {
                ino,
                is_root: false,
                is_dir: true,
                attr: info.attr,
                first_cluster: target_cluster,
                size: 0,
                parent_cluster: info.parent_cluster,
                first_slot: info.first_slot,
                short_slot: info.short_slot,
                atime: info.atime,
                mtime: info.mtime,
                ctime: info.ctime,
                unlinked: false,
                deleted_name: None,
                deleted_parent: None,
                cluster_cursor: None,
                tail_cluster: None,
                parent_slot_cluster: None,
            };
            st.metas.try_insert(ino, meta).map_err(|_| FsError::NoMem)?;
            st.bind_loc_ino(loc, ino)?;
            st.inodes
                .try_insert(ino, Arc::downgrade(&inode))
                .map_err(|_| FsError::NoMem)?;
            if let Some(di) = st.dir_info.get_mut(&target_cluster) {
                di.ino = ino;
            }
            inode.published.store(true, Ordering::Release);
            return Ok(inode);
        }
        // Fallback: inspect `..` inside `target_cluster` to find its grandparent,
        // then scan the grandparent to recover the directory's slot entry.
        let child_entries = self.scan_directory(target_cluster)?;
        let grandparent_cluster = child_entries
            .iter()
            .find(|e| e.name == "..")
            .map(|e| {
                if e.first_cluster == 0 {
                    self.geom.root_cluster
                } else {
                    e.first_cluster
                }
            })
            .ok_or(FsError::NotFound)?;
        let gp_entries = self.scan_directory(grandparent_cluster)?;
        let found = gp_entries
            .iter()
            .find(|e| (e.attr & ATTR_DIRECTORY) != 0 && e.first_cluster == target_cluster)
            .ok_or(FsError::NotFound)?;
        self.get_or_insert_inode_locked(st, grandparent_cluster, found)
    }

    fn require_dir_cluster_locked(
        &self,
        st: &Fat32State,
        inode: &Arc<dyn Inode>,
    ) -> Result<u32, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let meta = st.metas.get(&inode.ino()).ok_or(FsError::NotFound)?;
        if !meta.is_dir {
            return Err(FsError::NotDir);
        }
        if meta.unlinked {
            return Err(FsError::NotFound);
        }
        if !self.geom.is_valid_cluster(meta.first_cluster) {
            return Err(FsError::Io);
        }
        Ok(meta.first_cluster)
    }

    /// Check whether `ancestor_cluster` is an ancestor of `dir_cluster` (for rename cycle prevention).
    fn is_ancestor_dir(
        &self,
        ancestor_cluster: u32,
        mut cur_cluster: u32,
    ) -> Result<bool, FsError> {
        let max_depth = self.geom.data_clusters.min(4096);
        for _ in 0..max_depth {
            if cur_cluster == ancestor_cluster {
                return Ok(true);
            }
            if cur_cluster == self.geom.root_cluster || cur_cluster == 0 {
                return Ok(false);
            }
            let entries = self.scan_directory(cur_cluster)?;
            let dotdot = entries.iter().find(|e| e.name == "..");
            match dotdot {
                Some(e) => {
                    let parent = if e.first_cluster == 0 {
                        self.geom.root_cluster
                    } else {
                        e.first_cluster
                    };
                    if parent == cur_cluster {
                        return Ok(false);
                    }
                    cur_cluster = parent;
                }
                None => return Ok(false),
            }
        }
        Err(FsError::Io)
    }

    /// Allocate `extra` clusters into a detached chain (`new[0] -> ... -> new[extra-1] -> EOC`)
    /// with `zero_fill = false`, WITHOUT linking them onto the file's chain yet.
    ///
    /// Keeping the new chain detached until out-of-lock zero-fill (and payload
    /// write) completes ensures that an I/O or allocation failure cleanly rolls
    /// back and frees the detached chain rather than leaving uninitialized
    /// clusters attached to the file or leaking clusters on retry.
    fn alloc_detached_cluster_chain_locked(
        &self,
        st: &mut Fat32State,
        extra: usize,
    ) -> Result<mm::AdmittedVec<u32>, FsError> {
        let mut newly_allocated = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
        if extra == 0 {
            return Ok(newly_allocated);
        }
        newly_allocated
            .try_reserve_exact(extra)
            .map_err(|_| FsError::NoMem)?;

        let mut prev: Option<u32> = None;
        for _ in 0..extra {
            let new_c = match self.alloc_cluster(st, false) {
                Ok(c) => c,
                Err(e) => {
                    let _ = self.free_chain_slice(st, &newly_allocated);
                    return Err(e);
                }
            };
            if let Some(last) = prev {
                if let Err(e) = self.write_fat_entry(last, new_c) {
                    let _ = self.free_chain_slice(st, &[new_c]);
                    let _ = self.free_chain_slice(st, &newly_allocated);
                    return Err(e);
                }
            }
            prev = Some(new_c);
            let _ = newly_allocated.push_reserved(new_c);
        }
        Ok(newly_allocated)
    }

    /// Link a previously zeroed detached cluster chain `new_clusters` onto
    /// `old_tail` (or publish `meta.first_cluster` for an empty file).
    /// Restores `old_tail -> EOC` and frees `new_clusters` ONLY when FAT0 is
    /// confirmed back at `EOC`, preventing cross-linked files on double failure.
    fn attach_detached_chain_locked(
        &self,
        st: &mut Fat32State,
        ino: u64,
        old_tail: Option<(usize, u32)>,
        new_clusters: &[u32],
    ) -> Result<(), FsError> {
        let Some(&first_new) = new_clusters.first() else {
            return Ok(());
        };
        let last_new = *new_clusters.last().expect("non-empty new_clusters");
        if let Some((tail_idx, tail_c)) = old_tail {
            // A failed link and rollback can still change the chain on disk.
            if let Some(meta) = st.metas.get_mut(&ino) {
                meta.tail_cluster = None;
            }
            let (_fat0_linked, res) = self.write_fat_entry_report_fat0(tail_c, first_new);
            if let Err(e) = res {
                // Even if `fat0_linked` is false, a short sector write may have
                // persisted `tail_c -> first_new` on FAT0. Unconditionally
                // confirm `tail_c -> EOC` on FAT0 BEFORE freeing `new_clusters`
                // so a double failure can never cross-link files.
                let safe_to_free = self.write_fat_entry_report_fat0(tail_c, FAT32_EOC_WRITE).0;
                if safe_to_free {
                    let _ = self.free_chain_slice(st, new_clusters);
                }
                return Err(e);
            }
            if let Some(meta) = st.metas.get_mut(&ino) {
                meta.tail_cluster = Some((tail_idx + new_clusters.len(), last_new));
            }
        } else if let Some(meta) = st.metas.get_mut(&ino) {
            meta.first_cluster = first_new;
            meta.tail_cluster = Some((new_clusters.len() - 1, last_new));
        }
        Ok(())
    }

    /// Best-effort rollback of `new_clusters` attached to `ino` when a
    /// subsequent step fails. Preserves concurrent `setattr` timestamps and
    /// refuses to free clusters unless the on-disk directory entry and FAT0
    /// tail EOC are confirmed reverted first (never cross-linking files).
    #[allow(clippy::too_many_arguments)]
    fn rollback_attached_chain_locked(
        &self,
        st: &mut Fat32State,
        ino: u64,
        orig_first: u32,
        orig_size: u32,
        attach_tail: Option<(usize, u32)>,
        new_clusters: &[u32],
        dir_entry_may_be_dirty: bool,
    ) {
        let mut safe_to_free = true;
        if let Some(meta) = st.metas.get_mut(&ino) {
            meta.first_cluster = orig_first;
            meta.size = orig_size;
            meta.cluster_cursor = None;
            meta.tail_cluster = None;
            if dir_entry_may_be_dirty && self.write_back_dir_entry(meta).is_err() {
                // A short sector write may have persisted the new first_cluster
                // or size on disk; do NOT free `new_clusters` unless the
                // on-disk entry is confirmed restored.
                safe_to_free = false;
            }
        }
        if safe_to_free && !new_clusters.is_empty() {
            let tail_reverted = match attach_tail {
                Some((_, tail_c)) => self.write_fat_entry_report_fat0(tail_c, FAT32_EOC_WRITE).0,
                None => true,
            };
            if tail_reverted {
                let _ = self.free_chain_slice(st, new_clusters);
            }
        }
    }

    /// Trim a cluster chain from `chain.len()` down to `needed_clusters` in
    /// tail-to-head order (`prev -> EOC`, then free `last`).
    ///
    /// Tail-to-head trimming guarantees that if any transient FAT write error
    /// interrupts shrinking, every remaining unfreed cluster stays reachable
    /// from `first_cluster` so retrying `truncate` cleanly finishes reclaiming
    /// them without orphaning clusters.
    fn trim_chain_tail_to_head_locked(
        &self,
        st: &mut Fat32State,
        chain: &[u32],
        needed_clusters: usize,
    ) -> Result<(), FsError> {
        if chain.len() <= needed_clusters {
            return Ok(());
        }
        for idx in (needed_clusters..chain.len()).rev() {
            if idx > 0 {
                let (eoc_fat0, eoc_res) =
                    self.write_fat_entry_report_fat0(chain[idx - 1], FAT32_EOC_WRITE);
                if let Err(e) = eoc_res {
                    // Even when `eoc_fat0 == false`, a short FAT0 write may have
                    // persisted `EOC` before failing. Re-read FAT0 (evicted on
                    // error) and restore `chain[idx - 1] -> chain[idx]` unless
                    // FAT0 is confirmed to still link to `chain[idx]`.
                    let prev_still_linked = !eoc_fat0
                        && self
                            .read_fat_entry(chain[idx - 1])
                            .is_ok_and(|v| v == chain[idx]);
                    if !prev_still_linked {
                        self.restore_fat_link_or_record_fault(chain[idx - 1], chain[idx]);
                    }
                    return Err(e);
                }
            }
            match self.free_cluster_and_reconcile_locked(
                st,
                chain[idx],
                ExpectedOldFatEntry::Eoc,
                false,
            ) {
                ClusterFreeOutcome::FreedClean | ClusterFreeOutcome::FreedRepaired(_) => {}
                ClusterFreeOutcome::Intact(e) => {
                    if idx > 0 {
                        self.restore_fat_link_or_record_fault(chain[idx - 1], chain[idx]);
                    }
                    return Err(e);
                }
                ClusterFreeOutcome::Faulted(e) => {
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn truncate_with_io_lock(&self, ino: u64, new_len: u64) -> Result<(), FsError> {
        self.require_writable()?;
        let new_size = u32::try_from(new_len).map_err(|_| FsError::Invalid)?;
        let cs = self.geom.cluster_size;
        let needed_clusters = if new_size == 0 {
            0usize
        } else {
            (u64::from(new_size).div_ceil(cs as u64)) as usize
        };

        let mut new_clusters = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
        let mut existing_zero_clusters = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
        let mut attach_tail: Option<(usize, u32)> = None;
        let mut partial_zero: Option<(u32, usize, usize)> = None;
        let mut shrink_done = false;
        let orig_first: u32;
        let orig_size: u32;

        {
            let mut st = self.state.lock();
            let (is_dir, old_size, first_cluster, old_cursor, tail_cluster) = {
                let meta = st.metas.get(&ino).ok_or(FsError::NotFound)?;
                (
                    meta.is_dir,
                    meta.size,
                    meta.first_cluster,
                    meta.cluster_cursor,
                    meta.tail_cluster,
                )
            };
            if is_dir {
                return Err(FsError::IsDir);
            }
            orig_first = first_cluster;
            orig_size = old_size;

            if new_size <= old_size {
                if first_cluster != 0 {
                    // Validate the FULL chain for cycles (e.g. `A -> B -> A`)
                    // BEFORE mutating any FAT entry; clear cached hints on
                    // failure so a subsequent append cannot bypass validation
                    // via a stale `tail_cluster`.
                    let chain = match self.collect_chain(first_cluster) {
                        Ok(c) => c,
                        Err(e) => {
                            if let Some(meta) = st.metas.get_mut(&ino) {
                                meta.cluster_cursor = None;
                                meta.tail_cluster = None;
                            }
                            return Err(e);
                        }
                    };
                    if needed_clusters == 0 {
                        // First commit `size = 0` on disk while keeping
                        // `first_cluster` pointing to the chain so readers
                        // immediately see EOF = 0, then trim tail-to-head down
                        // to 1 cluster, then clear `first_cluster = 0` on disk,
                        // then free `chain[0]`. Any transient error before the
                        // final step leaves unfreed clusters reachable on retry.
                        let now = TimeSpec::realtime_now();
                        {
                            let meta = st.metas.get_mut(&ino).ok_or(FsError::NotFound)?;
                            meta.cluster_cursor = None;
                            meta.tail_cluster = None;
                            if meta.size != 0 {
                                let prev_mtime = meta.mtime;
                                let prev_ctime = meta.ctime;
                                meta.size = 0;
                                meta.mtime = now;
                                meta.ctime = now;
                                let (disk_touched, wb_res) =
                                    self.write_back_dir_entry_report_disk(meta);
                                if let Err(e) = wb_res {
                                    self.restore_truncate_dir_entry(
                                        meta,
                                        old_size,
                                        first_cluster,
                                        prev_mtime,
                                        prev_ctime,
                                        first_cluster,
                                        disk_touched,
                                    );
                                    return Err(e);
                                }
                            }
                        }
                        if chain.len() > 1 {
                            self.trim_chain_tail_to_head_locked(&mut st, &chain, 1)?;
                        }
                        let (pre_zero_mtime, pre_zero_ctime) = {
                            let meta = st.metas.get_mut(&ino).ok_or(FsError::NotFound)?;
                            let prev_mtime = meta.mtime;
                            let prev_ctime = meta.ctime;
                            meta.first_cluster = 0;
                            meta.mtime = now;
                            meta.ctime = now;
                            let (disk_touched, wb_res) =
                                self.write_back_dir_entry_report_disk(meta);
                            if let Err(e) = wb_res {
                                self.restore_truncate_dir_entry(
                                    meta,
                                    0,
                                    first_cluster,
                                    prev_mtime,
                                    prev_ctime,
                                    first_cluster,
                                    disk_touched,
                                );
                                return Err(e);
                            }
                            (prev_mtime, prev_ctime)
                        };
                        match self.free_cluster_and_reconcile_locked(
                            &mut st,
                            chain[0],
                            ExpectedOldFatEntry::Eoc,
                            false,
                        ) {
                            ClusterFreeOutcome::FreedClean
                            | ClusterFreeOutcome::FreedRepaired(_) => return Ok(()),
                            ClusterFreeOutcome::Intact(e) => {
                                if let Some(meta) = st.metas.get_mut(&ino) {
                                    self.restore_truncate_dir_entry(
                                        meta,
                                        0,
                                        first_cluster,
                                        pre_zero_mtime,
                                        pre_zero_ctime,
                                        0,
                                        true,
                                    );
                                }
                                return Err(e);
                            }
                            ClusterFreeOutcome::Faulted(e) => return Err(e),
                        }
                    } else if new_size < old_size || chain.len() > needed_clusters {
                        if chain.len() < needed_clusters {
                            return Err(FsError::Io);
                        }
                        let new_last = chain[needed_clusters - 1];
                        // Commit the reduced size to disk & memory BEFORE
                        // trimming excess clusters tail-to-head so `meta.size`
                        // never extends past the shortened chain AND any
                        // transient FAT error leaves unfreed clusters reachable
                        // on a retry of `truncate(new_len)`.
                        let now = TimeSpec::realtime_now();
                        {
                            let meta = st.metas.get_mut(&ino).ok_or(FsError::NotFound)?;
                            meta.cluster_cursor = None;
                            meta.tail_cluster = None;
                            if meta.size != new_size {
                                let prev_mtime = meta.mtime;
                                let prev_ctime = meta.ctime;
                                meta.size = new_size;
                                meta.mtime = now;
                                meta.ctime = now;
                                let (disk_touched, wb_res) =
                                    self.write_back_dir_entry_report_disk(meta);
                                if let Err(e) = wb_res {
                                    self.restore_truncate_dir_entry(
                                        meta,
                                        old_size,
                                        first_cluster,
                                        prev_mtime,
                                        prev_ctime,
                                        first_cluster,
                                        disk_touched,
                                    );
                                    return Err(e);
                                }
                            }
                        }
                        self.trim_chain_tail_to_head_locked(&mut st, &chain, needed_clusters)?;
                        if let Some(meta) = st.metas.get_mut(&ino) {
                            meta.tail_cluster = Some((needed_clusters - 1, new_last));
                        }
                        if new_size < old_size {
                            let tail_off = (new_size as usize) % cs;
                            if tail_off != 0 {
                                partial_zero = Some((new_last, tail_off, cs - tail_off));
                            }
                        }
                        shrink_done = true;
                    }
                } else if needed_clusters != 0 {
                    return Err(FsError::Io);
                }
            } else if new_size > old_size {
                let (cur_len, cur_tail) = if first_cluster == 0 {
                    (0usize, None)
                } else {
                    let cursor_hint = old_cursor.map(|c| (c.idx, c.cluster));
                    let best_hint = match (tail_cluster, cursor_hint) {
                        (Some((ti, tc)), Some((ci, cc))) if ci > ti => Some((ci, cc)),
                        (Some(t), _) => Some(t),
                        (None, Some(c)) => Some(c),
                        (None, None) => None,
                    };
                    let (tail_idx, tail_c) = self.find_chain_tail(first_cluster, best_hint)?;
                    if let Some(meta) = st.metas.get_mut(&ino) {
                        meta.tail_cluster = Some((tail_idx, tail_c));
                    }
                    (tail_idx + 1, Some((tail_idx, tail_c)))
                };
                if old_size > 0 {
                    let old_tail_off = (old_size as usize) % cs;
                    if old_tail_off != 0 {
                        let old_ci = ((old_size as usize) - 1) / cs;
                        let gap_end = if ((new_size as usize) - 1) / cs == old_ci {
                            (new_size as usize) - old_ci * cs
                        } else {
                            cs
                        };
                        if gap_end > old_tail_off {
                            let (resolved, _) =
                                self.resolve_cluster_range(first_cluster, old_cursor, old_ci, 1)?;
                            if let Some(&c) = resolved.first() {
                                partial_zero = Some((c, old_tail_off, gap_end - old_tail_off));
                            }
                        }
                    }
                }
                // Any pre-allocated clusters already present beyond `old_size`
                // must also be zeroed when extending EOF across them.
                let old_data_clusters = if old_size == 0 {
                    0usize
                } else {
                    (u64::from(old_size).div_ceil(cs as u64)) as usize
                };
                let prealloc_end = cur_len.min(needed_clusters);
                if prealloc_end > old_data_clusters {
                    let (resolved, _) = self.resolve_cluster_range(
                        first_cluster,
                        old_cursor,
                        old_data_clusters,
                        prealloc_end - old_data_clusters,
                    )?;
                    existing_zero_clusters = resolved;
                }
                let extra = needed_clusters.saturating_sub(cur_len);
                if extra > 0 {
                    new_clusters = self.alloc_detached_cluster_chain_locked(&mut st, extra)?;
                    attach_tail = cur_tail;
                }
            }
        }

        // Perform newly allocated cluster zeroing, pre-allocated beyond-EOF
        // cluster zeroing, and partial-cluster zeroing strictly outside
        // `Fat32Fs::state` (serialized by per-inode `io_lock`).
        let zero_res = (|| -> Result<(), FsError> {
            self.zero_fill_clusters_coalesced(&new_clusters)?;
            self.zero_fill_clusters_coalesced(&existing_zero_clusters)?;
            if let Some((cluster, off_in_c, zero_len)) = partial_zero {
                let zeros = alloc_zero_vec(zero_len)?;
                let c_off = self.geom.cluster_byte_offset(cluster)?;
                self.write_bytes(c_off + off_in_c as u64, &zeros)?;
            }
            Ok(())
        })();
        if let Err(e) = zero_res {
            if !new_clusters.is_empty() {
                let mut st = self.state.lock();
                let _ = self.free_chain_slice(&mut st, &new_clusters);
            }
            return Err(e);
        }

        if shrink_done {
            return Ok(());
        }

        let mut st = self.state.lock();
        if !new_clusters.is_empty() {
            self.attach_detached_chain_locked(&mut st, ino, attach_tail, &new_clusters)?;
        }
        let now = TimeSpec::realtime_now();
        let (orig_mtime, orig_ctime, disk_touched, writeback_res) = {
            let meta = st.metas.get_mut(&ino).ok_or(FsError::NotFound)?;
            let om = meta.mtime;
            let oc = meta.ctime;
            meta.size = new_size;
            meta.mtime = now;
            meta.ctime = now;
            let (touched, res) = self.write_back_dir_entry_report_disk(meta);
            (om, oc, touched, res)
        };
        if let Err(e) = writeback_res {
            if let Some(meta) = st.metas.get_mut(&ino) {
                meta.mtime = orig_mtime;
                meta.ctime = orig_ctime;
            }
            self.rollback_attached_chain_locked(
                &mut st,
                ino,
                orig_first,
                orig_size,
                attach_tail,
                &new_clusters,
                disk_touched,
            );
            return Err(e);
        }
        Ok(())
    }

    fn write_at_with_io_lock(
        &self,
        ino: u64,
        offset: Option<u64>,
        eof_align: Option<u64>,
        data: &[u8],
    ) -> Result<(usize, u64), FsError> {
        self.require_writable()?;
        if let Some(align) = eof_align {
            if align == 0 {
                return Err(FsError::Invalid);
            }
        }
        let cs = self.geom.cluster_size;

        let (
            start_off,
            end_u32,
            start_ci,
            existing_count,
            existing_cursor,
            write_clusters,
            new_clusters,
            existing_zero_clusters,
            mut zero_scratch,
            attach_tail,
            gap_zero,
            orig_first,
            orig_size,
        ) = {
            let mut st = self.state.lock();
            let (is_dir, old_size, first_cluster, old_cursor, tail_cluster) = {
                let meta = st.metas.get(&ino).ok_or(FsError::NotFound)?;
                (
                    meta.is_dir,
                    meta.size,
                    meta.first_cluster,
                    meta.cluster_cursor,
                    meta.tail_cluster,
                )
            };
            if is_dir {
                return Err(FsError::IsDir);
            }
            let start_off = offset.unwrap_or_else(|| u64::from(old_size));
            if data.is_empty() {
                return Ok((0, start_off));
            }
            if let Some(align) = eof_align {
                if !start_off.is_multiple_of(align) {
                    return Err(FsError::Io);
                }
            }
            let end_u64 = start_off
                .checked_add(data.len() as u64)
                .ok_or(FsError::Invalid)?;
            let end_u32 = u32::try_from(end_u64).map_err(|_| FsError::Invalid)?;

            let needed_clusters = (end_u64.div_ceil(cs as u64)) as usize;
            let start_ci = (start_off as usize) / cs;
            let end_ci = ((end_u64 as usize) - 1) / cs;
            let count = end_ci - start_ci + 1;

            // Pre-reserve `write_clusters` BEFORE allocating any FAT clusters so
            // allocation failure cannot leak newly allocated clusters.
            let mut write_clusters = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
            write_clusters
                .try_reserve_exact(count)
                .map_err(|_| FsError::NoMem)?;

            let (cur_len, cur_tail) = if first_cluster == 0 {
                (0usize, None)
            } else {
                let cursor_hint = old_cursor.map(|c| (c.idx, c.cluster));
                let best_hint = match (tail_cluster, cursor_hint) {
                    (Some((ti, tc)), Some((ci, cc))) if ci > ti => Some((ci, cc)),
                    (Some(t), _) => Some(t),
                    (None, Some(c)) => Some(c),
                    (None, None) => None,
                };
                let (tail_idx, tail_c) = self.find_chain_tail(first_cluster, best_hint)?;
                if let Some(meta) = st.metas.get_mut(&ino) {
                    meta.tail_cluster = Some((tail_idx, tail_c));
                }
                (tail_idx + 1, Some((tail_idx, tail_c)))
            };

            // Resolve the existing portion of `start_ci..=end_ci`, any
            // pre-allocated clusters beyond `old_size`, and any intra-cluster
            // gap BEFORE allocating detached new clusters.
            let existing_count = cur_len.saturating_sub(start_ci).min(count);
            let mut existing_cursor = None;
            if existing_count > 0 {
                let (existing, next_cur) = self.resolve_cluster_range(
                    first_cluster,
                    old_cursor,
                    start_ci,
                    existing_count,
                )?;
                write_clusters
                    .try_extend_from_slice(&existing)
                    .map_err(|_| FsError::NoMem)?;
                existing_cursor = next_cur;
            }

            let mut existing_zero_clusters = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
            let old_data_clusters = if old_size == 0 {
                0usize
            } else {
                (u64::from(old_size).div_ceil(cs as u64)) as usize
            };
            let prealloc_end = cur_len.min(needed_clusters);
            if prealloc_end > old_data_clusters {
                let (resolved, _) = self.resolve_cluster_range(
                    first_cluster,
                    old_cursor,
                    old_data_clusters,
                    prealloc_end - old_data_clusters,
                )?;
                existing_zero_clusters = resolved;
            }

            let mut gap_zero: Option<(u32, usize, usize)> = None;
            if start_off > u64::from(old_size) && old_size > 0 {
                let old_tail_off = (old_size as usize) % cs;
                if old_tail_off != 0 {
                    let old_ci = ((old_size as usize) - 1) / cs;
                    let gap_end = if start_ci == old_ci {
                        (start_off as usize) % cs
                    } else {
                        cs
                    };
                    if gap_end > old_tail_off {
                        let (resolved, _) =
                            self.resolve_cluster_range(first_cluster, old_cursor, old_ci, 1)?;
                        if let Some(&c) = resolved.first() {
                            gap_zero = Some((c, old_tail_off, gap_end - old_tail_off));
                        }
                    }
                }
            }

            let extra = needed_clusters.saturating_sub(cur_len);
            // Pre-allocate the minimum zero-fill scratch buffer BEFORE mutating
            // any FAT entries so `FilesystemIo` heap-admission exhaustion fails
            // cleanly with zero persistent cluster allocations to roll back.
            let zero_scratch =
                if extra > 0 || !existing_zero_clusters.is_empty() || gap_zero.is_some() {
                    Some(alloc_zero_vec(cs.min(MAX_CLUSTER_IO_BATCH))?)
                } else {
                    None
                };
            let new_clusters = self.alloc_detached_cluster_chain_locked(&mut st, extra)?;
            let new_needed = count - existing_count;
            if new_needed > 0 {
                let new_start_rel = (start_ci + existing_count).saturating_sub(cur_len);
                if new_start_rel + new_needed > new_clusters.len() {
                    let _ = self.free_chain_slice(&mut st, &new_clusters);
                    return Err(FsError::Io);
                }
                write_clusters
                    .try_extend_from_slice(&new_clusters[new_start_rel..new_start_rel + new_needed])
                    .map_err(|_| {
                        let _ = self.free_chain_slice(&mut st, &new_clusters);
                        FsError::NoMem
                    })?;
            }

            (
                start_off,
                end_u32,
                start_ci,
                existing_count,
                existing_cursor,
                write_clusters,
                new_clusters,
                existing_zero_clusters,
                zero_scratch,
                cur_tail,
                gap_zero,
                first_cluster,
                old_size,
            )
        };

        let first_in_c = (start_off as usize) - start_ci * cs;
        let existing_bytes = if existing_count == 0 {
            0usize
        } else {
            ((cs - first_in_c) + (existing_count - 1) * cs).min(data.len())
        };

        // Phase 2 (outside `state`): zero-fill detached `new_clusters` and write
        // the payload slice targeting `new_clusters` BEFORE touching any
        // previously visible file clusters or attaching the new chain.
        let mut attached_to_existing_tail = false;
        if !new_clusters.is_empty() {
            let stage_res = (|| -> Result<(), FsError> {
                self.zero_fill_clusters_coalesced_with_buf(&new_clusters, zero_scratch.as_mut())?;
                if existing_bytes < data.len() {
                    let new_in_c = if existing_count == 0 { first_in_c } else { 0 };
                    self.write_clusters_coalesced(
                        &write_clusters[existing_count..],
                        new_in_c,
                        &data[existing_bytes..],
                    )?;
                }
                Ok(())
            })();
            if let Err(e) = stage_res {
                let mut st = self.state.lock();
                if let Err(rb_err) = self.free_chain_slice(&mut st, &new_clusters) {
                    klog!(
                        Warn,
                        "fat32: detached cluster rollback failed after {:?}: {:?}",
                        e,
                        rb_err
                    );
                }
                return Err(e);
            }

            // Phase 3: For non-empty files (`attach_tail.is_some()`), link
            // `old_tail -> first_new` BEFORE mutating existing visible clusters
            // so an attachment failure leaves existing visible data untouched.
            // For initially empty files (`attach_tail.is_none()`), keep
            // `meta.first_cluster` unpublished until Phase 5 so concurrent
            // `rename`/`setattr` can never observe or persist a provisional
            // `first_cluster` before final directory-entry commit.
            if attach_tail.is_some() {
                let mut st = self.state.lock();
                self.attach_detached_chain_locked(&mut st, ino, attach_tail, &new_clusters)?;
                attached_to_existing_tail = true;
            }
        }

        // Phase 4 (outside `state`): zero any pre-allocated beyond-EOF clusters
        // + intra-cluster gap and write the payload slice targeting existing clusters.
        if !existing_zero_clusters.is_empty() || gap_zero.is_some() || existing_bytes > 0 {
            let existing_io_res = (|| -> Result<(), FsError> {
                self.zero_fill_clusters_coalesced_with_buf(
                    &existing_zero_clusters,
                    zero_scratch.as_mut(),
                )?;
                if let Some((cluster, off_in_c, zero_len)) = gap_zero {
                    let zeros = zero_scratch.as_ref().expect("pre-allocated zero scratch");
                    let c_off = self.geom.cluster_byte_offset(cluster)?;
                    let mut done = 0usize;
                    while done < zero_len {
                        let chunk = (zero_len - done).min(zeros.len());
                        self.write_bytes(c_off + (off_in_c + done) as u64, &zeros[..chunk])?;
                        done += chunk;
                    }
                }
                if existing_bytes > 0 {
                    self.write_clusters_coalesced(
                        &write_clusters[..existing_count],
                        first_in_c,
                        &data[..existing_bytes],
                    )?;
                }
                Ok(())
            })();
            if let Err(e) = existing_io_res {
                if !new_clusters.is_empty() {
                    let mut st = self.state.lock();
                    self.rollback_attached_chain_locked(
                        &mut st,
                        ino,
                        orig_first,
                        orig_size,
                        if attached_to_existing_tail {
                            attach_tail
                        } else {
                            None
                        },
                        &new_clusters,
                        false,
                    );
                }
                return Err(e);
            }
        }

        // Phase 5: Atomically publish `first_cluster` (for initially empty files),
        // `size`, timestamps, and write back directory entry under `state.lock()`.
        let mut st = self.state.lock();
        if !new_clusters.is_empty() && !attached_to_existing_tail {
            self.attach_detached_chain_locked(&mut st, ino, None, &new_clusters)?;
        }
        let now = TimeSpec::realtime_now();
        let (orig_mtime, orig_ctime, writeback_res) = {
            let meta = st.metas.get_mut(&ino).ok_or(FsError::NotFound)?;
            let om = meta.mtime;
            let oc = meta.ctime;
            if end_u32 > meta.size {
                meta.size = end_u32;
            }
            if new_clusters.is_empty() {
                if let Some(cur) = existing_cursor {
                    meta.cluster_cursor = Some(cur);
                }
            } else {
                meta.cluster_cursor = None;
            }
            meta.mtime = now;
            meta.ctime = now;
            (om, oc, self.write_back_dir_entry_report_disk(meta))
        };
        if let Err(e) = writeback_res.1 {
            if let Some(meta) = st.metas.get_mut(&ino) {
                meta.mtime = orig_mtime;
                meta.ctime = orig_ctime;
            }
            self.rollback_attached_chain_locked(
                &mut st,
                ino,
                orig_first,
                orig_size,
                attach_tail,
                &new_clusters,
                writeback_res.0,
            );
            return Err(e);
        }
        Ok((data.len(), start_off + data.len() as u64))
    }

    fn lookup_dir_inode_locked(
        &self,
        st: &Fat32State,
        parent: &Arc<dyn Inode>,
    ) -> Option<Arc<Fat32Inode>> {
        let ino = parent.ino();
        if ino == ROOT_INO {
            self.root_inode.lock().clone()
        } else {
            st.inodes.get(&ino).and_then(|w| w.upgrade())
        }
    }
}

impl FileSystem for Fat32Fs {
    fn is_disk_backed_fs(&self) -> bool {
        true
    }

    fn retires_watches_and_handles_on_unlink(&self) -> bool {
        true
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "vfat"
    }

    fn is_case_insensitive(&self) -> bool {
        true
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn uses_single_link_entry_aliases(&self) -> bool {
        true
    }

    fn is_inherently_readonly(&self) -> bool {
        self.opts.readonly || self.dev.is_read_only()
    }

    fn supports_acct_target(&self) -> bool {
        !self.is_inherently_readonly()
    }

    fn max_acct_file_size(&self) -> u64 {
        u64::from(u32::MAX)
    }

    fn is_loop_backed(&self) -> bool {
        self.dev.dev_major() == block::LOOP_DEV_MAJOR
            || self.dev.dev_major() == block::BLOCK_EXT_MAJOR
                && self
                    .dev
                    .parent_name()
                    .is_some_and(|p| p.starts_with("loop"))
    }

    fn visit_backing_block_devices(&self, visit: &mut dyn FnMut(&Arc<dyn block::BlockDevice>)) {
        visit(&self.dev);
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root_inode
            .lock()
            .as_ref()
            .expect("fat32: root inode missing")
            .clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() {
            return Err(FsError::NotFound);
        }
        let mut st = self.state.lock();
        let dir_cluster = self.require_dir_cluster_locked(&st, parent)?;

        if name == "." {
            return Ok(parent.clone());
        }
        if name == ".." {
            if parent.ino() == ROOT_INO {
                return Ok(parent.clone());
            }
            let entries = self.scan_directory(dir_cluster)?;
            let parent_cluster = entries
                .iter()
                .find(|e| e.name == "..")
                .map(|e| {
                    if e.first_cluster == 0 {
                        self.geom.root_cluster
                    } else {
                        e.first_cluster
                    }
                })
                .unwrap_or(self.geom.root_cluster);
            if parent_cluster == self.geom.root_cluster {
                return Ok(self.root_inode());
            }
            let parent_inode = self.resolve_dir_inode_by_cluster_locked(&mut st, parent_cluster)?;
            return Ok(parent_inode);
        }

        let entries = self.scan_directory(dir_cluster)?;
        let entry = entries
            .iter()
            .find(|e| e.matches_name(name))
            .ok_or(FsError::NotFound)?;
        let inode = self.get_or_insert_inode_locked(&mut st, dir_cluster, entry)?;
        Ok(inode)
    }

    fn directory_parent(&self, dir: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if dir.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        if dir.ino() == ROOT_INO {
            return Ok(None);
        }
        // Keep any cloned parent `Arc<Fat32Inode>` declared outside `st` so an
        // error return never drops the final reference while `self.state` is locked.
        let mut saved_deleted_parent: Option<Arc<Fat32Inode>>;
        let mut st = self.state.lock();
        let (is_dir, is_root, unlinked, parent_cluster, short_slot, first_cluster, deleted_name) = {
            let meta = st.metas.get(&dir.ino()).ok_or(FsError::NotFound)?;
            saved_deleted_parent = meta.deleted_parent.clone();
            (
                meta.is_dir,
                meta.is_root,
                meta.unlinked,
                meta.parent_cluster,
                meta.short_slot,
                meta.first_cluster,
                meta.deleted_name.clone(),
            )
        };
        if !is_dir {
            return Err(FsError::NotDir);
        }
        if is_root {
            return Ok(None);
        }
        // Complete all fallible work before acquiring a reconstructed parent Arc.
        // A failed directory read or name copy must not drop the final
        // reference while the filesystem state lock is held.
        let (attached, name) = if unlinked {
            (
                false,
                deleted_name
                    .as_deref()
                    .map(|s| try_clone_str(s.as_str()))
                    .transpose()?,
            )
        } else {
            let parent_entries = self.scan_directory(parent_cluster)?;
            let found = parent_entries
                .iter()
                .find(|e| e.short_slot == short_slot && e.first_cluster == first_cluster)
                .or_else(|| {
                    parent_entries.iter().find(|e| {
                        (e.attr & ATTR_DIRECTORY) != 0 && e.first_cluster == first_cluster
                    })
                })
                .map(|entry| try_clone_str(&entry.name))
                .transpose()?;
            (found.is_some(), found)
        };
        let parent_inode = if unlinked {
            if let Some(parent_arc) = saved_deleted_parent.take() {
                parent_arc
            } else {
                self.resolve_dir_inode_by_cluster_locked(&mut st, parent_cluster)?
            }
        } else {
            self.resolve_dir_inode_by_cluster_locked(&mut st, parent_cluster)?
        };
        Ok(Some(DirectoryParent {
            inode: parent_inode,
            attached,
            name: name.unwrap_or_default(),
        }))
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.require_writable()?;
        validate_fat_filename(name)?;
        match mode.file_type {
            FileType::Regular | FileType::Directory => {}
            _ => return Err(FsError::NotSupported),
        }

        let mut st = self.state.lock();
        let dir_cluster = self.require_dir_cluster_locked(&st, parent)?;
        let existing = self.scan_directory(dir_cluster)?;
        if existing.iter().any(|e| e.matches_name(name)) {
            return Err(FsError::Exists);
        }

        let now = TimeSpec::realtime_now();
        let is_dir = mode.file_type == FileType::Directory;
        let mut attr = if is_dir { ATTR_DIRECTORY } else { ATTR_ARCHIVE };
        if !is_dir && (mode.perm & 0o222) == 0 {
            attr |= ATTR_READ_ONLY;
        }

        let first_cluster = if is_dir {
            let c = self.alloc_cluster(&mut st, true)?;
            // Populate '.' and '..' entries in the new directory cluster.
            let dot_name = *b".          ";
            let dotdot_name = *b"..         ";
            let parent_dotdot_cluster = if dir_cluster == self.geom.root_cluster {
                0
            } else {
                dir_cluster
            };
            let dot_slot = encode_short_slot(&dot_name, ATTR_DIRECTORY, 0, c, 0, now, now, now);
            let dotdot_slot = encode_short_slot(
                &dotdot_name,
                ATTR_DIRECTORY,
                0,
                parent_dotdot_cluster,
                0,
                now,
                now,
                now,
            );
            let c_off = self.geom.cluster_byte_offset(c)?;
            if let Err(e) = self
                .write_bytes(c_off, &dot_slot)
                .and_then(|_| self.write_bytes(c_off + 32, &dotdot_slot))
            {
                if self.free_chain(&mut st, c).is_err() {
                    self.pending_reclaim_err.store(true, Ordering::Release);
                }
                return Err(e);
            }
            c
        } else {
            0
        };

        let slots = match build_dir_entry_slots(
            name,
            attr,
            first_cluster,
            0,
            now,
            now,
            now,
            &existing,
            &[],
        ) {
            Ok(s) => s,
            Err(e) => {
                if first_cluster != 0 && self.free_chain(&mut st, first_cluster).is_err() {
                    self.pending_reclaim_err.store(true, Ordering::Release);
                }
                return Err(e);
            }
        };

        let (first_slot, short_slot) = match self.insert_dir_slots(&mut st, parent.ino(), &slots) {
            Ok(pos) => pos,
            Err(e) => {
                // Reclaim newly allocated directory cluster ONLY when rollback
                // confirmed no live directory entry references it (`!io_faulted`).
                if first_cluster != 0
                    && !self.is_io_faulted()
                    && self.free_chain(&mut st, first_cluster).is_err()
                {
                    self.pending_reclaim_err.store(true, Ordering::Release);
                }
                return Err(e);
            }
        };

        let mut short_name = [b' '; 11];
        if let Some(last) = slots.last() {
            short_name.copy_from_slice(&last[..11]);
        }
        let parsed = ParsedDirEntry {
            name: try_clone_str(name)?,
            short_name,
            attr,
            first_cluster,
            size: 0,
            first_slot,
            short_slot,
            atime: now,
            mtime: now,
            ctime: now,
        };
        let inode = self.get_or_insert_inode_locked(&mut st, dir_cluster, &parsed)?;
        Ok(inode)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.require_writable()?;
        if name.is_empty() || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }

        // Declared strictly before `st` so any unused/displaced parent inode
        // reference drops outside `self.state.lock()`.
        let mut saved_deleted_parent: Option<Arc<Fat32Inode>> = None;
        let mut removed_meta: Option<Fat32InodeMeta> = None;
        let mut st = self.state.lock();
        let dir_cluster = self.require_dir_cluster_locked(&st, parent)?;
        let entries = self.scan_directory(dir_cluster)?;
        let entry = entries
            .iter()
            .find(|e| e.matches_name(name))
            .ok_or(FsError::NotFound)?;

        let loc = DirEntryLoc {
            parent_cluster: dir_cluster,
            short_slot: entry.short_slot,
        };
        let live_ino = st
            .loc_to_ino
            .get(&loc)
            .copied()
            .unwrap_or_else(|| make_slot_ino(dir_cluster, entry.short_slot));
        if live_ino != expected_ino {
            return Err(FsError::NotFound);
        }

        let is_dir = (entry.attr & ATTR_DIRECTORY) != 0;
        match must_be_dir {
            Some(true) if !is_dir => return Err(FsError::NotDir),
            Some(false) if is_dir => return Err(FsError::IsDir),
            _ => {}
        }

        if is_dir && entry.first_cluster != 0 {
            let children = self.scan_directory(entry.first_cluster)?;
            if children.iter().any(|c| c.name != "." && c.name != "..") {
                return Err(FsError::NotEmpty);
            }
        }

        // Prepare retained directory name and parent reference fallibly BEFORE
        // the first destructive disk write so OOM never drops `/proc/<pid>/cwd`
        // ancestry or requires post-unlink rollback.
        let still_live_pre = st
            .inodes
            .get(&live_ino)
            .is_some_and(|w| w.strong_count() > 0);
        let saved_name = if is_dir && still_live_pre {
            saved_deleted_parent = self.lookup_dir_inode_locked(&st, parent);
            Some(Arc::try_new(try_clone_str(&entry.name)?).map_err(|_| FsError::NoMem)?)
        } else {
            None
        };

        // Pre-reserve 1 slot in `st.metas` BEFORE deleting the directory slot
        // so the synchronous `!still_live` watch-retirement path can always
        // hold a retiring-identity reservation across `drop(st)` without OOM.
        if !st.metas.contains_key(&live_ino) {
            st.metas.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }

        let dir_chain = self.collect_chain(dir_cluster)?;
        st.dir_cache = None;
        let (short_outcome, del_res) = self.mark_slots_deleted_in_chain_tracked(
            &dir_chain,
            entry.first_slot,
            entry.short_slot,
        );
        // ONLY a confirmed deletion authorizes `mark_target_removed()`, dropping
        // `loc_to_ino`, or reclaiming clusters. On `Unknown`, transition the
        // filesystem into fail-closed `io_faulted` so the ambiguous slot can
        // never be reused or written back by a surviving live inode.
        if short_outcome != SlotDeleteOutcome::Deleted {
            if short_outcome == SlotDeleteOutcome::Unknown {
                self.mark_io_faulted();
            }
            return Err(del_res.err().unwrap_or(FsError::Io));
        }
        _context.mark_target_removed();
        st.unbind_loc(&loc);
        if is_dir && entry.first_cluster != 0 {
            st.dir_info.remove(&entry.first_cluster);
        }

        // If an Arc<Fat32Inode> is still open, defer freeing its cluster chain
        // until the last handle drops (POSIX open-then-unlink semantics).
        let still_live = st
            .inodes
            .get(&live_ino)
            .is_some_and(|w| w.strong_count() > 0);
        let mut post_err = del_res.err();
        let fault_after_cleanup = post_err.is_some();
        let mut sync_retire_ino: Option<u64> = None;
        if still_live {
            if let Some(meta) = st.metas.get_mut(&live_ino) {
                meta.unlinked = true;
                if saved_name.is_some() {
                    meta.deleted_name = saved_name;
                }
                if let Some(parent_arc) = saved_deleted_parent.take() {
                    saved_deleted_parent = meta.deleted_parent.replace(parent_arc);
                }
            }
        } else {
            st.inodes.remove(&live_ino);
            let cluster_to_free = if let Some(meta) = st.metas.get_mut(&live_ino) {
                meta.unlinked = true;
                core::mem::replace(&mut meta.first_cluster, 0)
            } else {
                // Retain a retiring-identity reservation in `st.metas` while
                // `notify_inode_destroyed` runs outside `self.state.lock()` so
                // a concurrent `create()` reusing the freed 0xE5 slot cannot
                // recycle `live_ino` before its watches are retired.
                let _ = st.metas.try_insert(
                    live_ino,
                    Fat32InodeMeta {
                        ino: live_ino,
                        is_root: false,
                        is_dir,
                        attr: entry.attr,
                        first_cluster: 0,
                        size: 0,
                        parent_cluster: dir_cluster,
                        first_slot: entry.first_slot,
                        short_slot: entry.short_slot,
                        atime: TimeSpec::default(),
                        mtime: TimeSpec::default(),
                        ctime: TimeSpec::default(),
                        unlinked: true,
                        deleted_name: None,
                        deleted_parent: None,
                        cluster_cursor: None,
                        tail_cluster: None,
                        parent_slot_cluster: None,
                    },
                );
                entry.first_cluster
            };
            if cluster_to_free != 0 {
                if let Err(e) = self.free_chain_noalloc(&mut st, cluster_to_free) {
                    self.pending_reclaim_err.store(true, Ordering::Release);
                    if post_err.is_none() {
                        post_err = Some(e);
                    }
                }
            }
            sync_retire_ino = Some(live_ino);
        }
        if fault_after_cleanup {
            // Preceding LFN cleanup failed after confirmed short-slot deletion;
            // freeze mutations fail-closed while preserving confirmed-detach
            // reclamation for any still-open unlinked inodes.
            self.mark_lfn_cleanup_faulted();
        }
        drop(st);
        if let Some(retire_ino) = sync_retire_ino {
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, retire_ino);
            let mut st = self.state.lock();
            if st
                .inodes
                .get(&retire_ino)
                .map(|w| w.strong_count() == 0)
                .unwrap_or(true)
            {
                st.inodes.remove(&retire_ino);
                removed_meta = st.metas.remove(&retire_ino);
            }
        }
        drop(removed_meta);
        drop(saved_deleted_parent);
        if let Some(e) = post_err {
            return Err(e);
        }
        Ok(())
    }

    fn rename(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.require_writable()?;
        if old_name.is_empty() || old_name == "." || old_name == ".." {
            return Err(FsError::Invalid);
        }
        validate_fat_filename(new_name)?;

        // Declared strictly before `st` so any unused/displaced parent inode
        // reference drops outside `self.state.lock()`.
        let mut saved_dst_deleted_parent: Option<Arc<Fat32Inode>> = None;
        let mut removed_dst_meta: Option<Fat32InodeMeta> = None;
        let mut sync_retire_dst_ino: Option<u64> = None;
        let mut st = self.state.lock();
        let old_dir_cluster = self.require_dir_cluster_locked(&st, old_parent)?;
        let new_dir_cluster = self.require_dir_cluster_locked(&st, new_parent)?;

        let old_entries = self.scan_directory(old_dir_cluster)?;
        let src_idx = old_entries
            .iter()
            .position(|e| e.matches_name(old_name))
            .ok_or(FsError::NotFound)?;
        let src_first_slot = old_entries[src_idx].first_slot;
        let src_short_slot = old_entries[src_idx].short_slot;
        let src_attr = old_entries[src_idx].attr;
        let src_first_cluster = old_entries[src_idx].first_cluster;
        let src_size = old_entries[src_idx].size;
        let src_atime = old_entries[src_idx].atime;
        let src_mtime = old_entries[src_idx].mtime;
        let src_ctime = old_entries[src_idx].ctime;

        let src_loc = DirEntryLoc {
            parent_cluster: old_dir_cluster,
            short_slot: src_short_slot,
        };
        let src_ino = st
            .loc_to_ino
            .get(&src_loc)
            .copied()
            .unwrap_or_else(|| make_slot_ino(old_dir_cluster, src_short_slot));
        if src_ino != expected_src_ino {
            return Err(FsError::NotFound);
        }

        let same_dir = old_dir_cluster == new_dir_cluster;
        let new_entries_owned = if same_dir {
            None
        } else {
            Some(self.scan_directory(new_dir_cluster)?)
        };
        let new_entries: &[ParsedDirEntry] = new_entries_owned
            .as_deref()
            .unwrap_or(old_entries.as_slice());
        let dst_entry = new_entries.iter().find(|e| e.matches_name(new_name));
        let dst_info = dst_entry.map(|e| (e.first_slot, e.short_slot, e.attr, e.first_cluster));

        // Revalidate expected destination inode.
        match (dst_info, expected_dest_ino) {
            (Some((_, dst_short_slot, _, _)), Some(exp)) => {
                let dst_loc = DirEntryLoc {
                    parent_cluster: new_dir_cluster,
                    short_slot: dst_short_slot,
                };
                let actual = st
                    .loc_to_ino
                    .get(&dst_loc)
                    .copied()
                    .unwrap_or_else(|| make_slot_ino(new_dir_cluster, dst_short_slot));
                if actual != exp {
                    return Err(FsError::NotFound);
                }
            }
            (Some(_), None) => {
                return Err(FsError::Exists);
            }
            (None, Some(_)) => return Err(FsError::NotFound),
            (None, None) => {}
        }

        if dst_info.is_some() && noreplace {
            return Err(FsError::Exists);
        }

        // Identical path in the same directory is always a POSIX no-op (after
        // inode & `RENAME_NOREPLACE` validation), even when accessed via a
        // different-case or 8.3 alias of a mixed-case LFN entry. Renaming onto
        // the same entry via a distinct non-display alias must also preserve
        // the LFN; only an explicit case change of the display name allocates
        // new directory slots.
        if same_dir && dst_info.is_some_and(|(_, slot, _, _)| slot == src_short_slot) {
            let display_name = &old_entries[src_idx].name;
            if old_name == new_name
                || display_name == new_name
                || !fat_name_eq(display_name, new_name)
            {
                return Ok(());
            }
        }

        let src_is_dir = (src_attr & ATTR_DIRECTORY) != 0;

        // Prevent moving a directory into its own subtree.
        if src_is_dir && !same_dir && src_first_cluster != 0 {
            if self.is_ancestor_dir(src_first_cluster, new_dir_cluster)? {
                return Err(FsError::Invalid);
            }
        }

        // Validate destination replacement compatibility BEFORE mutating disk.
        let mut replacing_dst: Option<(usize, usize, u32, u64, bool)> = None;
        if let Some((dst_first_slot, dst_short_slot, dst_attr, dst_first_cluster)) = dst_info {
            let dst_loc = DirEntryLoc {
                parent_cluster: new_dir_cluster,
                short_slot: dst_short_slot,
            };
            let dst_ino = st
                .loc_to_ino
                .get(&dst_loc)
                .copied()
                .unwrap_or_else(|| make_slot_ino(new_dir_cluster, dst_short_slot));
            if dst_ino != src_ino {
                let dst_is_dir = (dst_attr & ATTR_DIRECTORY) != 0;
                if src_is_dir && !dst_is_dir {
                    return Err(FsError::NotDir);
                }
                if !src_is_dir && dst_is_dir {
                    return Err(FsError::IsDir);
                }
                if dst_is_dir && dst_first_cluster != 0 {
                    let children = self.scan_directory(dst_first_cluster)?;
                    if children.iter().any(|c| c.name != "." && c.name != "..") {
                        return Err(FsError::NotEmpty);
                    }
                }
                replacing_dst = Some((
                    dst_first_slot,
                    dst_short_slot,
                    dst_first_cluster,
                    dst_ino,
                    dst_is_dir,
                ));
            }
        }

        // Pull most up-to-date cluster/size from live metadata if cached.
        let (cur_cluster, cur_size, cur_attr, ctime, mtime, atime) =
            if let Some(meta) = st.metas.get(&src_ino) {
                (
                    meta.first_cluster,
                    meta.size,
                    meta.attr,
                    meta.ctime,
                    meta.mtime,
                    meta.atime,
                )
            } else {
                (
                    src_first_cluster,
                    src_size,
                    src_attr,
                    src_ctime,
                    src_mtime,
                    src_atime,
                )
            };

        // Ignore slots belonging to entries we are about to remove in `new_dir_cluster`
        // when checking 8.3 short-name collisions.
        let mut ignore_slots = [usize::MAX; 2];
        let mut ignore_len = 0usize;
        if same_dir {
            ignore_slots[ignore_len] = src_short_slot;
            ignore_len += 1;
        }
        if let Some((_, dst_short_slot, _, _, _)) = replacing_dst {
            ignore_slots[ignore_len] = dst_short_slot;
            ignore_len += 1;
        }

        // Preserve an existing LFN destination's 8.3 short-name binding both
        // when replaced via its short alias and when replaced through its long
        // spelling so a freed lower-numbered `~N` slot cannot silently renumber
        // the alias. Allow conversion to a pure 8.3 entry when explicitly
        // renaming onto a pure short spelling.
        let (target_name, preserved_short) = match (replacing_dst, dst_entry) {
            (Some(_), Some(dst)) if !fat_name_eq(&dst.name, new_name) => {
                (dst.name.as_str(), Some(dst.short_name))
            }
            (Some(_), Some(dst)) if try_encode_pure_short_name(new_name).is_none() => {
                (new_name, Some(dst.short_name))
            }
            _ => (new_name, None),
        };
        // Pre-allocate retained name and parent reference for an open replaced
        // directory BEFORE the first destructive disk write.
        let saved_dst_deleted_name = match (replacing_dst, dst_entry) {
            (Some((_, _, _, dst_ino, true)), Some(dst))
                if st
                    .inodes
                    .get(&dst_ino)
                    .is_some_and(|w| w.strong_count() > 0) =>
            {
                saved_dst_deleted_parent = self.lookup_dir_inode_locked(&st, new_parent);
                Some(Arc::try_new(try_clone_str(&dst.name)?).map_err(|_| FsError::NoMem)?)
            }
            _ => None,
        };

        // Pre-reserve in-memory relocation bookkeeping and pre-read any
        // cross-directory `..` cluster/slot BEFORE modifying on-disk entries so
        // post-commit steps cannot fail with OOM or chain-read errors.
        st.loc_to_ino.try_reserve(1).map_err(|_| FsError::NoMem)?;
        st.ino_to_loc.try_reserve(1).map_err(|_| FsError::NoMem)?;
        if src_is_dir && cur_cluster != 0 {
            st.dir_info.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        if let Some((_, _, _, dst_ino, _)) = replacing_dst {
            if !st.metas.contains_key(&dst_ino) {
                st.metas.try_reserve(1).map_err(|_| FsError::NoMem)?;
            }
        }
        let prepared_dotdot = if src_is_dir && !same_dir && cur_cluster != 0 {
            let child_chain = self.collect_chain(cur_cluster)?;
            if child_chain.is_empty() {
                return Err(FsError::Io);
            }
            let old_dotdot = self.read_dir_slot(&child_chain, 1)?;
            if &old_dotdot[..11] != b"..         " {
                // Reject malformed directory missing its required `..` record
                // before mutating any on-disk slots.
                return Err(FsError::Io);
            }
            let mut new_dotdot = old_dotdot;
            let parent_clus = if new_dir_cluster == self.geom.root_cluster {
                0
            } else {
                new_dir_cluster
            };
            write_u16_le(&mut new_dotdot, 20, ((parent_clus >> 16) & 0x0FFF) as u16);
            write_u16_le(&mut new_dotdot, 26, (parent_clus & 0xFFFF) as u16);
            Some((child_chain, old_dotdot, new_dotdot))
        } else {
            None
        };

        // Pre-collect source and destination directory chains BEFORE any disk
        // mutation so source deletion, rollback on failure, and replaced
        // destination cleanup execute completely allocation-free.
        let mut new_dir_chain = self.collect_chain(new_dir_cluster)?;
        let old_dir_chain_opt = if same_dir {
            None
        } else {
            Some(self.collect_chain(old_dir_cluster)?)
        };

        // Insert the new destination entry FIRST so an ENOSPC/NoMem/Io failure
        // leaves BOTH the source and any existing destination completely intact.
        let slots = build_dir_entry_slots_with_short(
            target_name,
            cur_attr,
            cur_cluster,
            cur_size,
            ctime,
            mtime,
            atime,
            new_entries,
            &ignore_slots[..ignore_len],
            preserved_short,
        )?;
        let (new_first_slot, new_short_slot) = self.insert_dir_slots_with_chain(
            &mut st,
            new_parent.ino(),
            &mut new_dir_chain,
            &slots,
        )?;

        let dest_shadowed_by_dst =
            replacing_dst.is_some_and(|(_, dst_short, _, _, _)| dst_short < new_short_slot);
        let case_only_shadowed =
            same_dir && fat_name_eq(old_name, new_name) && src_short_slot < new_short_slot;

        // Persist the updated `..` entry BEFORE deleting the source directory
        // entry so a cross-directory move never commits with a stale on-disk
        // parent link. On any `..` write error, restore and verify `old_dotdot`
        // AND remove the inserted destination; if either cannot be confirmed,
        // transition fail-closed into `io_faulted`.
        if let Some((ref child_chain, ref old_dotdot, ref new_dotdot)) = prepared_dotdot {
            if let Err(e) = self.write_dir_slot(child_chain, 1, new_dotdot) {
                let dotdot_restored = match self.read_dir_slot(child_chain, 1) {
                    Ok(cur) if cur == *old_dotdot => true,
                    _ => {
                        self.write_dir_slot(child_chain, 1, old_dotdot).is_ok()
                            || self
                                .read_dir_slot(child_chain, 1)
                                .is_ok_and(|cur| cur == *old_dotdot)
                    }
                };
                let (rb_outcome, rb_res) = self.mark_slots_deleted_in_chain_tracked(
                    &new_dir_chain,
                    new_first_slot,
                    new_short_slot,
                );
                let dest_confirmed_live = match rb_outcome {
                    SlotDeleteOutcome::Intact => true,
                    SlotDeleteOutcome::Unknown => self
                        .read_dir_slot(&new_dir_chain, new_short_slot)
                        .is_ok_and(|v| v[0] != 0xE5 && v[0] != 0x00),
                    SlotDeleteOutcome::Deleted => false,
                };
                if dest_confirmed_live && !dest_shadowed_by_dst && !case_only_shadowed {
                    if replacing_dst.is_some() {
                        // Surviving inserted entry occupies an earlier slot than
                        // `replacing_dst`, logically displacing it for lookups
                        // without freeing its still-live on-disk clusters.
                        _context.mark_target_removed();
                    }
                    _context.mark_create_committed(src_ino);
                }
                if !dotdot_restored || rb_outcome != SlotDeleteOutcome::Deleted || rb_res.is_err() {
                    self.mark_io_faulted();
                }
                return Err(e);
            }
        }

        // Delete the old source directory entry now that the destination exists.
        // Only roll back the newly inserted destination slots (and `..`) when
        // the source's live 8.3 short entry is confirmed `Intact` on disk; on
        // `Unknown` or failed rollback, transition fail-closed into `io_faulted`
        // so dual aliases sharing one cluster chain can never be mutated/freed.
        st.dir_cache = None;
        let old_chain_ref: &[u32] = match old_dir_chain_opt.as_deref() {
            Some(chain) => chain,
            None => &new_dir_chain,
        };
        let (src_outcome, src_del_res) =
            self.mark_slots_deleted_in_chain_tracked(old_chain_ref, src_first_slot, src_short_slot);
        match src_outcome {
            SlotDeleteOutcome::Intact => {
                let mut dotdot_restored = true;
                if let Some((ref child_chain, ref old_dotdot, _)) = prepared_dotdot {
                    dotdot_restored = self.write_dir_slot(child_chain, 1, old_dotdot).is_ok()
                        || self
                            .read_dir_slot(child_chain, 1)
                            .is_ok_and(|cur| cur == *old_dotdot);
                }
                let (rb_outcome, rb_res) = self.mark_slots_deleted_in_chain_tracked(
                    &new_dir_chain,
                    new_first_slot,
                    new_short_slot,
                );
                let dest_confirmed_live = match rb_outcome {
                    SlotDeleteOutcome::Intact => true,
                    SlotDeleteOutcome::Unknown => self
                        .read_dir_slot(&new_dir_chain, new_short_slot)
                        .is_ok_and(|v| v[0] != 0xE5 && v[0] != 0x00),
                    SlotDeleteOutcome::Deleted => false,
                };
                if dest_confirmed_live && !dest_shadowed_by_dst && !case_only_shadowed {
                    if replacing_dst.is_some() {
                        _context.mark_target_removed();
                    }
                    _context.mark_create_committed(src_ino);
                }
                if !dotdot_restored || rb_outcome != SlotDeleteOutcome::Deleted || rb_res.is_err() {
                    self.mark_io_faulted();
                }
                return Err(src_del_res.err().unwrap_or(FsError::Io));
            }
            SlotDeleteOutcome::Unknown => {
                // Indeterminate source deletion: freeze filesystem fail-closed
                // so neither alias can be reused, overwritten, or freed.
                self.mark_io_faulted();
                if !dest_shadowed_by_dst && !case_only_shadowed {
                    if replacing_dst.is_some() {
                        _context.mark_target_removed();
                    }
                    _context.mark_create_committed(src_ino);
                }
                return Err(src_del_res.err().unwrap_or(FsError::Io));
            }
            SlotDeleteOutcome::Deleted => {}
        }
        _context.mark_source_removed();
        if !dest_shadowed_by_dst {
            if replacing_dst.is_some() {
                // New entry already precedes `replacing_dst` in the directory,
                // so lookups resolve to the moved source even before physical
                // deletion of the old destination slot completes.
                _context.mark_target_removed();
            }
            _context.mark_rename_committed();
        }
        let mut post_commit_err: Option<FsError> = src_del_res.err();
        let mut lfn_fault_after_cleanup = post_commit_err.is_some();
        let mut indeterminate_fault_after_cleanup = false;

        // Update in-memory source inode location immediately after source removal
        // commits so subsequent errors never leave stale `loc_to_ino` state.
        let _ = st.unbind_loc(&src_loc);
        let new_loc = DirEntryLoc {
            parent_cluster: new_dir_cluster,
            short_slot: new_short_slot,
        };
        if let Some(meta) = st.metas.get_mut(&src_ino) {
            meta.parent_cluster = new_dir_cluster;
            meta.first_slot = new_first_slot;
            meta.short_slot = new_short_slot;
            meta.parent_slot_cluster = None;
            let _ = st.bind_loc_ino(new_loc, src_ino);
        } else if src_ino != make_slot_ino(new_dir_cluster, new_short_slot) {
            let _ = st.bind_loc_ino(new_loc, src_ino);
        }
        if src_is_dir && cur_cluster != 0 {
            let _ = st.dir_info.try_insert(
                cur_cluster,
                DirParentInfo {
                    parent_cluster: new_dir_cluster,
                    first_slot: new_first_slot,
                    short_slot: new_short_slot,
                    ino: src_ino,
                    attr: cur_attr,
                    atime,
                    mtime,
                    ctime,
                },
            );
        }

        // Now remove the replaced destination entry (if any) allocation-free
        // and free/defer its clusters ONLY on confirmed `SlotDeleteOutcome::Deleted`.
        if let Some((dst_first_slot, dst_short_slot, dst_first_cluster, dst_ino, dst_is_dir)) =
            replacing_dst
        {
            let (mut dst_outcome, dst_del_res) = self.mark_slots_deleted_in_chain_tracked(
                &new_dir_chain,
                dst_first_slot,
                dst_short_slot,
            );
            if dst_outcome == SlotDeleteOutcome::Unknown {
                // Retry allocation-free slot verification once before leaving
                // the destination outcome indeterminate.
                match self.read_dir_slot(&new_dir_chain, dst_short_slot) {
                    Ok(v) if v[0] == 0xE5 => dst_outcome = SlotDeleteOutcome::Deleted,
                    Ok(_) => dst_outcome = SlotDeleteOutcome::Intact,
                    Err(_) => {}
                }
            }
            if dst_outcome == SlotDeleteOutcome::Deleted {
                _context.mark_target_removed();
                _context.mark_rename_committed();
                st.unbind_loc(&DirEntryLoc {
                    parent_cluster: new_dir_cluster,
                    short_slot: dst_short_slot,
                });
                if dst_is_dir && dst_first_cluster != 0 {
                    st.dir_info.remove(&dst_first_cluster);
                }
                let dst_live = st
                    .inodes
                    .get(&dst_ino)
                    .is_some_and(|w| w.strong_count() > 0);
                if dst_live {
                    if let Some(meta) = st.metas.get_mut(&dst_ino) {
                        meta.unlinked = true;
                        if saved_dst_deleted_name.is_some() {
                            meta.deleted_name = saved_dst_deleted_name;
                        }
                        if let Some(parent_arc) = saved_dst_deleted_parent.take() {
                            saved_dst_deleted_parent = meta.deleted_parent.replace(parent_arc);
                        }
                    }
                } else {
                    st.inodes.remove(&dst_ino);
                    let to_free = if let Some(meta) = st.metas.get_mut(&dst_ino) {
                        meta.unlinked = true;
                        core::mem::replace(&mut meta.first_cluster, 0)
                    } else {
                        let _ = st.metas.try_insert(
                            dst_ino,
                            Fat32InodeMeta {
                                ino: dst_ino,
                                is_root: false,
                                is_dir: dst_is_dir,
                                attr: if dst_is_dir { ATTR_DIRECTORY } else { 0 },
                                first_cluster: 0,
                                size: 0,
                                parent_cluster: new_dir_cluster,
                                first_slot: dst_first_slot,
                                short_slot: dst_short_slot,
                                atime: TimeSpec::default(),
                                mtime: TimeSpec::default(),
                                ctime: TimeSpec::default(),
                                unlinked: true,
                                deleted_name: None,
                                deleted_parent: None,
                                cluster_cursor: None,
                                tail_cluster: None,
                                parent_slot_cluster: None,
                            },
                        );
                        dst_first_cluster
                    };
                    if to_free != 0 {
                        if let Err(e) = self.free_chain_noalloc(&mut st, to_free) {
                            self.pending_reclaim_err.store(true, Ordering::Release);
                            if post_commit_err.is_none() {
                                post_commit_err = Some(e);
                            }
                        }
                    }
                    sync_retire_dst_ino = Some(dst_ino);
                }
            } else {
                // Source entry was already deleted while the previous destination
                // entry could not be confirmed deleted, leaving competing names
                // on disk; transition fail-closed to prevent further corruption.
                indeterminate_fault_after_cleanup = true;
                // On indeterminate (`Unknown`) destination deletion, mark
                // `rename_committed` WITHOUT `target_removed` or cluster
                // reclamation so VFS error reconciliation re-probes `new_name`
                // if reads recover (reconciling the committed rename when the
                // tombstone actually landed, or falling back to `source_removed`
                // when the old destination still resolves or reads still fail).
                if dst_outcome == SlotDeleteOutcome::Unknown {
                    _context.mark_rename_committed();
                }
                if post_commit_err.is_none() {
                    post_commit_err =
                        Some(dst_del_res.as_ref().err().copied().unwrap_or(FsError::Io));
                }
            }
            if let Err(e) = dst_del_res {
                if dst_outcome == SlotDeleteOutcome::Deleted {
                    // Preceding LFN cleanup failed after short-slot deletion;
                    // fault closed so stale LFN entries cannot be reused.
                    lfn_fault_after_cleanup = true;
                }
                if post_commit_err.is_none() {
                    post_commit_err = Some(e);
                }
            }
        }
        if indeterminate_fault_after_cleanup {
            self.mark_io_faulted();
        } else if lfn_fault_after_cleanup {
            self.mark_lfn_cleanup_faulted();
        }

        drop(st);
        if let Some(retire_ino) = sync_retire_dst_ino {
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, retire_ino);
            let mut st = self.state.lock();
            if st
                .inodes
                .get(&retire_ino)
                .map(|w| w.strong_count() == 0)
                .unwrap_or(true)
            {
                st.inodes.remove(&retire_ino);
                removed_dst_meta = st.metas.remove(&retire_ino);
            }
        }
        drop(removed_dst_meta);
        drop(saved_dst_deleted_parent);

        if let Some(e) = post_commit_err {
            return Err(e);
        }

        Ok(())
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let mut st = self.state.lock();
        let free = self.count_free_clusters(&mut st)?;
        let fsid_lo = (self.fs_id & 0xFFFF_FFFF) as i32;
        let fsid_hi = ((self.fs_id >> 32) & 0xFFFF_FFFF) as i32;
        Ok(FsStat {
            f_type: MSDOS_SUPER_MAGIC,
            f_bsize: self.geom.cluster_size as i64,
            f_blocks: u64::from(self.geom.data_clusters),
            f_bfree: u64::from(free),
            f_bavail: u64::from(free),
            f_files: 0,
            f_ffree: 0,
            f_fsid: [fsid_lo, fsid_hi],
            f_namelen: MAX_LFN_CHARS as i64,
            f_frsize: self.geom.cluster_size as i64,
            f_flags: if self.opts.readonly || self.is_io_faulted() {
                1
            } else {
                0
            },
        })
    }

    fn sync(&self) -> Result<(), FsError> {
        let fsinfo_res = {
            let mut st = self.state.lock();
            self.flush_fsinfo_locked(&mut st)
        };
        let dev_res = if self.opts.readonly || self.dev.is_read_only() {
            Ok(())
        } else {
            // Always issue the device durability barrier even if FSInfo
            // reconciliation failed so committed metadata/data still flushes.
            match self.dev.durability() {
                DurabilityGuarantee::WriteThrough => Ok(()),
                DurabilityGuarantee::FlushBarrier => self.dev.flush().map_err(map_block_error),
                DurabilityGuarantee::Unsupported => Err(FsError::NotSupported),
            }
        };
        let res = fsinfo_res.and(dev_res);
        if self.indeterminate_disk_fault.load(Ordering::Acquire)
            || self.pending_reclaim_err.load(Ordering::Acquire)
        {
            return Err(FsError::Io);
        }
        res
    }

    fn shutdown_sync(&self) -> Result<(), FsError> {
        match self.sync() {
            Ok(()) => Ok(()),
            // Writable FAT32 must not allow ordinary unmount to treat a
            // missing or failed block durability barrier as a clean flush
            // (matching ext2's `shutdown_sync` durability contract).
            Err(FsError::NotSupported) if !(self.opts.readonly || self.dev.is_read_only()) => {
                Err(FsError::Io)
            }
            Err(err) => Err(err),
        }
    }
}

impl Fat32Inode {
    /// Retire a single published non-root inode from the `Fat32Fs` cache and
    /// return its preserved `deleted_parent` (if any) so `Drop` can unwind deep
    /// unlinked-directory chains iteratively in O(1) kernel stack.
    fn retire_single(&self) -> Option<Arc<Fat32Inode>> {
        if self.ino == ROOT_INO || !self.published.swap(false, Ordering::AcqRel) {
            return None;
        }
        let mut retire_fs: Option<Arc<Fat32Fs>> = None;
        let mut removed_meta: Option<Fat32InodeMeta> = None;
        if let Some(fs) = self.fs.upgrade() {
            let mut st = fs.state.lock();
            // Only remove if the cache still points to a dead Weak (i.e. not
            // already taken over by synchronous unlink/rename retirement or
            // replaced by a newer inode).
            let dead = st
                .inodes
                .get(&self.ino)
                .is_some_and(|w| w.strong_count() == 0);
            if dead {
                let is_unlinked = st.metas.get(&self.ino).is_some_and(|m| m.unlinked);
                if is_unlinked {
                    // Claim exclusive deferred retirement by removing `st.inodes`
                    // now (matching synchronous unlink/rename retirement) while
                    // retaining `st.metas` as an allocation-free identity
                    // reservation across `notify_inode_destroyed` outside locks,
                    // preventing any racing stale drop from double-retiring or
                    // recycling `self.ino` prematurely.
                    st.inodes.remove(&self.ino);
                    let cluster_to_free = st
                        .metas
                        .get_mut(&self.ino)
                        .map(|m| core::mem::replace(&mut m.first_cluster, 0))
                        .unwrap_or(0);
                    if cluster_to_free != 0
                        && fs
                            .free_chain_noalloc_for_confirmed_detach(&mut st, cluster_to_free)
                            .is_err()
                    {
                        // Preserve known-intact FAT state (do not escalate
                        // `indeterminate_disk_fault`), but prevent `shutdown_sync`
                        // from reporting clean durability while detached clusters
                        // remain unreclaimed on disk.
                        fs.pending_reclaim_err.store(true, Ordering::Release);
                    }
                    drop(st);
                    retire_fs = Some(fs);
                } else {
                    st.inodes.remove(&self.ino);
                    if let Some(meta) = st.metas.remove(&self.ino) {
                        let loc = DirEntryLoc {
                            parent_cluster: meta.parent_cluster,
                            short_slot: meta.short_slot,
                        };
                        if st.loc_to_ino.get(&loc).copied() == Some(self.ino)
                            && self.ino == make_slot_ino(loc.parent_cluster, loc.short_slot)
                        {
                            st.unbind_loc(&loc);
                        }
                        removed_meta = Some(meta);
                    }
                }
            }
        }
        let mut next_parent = removed_meta
            .as_mut()
            .and_then(|meta| meta.deleted_parent.take());
        drop(removed_meta);
        // Retire inotify/fanotify watches strictly outside `fs.state.lock()` on
        // deferred final reclamation of an unlinked inode, then release the
        // `st.metas` identity reservation once watch retirement completes.
        if let Some(fs) = retire_fs {
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, self.ino);
            let mut retired_meta: Option<Fat32InodeMeta> = None;
            {
                let mut st = fs.state.lock();
                if !st.inodes.contains_key(&self.ino) {
                    retired_meta = st.metas.remove(&self.ino);
                }
            }
            if next_parent.is_none() {
                next_parent = retired_meta
                    .as_mut()
                    .and_then(|meta| meta.deleted_parent.take());
            }
            drop(retired_meta);
        }
        next_parent
    }
}

impl Drop for Fat32Inode {
    fn drop(&mut self) {
        let mut next_parent = self.retire_single();
        while let Some(parent_arc) = next_parent {
            // `Arc::into_inner` atomically releases this reference and yields
            // ownership ONLY if it dropped the final strong count, eliminating
            // any concurrent recursive `Drop::drop` race across ancestor links.
            if let Some(parent_inode) = Arc::into_inner(parent_arc) {
                next_parent = parent_inode.retire_single();
                // `published` is already `false`, so `Drop::drop` returns immediately.
                drop(parent_inode);
            } else {
                break;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotDeleteOutcome {
    Intact,
    Deleted,
    Unknown,
}

impl Inode for Fat32Inode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        self.is_dir
    }

    fn is_file(&self) -> bool {
        !self.is_dir
    }

    fn is_fsync_eligible(&self) -> bool {
        true
    }

    fn is_disk_backed(&self) -> bool {
        true
    }

    fn mark_unlinked_for_watch_retire(&self) -> bool {
        true
    }

    fn io_device_key(
        &self,
        _op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        self.fs
            .upgrade()
            .map(|fs| crate::traits::block_device_io_key(fs.dev.as_ref()))
            .unwrap_or(kernel_core::cgroup::IoDeviceKey::WILDCARD)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let mut st = fs.state.lock();
        let meta = st.metas.get_mut(&self.ino).ok_or(FsError::NotFound)?;

        let mode = if meta.is_dir {
            FileMode::directory(0o777 & !fs.opts.dmask)
        } else {
            let mut perm = 0o777 & !fs.opts.fmask;
            if (meta.attr & ATTR_READ_ONLY) != 0 {
                perm &= !0o222;
            }
            FileMode::regular(perm)
        };

        // Directories have no size on disk and files can own clusters past EOF.
        // The zero-based tail index gives the allocation without building a Vec.
        let clusters = match (meta.first_cluster, meta.tail_cluster) {
            (0, _) => 0,
            (_, Some((idx, _))) => idx + 1,
            (first, None) => {
                let tail = fs.find_chain_tail(first, None)?;
                meta.tail_cluster = Some(tail);
                tail.0 + 1
            }
        };
        let allocated = clusters as u64 * fs.geom.cluster_size as u64;
        let size = if meta.is_dir {
            allocated
        } else {
            u64::from(meta.size)
        };
        let blocks = allocated / 512;

        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode,
            nlink: if meta.unlinked {
                0
            } else if meta.is_dir {
                2
            } else {
                1
            },
            uid: fs.opts.uid,
            gid: fs.opts.gid,
            rdev: 0,
            size,
            blksize: fs.geom.cluster_size as u32,
            blocks,
            atime: meta.atime,
            mtime: meta.mtime,
            ctime: meta.ctime,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let seekable = !self.is_dir;
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if !self.is_dir {
            return Err(FsError::NotDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let mut st = fs.state.lock();
        let meta = st.metas.get(&self.ino).ok_or(FsError::NotFound)?;
        if meta.unlinked {
            return Ok(None);
        }
        let dir_cluster = meta.first_cluster;

        // Synthesize '.' and '..' at offsets 0 and 1 so root and subdirectories
        // behave consistently with POSIX/Linux `vfat`.
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: try_dirent_name(".")?,
                    ino: self.ino,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 1 {
            let parent_ino = if self.ino == ROOT_INO || meta.parent_cluster == fs.geom.root_cluster
            {
                ROOT_INO
            } else if let Some(info) = st.dir_info.get(&meta.parent_cluster) {
                info.ino
            } else {
                st.metas
                    .iter()
                    .find(|(_, m)| {
                        m.is_dir && !m.unlinked && m.first_cluster == meta.parent_cluster
                    })
                    .map(|(&ino, _)| ino)
                    .unwrap_or(ROOT_INO)
            };
            return Ok(Some((
                2,
                DirEntry {
                    name: try_dirent_name("..")?,
                    ino: parent_ino,
                    file_type: FileType::Directory,
                },
            )));
        }

        // Cursor for real entries is `short_slot + 2` so deleting earlier entries
        // mid-iteration never skips subsequent entries.
        let min_slot = offset - 2;
        let cache_hit = st
            .dir_cache
            .as_ref()
            .is_some_and(|(cached_cluster, _)| *cached_cluster == dir_cluster);
        if !cache_hit {
            let scanned = fs.scan_directory(dir_cluster)?;
            st.dir_cache = Some((dir_cluster, scanned));
        }
        let entries = &st.dir_cache.as_ref().expect("dir_cache populated").1;
        let start_idx = entries.partition_point(|e| e.short_slot < min_slot);
        for entry in &entries[start_idx..] {
            if entry.name == "." || entry.name == ".." {
                continue;
            }
            let loc = DirEntryLoc {
                parent_cluster: dir_cluster,
                short_slot: entry.short_slot,
            };
            let ino = st
                .loc_to_ino
                .get(&loc)
                .copied()
                .unwrap_or_else(|| make_slot_ino(dir_cluster, entry.short_slot));
            let file_type = if (entry.attr & ATTR_DIRECTORY) != 0 {
                FileType::Directory
            } else {
                FileType::Regular
            };
            let name = try_dirent_name(&entry.name)?;
            let next_offset = entry.short_slot.checked_add(3).ok_or(FsError::Invalid)?;
            return Ok(Some((
                next_offset,
                DirEntry {
                    name,
                    ino,
                    file_type,
                },
            )));
        }
        Ok(None)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let _io = self.io_lock.read();

        // Snapshot metadata under `fs.state`, then release `fs.state` before
        // traversing FAT clusters or reading file data from the block device.
        let (to_read, first_cluster, cursor) = {
            let st = fs.state.lock();
            let meta = st.metas.get(&self.ino).ok_or(FsError::NotFound)?;
            let file_size = u64::from(meta.size);
            if offset >= file_size {
                return Ok(0);
            }
            let to_read = (buf.len() as u64).min(file_size - offset) as usize;
            if to_read == 0 || meta.first_cluster == 0 {
                return Ok(0);
            }
            (to_read, meta.first_cluster, meta.cluster_cursor)
        };

        let cs = fs.geom.cluster_size;
        let end_u64 = offset.checked_add(to_read as u64).ok_or(FsError::Io)?;
        let start_ci = (offset as usize) / cs;
        let end_ci = ((end_u64 as usize) - 1) / cs;
        let count = end_ci - start_ci + 1;
        let (clusters, next_cursor) =
            fs.resolve_cluster_range(first_cluster, cursor, start_ci, count)?;
        let first_in_c = (offset as usize) - start_ci * cs;
        fs.read_clusters_coalesced(&clusters, first_in_c, &mut buf[..to_read])?;

        if let Some(cur) = next_cursor {
            let mut st = fs.state.lock();
            if let Some(meta) = st.metas.get_mut(&self.ino) {
                if meta.first_cluster == first_cluster {
                    meta.cluster_cursor = Some(cur);
                }
            }
        }
        Ok(to_read)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let _io = self.io_lock.write();
        let (written, _) = fs.write_at_with_io_lock(self.ino, Some(offset), None, data)?;
        Ok(written)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let _io = self.io_lock.write();
        fs.write_at_with_io_lock(self.ino, None, None, data)
    }

    fn append_write_aligned(&self, data: &[u8], align: u64) -> Result<(usize, u64), FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let _io = self.io_lock.write();
        fs.write_at_with_io_lock(self.ino, None, Some(align), data)
    }

    fn append_write_limited(
        &self,
        data: &[u8],
        max_file_size: u64,
        direct_align: Option<usize>,
        _sync: bool,
    ) -> Result<Option<(usize, u64)>, FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        fs.require_writable()?;
        let _io = self.io_lock.write();
        let eof = {
            let st = fs.state.lock();
            u64::from(st.metas.get(&self.ino).ok_or(FsError::NotFound)?.size)
        };
        if let Some(align) = direct_align {
            if !data.is_empty()
                && (!data.len().is_multiple_of(align) || !eof.is_multiple_of(align as u64))
            {
                return Err(FsError::Invalid);
            }
        }
        let Some(allowed) =
            crate::traits::rlimit_fsize_clamp_len(max_file_size, eof, data.len(), direct_align)
        else {
            return Ok(None);
        };
        let eof_align = direct_align.map(|a| a as u64);
        fs.write_at_with_io_lock(self.ino, None, eof_align, &data[..allowed])
            .map(Some)
    }

    fn check_acct_appendable(&self, record_len: u64) -> Result<(), FsError> {
        if self.is_dir {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        fs.require_writable()?;
        let st = fs.state.lock();
        let meta = st.metas.get(&self.ino).ok_or(FsError::NotFound)?;
        let end = u64::from(meta.size)
            .checked_add(record_len)
            .ok_or(FsError::Invalid)?;
        u32::try_from(end).map_err(|_| FsError::Invalid)?;
        Ok(())
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let _io = self.io_lock.write();
        fs.truncate_with_io_lock(self.ino, len)
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        fs.require_writable()?;
        let mut st = fs.state.lock();
        let mut updated = st.metas.get(&self.ino).ok_or(FsError::NotFound)?.clone();
        if let Some(mode) = attr.mode {
            if !updated.is_dir {
                if (mode & 0o222) == 0 {
                    updated.attr |= ATTR_READ_ONLY;
                } else {
                    updated.attr &= !ATTR_READ_ONLY;
                }
            }
        }
        if let Some(atime) = attr.atime {
            updated.atime = atime;
        }
        if let Some(mtime) = attr.mtime {
            updated.mtime = mtime;
        }
        updated.ctime = TimeSpec::realtime_now();
        fs.write_back_dir_entry(&mut updated)?;
        if updated.is_dir && updated.first_cluster != 0 {
            if let Some(info) = st.dir_info.get_mut(&updated.first_cluster) {
                info.attr = updated.attr;
                info.atime = updated.atime;
                info.mtime = updated.mtime;
                info.ctime = updated.ctime;
            }
        }
        if let Some(meta) = st.metas.get_mut(&self.ino) {
            *meta = updated;
        }
        Ok(())
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        fs.sync()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Format an in-memory or block-device byte buffer as a valid FAT32 volume.
/// Exposed for tests and image creation helpers.
#[cfg(test)]
pub(crate) fn format_fat32_buffer(total_sectors: u32, sectors_per_cluster: u8) -> Vec<u8> {
    let bps: usize = 512;
    let reserved: u16 = 32;
    let num_fats: u8 = 2;
    let spc = u32::from(sectors_per_cluster);
    // Compute FAT size large enough for all data clusters.
    let approx_clusters = (total_sectors - u32::from(reserved)) / spc;
    let fat_size_32 = ((approx_clusters + 2) * 4).div_ceil(bps as u32).max(1);
    let first_data = u32::from(reserved) + u32::from(num_fats) * fat_size_32;
    let data_clusters = (total_sectors - first_data) / spc;

    let mut img = alloc::vec![0u8; (total_sectors as usize) * bps];

    // Boot sector (BPB)
    img[0] = 0xEB;
    img[1] = 0x58;
    img[2] = 0x90;
    img[3..11].copy_from_slice(b"NILIXFAT");
    write_u16_le(&mut img, 11, bps as u16);
    img[13] = sectors_per_cluster;
    write_u16_le(&mut img, 14, reserved);
    img[16] = num_fats;
    write_u16_le(&mut img, 17, 0); // root_entry_count == 0
    write_u16_le(&mut img, 19, 0); // total_sectors_16 == 0
    img[21] = 0xF8; // media descriptor
    write_u16_le(&mut img, 22, 0); // fat_size_16 == 0
    write_u32_le(&mut img, 32, total_sectors);
    write_u32_le(&mut img, 36, fat_size_32);
    write_u16_le(&mut img, 42, 0); // fs_version
    write_u32_le(&mut img, 44, 2); // root_cluster = 2
    write_u16_le(&mut img, 48, 1); // fs_info_sector = 1
    write_u16_le(&mut img, 50, 6); // backup boot sector
    img[66] = 0x29;
    img[82..90].copy_from_slice(b"FAT32   ");
    img[510] = 0x55;
    img[511] = 0xAA;

    // FSInfo sector at sector 1
    let fi_off = bps;
    write_u32_le(&mut img, fi_off, FSINFO_LEAD_SIG);
    write_u32_le(&mut img, fi_off + 484, FSINFO_STRUCT_SIG);
    write_u32_le(&mut img, fi_off + 488, data_clusters.saturating_sub(1));
    write_u32_le(&mut img, fi_off + 492, 3);
    write_u32_le(&mut img, fi_off + 508, FSINFO_TRAIL_SIG);

    // Initialize both FAT tables: entries 0, 1 (reserved) and 2 (root dir EOC).
    for fat_idx in 0..u32::from(num_fats) {
        let base = (u32::from(reserved) + fat_idx * fat_size_32) as usize * bps;
        write_u32_le(&mut img, base, 0x0FFF_FFF8);
        write_u32_le(&mut img, base + 4, 0x0FFF_FFFF);
        write_u32_le(&mut img, base + 8, FAT32_EOC_WRITE);
    }

    img
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::topology;
    use alloc::vec;
    use block::Bio;
    use core::sync::atomic::AtomicBool;

    pub(crate) struct MemBlockDevice {
        name: &'static str,
        data: Mutex<Vec<u8>>,
        readonly: AtomicBool,
    }

    impl MemBlockDevice {
        pub(crate) fn test_new(name: &'static str, data: Vec<u8>) -> Arc<Self> {
            Arc::new(Self {
                name,
                data: Mutex::new(data),
                readonly: AtomicBool::new(false),
            })
        }
    }

    impl BlockDevice for MemBlockDevice {
        fn name(&self) -> &str {
            self.name
        }

        fn capacity_sectors(&self) -> u64 {
            (self.data.lock().len() / 512) as u64
        }

        fn is_read_only(&self) -> bool {
            self.readonly.load(Ordering::Acquire)
        }

        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let off = (sector as usize) * 512;
            let data = self.data.lock();
            if off + buf.len() > data.len() {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&data[off..off + buf.len()]);
            Ok(buf.len())
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            if self.is_read_only() {
                return Err(BlockError::ReadOnly);
            }
            let off = (sector as usize) * 512;
            let mut data = self.data.lock();
            if off + buf.len() > data.len() {
                return Err(BlockError::Invalid);
            }
            data[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&self) -> Result<(), BlockError> {
            Ok(())
        }

        fn durability(&self) -> DurabilityGuarantee {
            DurabilityGuarantee::FlushBarrier
        }
    }

    fn test_mutation_ctx() -> (topology::WriteGuard, ()) {
        (topology::write(), ())
    }

    #[test]
    fn test_fat32_mount_create_lfn_read_write_and_remount() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(2048, 2); // 1 MiB volume, 1 KiB clusters
        let dev = MemBlockDevice::test_new("fat32test0", img);

        let long_name = "Very Long Unicode File Name — 测试文档.txt";
        let payload = vec![0x5Au8; 3072]; // spans 3 clusters

        {
            let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
            assert_eq!(fs.fs_type(), "vfat");
            let stfs = fs.statfs().expect("statfs");
            assert_eq!(stfs.f_type, MSDOS_SUPER_MAGIC);
            assert!(stfs.f_bfree > 0);

            let root = fs.root_inode();
            let (guard, _) = test_mutation_ctx();
            let ctx = guard.setup(0, 0);

            // Create both an 8.3 short file and an LFN file.
            let short_file = fs
                .create(&root, "README.TXT", FileMode::regular(0o644), &ctx)
                .expect("create 8.3");
            assert_eq!(short_file.stat().unwrap().blocks, 0);
            assert_eq!(short_file.write_at(0, b"h").unwrap(), 1);
            assert_eq!(short_file.stat().unwrap().blocks, 2);
            assert_eq!(stfs.f_bfree - fs.statfs().unwrap().f_bfree, 1);
            assert_eq!(short_file.write_at(1, b"ello fat32").expect("write"), 10);
            let (app_n, new_end) = short_file.append_write(b"!").expect("append");
            assert_eq!(app_n, 1);
            assert_eq!(new_end, 12);

            let lfn_file = fs
                .create(&root, long_name, FileMode::regular(0o644), &ctx)
                .expect("create LFN");
            assert_eq!(
                lfn_file.write_at(0, &payload).expect("write lfn"),
                payload.len()
            );
            lfn_file.truncate(2500).expect("truncate down");
            let stat = lfn_file.stat().expect("stat");
            assert_eq!((stat.size, stat.blocks), (2500, 6));

            // Case-insensitive lookup works on both 8.3 and LFN.
            let found_ci = fs
                .lookup(&root, "readme.txt")
                .expect("case-insensitive lookup");
            assert_eq!(found_ci.ino(), short_file.ino());
            let alias = fs.lookup(&root, "VeryLo~1.TxT").expect("lookup LFN alias");
            assert_eq!(alias.ino(), lfn_file.ino());
            assert!(matches!(
                fs.create(&root, "verylo~1.txt", FileMode::regular(0o644), &ctx),
                Err(FsError::Exists)
            ));

            // A mixed-case LFN can reserve ~2 even though its own alias is ~1.
            fs.create(&root, "LongFi~2.txt", FileMode::regular(0o644), &ctx)
                .expect("create mixed-case LFN");
            let next = fs
                .create(&root, "Long File Name.txt", FileMode::regular(0o644), &ctx)
                .expect("create with conflicting alias");
            assert_eq!(fs.lookup(&root, "LONGFI~3.TXT").unwrap().ino(), next.ino());

            // Simulate a volume with an extra cluster allocated beyond EOF.
            {
                let mut st = fs.state.lock();
                let ino = short_file.ino();
                let tail = st.metas.get(&ino).unwrap().tail_cluster.expect("file tail");
                let extra = fs.alloc_cluster(&mut st, true).expect("preallocate");
                fs.attach_detached_chain_locked(&mut st, ino, Some(tail), &[extra])
                    .expect("attach extra cluster");
            }
            assert_eq!(short_file.stat().unwrap().blocks, 4);

            // Sync persists FSInfo and flushes block device.
            fs.sync().expect("sync");
        }

        // Remount from the same backing device and verify persistence.
        let fs2 = Fat32Fs::mount(dev.clone()).expect("remount fat32");
        let root2 = fs2.root_inode();

        let short2 = fs2.lookup(&root2, "README.TXT").expect("lookup short");
        let stat = short2.stat().unwrap();
        assert_eq!((stat.size, stat.blocks), (12, 4));
        let lookups = fs2.fat_entry_lookups.load(Ordering::SeqCst);
        assert_eq!(short2.stat().unwrap().blocks, 4);
        assert_eq!(fs2.fat_entry_lookups.load(Ordering::SeqCst), lookups);
        let mut buf = [0u8; 32];
        let n = short2.read_at(0, &mut buf).expect("read short");
        assert_eq!(&buf[..n], b"hello fat32!");

        let lfn2 = fs2.lookup(&root2, long_name).expect("lookup lfn");
        let alias2 = fs2.lookup(&root2, "VERYLO~1.TXT").expect("remounted alias");
        assert_eq!(alias2.ino(), lfn2.ino());
        assert_eq!(alias2.stat().unwrap().blocks, 6);
        let mut lfn_buf = vec![0u8; 3000];
        let ln = lfn2.read_at(0, &mut lfn_buf).expect("read lfn");
        assert_eq!(ln, 2500);
        assert!(lfn_buf[..2500].iter().all(|&b| b == 0x5A));
        lfn2.truncate(1025).unwrap();
        assert_eq!(alias2.stat().unwrap().blocks, 4);
        lfn2.truncate(0).unwrap();
        assert_eq!(alias2.stat().unwrap().blocks, 0);

        // Replacing another file via its 8.3 short alias must preserve the
        // destination's long filename and short alias across remount.
        let (guard2, _) = test_mutation_ctx();
        let ctx2 = guard2.setup(0, 0);
        let temp = fs2
            .create(&root2, "TEMP.TXT", FileMode::regular(0o644), &ctx2)
            .expect("create TEMP.TXT");
        assert_eq!(temp.write_at(0, b"replaced").unwrap(), 8);
        let temp_ino = temp.ino();
        let lfn2_ino = lfn2.ino();
        drop(temp);
        drop(lfn2);
        drop(alias2);
        fs2.rename(
            &root2,
            "TEMP.TXT",
            &root2,
            "VERYLO~1.TXT",
            false,
            temp_ino,
            Some(lfn2_ino),
            &ctx2,
        )
        .expect("replace via destination short alias");
        let after_lfn = fs2
            .lookup(&root2, long_name)
            .expect("LFN preserved after alias replace");
        let after_alias = fs2
            .lookup(&root2, "VERYLO~1.TXT")
            .expect("alias preserved after alias replace");
        assert_eq!(after_lfn.ino(), after_alias.ino());
        let mut repl_buf = [0u8; 16];
        assert_eq!(after_lfn.read_at(0, &mut repl_buf).unwrap(), 8);
        assert_eq!(&repl_buf[..8], b"replaced");
        drop(after_lfn);
        drop(after_alias);
        drop(root2);
        drop(fs2);

        let fs3 = Fat32Fs::mount(dev).expect("remount 3");
        let root3 = fs3.root_inode();
        let remount_lfn = fs3.lookup(&root3, long_name).expect("LFN survives remount");
        let remount_alias = fs3
            .lookup(&root3, "VERYLO~1.TXT")
            .expect("alias survives remount");
        assert_eq!(remount_lfn.ino(), remount_alias.ino());
        assert_eq!(remount_lfn.read_at(0, &mut repl_buf).unwrap(), 8);
        assert_eq!(&repl_buf[..8], b"replaced");
    }

    #[test]
    fn test_fat32_mkdir_rename_unlink_and_open_unlinked() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(2048, 2);
        let dev = MemBlockDevice::test_new("fat32test1", img);
        let fs = Fat32Fs::mount(dev).expect("mount");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        let dir_a = fs
            .create(&root, "dir_alpha", FileMode::directory(0o755), &ctx)
            .expect("mkdir dir_alpha");
        let dir_b = fs
            .create(&root, "dir_beta", FileMode::directory(0o755), &ctx)
            .expect("mkdir dir_beta");

        let file = fs
            .create(&dir_a, "moving_file.dat", FileMode::regular(0o644), &ctx)
            .expect("create");
        assert_eq!(file.write_at(0, b"payload-1234").expect("write"), 12);
        let orig_ino = file.ino();

        // An allocation failure drops an unpublished value inline under
        // the state lock. It must leave the live inode's metadata intact.
        {
            let st = fs.state.lock();
            drop(Fat32Inode {
                published: AtomicBool::new(false),
                fs: Arc::downgrade(&fs),
                fs_id: fs.fs_id,
                ino: orig_ino,
                is_dir: false,
                io_lock: RwLock::new(()),
            });
            assert!(st.metas.contains_key(&orig_ino));
            assert_eq!(st.inodes.get(&orig_ino).unwrap().strong_count(), 1);
        }

        // Renaming to the same file's alias leaves its long name intact.
        fs.rename(
            &dir_a,
            "moving_file.dat",
            &dir_a,
            "MOVING~1.DAT",
            false,
            orig_ino,
            Some(orig_ino),
            &ctx,
        )
        .expect("rename to own alias");
        assert_eq!(
            fs.lookup(&dir_a, "moving_file.dat").unwrap().ino(),
            orig_ino
        );

        // Cross-directory rename preserves inode identity and content.
        fs.rename(
            &dir_a,
            "moving~1.dat",
            &dir_b,
            "renamed_file.dat",
            true,
            orig_ino,
            None,
            &ctx,
        )
        .expect("rename");
        assert!(matches!(
            fs.lookup(&dir_a, "moving_file.dat"),
            Err(FsError::NotFound)
        ));
        let moved = fs.lookup(&dir_b, "renamed_file.dat").expect("lookup moved");
        assert_eq!(moved.ino(), orig_ino);

        // Non-empty rmdir fails with NotEmpty.
        let dir_b_ino = dir_b.ino();
        assert!(matches!(
            fs.unlink(&root, "dir_beta", dir_b_ino, Some(true), &ctx),
            Err(FsError::NotEmpty)
        ));

        // Open-then-unlink keeps data readable until last Arc drops, then reclaims clusters.
        let free_before = fs.statfs().expect("statfs").f_bfree;
        fs.unlink(&dir_b, "RENAME~1.DAT", orig_ino, Some(false), &ctx)
            .expect("unlink");
        assert!(matches!(
            fs.lookup(&dir_b, "renamed_file.dat"),
            Err(FsError::NotFound)
        ));
        let mut rbuf = [0u8; 16];
        assert_eq!(file.read_at(0, &mut rbuf).expect("read open-unlinked"), 12);
        assert_eq!(&rbuf[..12], b"payload-1234");
        drop(file);
        drop(moved);
        let free_after = fs.statfs().expect("statfs").f_bfree;
        assert_eq!(free_after, free_before + 1);

        // Now dir_beta is empty and can be removed.
        fs.unlink(&root, "dir_beta", dir_b_ino, Some(true), &ctx)
            .expect("rmdir empty");
    }

    #[test]
    fn test_fat32_rejects_readonly_writes_and_corrupt_bpb() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        // Corrupt BPB (bad signature) must fail mount.
        let bad = MemBlockDevice::test_new("fat32bad", vec![0u8; 512 * 64]);
        assert!(matches!(Fat32Fs::mount(bad), Err(FsError::Invalid)));

        // Read-only mount rejects create.
        let img = format_fat32_buffer(1024, 1);
        let dev = MemBlockDevice::test_new("fat32ro", img);
        let lease_key = Arc::as_ptr(&dev) as *const () as usize;
        let opts = Fat32MountOptions {
            readonly: true,
            ..Fat32MountOptions::default()
        };
        let fs = Fat32Fs::mount_with_options(dev, lease_key, opts).expect("mount ro");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);
        assert!(matches!(
            fs.create(&root, "nope.txt", FileMode::regular(0o644), &ctx),
            Err(FsError::ReadOnly)
        ));
    }

    #[test]
    fn test_fat32_detects_circular_fat_chain() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let mut img = format_fat32_buffer(1024, 1);
        // Point root cluster 2 back to itself in FAT0 (cycle!).
        let fat0_off = 32 * 512;
        write_u32_le(&mut img, fat0_off + 8, 2);
        let dev = MemBlockDevice::test_new("fat32cycle", img);
        let fs = Fat32Fs::mount(dev).expect("mount");
        let root = fs.root_inode();
        assert!(matches!(fs.lookup(&root, "anything"), Err(FsError::Io)));
        assert!(matches!(root.stat(), Err(FsError::Io)));
    }

    #[test]
    fn short_name_tails_match_both_spellings_and_exclude_rename_slots() {
        let entry = |short_slot, short_name, name: &str| ParsedDirEntry {
            name: String::from(name),
            short_name,
            attr: ATTR_ARCHIVE,
            first_cluster: 0,
            size: 0,
            first_slot: short_slot - 1,
            short_slot,
            atime: TimeSpec::new(0, 0),
            mtime: TimeSpec::new(0, 0),
            ctime: TimeSpec::new(0, 0),
        };
        let entries = [
            entry(1, *b"a~2     txt", "A~1.TxT"),
            entry(3, *b"A~3     TXT", "a~4.tXt"),
            entry(5, *b"A~05    TXT", "A~5.bin"),
            entry(7, *b"B~5     TXT", "A~5x.txt"),
        ];
        let generate = |n, ignore: &[usize]| {
            generate_unique_short_name("A +.txt", entries[..n].iter(), ignore).unwrap()
        };
        // Two entries can fill four tails. Near misses do not reserve ~5.
        assert_eq!(generate(2, &[]), *b"A~5     TXT");
        assert_eq!(generate(4, &[]), *b"A~5     TXT");
        assert_eq!(generate(4, &[3]), *b"A~3     TXT");
        assert_eq!(generate(4, &[3, 1]), *b"A~1     TXT");
    }

    #[test]
    fn short_name_generation_visits_each_entry_once_and_reuses_gaps() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let dev = MemBlockDevice::test_new("fat32-aliases", format_fat32_buffer(2048, 1));
        let fs = Fat32Fs::mount(dev).unwrap();
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);
        let mode = FileMode::regular(0o644);
        for n in 1..=100 {
            let name = alloc::format!("Shared family report {n}.txt");
            fs.create(&root, &name, mode, &ctx).unwrap();
        }
        let entries = fs.scan_directory(fs.geom.root_cluster).unwrap();
        assert_eq!(entries.len(), 100);
        // The old candidate loop visited 54 and 5,049 entries respectively.
        for (k, expected) in [(9, *b"SHARE~10TXT"), (99, *b"SHAR~100TXT")] {
            let mut visits = 0;
            let prefix = entries[..k].iter().inspect(|_| visits += 1);
            let next = generate_unique_short_name("Shared report.txt", prefix, &[]).unwrap();
            assert_eq!(visits, k);
            assert_eq!(next, expected);
            assert_eq!(entries[k].short_name, expected);
        }

        #[cfg(feature = "host_harness")]
        {
            crate::allocation_probe::fail_allocations_from(0);
            let result = generate_unique_short_name("Shared report.txt", entries.iter(), &[]);
            assert!(crate::allocation_probe::finish_failure());
            assert_eq!(result, Err(FsError::NoMem));
        }

        let gap = fs.lookup(&root, "share~42.txt").unwrap();
        fs.unlink(&root, "share~42.txt", gap.ino(), Some(false), &ctx)
            .unwrap();
        let replacement = fs
            .create(&root, "Shared replacement.txt", mode, &ctx)
            .unwrap();
        assert_eq!(
            fs.lookup(&root, "SHARE~42.TXT").unwrap().ino(),
            replacement.ino()
        );
        fs.rename(
            &root,
            "Shared replacement.txt",
            &root,
            "Shared renamed.txt",
            false,
            replacement.ino(),
            None,
            &ctx,
        )
        .unwrap();
        assert_eq!(
            fs.lookup(&root, "SHARE~42.TXT").unwrap().ino(),
            replacement.ino()
        );
    }

    #[test]
    fn test_fat32_directory_expansion_and_readdir() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(2048, 1); // 512-byte clusters (16 dir slots/cluster)
        let dev = MemBlockDevice::test_new("fat32grow", img);
        let fs = Fat32Fs::mount(dev).expect("mount");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        assert_eq!(root.stat().unwrap().blocks, 1);
        // Twenty entries with three LFN slots and one 8.3 slot each need five clusters.
        for i in 0..20u32 {
            let name = alloc::format!("long_filename_entry_{:02}.data", i);
            let f = fs
                .create(&root, &name, FileMode::regular(0o644), &ctx)
                .expect("create in growing dir");
            assert_eq!(f.write_at(0, name.as_bytes()).expect("write"), name.len());
        }

        let stat = root.stat().unwrap();
        assert_eq!((stat.size, stat.blocks), (5 * 512, 5));

        // Enumerate via readdir and verify '.' + '..' + all 20 entries.
        let mut names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = root.readdir(off).expect("readdir") {
            assert!(next > off);
            names.push(ent.name);
            off = next;
        }
        assert_eq!(names.len(), 22);
        assert_eq!(names[0], ".");
        assert_eq!(names[1], "..");
        assert!(names.iter().any(|n| n == "long_filename_entry_00.data"));
        assert!(names.iter().any(|n| n == "long_filename_entry_19.data"));
    }

    #[test]
    fn test_fat32_deep_dotdot_and_directory_parent_after_arc_drop() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(1024, 1);
        let dev = MemBlockDevice::test_new("fat32depth", img);
        let fs = Fat32Fs::mount(dev).expect("mount");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        let a = fs
            .create(&root, "alpha", FileMode::directory(0o755), &ctx)
            .expect("mkdir alpha");
        let a_ino = a.ino();
        let b = fs
            .create(&a, "beta", FileMode::directory(0o755), &ctx)
            .expect("mkdir beta");
        let b_ino = b.ino();
        let c = fs
            .create(&b, "gamma", FileMode::directory(0o755), &ctx)
            .expect("mkdir gamma");

        // Drop intermediate Arc<Fat32Inode> handles to prove reconstruction works.
        drop(b);
        drop(a);

        let parent_of_c = fs.lookup(&c, "..").expect("lookup c/..");
        assert_eq!(parent_of_c.ino(), b_ino);
        assert_ne!(parent_of_c.ino(), root.ino());

        let dp_c = fs
            .directory_parent(&c)
            .expect("directory_parent(c)")
            .expect("c has parent");
        assert!(dp_c.attached);
        assert_eq!(dp_c.name, "gamma");
        assert_eq!(dp_c.inode.ino(), b_ino);

        let dp_b = fs
            .directory_parent(&dp_c.inode)
            .expect("directory_parent(b)")
            .expect("b has parent");
        assert!(dp_b.attached);
        assert_eq!(dp_b.name, "beta");
        assert_eq!(dp_b.inode.ino(), a_ino);

        let dp_a = fs
            .directory_parent(&dp_b.inode)
            .expect("directory_parent(a)")
            .expect("a has parent");
        assert!(dp_a.attached);
        assert_eq!(dp_a.name, "alpha");
        assert_eq!(dp_a.inode.ino(), root.ino());
    }

    #[test]
    fn test_fat32_stable_readdir_cursor_during_unlink() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(1024, 1);
        let dev = MemBlockDevice::test_new("fat32cursor", img);
        let fs = Fat32Fs::mount(dev).expect("mount");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        let f1 = fs
            .create(&root, "one.txt", FileMode::regular(0o644), &ctx)
            .expect("f1");
        let f1_ino = f1.ino();
        drop(f1);
        let _f2 = fs
            .create(&root, "two.txt", FileMode::regular(0o644), &ctx)
            .expect("f2");
        let _f3 = fs
            .create(&root, "three.txt", FileMode::regular(0o644), &ctx)
            .expect("f3");

        let (off1, e0) = root.readdir(0).unwrap().unwrap();
        assert_eq!(e0.name, ".");
        let (off2, e1) = root.readdir(off1).unwrap().unwrap();
        assert_eq!(e1.name, "..");
        let (off3, e2) = root.readdir(off2).unwrap().unwrap();
        assert_eq!(e2.name, "one.txt");

        // Unlink the entry we just returned; next readdir must NOT skip "two.txt".
        fs.unlink(&root, "one.txt", f1_ino, Some(false), &ctx)
            .expect("unlink one");

        let (off4, e3) = root.readdir(off3).unwrap().unwrap();
        assert_eq!(e3.name, "two.txt");
        let (off5, e4) = root.readdir(off4).unwrap().unwrap();
        assert_eq!(e4.name, "three.txt");
        assert!(root.readdir(off5).unwrap().is_none());
    }

    struct CountingFatBlockDevice {
        inner: Arc<dyn BlockDevice>,
        read_ops: AtomicU64,
        write_ops: AtomicU64,
        probe_fs: Mutex<Option<Weak<Fat32Fs>>>,
        saw_state_locked_during_read: AtomicBool,
    }

    impl CountingFatBlockDevice {
        // lint-fallible-fn: INFALLIBLE-OK(hosted unit test counting block device wrapper)
        fn new(inner: Arc<dyn BlockDevice>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                read_ops: AtomicU64::new(0),
                write_ops: AtomicU64::new(0),
                probe_fs: Mutex::new(None),
                saw_state_locked_during_read: AtomicBool::new(false),
            })
        }

        fn reset_counts(&self) {
            self.read_ops.store(0, Ordering::SeqCst);
            self.write_ops.store(0, Ordering::SeqCst);
            self.saw_state_locked_during_read
                .store(false, Ordering::SeqCst);
        }
    }

    impl BlockDevice for CountingFatBlockDevice {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn sector_size(&self) -> u32 {
            self.inner.sector_size()
        }

        fn capacity_sectors(&self) -> u64 {
            self.inner.capacity_sectors()
        }

        fn geometry(&self) -> Result<block::BlockGeometry, BlockError> {
            self.inner.geometry()
        }

        fn is_read_only(&self) -> bool {
            self.inner.is_read_only()
        }

        fn durability(&self) -> DurabilityGuarantee {
            self.inner.durability()
        }

        fn max_sectors_per_bio(&self) -> u32 {
            self.inner.max_sectors_per_bio()
        }

        fn submit_bio(&self, bio: block::Bio) -> Result<(), BlockError> {
            self.inner.submit_bio(bio)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            // lint-fetch-add: allow (test I/O read counter)
            self.read_ops.fetch_add(1, Ordering::SeqCst);
            if let Some(fs) = self.probe_fs.lock().as_ref().and_then(|w| w.upgrade()) {
                if fs.state.try_lock().is_none() {
                    self.saw_state_locked_during_read
                        .store(true, Ordering::SeqCst);
                }
            }
            self.inner.read_sync(sector, buf)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            // lint-fetch-add: allow (test I/O write counter)
            self.write_ops.fetch_add(1, Ordering::SeqCst);
            self.inner.write_sync(sector, buf)
        }

        fn flush(&self) -> Result<(), BlockError> {
            self.inner.flush()
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying FAT32 linear sequential cluster reads)
    fn test_fat32_sequential_1024_cluster_read_is_linear_and_coalesced() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        const CLUSTERS: usize = 1024;
        const CLUSTER_BYTES: usize = 512;

        // 2,048 sectors at 1 sector/cluster yields > 1,900 data clusters.
        let img = format_fat32_buffer(2048, 1);
        let mem = MemBlockDevice::test_new("fat32lin", img);
        let dev = CountingFatBlockDevice::new(mem);
        let fs = Fat32Fs::mount(dev.clone()).expect("mount");
        *dev.probe_fs.lock() = Some(Arc::downgrade(&fs));

        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        let file = fs
            .create(&root, "big.bin", FileMode::regular(0o644), &ctx)
            .expect("create big.bin");

        // Write 1,024 clusters with per-cluster deterministic byte patterns.
        let mut payload = alloc::vec![0u8; CLUSTERS * CLUSTER_BYTES];
        for c in 0..CLUSTERS {
            let tag = ((c * 37 + 11) & 0xFF) as u8;
            let off = c * CLUSTER_BYTES;
            payload[off..off + CLUSTER_BYTES].fill(tag);
            payload[off] = (c & 0xFF) as u8;
            payload[off + 1] = ((c >> 8) & 0xFF) as u8;
        }
        assert_eq!(
            file.write_at(0, &payload).expect("write big.bin"),
            payload.len()
        );

        // 1. Read the 1,024-cluster file sequentially in 1-cluster steps:
        //    BOTH device reads AND FAT entry lookups MUST be linear O(N)
        //    (proving `cluster_cursor` avoids O(N^2) cached FAT walks), and
        //    `fs.state` must NEVER be held during data reads.
        dev.reset_counts();
        fs.fat_entry_lookups.store(0, Ordering::SeqCst);
        let mut buf = [0u8; CLUSTER_BYTES];
        for c in 0..CLUSTERS {
            let off = (c * CLUSTER_BYTES) as u64;
            let n = file.read_at(off, &mut buf).expect("seq cluster read");
            assert_eq!(n, CLUSTER_BYTES);
            assert_eq!(buf[0], (c & 0xFF) as u8);
            assert_eq!(buf[1], ((c >> 8) & 0xFF) as u8);
            assert_eq!(buf[CLUSTER_BYTES - 1], ((c * 37 + 11) & 0xFF) as u8);
        }
        let seq_reads = dev.read_ops.load(Ordering::SeqCst);
        let seq_lookups = fs.fat_entry_lookups.load(Ordering::SeqCst);
        assert!(
            seq_reads <= (CLUSTERS as u64) + 32,
            "1,024-cluster sequential read issued {} device reads (expected linear <= {})",
            seq_reads,
            CLUSTERS + 32
        );
        assert!(
            seq_lookups <= CLUSTERS * 2,
            "1,024-cluster sequential read performed {} FAT lookups (expected O(N) <= {})",
            seq_lookups,
            CLUSTERS * 2
        );
        assert!(
            !dev.saw_state_locked_during_read.load(Ordering::SeqCst),
            "Fat32Fs::state spinlock must not be held during file read_at I/O"
        );

        // 2. Reading 64 contiguous clusters in one read_at coalesces into very
        //    few batched device reads (instead of 64 separate 1-cluster reads).
        dev.reset_counts();
        let mut batch = alloc::vec![0u8; 64 * CLUSTER_BYTES];
        assert_eq!(
            file.read_at(0, &mut batch).expect("coalesced read"),
            batch.len()
        );
        assert_eq!(&batch[..], &payload[..batch.len()]);
        let coalesced_reads = dev.read_ops.load(Ordering::SeqCst);
        assert!(
            coalesced_reads <= 8,
            "64-cluster contiguous read issued {} device reads (expected coalesced <= 8)",
            coalesced_reads
        );
        assert!(!dev.saw_state_locked_during_read.load(Ordering::SeqCst));

        // 3. Unaligned multi-sector read (offset 100, len 4096) batches the
        //    aligned middle sectors into a single request (<= 3 total reads).
        dev.reset_counts();
        let mut unaligned = [0u8; 4096];
        assert_eq!(
            file.read_at(100, &mut unaligned).expect("unaligned read"),
            unaligned.len()
        );
        assert_eq!(&unaligned[..], &payload[100..100 + 4096]);
        let unaligned_reads = dev.read_ops.load(Ordering::SeqCst);
        assert!(
            unaligned_reads <= 4,
            "unaligned 4 KiB read issued {} device reads (expected <= 4)",
            unaligned_reads
        );

        // 4. Extending write by 1 cluster resumes from cached tail_cluster and
        //    writes directory entry via cached parent_slot_cluster.
        dev.reset_counts();
        let tail_data = [0xABu8; CLUSTER_BYTES];
        let (w, new_off) = file.append_write(&tail_data).expect("append 1 cluster");
        assert_eq!(w, CLUSTER_BYTES);
        assert_eq!(new_off, (payload.len() + CLUSTER_BYTES) as u64);
        let append_reads = dev.read_ops.load(Ordering::SeqCst);
        assert!(
            append_reads <= 16,
            "appending 1 cluster to 1,024-cluster file issued {} reads (expected O(1) <= 16)",
            append_reads
        );
    }

    struct ExhaustAndFailDataWriteDevice {
        inner: Arc<MemBlockDevice>,
        probe_fs: Mutex<Option<Weak<Fat32Fs>>>,
        data_start_sector: AtomicU64,
        /// When non-zero, only fail writes targeting this exact sector; when 0,
        /// fail the first write targeting `sector >= data_start_sector`.
        exact_target_sector: AtomicU64,
        failed_sector: AtomicU64,
        last_non_root_data_sector: AtomicU64,
        alloc_calls_at_trigger: core::sync::atomic::AtomicUsize,
        armed: AtomicBool,
        triggered: AtomicBool,
        held: Mutex<alloc::vec::Vec<mm::HeapReservation>>,
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test helper saturating FilesystemIo budget)
    fn drain_filesystem_io_budget() -> alloc::vec::Vec<mm::HeapReservation> {
        let mut held = alloc::vec::Vec::new();
        let mut chunk = mm::HeapClass::FilesystemIo.runtime_limit_bytes().max(64);
        while chunk >= 1 {
            while let Ok(res) = mm::try_reserve_heap(mm::HeapClass::FilesystemIo, chunk) {
                held.push(res);
            }
            chunk /= 2;
        }
        held
    }

    impl BlockDevice for ExhaustAndFailDataWriteDevice {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn sector_size(&self) -> u32 {
            self.inner.sector_size()
        }

        fn capacity_sectors(&self) -> u64 {
            self.inner.capacity_sectors()
        }

        fn is_read_only(&self) -> bool {
            false
        }

        fn durability(&self) -> DurabilityGuarantee {
            self.inner.durability()
        }

        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            self.inner.submit_bio(bio)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            self.inner.read_sync(sector, buf)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            let data_start = self.data_start_sector.load(Ordering::SeqCst);
            let exact = self.exact_target_sector.load(Ordering::SeqCst);
            if exact != 0 && sector > exact {
                self.last_non_root_data_sector
                    .store(sector, Ordering::SeqCst);
            }
            let matches_target = if exact != 0 {
                sector == exact
            } else {
                sector >= data_start
            };
            if self.armed.load(Ordering::SeqCst)
                && matches_target
                && !self.triggered.swap(true, Ordering::SeqCst)
            {
                self.failed_sector.store(sector, Ordering::SeqCst);
                if let Some(fs) = self.probe_fs.lock().as_ref().and_then(Weak::upgrade) {
                    // Evict every cached FAT sector before exhausting the
                    // FilesystemIo budget so rollback MUST survive a cold FAT
                    // cache miss with 0 free FilesystemIo bytes and 0 alloc calls.
                    fs.fat_cache.lock().invalidate_all();
                }
                *self.held.lock() = drain_filesystem_io_budget();
                self.alloc_calls_at_trigger.store(
                    FAT32_ALLOC_ZERO_VEC_CALLS.load(Ordering::SeqCst),
                    Ordering::SeqCst,
                );
                return Err(BlockError::Io);
            }
            self.inner.write_sync(sector, buf)
        }

        fn flush(&self) -> Result<(), BlockError> {
            self.inner.flush()
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying FAT32 detached-chain and Phase 5 dir-entry rollback under FilesystemIo admission exhaustion)
    fn test_fat32_acct_append_rollback_under_filesystem_io_exhaustion() {
        let _lock = crate::HEAP_TEST_LOCK.lock();

        let img = format_fat32_buffer(256, 1);
        let mem = MemBlockDevice::test_new("fat32rb", img);
        let dev = Arc::new(ExhaustAndFailDataWriteDevice {
            inner: mem,
            probe_fs: Mutex::new(None),
            data_start_sector: AtomicU64::new(0),
            exact_target_sector: AtomicU64::new(0),
            failed_sector: AtomicU64::new(0),
            last_non_root_data_sector: AtomicU64::new(0),
            alloc_calls_at_trigger: core::sync::atomic::AtomicUsize::new(0),
            armed: AtomicBool::new(false),
            triggered: AtomicBool::new(false),
            held: Mutex::new(alloc::vec::Vec::new()),
        });
        let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
        *dev.probe_fs.lock() = Some(Arc::downgrade(&fs));
        dev.data_start_sector
            .store(fs.geom.first_data_sector, Ordering::SeqCst);

        assert_eq!(fs.max_acct_file_size(), u64::from(u32::MAX));

        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);
        let file = fs
            .create(&root, "acct.log", FileMode::regular(0o644), &ctx)
            .expect("create acct.log");
        assert!(file.check_acct_appendable(64).is_ok());

        let rec = [0xAAu8; 64];
        let (written, new_size) = file
            .append_write_aligned(&rec, 64)
            .expect("initial aligned append");
        assert_eq!(written, 64);
        assert_eq!(new_size, 64);

        let pre_size = file.stat().expect("stat before").size;
        let pre_bfree = fs.statfs().expect("statfs before").f_bfree;

        // Case 1: Exhaust FilesystemIo budget BEFORE a cluster-extending write.
        // Pre-allocation fails cleanly with NoMem and leaks zero clusters.
        {
            let _drained = drain_filesystem_io_budget();
            let err = file.append_write_aligned(&[0xBBu8; 512], 64).expect_err(
                "cluster-extending append must fail with NoMem under exhausted FilesystemIo",
            );
            assert_eq!(err, FsError::NoMem);
        }
        assert_eq!(file.stat().expect("stat after NoMem").size, pre_size);
        assert_eq!(fs.statfs().expect("statfs after NoMem").f_bfree, pre_bfree);

        // Case 2: Let Phase 1 allocate a detached cluster, then evict the FAT
        // cache, exhaust 100% of FilesystemIo budget, AND fail the Phase 2
        // data-cluster write so `free_chain_slice` rollback executes across a
        // cold FAT cache miss with 0 remaining FilesystemIo bytes AND 0 fresh
        // `alloc_zero_vec` attempts.
        dev.armed.store(true, Ordering::SeqCst);
        let err = file
            .append_write_aligned(&[0xCCu8; 512], 64)
            .expect_err("Phase 2 data-cluster I/O error must propagate");
        assert_eq!(err, FsError::Io);
        assert!(
            dev.triggered.load(Ordering::SeqCst),
            "hook must have fired on Phase 2 data-cluster write"
        );
        let allocs_after_case2 = FAT32_ALLOC_ZERO_VEC_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            allocs_after_case2,
            dev.alloc_calls_at_trigger.load(Ordering::SeqCst),
            "Phase 2 detached-chain rollback must perform zero fresh alloc_zero_vec attempts"
        );
        let failed_sector = dev.failed_sector.load(Ordering::SeqCst);
        assert!(failed_sector >= fs.geom.first_data_sector);
        let detached_cluster = ((failed_sector - fs.geom.first_data_sector)
            / u64::from(fs.geom.sectors_per_cluster)) as u32
            + 2;
        dev.held.lock().clear();

        assert_eq!(file.stat().expect("stat after rollback").size, pre_size);
        assert_eq!(
            fs.statfs().expect("statfs after rollback").f_bfree,
            pre_bfree,
            "detached cluster rollback must restore exact free cluster count even on a cold FAT cache miss with 0 FilesystemIo budget"
        );
        fs.fat_cache.lock().invalidate_all();
        assert_eq!(
            fs.read_fat_entry(detached_cluster)
                .expect("read rolled-back FAT0 entry from disk"),
            FAT32_FREE,
            "rolled-back detached cluster must be FAT32_FREE on disk"
        );

        // Case 3 (Phase 5 directory-entry rollback on empty file under 0
        // FilesystemIo budget + cold FAT cache): allocate first cluster,
        // succeed Phase 2 data write, then fail the Phase 5 directory-entry
        // write into the root directory sector while exhausting FilesystemIo.
        let empty_file = fs
            .create(&root, "empty.log", FileMode::regular(0o644), &ctx)
            .expect("create empty.log");
        assert_eq!(empty_file.stat().expect("empty stat").size, 0);
        let pre_bfree_3 = fs.statfs().expect("statfs before case 3").f_bfree;
        let root_sector = fs
            .geom
            .cluster_byte_offset(fs.geom.root_cluster)
            .expect("root cluster offset")
            / u64::from(fs.geom.bytes_per_sector);

        dev.armed.store(false, Ordering::SeqCst);
        dev.triggered.store(false, Ordering::SeqCst);
        dev.last_non_root_data_sector.store(0, Ordering::SeqCst);
        dev.exact_target_sector.store(root_sector, Ordering::SeqCst);
        dev.armed.store(true, Ordering::SeqCst);

        let err3 = empty_file
            .append_write_aligned(&[0xDDu8; 64], 64)
            .expect_err("Phase 5 directory-entry I/O error must propagate");
        assert_eq!(err3, FsError::Io);
        assert!(
            dev.triggered.load(Ordering::SeqCst),
            "hook must have fired on Phase 5 root directory-entry write"
        );
        let allocs_after_case3 = FAT32_ALLOC_ZERO_VEC_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            allocs_after_case3,
            dev.alloc_calls_at_trigger.load(Ordering::SeqCst),
            "Phase 5 directory-entry + FAT rollback must perform zero fresh alloc_zero_vec attempts"
        );
        let phase5_data_sector = dev.last_non_root_data_sector.load(Ordering::SeqCst);
        assert!(
            phase5_data_sector > root_sector,
            "Phase 2 must have written the newly allocated first cluster before Phase 5 failed"
        );
        let phase5_cluster = ((phase5_data_sector - fs.geom.first_data_sector)
            / u64::from(fs.geom.sectors_per_cluster)) as u32
            + 2;
        dev.held.lock().clear();

        assert_eq!(
            empty_file.stat().expect("stat after Phase 5 rollback").size,
            0,
            "empty file size must remain 0 after Phase 5 rollback"
        );
        assert_eq!(
            fs.statfs().expect("statfs after Phase 5 rollback").f_bfree,
            pre_bfree_3,
            "Phase 5 rollback must restore exact free cluster count under 0 FilesystemIo budget"
        );
        fs.fat_cache.lock().invalidate_all();
        assert_eq!(
            fs.read_fat_entry(phase5_cluster)
                .expect("read Phase 5 rolled-back FAT0 entry from disk"),
            FAT32_FREE,
            "Phase 5 rolled-back first cluster must be FAT32_FREE on disk"
        );
        // Verify on-disk directory entry persists first_cluster == 0 and size == 0
        // by dropping the mounted instance and remounting read-only.
        drop(empty_file);
        drop(file);
        drop(root);
        drop(fs);
        let remount_dev: Arc<dyn BlockDevice> = dev.inner.clone();
        let remount_lease_key = Arc::as_ptr(&remount_dev) as *const () as usize;
        let remount = Fat32Fs::mount_with_options(
            remount_dev,
            remount_lease_key,
            Fat32MountOptions {
                readonly: true,
                ..Fat32MountOptions::default()
            },
        )
        .expect("remount ro");
        let remount_root = remount.root_inode();
        let remount_empty = remount
            .lookup(&remount_root, "empty.log")
            .expect("lookup empty.log on remount");
        assert_eq!(
            remount_empty.stat().expect("remount stat").size,
            0,
            "on-disk directory entry size must remain 0 after Phase 5 rollback"
        );
        assert_eq!(
            remount
                .state
                .lock()
                .metas
                .get(&remount_empty.ino())
                .expect("remount empty meta")
                .first_cluster,
            0,
            "on-disk directory entry first_cluster must remain 0 after Phase 5 rollback"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn fat32_r7_fault_isolation_rollback_and_corrupt_chain_guards() {
        use core::sync::atomic::AtomicU64;

        struct FaultSectorDisk {
            inner: Arc<MemBlockDevice>,
            fail_write_sector: AtomicU64,
            fail_read_sector: AtomicU64,
            persist_before_fail: AtomicBool,
        }

        impl FaultSectorDisk {
            fn new(inner: Arc<MemBlockDevice>) -> Arc<Self> {
                Arc::try_new(Self {
                    inner,
                    fail_write_sector: AtomicU64::new(u64::MAX),
                    fail_read_sector: AtomicU64::new(u64::MAX),
                    persist_before_fail: AtomicBool::new(false),
                })
                .unwrap()
            }
        }

        impl BlockDevice for FaultSectorDisk {
            fn name(&self) -> &str {
                "fat32-fault-r7"
            }
            fn capacity_sectors(&self) -> u64 {
                self.inner.capacity_sectors()
            }
            fn is_read_only(&self) -> bool {
                false
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Err(BlockError::NotSupported));
                Err(BlockError::NotSupported)
            }
            fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                let fail_sec = self.fail_read_sector.load(Ordering::Acquire);
                let n_sec = (buf.len() / 512) as u64;
                if fail_sec != u64::MAX && sector <= fail_sec && fail_sec < sector + n_sec {
                    return Err(BlockError::Io);
                }
                self.inner.read_sync(sector, buf)
            }
            fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                let fail_sec = self.fail_write_sector.load(Ordering::Acquire);
                let n_sec = (buf.len() / 512) as u64;
                if fail_sec != u64::MAX && sector <= fail_sec && fail_sec < sector + n_sec {
                    if self.persist_before_fail.swap(false, Ordering::AcqRel) {
                        let _ = self.inner.write_sync(sector, buf);
                    }
                    return Err(BlockError::Io);
                }
                self.inner.write_sync(sector, buf)
            }
            fn flush(&self) -> Result<(), BlockError> {
                self.inner.flush()
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Corrupt chains (`FAT32_FREE`, `FAT32_BAD`, and non-root cycle A->B->C->B)
        //    must be rejected by `free_chain_noalloc` BEFORE modifying FAT0 or free_clusters.
        {
            let img = format_fat32_buffer(4096, 1);
            let mem = MemBlockDevice::test_new("fat32-corrupt", img);
            let dev: Arc<dyn BlockDevice> = mem;
            let lease_key = Arc::as_ptr(&dev) as *const () as usize;
            let fs = Fat32Fs::mount_with_options(dev, lease_key, Fat32MountOptions::default())
                .expect("mount corrupt test fat32");
            let mut st = fs.state.lock();
            let c_a = fs.alloc_cluster(&mut st, false).unwrap();
            let c_b = fs.alloc_cluster(&mut st, false).unwrap();
            let c_c = fs.alloc_cluster(&mut st, false).unwrap();
            let free_before = st.free_clusters;

            // (a) Non-root cycle A -> B -> C -> B
            fs.write_fat_entry(c_a, c_b).unwrap();
            fs.write_fat_entry(c_b, c_c).unwrap();
            fs.write_fat_entry(c_c, c_b).unwrap();
            assert_eq!(fs.free_chain_noalloc(&mut st, c_a), Err(FsError::Io));
            assert_eq!(st.free_clusters, free_before);
            assert_eq!(fs.read_fat_entry_noalloc(c_a).unwrap(), c_b);
            assert_eq!(fs.read_fat_entry_noalloc(c_b).unwrap(), c_c);
            assert_eq!(fs.read_fat_entry_noalloc(c_c).unwrap(), c_b);

            // (b) Bad-cluster marker A -> FAT32_BAD
            fs.write_fat_entry(c_a, FAT32_BAD).unwrap();
            assert_eq!(fs.free_chain_noalloc(&mut st, c_a), Err(FsError::Io));
            assert_eq!(st.free_clusters, free_before);
            assert_eq!(fs.read_fat_entry_noalloc(c_a).unwrap(), FAT32_BAD);

            // (c) Free-cluster marker A -> FAT32_FREE
            fs.write_fat_entry(c_a, FAT32_FREE).unwrap();
            assert_eq!(fs.free_chain_noalloc(&mut st, c_a), Err(FsError::Io));
            assert_eq!(st.free_clusters, free_before);
            assert_eq!(fs.read_fat_entry_noalloc(c_a).unwrap(), FAT32_FREE);

            // Clean up valid chains
            fs.write_fat_entry(c_a, FAT32_EOC_WRITE).unwrap();
            fs.write_fat_entry(c_b, FAT32_EOC_WRITE).unwrap();
            fs.write_fat_entry(c_c, FAT32_EOC_WRITE).unwrap();
            assert!(fs.free_chain_noalloc(&mut st, c_a).is_ok());
            assert!(fs.free_chain_noalloc(&mut st, c_b).is_ok());
            assert!(fs.free_chain_noalloc(&mut st, c_c).is_ok());
        }

        // 2. Failed short-slot write + failed tombstone rollback during `mkdir`
        //    must mark `io_faulted`, leave the child cluster allocated, and fail
        //    closed on subsequent mutations.
        {
            let img = format_fat32_buffer(4096, 1);
            let mem = MemBlockDevice::test_new("fat32-mkdir-fault", img);
            let fault = FaultSectorDisk::new(mem);
            let dev: Arc<dyn BlockDevice> = fault.clone();
            let lease_key = Arc::as_ptr(&dev) as *const () as usize;
            let fs = Fat32Fs::mount_with_options(dev, lease_key, Fat32MountOptions::default())
                .expect("mount mkdir fault fat32");
            let root = fs.root_inode();
            let root_sec = fs.geom.cluster_byte_offset(fs.geom.root_cluster).unwrap()
                / u64::from(fs.geom.bytes_per_sector);
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            // Create and unlink a placeholder so slot 0 is `0xE5` before `eod_slot = 1`,
            // ensuring `create("DIR1")` writes directly to slot 0 without advancing EOD.
            let pad = fs
                .create(&root, "PAD.TXT", FileMode::regular(0o644), &ctx)
                .unwrap();
            fs.unlink(&root, "PAD.TXT", pad.ino(), Some(false), &ctx)
                .unwrap();
            drop(pad);
            let free_before = fs.statfs().unwrap().f_bfree;
            // Persist the first short-slot write and fail the compensating tombstone
            // write without persisting so readback observes a surviving live entry
            // (`rollback_confirmed == false` -> `io_faulted`).
            fault.persist_before_fail.store(true, Ordering::Release);
            fault.fail_write_sector.store(root_sec, Ordering::Release);
            let res = fs.create(&root, "DIR1", FileMode::directory(0o755), &ctx);
            assert_eq!(res.err(), Some(FsError::Io));
            assert!(
                fs.is_io_faulted(),
                "unconfirmed insertion tombstone rollback must transition FAT32 to io_faulted"
            );
            // Clear injected disk error: filesystem must remain fail-closed AND
            // the newly allocated directory cluster must NOT have been freed!
            fault.fail_write_sector.store(u64::MAX, Ordering::Release);
            assert_eq!(
                fs.statfs().unwrap().f_bfree,
                free_before - 1,
                "directory cluster referenced by surviving entry must NOT be freed"
            );
            assert_eq!(
                fs.create(&root, "AFTER", FileMode::regular(0o644), &ctx)
                    .err(),
                Some(FsError::Io),
                "subsequent mutations must fail closed once io_faulted"
            );
        }

        // 3. Indeterminate (`Unknown`) deletion during `unlink` must transition
        //    to `io_faulted` so neither slot reuse nor metadata writeback can run.
        {
            struct UnknownDeleteDisk {
                inner: Arc<MemBlockDevice>,
                target_sec: u64,
                armed: AtomicBool,
                write_failed: AtomicBool,
            }
            impl BlockDevice for UnknownDeleteDisk {
                fn name(&self) -> &str {
                    "fat32-unk-del"
                }
                fn capacity_sectors(&self) -> u64 {
                    self.inner.capacity_sectors()
                }
                fn is_read_only(&self) -> bool {
                    false
                }
                fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                    bio.complete(Err(BlockError::NotSupported));
                    Err(BlockError::NotSupported)
                }
                fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                    if self.write_failed.load(Ordering::Acquire) && sector == self.target_sec {
                        return Err(BlockError::Io);
                    }
                    self.inner.read_sync(sector, buf)
                }
                fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                    if self.armed.load(Ordering::Acquire) && sector == self.target_sec {
                        let _ = self.inner.write_sync(sector, buf);
                        self.write_failed.store(true, Ordering::Release);
                        return Err(BlockError::Io);
                    }
                    self.inner.write_sync(sector, buf)
                }
                fn flush(&self) -> Result<(), BlockError> {
                    Ok(())
                }
            }

            let img2 = format_fat32_buffer(4096, 1);
            let mem2 = MemBlockDevice::test_new("fat32-unk2", img2);
            let unk = Arc::try_new(UnknownDeleteDisk {
                inner: mem2,
                target_sec: 0,
                armed: AtomicBool::new(false),
                write_failed: AtomicBool::new(false),
            })
            .unwrap();
            let dev2: Arc<dyn BlockDevice> = unk.clone();
            let lk2 = Arc::as_ptr(&dev2) as *const () as usize;
            let fs2 = Fat32Fs::mount_with_options(dev2, lk2, Fat32MountOptions::default())
                .expect("mount unk2");
            let root2 = fs2.root_inode();
            let root_sec2 = fs2.geom.cluster_byte_offset(fs2.geom.root_cluster).unwrap()
                / u64::from(fs2.geom.bytes_per_sector);
            drop(root2);
            drop(fs2);
            let img3 = format_fat32_buffer(4096, 1);
            let mem3 = MemBlockDevice::test_new("fat32-unk3", img3);
            let unk3 = Arc::try_new(UnknownDeleteDisk {
                inner: mem3,
                target_sec: root_sec2,
                armed: AtomicBool::new(false),
                write_failed: AtomicBool::new(false),
            })
            .unwrap();
            let dev3: Arc<dyn BlockDevice> = unk3.clone();
            let lk3 = Arc::as_ptr(&dev3) as *const () as usize;
            let fs3 = Fat32Fs::mount_with_options(dev3, lk3, Fat32MountOptions::default())
                .expect("mount unk3");
            let root3 = fs3.root_inode();
            let topo3 = crate::topology::write();
            let ctx3 = topo3.setup(0, 0);
            let keep = fs3
                .create(&root3, "KEEP.TXT", FileMode::regular(0o644), &ctx3)
                .expect("create keep");
            unk3.armed.store(true, Ordering::Release);
            let ures = fs3.unlink(&root3, "KEEP.TXT", keep.ino(), Some(false), &ctx3);
            assert_eq!(ures, Err(FsError::Io));
            assert!(
                fs3.is_io_faulted(),
                "SlotDeleteOutcome::Unknown must transition FAT32 to io_faulted"
            );
            assert!(!ctx3.target_removed());
            // Clear fault: subsequent create, metadata writeback, acct preflight,
            // and dirty fsinfo flush must STILL fail closed!
            unk3.armed.store(false, Ordering::Release);
            unk3.write_failed.store(false, Ordering::Release);
            assert_eq!(
                fs3.create(&root3, "REUSE.TXT", FileMode::regular(0o644), &ctx3)
                    .err(),
                Some(FsError::Io)
            );
            assert_eq!(keep.setattr(&SetAttr::default(), &ctx3), Err(FsError::Io));
            assert_eq!(keep.check_acct_appendable(64), Err(FsError::Io));
            {
                let mut st3 = fs3.state.lock();
                st3.fsinfo_dirty = true;
                assert_eq!(fs3.flush_fsinfo_locked(&mut st3), Err(FsError::Io));
            }
        }

        // 4. Failed `..` write during cross-dir rename must restore `..` cleanly
        //    (or fault closed if restoration cannot be confirmed).
        {
            let img = format_fat32_buffer(4096, 1);
            let mem = MemBlockDevice::test_new("fat32-dotdot-fail", img);
            let fault = FaultSectorDisk::new(mem);
            let dev: Arc<dyn BlockDevice> = fault.clone();
            let lease_key = Arc::as_ptr(&dev) as *const () as usize;
            let fs = Fat32Fs::mount_with_options(dev, lease_key, Fat32MountOptions::default())
                .expect("mount dotdot fat32");
            let root = fs.root_inode();
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let d1 = fs
                .create(&root, "D1", FileMode::directory(0o755), &ctx)
                .unwrap();
            let d2 = fs
                .create(&root, "D2", FileMode::directory(0o755), &ctx)
                .unwrap();
            let sub = fs
                .create(&d1, "SUB", FileMode::directory(0o755), &ctx)
                .unwrap();
            let d1_cluster = fs.state.lock().metas.get(&d1.ino()).unwrap().first_cluster;
            let d2_cluster = fs.state.lock().metas.get(&d2.ino()).unwrap().first_cluster;
            let sub_cluster = fs.state.lock().metas.get(&sub.ino()).unwrap().first_cluster;
            let sub_sec = fs.geom.cluster_byte_offset(sub_cluster).unwrap()
                / u64::from(fs.geom.bytes_per_sector);
            let read_dotdot_cluster = || -> u32 {
                let raw = fs.read_dir_slot(&[sub_cluster], 1).unwrap();
                let hi = u32::from(u16::from_le_bytes([raw[20], raw[21]]));
                let lo = u32::from(u16::from_le_bytes([raw[26], raw[27]]));
                (hi << 16) | lo
            };
            assert_eq!(read_dotdot_cluster(), d1_cluster);
            // Fault `..` write WITHOUT persisting -> rollback deletes dest and verifies old_dotdot.
            fault.persist_before_fail.store(false, Ordering::Release);
            fault.fail_write_sector.store(sub_sec, Ordering::Release);
            let r1 = fs.rename(&d1, "SUB", &d2, "SUB", false, sub.ino(), None, &ctx);
            assert_eq!(r1, Err(FsError::Io));
            assert!(
                !fs.is_io_faulted(),
                "cleanly verified .. rollback must keep filesystem writable"
            );
            assert_eq!(read_dotdot_cluster(), d1_cluster);
            assert!(fs.lookup(&d1, "SUB").is_ok());
            assert_eq!(fs.lookup(&d2, "SUB").err(), Some(FsError::NotFound));

            // Now persist corrupted `..` (pointing to d2) before failing AND block restore write -> must fault closed!
            fault.persist_before_fail.store(true, Ordering::Release);
            let r2 = fs.rename(&d1, "SUB", &d2, "SUB", false, sub.ino(), None, &ctx);
            assert_eq!(r2, Err(FsError::Io));
            assert_eq!(read_dotdot_cluster(), d2_cluster);
            assert!(
                fs.is_io_faulted(),
                "unrestorable partial .. write must transition FAT32 to io_faulted"
            );
        }
    }

    #[test]
    fn replacing_lfn_by_long_name_preserves_existing_short_alias_across_remount() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(4096, 1);
        let mem = MemBlockDevice::test_new("fat32-lfn-short-preserve", img);
        {
            let fs = Fat32Fs::mount(mem.clone()).expect("mount fat32");
            let root = fs.root_inode();
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let f1 = fs
                .create(&root, "LongNameOne.txt", FileMode::regular(0o644), &ctx)
                .unwrap();
            let f2 = fs
                .create(&root, "LongNameTwo.txt", FileMode::regular(0o644), &ctx)
                .unwrap();
            let src = fs
                .create(&root, "Replacement.txt", FileMode::regular(0o644), &ctx)
                .unwrap();
            src.write_at(0, b"updated").unwrap();
            // f2 received LONGNA~2.TXT because f1 occupied LONGNA~1.TXT.
            assert_eq!(fs.lookup(&root, "LONGNA~2.TXT").unwrap().ino(), f2.ino());
            // Free LONGNA~1.TXT, then replace LongNameTwo.txt via its LFN spelling.
            fs.unlink(&root, "LongNameOne.txt", f1.ino(), Some(false), &ctx)
                .unwrap();
            fs.rename(
                &root,
                "Replacement.txt",
                &root,
                "LongNameTwo.txt",
                false,
                src.ino(),
                Some(f2.ino()),
                &ctx,
            )
            .unwrap();
            fs.sync().unwrap();
        }
        // Remount and verify LONGNA~2.TXT still resolves to the replaced LFN.
        let fs2 = Fat32Fs::mount(mem).expect("remount fat32");
        let root2 = fs2.root_inode();
        let entry = fs2
            .lookup(&root2, "LONGNA~2.TXT")
            .expect("LONGNA~2.TXT binding must survive LFN replacement across remount");
        let mut buf = [0u8; 7];
        assert_eq!(entry.read_at(0, &mut buf).unwrap(), 7);
        assert_eq!(&buf, b"updated");
        assert_eq!(
            fs2.lookup(&root2, "LONGNA~1.TXT").err(),
            Some(FsError::NotFound)
        );
    }

    #[test]
    fn same_name_alias_rename_on_mixed_case_lfn_is_noop() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(4096, 1);
        let mem = MemBlockDevice::test_new("fat32-same-alias-noop", img);
        let fs = Fat32Fs::mount(mem).expect("mount fat32");
        let root = fs.root_inode();
        let topo = crate::topology::write();

        // Mixed-case short-compatible name has LFN "Foo.exe" and 8.3 alias "FOO.EXE".
        let f = fs
            .create(
                &root,
                "Foo.exe",
                FileMode::regular(0o755),
                &topo.setup(0, 0),
            )
            .unwrap();
        let ctx = topo.setup(0, 0);
        fs.rename(
            &root,
            "FOO.EXE",
            &root,
            "FOO.EXE",
            false,
            f.ino(),
            Some(f.ino()),
            &ctx,
        )
        .unwrap();
        assert!(
            !ctx.rename_committed(),
            "rename(FOO.EXE, FOO.EXE) on mixed-case Foo.exe must be a no-op"
        );
        let entries = fs.scan_directory(fs.geom.root_cluster).unwrap();
        assert!(
            entries.iter().any(|e| e.name == "Foo.exe"),
            "identical-name alias rename must preserve mixed-case LFN display name"
        );

        // Long name with numeric tail `~1` alias.
        let long_f = fs
            .create(
                &root,
                "Foo Long.exe",
                FileMode::regular(0o755),
                &topo.setup(0, 0),
            )
            .unwrap();
        let ctx2 = topo.setup(0, 0);
        fs.rename(
            &root,
            "FOOLON~1.EXE",
            &root,
            "FOOLON~1.EXE",
            false,
            long_f.ino(),
            Some(long_f.ino()),
            &ctx2,
        )
        .unwrap();
        assert!(!ctx2.rename_committed());
        let entries2 = fs.scan_directory(fs.geom.root_cluster).unwrap();
        assert!(entries2.iter().any(|e| e.name == "Foo Long.exe"));
    }

    #[test]
    fn deep_unlinked_directory_chain_drops_iteratively() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(4096, 1);
        let mem = MemBlockDevice::test_new("fat32-deep-deleted-parent", img);
        let fs = Fat32Fs::mount(mem).expect("mount fat32");
        let root = fs.root_inode();
        let free_before = fs.statfs().unwrap().f_bfree;
        let topo = crate::topology::write();

        const DEPTH: usize = 64;
        let mut chain: alloc::vec::Vec<(Arc<dyn Inode>, alloc::string::String)> =
            alloc::vec::Vec::new();
        let mut parent = Arc::clone(&root);
        for level in 0..DEPTH {
            let name = alloc::format!("d{level}");
            let dir = fs
                .create(
                    &parent,
                    &name,
                    FileMode::directory(0o755),
                    &topo.setup(0, 0),
                )
                .unwrap();
            chain.push((Arc::clone(&dir), name));
            parent = dir;
        }
        // Keep only the leaf open across leaf-to-root rmdir.
        let leaf = Arc::clone(&chain[DEPTH - 1].0);
        for level in (0..DEPTH).rev() {
            let (dir, name) = chain.pop().unwrap();
            let dir_parent = if level == 0 {
                Arc::clone(&root)
            } else {
                Arc::clone(&chain[level - 1].0)
            };
            fs.unlink(&dir_parent, &name, dir.ino(), Some(true), &topo.setup(0, 0))
                .unwrap();
            drop(dir);
        }
        drop(parent);

        // Walk ancestry from leaf back to root via preserved `deleted_parent` links.
        let mut cur = Arc::clone(&leaf);
        let mut hops = 0usize;
        while let Some(dp) = fs.directory_parent(&cur).unwrap() {
            assert!(!dp.attached);
            cur = dp.inode;
            hops += 1;
        }
        assert_eq!(hops, DEPTH);
        assert_eq!(cur.ino(), root.ino());
        drop(cur);

        // Dropping the leaf must iteratively retire all 64 unlinked directories
        // and reclaim all 64 directory clusters.
        drop(leaf);
        assert_eq!(fs.statfs().unwrap().f_bfree, free_before);

        // Also exercise concurrent ancestor release via `Arc::into_inner` across
        // two threads dropping overlapping handles to an unlinked chain.
        let mut conc_chain: alloc::vec::Vec<(Arc<dyn Inode>, alloc::string::String)> =
            alloc::vec::Vec::new();
        let mut p = Arc::clone(&root);
        for level in 0..16 {
            let name = alloc::format!("c{level}");
            let d = fs
                .create(&p, &name, FileMode::directory(0o755), &topo.setup(0, 0))
                .unwrap();
            conc_chain.push((Arc::clone(&d), name));
            p = d;
        }
        let leaf_a = Arc::clone(&conc_chain[15].0);
        let mid_b = Arc::clone(&conc_chain[8].0);
        for level in (0..16).rev() {
            let (d, name) = conc_chain.pop().unwrap();
            let dp = if level == 0 {
                Arc::clone(&root)
            } else {
                Arc::clone(&conc_chain[level - 1].0)
            };
            fs.unlink(&dp, &name, d.ino(), Some(true), &topo.setup(0, 0))
                .unwrap();
            drop(d);
        }
        drop(p);
        extern crate std;
        let t = std::thread::spawn(move || drop(mid_b));
        drop(leaf_a);
        t.join().unwrap();
        assert_eq!(fs.statfs().unwrap().f_bfree, free_before);
    }

    #[test]
    fn rename_lfn_cleanup_fault_still_reclaims_replaced_dst_before_faulting() {
        use core::sync::atomic::AtomicU64;

        struct LfnCleanupFaultDisk {
            inner: Arc<MemBlockDevice>,
            fail_sector: AtomicU64,
            fail_slot_offset: AtomicU64,
            injected: AtomicBool,
        }

        impl BlockDevice for LfnCleanupFaultDisk {
            fn name(&self) -> &str {
                "fat32-lfn-cleanup-fault"
            }
            fn capacity_sectors(&self) -> u64 {
                self.inner.capacity_sectors()
            }
            fn is_read_only(&self) -> bool {
                false
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Err(BlockError::NotSupported));
                Err(BlockError::NotSupported)
            }
            fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                self.inner.read_sync(sector, buf)
            }
            fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                let target = self.fail_sector.load(Ordering::Acquire);
                let slot_off = self.fail_slot_offset.load(Ordering::Acquire) as usize;
                let n_sec = (buf.len() / 512) as u64;
                if target != u64::MAX
                    && sector <= target
                    && target < sector + n_sec
                    && !self.injected.load(Ordering::Acquire)
                {
                    let sec_off = ((target - sector) * 512) as usize + slot_off;
                    if sec_off < buf.len() && buf[sec_off] == 0xE5 {
                        self.injected.store(true, Ordering::Release);
                        return Err(BlockError::Io);
                    }
                }
                self.inner.write_sync(sector, buf)
            }
            fn flush(&self) -> Result<(), BlockError> {
                self.inner.flush()
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        // Test BOTH destination-shadowing slot orderings AND VFS-pinned
        // destination inodes:
        // - `insert_before_dst = false`: newly inserted DST.TXT lands AFTER
        //   existing DST.TXT (`dest_shadowed_by_dst == true`).
        // - `insert_before_dst = true`: a deleted earlier placeholder forces
        //   newly inserted DST.TXT BEFORE existing DST.TXT (`dest_shadowed_by_dst == false`).
        for insert_before_dst in [false, true] {
            let img = format_fat32_buffer(4096, 1);
            let mem = MemBlockDevice::test_new("fat32-lfn-fault-mem", img);
            let disk = Arc::try_new(LfnCleanupFaultDisk {
                inner: Arc::clone(&mem),
                fail_sector: AtomicU64::new(u64::MAX),
                fail_slot_offset: AtomicU64::new(0),
                injected: AtomicBool::new(false),
            })
            .unwrap();
            let dev: Arc<dyn BlockDevice> = Arc::clone(&disk) as Arc<dyn BlockDevice>;
            let lease_key = Arc::as_ptr(&dev) as *const () as usize;
            let fs = Fat32Fs::mount_with_options(dev, lease_key, Fat32MountOptions::default())
                .expect("mount");
            let root = fs.root_inode();
            let topo = crate::topology::write();

            let hole_ino = if insert_before_dst {
                // Occupy slot 0 while creating `src` and `dst`, then unlink it
                // right before `rename` so the newly inserted 1-slot `DST.TXT`
                // lands strictly BEFORE the existing `DST.TXT` slot.
                let hole = fs
                    .create(
                        &root,
                        "HOLE.TXT",
                        FileMode::regular(0o644),
                        &topo.setup(0, 0),
                    )
                    .unwrap();
                Some(hole.ino())
            } else {
                None
            };

            let src = fs
                .create(
                    &root,
                    "VeryLongSourceName.txt",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .unwrap();
            src.write_at(0, b"src-data").unwrap();
            // Keep `dst` pinned across `rename` (exact VFS behavior!) to verify
            // deferred cluster reclamation still succeeds after LFN-only fault.
            let dst = fs
                .create(
                    &root,
                    "DST.TXT",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .unwrap();
            dst.write_at(0, b"dst-data").unwrap();
            if let Some(h_ino) = hole_ino {
                fs.unlink(&root, "HOLE.TXT", h_ino, Some(false), &topo.setup(0, 0))
                    .unwrap();
            }
            let src_ino = src.ino();
            let dst_ino = dst.ino();

            let entries_pre = fs.scan_directory(fs.geom.root_cluster).unwrap();
            let src_entry = entries_pre
                .iter()
                .find(|e| e.name == "VeryLongSourceName.txt")
                .expect("src entry");
            let dst_entry_pre = entries_pre
                .iter()
                .find(|e| e.name == "DST.TXT")
                .expect("dst entry");
            assert!(
                src_entry.first_slot < src_entry.short_slot,
                "source must have at least one LFN slot before its short slot"
            );
            let old_dst_short_slot = dst_entry_pre.short_slot;
            let free_before_rename = fs.statfs().unwrap().f_bfree;
            let root_sec = fs.geom.cluster_byte_offset(fs.geom.root_cluster).unwrap() / 512;
            let lfn_slot_idx = src_entry.short_slot - 1;
            let lfn_sec = root_sec + ((lfn_slot_idx * DIR_ENTRY_SIZE) / 512) as u64;
            let lfn_off = (lfn_slot_idx * DIR_ENTRY_SIZE) % 512;

            // Fail specifically when `mark_slots_deleted_in_chain_tracked` wipes
            // the source's first preceding LFN slot AFTER its 8.3 short slot
            // has already been confirmed deleted.
            disk.injected.store(false, Ordering::Release);
            disk.fail_slot_offset
                .store(lfn_off as u64, Ordering::Release);
            disk.fail_sector.store(lfn_sec, Ordering::Release);

            let ctx = topo.setup(0, 0);
            let res = fs.rename(
                &root,
                "VeryLongSourceName.txt",
                &root,
                "DST.TXT",
                false,
                src_ino,
                Some(dst_ino),
                &ctx,
            );
            disk.fail_sector.store(u64::MAX, Ordering::Release);

            assert!(disk.injected.load(Ordering::Acquire));
            assert_eq!(res, Err(FsError::Io));
            assert!(
                ctx.target_removed() && ctx.rename_committed(),
                "replaced dst must be deleted even when src LFN cleanup fails (insert_before_dst={insert_before_dst})"
            );
            assert!(
                fs.is_io_faulted(),
                "volume must transition to io_faulted after cleanup completes"
            );
            let new_dst_entry = fs
                .scan_directory(fs.geom.root_cluster)
                .unwrap()
                .into_iter()
                .find(|e| e.name == "DST.TXT")
                .expect("new DST.TXT entry");
            if insert_before_dst {
                assert!(
                    new_dst_entry.short_slot < old_dst_short_slot,
                    "placeholder hole must force new DST.TXT strictly before old DST.TXT"
                );
            } else {
                assert!(
                    new_dst_entry.short_slot > old_dst_short_slot,
                    "packed dir must place new DST.TXT strictly after old DST.TXT"
                );
            }
            // While `dst` is still pinned (as VFS does across rename), its cluster
            // remains allocated; once the final reference drops, confirmed-detach
            // reclamation MUST still free it even though `io_faulted` is set.
            assert_eq!(fs.statfs().unwrap().f_bfree, free_before_rename);
            drop(dst);
            assert_eq!(
                fs.statfs().unwrap().f_bfree,
                free_before_rename + 1,
                "VFS-pinned replaced dst cluster must be freed on final drop even after LFN-only io_faulted"
            );
            drop(src);
            // Ordinary unmount durability path (`shutdown_sync`) MUST succeed
            // after confirmed-detach reclamation following an LFN-only fault,
            // reconciling FSInfo cleanly across remount.
            fs.shutdown_sync().expect(
                "shutdown_sync must succeed after confirmed-detach reclamation on LFN-only fault",
            );
            drop(root);
            drop(fs);

            // Remount and verify:
            // 1. Free-space count persisted cleanly across unmount/remount.
            // 2. DST.TXT holds src-data and VeryLongSourceName.txt is gone.
            // 3. Creating `VERYLO~1.TXT` does NOT reuse the slot right after the
            //    orphaned LFN sequence and does NOT resurrect `VeryLongSourceName.txt`.
            let remount = Fat32Fs::mount(mem).expect("remount");
            assert_eq!(remount.statfs().unwrap().f_bfree, free_before_rename + 1);
            let r2 = remount.root_inode();
            let entry = remount.lookup(&r2, "DST.TXT").expect("DST.TXT survives");
            let mut buf = [0u8; 8];
            assert_eq!(entry.read_at(0, &mut buf).unwrap(), 8);
            assert_eq!(&buf, b"src-data");
            assert_eq!(
                remount.lookup(&r2, "VeryLongSourceName.txt").err(),
                Some(FsError::NotFound)
            );
            let fresh = remount
                .create(
                    &r2,
                    "VERYLO~1.TXT",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .expect("create VERYLO~1.TXT after remount");
            fresh.write_at(0, b"new-short").unwrap();
            assert_eq!(
                remount.lookup(&r2, "VeryLongSourceName.txt").err(),
                Some(FsError::NotFound),
                "orphaned LFN sequence must NEVER resurrect deleted long name on remount"
            );
            let short_lookup = remount
                .lookup(&r2, "VERYLO~1.TXT")
                .expect("fresh short entry must remain reachable by its own name");
            let mut sbuf = [0u8; 9];
            assert_eq!(short_lookup.read_at(0, &mut sbuf).unwrap(), 9);
            assert_eq!(&sbuf, b"new-short");
        }
    }

    #[test]
    fn orphaned_lfn_at_cluster_boundary_and_unverified_fat_reclaim_fault_escalation() {
        use core::sync::atomic::AtomicU64;

        // 1. Orphaned LFN sequence ending at the VERY LAST physical slot of
        //    cluster 0 must NOT attach to a matching 8.3 entry created at the
        //    start of newly appended cluster 1 across remount!
        let _serial = crate::HEAP_TEST_LOCK.lock();
        {
            let img = format_fat32_buffer(4096, 1);
            let mem: Arc<dyn BlockDevice> =
                MemBlockDevice::test_new("fat32-lfn-cluster-boundary", img);
            let fs = Fat32Fs::mount(Arc::clone(&mem)).expect("mount");
            let root = fs.root_inode();
            let topo = crate::topology::write();
            let slots_per_cluster = fs.geom.cluster_size / DIR_ENTRY_SIZE;
            // Fill cluster 0 up to `slots_per_cluster - 3`, leaving 3 slots for
            // a 2-LFN + 1-short entry whose 2nd LFN lands at `slots_per_cluster - 1`
            // after we manually craft the boundary condition (or fill up to
            // `slots_per_cluster - 2` and place a 2-slot LFN+short spanning the
            // boundary so the LFN sits at `slots_per_cluster - 1` and short at
            // `slots_per_cluster` — then delete only the short slot at `slots_per_cluster`
            // or place an orphaned 1-LFN at `slots_per_cluster - 1` directly!).
            for i in 0..(slots_per_cluster - 2) {
                let name = alloc::format!("F{:04}.TXT", i);
                let _ = fs
                    .create(&root, &name, FileMode::regular(0o644), &topo.setup(0, 0))
                    .unwrap();
            }
            // Place a 2-slot LFN entry ("LongEnd.txt" -> 1 LFN + 1 short) where
            // we craft a complete 1-slot orphaned LFN for "OrphanEnd.txt" (checksum
            // matching `ORPHAN~1.TXT`) in the final slot `slots_per_cluster - 1`
            // of cluster 0 (the exact state left when a cluster-spanning delete
            // fails before wiping the LFN at the end of cluster 0, or on a 1-cluster
            // dir whose final slot holds an orphaned LFN).
            let raw_slots = build_dir_entry_slots_with_short(
                "OrphanEnd.txt",
                ATTR_ARCHIVE,
                0,
                0,
                TimeSpec::default(),
                TimeSpec::default(),
                TimeSpec::default(),
                &[],
                &[],
                None,
            )
            .unwrap();
            assert_eq!(raw_slots.len(), 2);
            let short_arr: [u8; 11] = raw_slots[1][..11].try_into().unwrap();
            let short_name_str = decode_short_name(&short_arr, 0).unwrap();
            // Fill slot `slots_per_cluster - 2` with a filler, then write the
            // orphaned LFN record into the final physical slot `slots_per_cluster - 1`.
            let _ = fs
                .create(
                    &root,
                    "FILLLAST.TXT",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .unwrap();
            let root_off = fs.geom.cluster_byte_offset(fs.geom.root_cluster).unwrap();
            let last_slot_off = root_off + ((slots_per_cluster - 1) * DIR_ENTRY_SIZE) as u64;
            fs.write_bytes(last_slot_off, &raw_slots[0]).unwrap();
            fs.shutdown_sync().unwrap();
            drop(root);
            drop(fs);

            // Remount, create the exact matching 8.3 short name (forcing directory
            // extension to cluster 1), and verify `OrphanEnd.txt` is NOT resurrected!
            let fs2 = Fat32Fs::mount(mem).expect("remount");
            let r2 = fs2.root_inode();
            let created = fs2
                .create(
                    &r2,
                    &short_name_str,
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .expect("create short name extending cluster 0 -> 1");
            created.write_at(0, b"fresh").unwrap();
            assert_eq!(
                fs2.lookup(&r2, "OrphanEnd.txt").err(),
                Some(FsError::NotFound),
                "orphaned LFN at final slot of cluster 0 must NOT attach to newly appended cluster 1"
            );
            let found = fs2
                .lookup(&r2, &short_name_str)
                .expect("short name entry must remain reachable");
            let mut buf = [0u8; 5];
            assert_eq!(found.read_at(0, &mut buf).unwrap(), 5);
            assert_eq!(&buf, b"fresh");
        }

        // 2. FAT0 failure classification & secondary-FAT mirror divergence during
        //    deferred reclamation:
        //    (a) Pre-write RMW read failure (no `write_sync` submitted) must NOT
        //        escalate `indeterminate_disk_fault`.
        //    (b) Failed FAT0 `write_sync` followed by failed verification read MUST
        //        escalate `indeterminate_disk_fault` so subsequent reclamations fail closed.
        //    (c) Secondary FAT mirror write failure after FAT0 freed the cluster
        //        must fault closed so `shutdown_sync()` cannot report clean durability.
        {
            struct FatReadWriteFaultDisk {
                inner: Arc<MemBlockDevice>,
                read_only: AtomicBool,
                fail_write_sector: AtomicU64,
                fail_write_once: AtomicBool,
                fail_read_sector: AtomicU64,
                fail_read_after_write_fail: AtomicBool,
                write_attempted: AtomicBool,
                write_failed: AtomicBool,
                read_failed: AtomicBool,
            }
            impl BlockDevice for FatReadWriteFaultDisk {
                fn name(&self) -> &str {
                    "fat32-fat0-indeterminate"
                }
                fn capacity_sectors(&self) -> u64 {
                    self.inner.capacity_sectors()
                }
                fn is_read_only(&self) -> bool {
                    self.read_only.load(Ordering::Acquire)
                }
                fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                    bio.complete(Err(BlockError::NotSupported));
                    Err(BlockError::NotSupported)
                }
                fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                    let target = self.fail_read_sector.load(Ordering::Acquire);
                    let n_sec = (buf.len() / 512) as u64;
                    if target != u64::MAX
                        && sector <= target
                        && target < sector + n_sec
                        && (!self.fail_read_after_write_fail.load(Ordering::Acquire)
                            || self.write_failed.load(Ordering::Acquire))
                    {
                        self.read_failed.store(true, Ordering::Release);
                        return Err(BlockError::Io);
                    }
                    self.inner.read_sync(sector, buf)
                }
                fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                    let target = self.fail_write_sector.load(Ordering::Acquire);
                    let n_sec = (buf.len() / 512) as u64;
                    if target != u64::MAX && sector <= target && target < sector + n_sec {
                        self.write_attempted.store(true, Ordering::Release);
                        if !self.fail_write_once.load(Ordering::Acquire)
                            || !self.write_failed.swap(true, Ordering::AcqRel)
                        {
                            self.write_failed.store(true, Ordering::Release);
                            return Err(BlockError::Io);
                        }
                    }
                    self.inner.write_sync(sector, buf)
                }
                fn flush(&self) -> Result<(), BlockError> {
                    self.inner.flush()
                }
                fn durability(&self) -> DurabilityGuarantee {
                    DurabilityGuarantee::FlushBarrier
                }
            }

            let img = format_fat32_buffer(4096, 1);
            let mem = MemBlockDevice::test_new("fat32-indet-mem", img);
            let disk = Arc::try_new(FatReadWriteFaultDisk {
                inner: mem,
                read_only: AtomicBool::new(false),
                fail_write_sector: AtomicU64::new(u64::MAX),
                fail_write_once: AtomicBool::new(false),
                fail_read_sector: AtomicU64::new(u64::MAX),
                fail_read_after_write_fail: AtomicBool::new(false),
                write_attempted: AtomicBool::new(false),
                write_failed: AtomicBool::new(false),
                read_failed: AtomicBool::new(false),
            })
            .unwrap();
            let dev: Arc<dyn BlockDevice> = Arc::clone(&disk) as Arc<dyn BlockDevice>;
            let lease_key = Arc::as_ptr(&dev) as *const () as usize;
            let fs = Fat32Fs::mount_with_options(dev, lease_key, Fat32MountOptions::default())
                .expect("mount");
            let root = fs.root_inode();
            let topo = crate::topology::write();

            let f0 = fs
                .create(&root, "F0.TXT", FileMode::regular(0o644), &topo.setup(0, 0))
                .unwrap();
            f0.write_at(0, b"zero").unwrap();
            let f1 = fs
                .create(&root, "F1.TXT", FileMode::regular(0o644), &topo.setup(0, 0))
                .unwrap();
            f1.write_at(0, b"one").unwrap();
            let f2 = fs
                .create(&root, "F2.TXT", FileMode::regular(0o644), &topo.setup(0, 0))
                .unwrap();
            f2.write_at(0, b"two").unwrap();
            fs.unlink(&root, "F0.TXT", f0.ino(), Some(false), &topo.setup(0, 0))
                .unwrap();
            fs.unlink(&root, "F1.TXT", f1.ino(), Some(false), &topo.setup(0, 0))
                .unwrap();
            fs.unlink(&root, "F2.TXT", f2.ino(), Some(false), &topo.setup(0, 0))
                .unwrap();
            // Simulate LFN-only fault (indeterminate_disk_fault still false).
            fs.mark_lfn_cleanup_faulted();
            assert!(!fs.indeterminate_disk_fault.load(Ordering::Acquire));

            // (a) Pre-write RMW read failure before any `write_sync` must NOT
            //     escalate `indeterminate_disk_fault`, must NEVER submit a write,
            //     and must record `pending_reclaim_err` so `shutdown_sync()` cannot
            //     report clean durability while detached clusters remain unreclaimed.
            let f0_cluster = fs.state.lock().metas.get(&f0.ino()).unwrap().first_cluster;
            let f0_fat0_sec = u64::from(fs.geom.reserved_sectors)
                + (u64::from(f0_cluster) * 4) / u64::from(fs.geom.bytes_per_sector);
            let _ = fs.read_fat_entry_noalloc(f0_cluster).unwrap();
            disk.fail_read_after_write_fail
                .store(false, Ordering::Release);
            disk.fail_write_sector.store(f0_fat0_sec, Ordering::Release);
            disk.fail_read_sector.store(f0_fat0_sec, Ordering::Release);
            drop(f0);
            disk.fail_write_sector.store(u64::MAX, Ordering::Release);
            disk.fail_read_sector.store(u64::MAX, Ordering::Release);
            assert!(
                disk.read_failed.load(Ordering::Acquire)
                    && !disk.write_attempted.load(Ordering::Acquire)
                    && !disk.write_failed.load(Ordering::Acquire),
                "pre-write read fault must fail before any write_sync is submitted"
            );
            assert!(
                !fs.indeterminate_disk_fault.load(Ordering::Acquire),
                "pre-write RMW read failure must NOT escalate indeterminate_disk_fault"
            );
            assert!(
                fs.pending_reclaim_err.load(Ordering::Acquire),
                "unreclaimed detached chain must mark pending_reclaim_err"
            );
            assert_eq!(
                fs.shutdown_sync(),
                Err(FsError::Io),
                "shutdown_sync must fail closed while detached clusters remain unreclaimed"
            );
            // Even if the underlying device transitions read-only after
            // `pending_reclaim_err` is recorded and FSInfo is clean,
            // `shutdown_sync()` MUST still fail closed with Err(Io).
            fs.state.lock().fsinfo_dirty = false;
            disk.read_only.store(true, Ordering::Release);
            assert_eq!(
                fs.shutdown_sync(),
                Err(FsError::Io),
                "read-only device transition must NOT bypass pending_reclaim_err on shutdown_sync"
            );
            disk.read_only.store(false, Ordering::Release);

            // (b) Allow initial RMW read, fail FAT0 `write_sync`, then fail
            //     verification `read_sync`: MUST escalate `indeterminate_disk_fault`!
            let f1_cluster = fs.state.lock().metas.get(&f1.ino()).unwrap().first_cluster;
            let fat0_sec = u64::from(fs.geom.reserved_sectors)
                + (u64::from(f1_cluster) * 4) / u64::from(fs.geom.bytes_per_sector);
            let _ = fs.read_fat_entry_noalloc(f1_cluster).unwrap();
            disk.write_attempted.store(false, Ordering::Release);
            disk.write_failed.store(false, Ordering::Release);
            disk.read_failed.store(false, Ordering::Release);
            disk.fail_read_after_write_fail
                .store(true, Ordering::Release);
            disk.fail_write_sector.store(fat0_sec, Ordering::Release);
            disk.fail_read_sector.store(fat0_sec, Ordering::Release);
            drop(f1);
            disk.fail_write_sector.store(u64::MAX, Ordering::Release);
            disk.fail_read_sector.store(u64::MAX, Ordering::Release);
            assert!(
                disk.write_failed.load(Ordering::Acquire)
                    && disk.read_failed.load(Ordering::Acquire),
                "both targeted FAT0 write failure and post-write verification read failure must execute"
            );
            assert!(
                fs.indeterminate_disk_fault.load(Ordering::Acquire),
                "unverified FAT0 write failure during deferred reclamation must escalate to indeterminate_disk_fault"
            );
            // Subsequent confirmed-detach reclamation (`f2`) must now fail closed!
            let f2_cluster = fs.state.lock().metas.get(&f2.ino()).unwrap().first_cluster;
            drop(f2);
            assert_ne!(
                fs.read_fat_entry_noalloc(f2_cluster).unwrap(),
                FAT32_FREE,
                "once indeterminate_disk_fault is set, subsequent deferred reclamations must fail closed"
            );
            assert_eq!(
                fs.shutdown_sync(),
                Err(FsError::Io),
                "shutdown_sync must fail closed once indeterminate_disk_fault is set"
            );

            // (c) Transient single-shot secondary FAT mirror failure during
            //     `free_chain_noalloc` (e.g. rollback) repairs cleanly on retry
            //     with Ok(()) and does NOT fault the volume; persistent mirror
            //     failure during truncate(0) or deferred reclamation faults
            //     closed so `shutdown_sync()` cannot report clean durability.
            let img_m = format_fat32_buffer(4096, 1);
            let mem_m = MemBlockDevice::test_new("fat32-mirror-mem", img_m);
            let disk_m = Arc::try_new(FatReadWriteFaultDisk {
                inner: mem_m,
                read_only: AtomicBool::new(false),
                fail_write_sector: AtomicU64::new(u64::MAX),
                fail_write_once: AtomicBool::new(false),
                fail_read_sector: AtomicU64::new(u64::MAX),
                fail_read_after_write_fail: AtomicBool::new(false),
                write_attempted: AtomicBool::new(false),
                write_failed: AtomicBool::new(false),
                read_failed: AtomicBool::new(false),
            })
            .unwrap();
            let dev_m: Arc<dyn BlockDevice> = Arc::clone(&disk_m) as Arc<dyn BlockDevice>;
            let lease_m = Arc::as_ptr(&dev_m) as *const () as usize;
            let fs_m = Fat32Fs::mount_with_options(dev_m, lease_m, Fat32MountOptions::default())
                .expect("mount mirror");
            assert!(fs_m.geom.num_fats >= 2, "test image must have FAT mirror");
            let root_m = fs_m.root_inode();
            let c_tmp = {
                let mut st = fs_m.state.lock();
                fs_m.alloc_cluster(&mut st, false).unwrap()
            };
            let fat1_tmp_sec =
                fs_m.geom.fat_entry_offset(1, c_tmp).unwrap() / fs_m.geom.dev_sector_size;
            disk_m.fail_write_once.store(true, Ordering::Release);
            disk_m
                .fail_write_sector
                .store(fat1_tmp_sec, Ordering::Release);
            {
                let mut st = fs_m.state.lock();
                assert_eq!(
                    fs_m.free_chain_noalloc(&mut st, c_tmp),
                    Ok(()),
                    "transient secondary FAT mirror failure repaired on retry must return Ok(())"
                );
            }
            disk_m.fail_write_sector.store(u64::MAX, Ordering::Release);
            disk_m.fail_write_once.store(false, Ordering::Release);
            assert!(disk_m.write_failed.load(Ordering::Acquire));
            assert!(
                !fs_m.is_io_faulted(),
                "transient mirror repair must NOT irreversibly fault the volume"
            );

            // Persistent mirror failure during truncate(0) must fault closed!
            let ft = fs_m
                .create(
                    &root_m,
                    "FT.TXT",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .unwrap();
            ft.write_at(0, b"trunc-mirror").unwrap();
            let ft_cluster = fs_m
                .state
                .lock()
                .metas
                .get(&ft.ino())
                .unwrap()
                .first_cluster;
            let fat1_ft_sec =
                fs_m.geom.fat_entry_offset(1, ft_cluster).unwrap() / fs_m.geom.dev_sector_size;
            disk_m.write_failed.store(false, Ordering::Release);
            disk_m
                .fail_write_sector
                .store(fat1_ft_sec, Ordering::Release);
            assert_eq!(ft.truncate(0), Err(FsError::Io));
            disk_m.fail_write_sector.store(u64::MAX, Ordering::Release);
            assert!(disk_m.write_failed.load(Ordering::Acquire));
            assert!(
                fs_m.indeterminate_disk_fault.load(Ordering::Acquire),
                "unresolved secondary FAT mirror failure during truncate(0) must fault closed"
            );
            assert_eq!(
                fs_m.shutdown_sync(),
                Err(FsError::Io),
                "shutdown_sync must NOT report clean durability when FAT mirrors diverged"
            );

            // (d) Predecessor restoration mirror divergence during truncate
            //     rollback (`trim_chain_tail_to_head_locked`) must fault closed
            //     when FAT0 restores the link but FAT1 fails to reconcile.
            let img_r = format_fat32_buffer(4096, 1);
            let mem_r = MemBlockDevice::test_new("fat32-restore-mirror-mem", img_r);
            let disk_r = Arc::try_new(FatReadWriteFaultDisk {
                inner: mem_r,
                read_only: AtomicBool::new(false),
                fail_write_sector: AtomicU64::new(u64::MAX),
                fail_write_once: AtomicBool::new(false),
                fail_read_sector: AtomicU64::new(u64::MAX),
                fail_read_after_write_fail: AtomicBool::new(false),
                write_attempted: AtomicBool::new(false),
                write_failed: AtomicBool::new(false),
                read_failed: AtomicBool::new(false),
            })
            .unwrap();
            let dev_r: Arc<dyn BlockDevice> = Arc::clone(&disk_r) as Arc<dyn BlockDevice>;
            let lease_r = Arc::as_ptr(&dev_r) as *const () as usize;
            let fs_r = Fat32Fs::mount_with_options(dev_r, lease_r, Fat32MountOptions::default())
                .expect("mount restore mirror");
            let root_r = fs_r.root_inode();
            let fr = fs_r
                .create(
                    &root_r,
                    "FR.TXT",
                    FileMode::regular(0o644),
                    &topo.setup(0, 0),
                )
                .unwrap();
            let cs_r = fs_r.geom.cluster_size;
            fr.write_at(0, &[0xABu8; 512]).unwrap();
            fr.write_at(cs_r as u64, &[0xABu8; 512]).unwrap();
            let fr_head = fs_r
                .state
                .lock()
                .metas
                .get(&fr.ino())
                .unwrap()
                .first_cluster;
            let fr_chain = fs_r.collect_chain(fr_head).unwrap();
            assert_eq!(fr_chain.len(), 2);
            let fat1_prev_sec =
                fs_r.geom.fat_entry_offset(1, fr_chain[0]).unwrap() / fs_r.geom.dev_sector_size;
            // Write EOC to predecessor cleanly, then fault FAT1 during restoration
            // of `fr_chain[0] -> fr_chain[1]`: FAT0 restores, FAT1 diverges -> must fault closed!
            fs_r.write_fat_entry(fr_chain[0], FAT32_EOC_WRITE).unwrap();
            disk_r
                .fail_write_sector
                .store(fat1_prev_sec, Ordering::Release);
            fs_r.restore_fat_link_or_record_fault(fr_chain[0], fr_chain[1]);
            disk_r.fail_write_sector.store(u64::MAX, Ordering::Release);
            assert!(disk_r.write_failed.load(Ordering::Acquire));
            assert_eq!(
                fs_r.read_fat_entry_noalloc(fr_chain[0]).unwrap(),
                fr_chain[1]
            );
            assert!(
                fs_r.indeterminate_disk_fault.load(Ordering::Acquire),
                "predecessor restoration with unresolved FAT1 mirror failure must fault closed"
            );
            assert_eq!(
                fs_r.shutdown_sync(),
                Err(FsError::Io),
                "shutdown_sync must fail closed after predecessor restoration mirror divergence"
            );

            // (e) Predecessor EOC write succeeds on FAT0, fails on FAT1, then
            //     compensating link restoration fails before modifying FAT0
            //     (leaving FAT0 at EOC while FAT1 still links to tail). Run
            //     each outcome on a fresh fixture:
            //     - `fail_mirror_reconcile = false`: FAT1 reconciles to EOC,
            //       volume stays writable (`!indeterminate_disk_fault`) with
            //       `pending_reclaim_err` set.
            //     - `fail_mirror_reconcile = true`: FAT1 reconciliation fails,
            //       setting BOTH `indeterminate_disk_fault` and
            //       `pending_reclaim_err` from the originally divergent state.
            for fail_mirror_reconcile in [false, true] {
                let img_e = format_fat32_buffer(4096, 1);
                let mem_e = MemBlockDevice::test_new("fat32-eoc-mirror-mem", img_e);
                let disk_e = Arc::try_new(FatReadWriteFaultDisk {
                    inner: mem_e,
                    read_only: AtomicBool::new(false),
                    fail_write_sector: AtomicU64::new(u64::MAX),
                    fail_write_once: AtomicBool::new(false),
                    fail_read_sector: AtomicU64::new(u64::MAX),
                    fail_read_after_write_fail: AtomicBool::new(false),
                    write_attempted: AtomicBool::new(false),
                    write_failed: AtomicBool::new(false),
                    read_failed: AtomicBool::new(false),
                })
                .unwrap();
                let dev_e: Arc<dyn BlockDevice> = Arc::clone(&disk_e) as Arc<dyn BlockDevice>;
                let lease_e = Arc::as_ptr(&dev_e) as *const () as usize;
                let fs_e =
                    Fat32Fs::mount_with_options(dev_e, lease_e, Fat32MountOptions::default())
                        .expect("mount eoc mirror");
                let root_e = fs_e.root_inode();
                let fe = fs_e
                    .create(
                        &root_e,
                        "FE.TXT",
                        FileMode::regular(0o644),
                        &topo.setup(0, 0),
                    )
                    .unwrap();
                let cs_e = fs_e.geom.cluster_size;
                fe.write_at(0, &[0xCDu8; 512]).unwrap();
                fe.write_at(cs_e as u64, &[0xCDu8; 512]).unwrap();
                let fe_head = fs_e
                    .state
                    .lock()
                    .metas
                    .get(&fe.ino())
                    .unwrap()
                    .first_cluster;
                let fe_chain = fs_e.collect_chain(fe_head).unwrap();
                assert_eq!(fe_chain.len(), 2);
                let fat0_e_sec =
                    fs_e.geom.fat_entry_offset(0, fe_chain[0]).unwrap() / fs_e.geom.dev_sector_size;
                let fat1_e_sec =
                    fs_e.geom.fat_entry_offset(1, fe_chain[0]).unwrap() / fs_e.geom.dev_sector_size;
                // 1. Write EOC on FAT0 while failing FAT1 (creates FAT0=EOC, FAT1=linked divergence).
                disk_e
                    .fail_write_sector
                    .store(fat1_e_sec, Ordering::Release);
                let (eoc_fat0, eoc_res) =
                    fs_e.write_fat_entry_report_fat0(fe_chain[0], FAT32_EOC_WRITE);
                assert!(eoc_fat0 && eoc_res.is_err());
                // 2. Fail FAT0 during compensating restoration (leaving FAT0 at EOC),
                //    optionally also failing FAT1 RMW read during mirror reconciliation.
                disk_e.write_failed.store(false, Ordering::Release);
                disk_e.read_failed.store(false, Ordering::Release);
                disk_e
                    .fail_write_sector
                    .store(fat0_e_sec, Ordering::Release);
                if fail_mirror_reconcile {
                    disk_e.fail_read_sector.store(fat1_e_sec, Ordering::Release);
                }
                fs_e.restore_fat_link_or_record_fault(fe_chain[0], fe_chain[1]);
                disk_e.fail_write_sector.store(u64::MAX, Ordering::Release);
                disk_e.fail_read_sector.store(u64::MAX, Ordering::Release);
                assert!(disk_e.write_failed.load(Ordering::Acquire));
                assert!(
                    fs_e.pending_reclaim_err.load(Ordering::Acquire),
                    "unreclaimed tail must set pending_reclaim_err (fail_mirror_reconcile={fail_mirror_reconcile})"
                );
                if fail_mirror_reconcile {
                    assert!(disk_e.read_failed.load(Ordering::Acquire));
                    assert!(
                        fs_e.indeterminate_disk_fault.load(Ordering::Acquire),
                        "failed mirror EOC reconciliation on divergent mirrors must fault closed"
                    );
                } else {
                    assert!(
                        !fs_e.indeterminate_disk_fault.load(Ordering::Acquire),
                        "successful mirror EOC reconciliation must leave volume writable"
                    );
                    let mut fat1_raw = [0u8; 4];
                    fs_e.read_bytes(
                        fs_e.geom.fat_entry_offset(1, fe_chain[0]).unwrap(),
                        &mut fat1_raw,
                    )
                    .unwrap();
                    assert!(
                        (u32::from_le_bytes(fat1_raw) & FAT32_MASK) >= FAT32_EOC_MIN,
                        "FAT1 mirror must be reconciled to EOC when FAT0 rollback stays at EOC"
                    );
                }
                assert_eq!(fs_e.shutdown_sync(), Err(FsError::Io));
            }
        }
    }

    #[test]
    fn fat32_unlink_reused_slot_while_old_file_open() {
        let _heap_lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(2048, 2);
        let dev = MemBlockDevice::test_new("fat32_reuse_slot", img);
        let fs = Fat32Fs::mount(dev).expect("mount fat32");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        // 1. Create and keep open `old.txt` (holds its slot-based `ino`).
        let old_inode = fs
            .create(&root, "old.txt", FileMode::regular(0o644), &ctx)
            .expect("create old.txt");
        let old_ino = old_inode.ino();
        fs.unlink(&root, "old.txt", old_ino, Some(false), &ctx)
            .expect("unlink old.txt while open");

        // 2. Create `new.txt`, which reuses the freed directory slot of `old.txt`
        //    and receives a dynamic `ino != old_ino` while `old_inode` stays live.
        let new_inode = fs
            .create(&root, "new.txt", FileMode::regular(0o644), &ctx)
            .expect("create new.txt in reused slot");
        let new_ino = new_inode.ino();
        assert_ne!(
            new_ino, old_ino,
            "reused slot must get distinct dynamic ino"
        );

        // 3. Drop the last strong reference to `new_inode` (matching VFS unlink
        //    behavior) while `old_inode` is still open, then unlink `new.txt`.
        drop(new_inode);
        fs.unlink(&root, "new.txt", new_ino, Some(false), &ctx)
            .expect("unlink of reused-slot file must succeed while old file stays open");
        assert_eq!(fs.lookup(&root, "new.txt").err(), Some(FsError::NotFound));

        drop(old_inode);
    }

    #[test]
    fn fat32_rename_drop_create_reused_slot_no_ino_collision() {
        let _heap_lock = crate::HEAP_TEST_LOCK.lock();
        let img = format_fat32_buffer(2048, 2);
        let dev = MemBlockDevice::test_new("fat32_rename_reuse_no_alias", img);
        let fs = Fat32Fs::mount(dev).expect("mount fat32");
        let root = fs.root_inode();
        let (guard, _) = test_mutation_ctx();
        let ctx = guard.setup(0, 0);

        // 1. Create `a.txt` (slot-based ino), write distinct payload, rename to `b.txt`, then drop.
        let a_inode = fs
            .create(&root, "a.txt", FileMode::regular(0o644), &ctx)
            .expect("create a.txt");
        let orig_ino = a_inode.ino();
        assert_eq!(a_inode.write_at(0, b"file-a-data").unwrap(), 11);
        fs.rename(&root, "a.txt", &root, "b.txt", false, orig_ino, None, &ctx)
            .expect("rename a.txt -> b.txt");
        drop(a_inode);

        // 2. Create `c.txt`, which reuses `a.txt`'s freed directory slot.
        //    Verify the slot was actually reused and its inode number does NOT
        //    collide with `orig_ino` still bound to `b.txt`.
        let c_inode = fs
            .create(&root, "c.txt", FileMode::regular(0o644), &ctx)
            .expect("create c.txt");
        let c_ino = c_inode.ino();
        {
            let st = fs.state.lock();
            let c_meta = st.metas.get(&c_ino).expect("c.txt meta");
            assert_eq!(
                make_slot_ino(c_meta.parent_cluster, c_meta.short_slot),
                orig_ino,
                "c.txt must actually reuse a.txt's freed directory slot"
            );
        }
        assert_ne!(
            c_ino, orig_ino,
            "new file reusing renamed source slot must not alias renamed target ino"
        );
        assert_eq!(c_inode.write_at(0, b"file-c-data").unwrap(), 11);

        // 3. `lookup(b.txt)` must return `b.txt`'s own inode & data, NOT `c.txt`.
        let b_inode = fs.lookup(&root, "b.txt").expect("lookup b.txt");
        assert_eq!(b_inode.ino(), orig_ino);
        let mut b_buf = [0u8; 11];
        assert_eq!(b_inode.read_at(0, &mut b_buf).unwrap(), 11);
        assert_eq!(&b_buf, b"file-a-data");
        drop(b_inode);

        // 4. Unlinking `b.txt` must not mark `c.txt` unlinked or free `c.txt`'s clusters.
        fs.unlink(&root, "b.txt", orig_ino, Some(false), &ctx)
            .expect("unlink b.txt");
        assert_eq!(fs.lookup(&root, "b.txt").err(), Some(FsError::NotFound));
        let mut c_buf = [0u8; 11];
        assert_eq!(c_inode.read_at(0, &mut c_buf).unwrap(), 11);
        assert_eq!(&c_buf, b"file-c-data");
        drop(c_inode);

        let c_reopened = fs.lookup(&root, "c.txt").expect("reopen c.txt");
        assert_eq!(c_reopened.ino(), c_ino);
        let mut c_buf2 = [0u8; 11];
        assert_eq!(c_reopened.read_at(0, &mut c_buf2).unwrap(), 11);
        assert_eq!(&c_buf2, b"file-c-data");
        drop(c_reopened);

        // 5. Cold rename into a freed slot whose natural slot ino is still
        //    owned by a live renamed file must bind `(new_loc, x_ino)` instead
        //    of leaving the reused slot unbound and aliasing the live file.
        let keep = fs
            .create(&root, "k1.txt", FileMode::regular(0o644), &ctx)
            .expect("create k1.txt");
        let keep_ino = keep.ino();
        assert_eq!(keep.write_at(0, b"keep-data!!").unwrap(), 11);
        let cold = fs
            .create(&root, "x1.txt", FileMode::regular(0o644), &ctx)
            .expect("create x1.txt");
        let cold_ino = cold.ino();
        assert_eq!(cold.write_at(0, b"cold-data!!").unwrap(), 11);
        drop(cold); // retired at natural slot -> unbound from loc_to_ino

        fs.rename(
            &root, "k1.txt", &root, "k2.txt", false, keep_ino, None, &ctx,
        )
        .expect("rename k1.txt -> k2.txt");
        // Cold-rename `x1.txt -> y1.txt`: lands in `k1.txt`'s freed slot.
        fs.rename(
            &root, "x1.txt", &root, "y1.txt", false, cold_ino, None, &ctx,
        )
        .expect("cold rename x1.txt -> y1.txt");
        let y_inode = fs.lookup(&root, "y1.txt").expect("lookup y1.txt");
        {
            let st = fs.state.lock();
            let y_meta = st.metas.get(&y_inode.ino()).expect("y1.txt meta");
            assert_eq!(
                make_slot_ino(y_meta.parent_cluster, y_meta.short_slot),
                keep_ino,
                "y1.txt must actually reuse k1.txt's freed directory slot"
            );
        }
        assert_ne!(
            y_inode.ino(),
            keep_ino,
            "cold rename into freed slot must not alias live renamed file ino"
        );
        assert_eq!(y_inode.ino(), cold_ino);
        let mut y_buf = [0u8; 11];
        assert_eq!(y_inode.read_at(0, &mut y_buf).unwrap(), 11);
        assert_eq!(&y_buf, b"cold-data!!");
        drop(y_inode);
        fs.unlink(&root, "y1.txt", cold_ino, Some(false), &ctx)
            .expect("unlink y1.txt");
        let mut k_buf = [0u8; 11];
        assert_eq!(keep.read_at(0, &mut k_buf).unwrap(), 11);
        assert_eq!(&k_buf, b"keep-data!!");
    }
}

#[cfg(test)]
#[path = "regression_tests/fat32_cache_io.rs"]
mod fat32_cache_io_regression_tests;
