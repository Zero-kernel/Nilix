//! RAM Filesystem (RamFS)
//!
//! In-memory filesystem for temporary storage and boot files.
//! Supports file and directory creation, reading, writing, and deletion.
//!
//! # Resource Limits (V-3 fix)
//!
//! - MAX_FILE_SIZE: Maximum size of a single file (16 MiB)
//! - MAX_TOTAL_BYTES: Maximum total bytes across all ramfs instances (64 MiB)
//!
//! These limits prevent memory exhaustion DoS attacks.
//!
//! # Heap ownership
//!
//! A file's mutable storage charge follows the last successful writer/grower,
//! including the inode and ALL allocated buffer capacity. Directory key/backing
//! storage similarly follows the successful inserter or rename destination.
//! This is aggregate ownership, not per-byte provenance: a writer must be able
//! to admit the whole affected aggregate. Inherited/duplicated descriptors and
//! hard links therefore cannot spend the original creator's remaining quota.
//!
//! A transfer first reserves the destination owner/UID for existing capacity,
//! without adding it to the global ledger again. Detached growth is separately
//! admitted for its full peak allocation. Only after every fallible preparation
//! succeeds are ownership and contents committed; old allocations are freed
//! before their charges are released. Failed adoption leaves contents, metadata,
//! the previous owner, and every ledger unchanged.
//!
//! Boot-created capacity has no free baseline after adoption: an in-place write
//! also claims the complete existing file charge. Directory adoption includes
//! existing keys/backing and the inode/control-block charge retained by Weak
//! parents. Untouched kernel objects stay kernel-owned. Pure deletion/shrink
//! keeps the old owner, so reclaim is not conditional on a new owner's budget;
//! non-empty directory compaction remains best-effort. No cgroup/DAC ownership
//! or file access permissions are changed by an accounting transfer.

// ramfs directory entries use the allocation-fallible `FallibleOrderedMap`
// (mm/fallible_map.rs) instead of `BTreeMap` — stable no_std `BTreeMap::insert` allocates a
// B-tree node infallibly on leaf-split, so OOM aborts the kernel via `handle_alloc_error`.
// `FallibleOrderedMap::try_insert` returns `Err` (-> ENOSPC) instead. Read-side API is
// method-name-compatible (get/contains_key/remove/iter/values/len/range), so only the
// inserts change. (Sibling devfs/initramfs/manager/mount_namespace children maps are the
// SAME class — tracked as R172-22-FOLLOWON, out of this ramfs-scoped fix.)
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::convert::TryFrom;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use mm::fallible_map::{FallibleOrderedMap, PreparedOrderedMapBacking};
use mm::{
    arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass, HeapReservation,
};
use spin::RwLock;

use crate::topology::{Edge, MutationContext, Retirement};
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{
    DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat, TimeSpec,
};
use kernel_core::wait_key::{WaitOutcome, WaitQueue};
use kernel_core::{current_credentials, FileDescriptor};

/// Single-instruction ERMS `rep movsb` copy for non-overlapping kernel buffers
/// `>= 64` bytes on bare-metal x86_64, avoiding `compiler_builtins::memcpy`'s
/// out-of-line call and 3-stage `rep` startup overhead on 4 KiB RamFS I/O.
#[inline(always)]
unsafe fn fast_copy_bytes_nonoverlapping(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if len >= 64 {
            core::arch::asm!(
                "cld",
                "rep movsb",
                inout("rdi") dst => _,
                inout("rsi") src => _,
                inout("rcx") len => _,
                options(nostack),
            );
            return;
        }
    }
    core::ptr::copy_nonoverlapping(src, dst, len);
}

/// V-3 fix: Base maximum allowed file size in ramfs (bytes) on <=512 MiB RAM
/// and in hosted test builds. On multi-GiB hosts (`admission_scale() >= 4`),
/// physical-page-backed `tmpfs`/`memfd` scales to 64 MiB per file.
const MAX_FILE_SIZE: usize = 16 * 1024 * 1024; // 16 MiB

/// Global quota: Base maximum total bytes allowed across all ramfs instances
/// on <=512 MiB RAM and in hosted test builds.
const MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024; // 64 MiB

/// Runtime managed physical RAM bytes observed from the buddy allocator
/// (`MAX_TOTAL_BYTES` fallback on 1x / hosted builds so small-RAM tests keep
/// exact 64 MiB / 32 MiB baselines).
#[inline]
pub fn runtime_tmpfs_percent_base_bytes() -> usize {
    if mm::heap_admission::admission_scale() >= 2 {
        if let Some(stats) = mm::buddy_allocator::get_allocator_stats() {
            let managed = stats
                .total_pages
                .saturating_sub(stats.reserved_pages)
                .saturating_mul(4096);
            if managed > MAX_TOTAL_BYTES {
                return managed;
            }
        }
        256 * 1024 * 1024
    } else {
        MAX_TOTAL_BYTES
    }
}

/// Runtime aggregate cap across all ramfs/tmpfs/memfd instances
/// (75% of managed RAM on `scale >= 2`, preserving 64 MiB on 1x).
#[inline]
fn runtime_max_total_bytes() -> usize {
    if mm::heap_admission::admission_scale() >= 2 {
        let managed = runtime_tmpfs_percent_base_bytes();
        (managed / 4).saturating_mul(3).max(256 * 1024 * 1024)
    } else {
        MAX_TOTAL_BYTES
    }
}

/// Runtime per-file cap (scales to 50% of managed RAM on `scale >= 2` where
/// RamFS data pages are backed by physical buddy frames, preserving 16 MiB on 1x).
#[inline]
fn runtime_max_file_size() -> usize {
    if mm::heap_admission::admission_scale() >= 2 {
        (runtime_tmpfs_percent_base_bytes() / 2)
            .max(64 * 1024 * 1024)
            .min(runtime_max_total_bytes())
    } else {
        MAX_FILE_SIZE
    }
}

const NO_REGISTRY_SLOT: u32 = u32::MAX;
const REGISTRY_BATCH: usize = 16;
type InodeBatch = [Option<Arc<RamFsInode>>; REGISTRY_BATCH];
type RegistryScan = [core::ops::Range<usize>; 2];

/// Slots never move during retirement. The free list uses the vacant slots
/// themselves, so returning a slot cannot allocate or fail under heap pressure.
enum RegistrySlot {
    Live(Weak<RamFsInode>),
    Free(u32),
}

struct InodeRegistry {
    slots: mm::AdmittedVec<RegistrySlot>,
    free_head: u32,
    live: usize,
    // One past the last possibly live slot. Vacant slots beyond this
    // bound remain available via free_head without scan overhead.
    scan_end: usize,
    scan_cursor: usize,
}

impl InodeRegistry {
    const fn new() -> Self {
        Self {
            slots: mm::AdmittedVec::new(HeapClass::RamFs),
            free_head: NO_REGISTRY_SLOT,
            live: 0,
            scan_end: 0,
            scan_cursor: 0,
        }
    }

    fn try_insert(&mut self, weak: Weak<RamFsInode>) -> Result<u32, FsError> {
        let index = if self.free_head == NO_REGISTRY_SLOT {
            let index = u32::try_from(self.slots.len()).map_err(|_| FsError::NoMem)?;
            if index == NO_REGISTRY_SLOT {
                return Err(FsError::NoMem);
            }
            self.slots
                .try_push(RegistrySlot::Live(weak))
                .map_err(|_| FsError::NoMem)?;
            index
        } else {
            let index = self.free_head;
            let slot = &mut self.slots.as_mut_slice()[index as usize];
            let RegistrySlot::Free(next) = slot else {
                return Err(FsError::Invalid);
            };
            self.free_head = *next;
            *slot = RegistrySlot::Live(weak);
            index
        };
        self.live += 1;
        self.scan_end = self.scan_end.max(index as usize + 1);
        Ok(index)
    }

    fn register(
        registry: &spin::Mutex<Self>,
        inode: &RamFsInode,
        slot: &AtomicU32,
    ) -> Result<(), FsError> {
        if slot.load(Ordering::Acquire) != NO_REGISTRY_SLOT {
            return Ok(());
        }
        let weak = inode.self_weak.get().ok_or(FsError::NoMem)?;
        let mut entries = registry.lock();
        if slot.load(Ordering::Relaxed) == NO_REGISTRY_SLOT {
            let index = entries.try_insert(weak.clone())?;
            slot.store(index, Ordering::Release);
        }
        Ok(())
    }

    /// Only the final inode drop unlinks the slot. A failed weak upgrade in
    /// a scan can mean that the destructor is still waiting for this lock.
    fn retire(registry: &spin::Mutex<Self>, index: u32, inode: &RamFsInode) {
        if index == NO_REGISTRY_SLOT {
            return;
        }
        let mut entries = registry.lock();
        let head = entries.free_head;
        let slot = &mut entries.slots.as_mut_slice()[index as usize];
        debug_assert!(
            matches!(slot, RegistrySlot::Live(weak) if core::ptr::eq(weak.as_ptr(), inode))
        );
        *slot = RegistrySlot::Free(head);
        entries.free_head = index;
        entries.live -= 1;
        if entries.live == 0 {
            let retired = core::mem::replace(&mut *entries, Self::new());
            drop(entries);
            drop(retired);
        } else {
            entries.trim_scan_end();
        }
    }

    /// Bound work under the spin lock, including when a long vacant tail
    /// becomes visible all at once. Later batches finish trimming the tail.
    fn trim_scan_end(&mut self) {
        let floor = self.scan_end.saturating_sub(REGISTRY_BATCH).max(self.live);
        while self.scan_end > floor {
            if let RegistrySlot::Live(_) = &self.slots.as_slice()[self.scan_end - 1] {
                break;
            }
            self.scan_end -= 1;
        }
        if self.scan_cursor >= self.scan_end {
            self.scan_cursor = 0;
        }
    }

    /// Return the number of slots examined, even for a completely vacant
    /// batch. The caller processes and drops all upgraded Arcs after unlocking.
    fn batch(&mut self, start: usize, limit: usize) -> (InodeBatch, usize) {
        self.trim_scan_end();
        self.batch_at(start, limit)
    }

    fn batch_at(&self, start: usize, limit: usize) -> (InodeBatch, usize) {
        let count = self
            .scan_end
            .saturating_sub(start)
            .min(REGISTRY_BATCH)
            .min(limit);
        let inodes = core::array::from_fn(|i| {
            if i >= count {
                return None;
            }
            match &self.slots.as_slice()[start + i] {
                RegistrySlot::Live(weak) => weak.upgrade(),
                RegistrySlot::Free(_) => None,
            }
        });
        (inodes, count)
    }

    /// Each reclaim pass owns its two disjoint ranges. Trimming the tail
    /// or advancing a concurrent scan cannot spend the prefix's budget.
    fn reclaim_scan(&self) -> RegistryScan {
        [self.scan_cursor..self.scan_end, 0..self.scan_cursor]
    }

    fn next_batch(&mut self, scan: &mut RegistryScan) -> (InodeBatch, usize) {
        self.trim_scan_end();
        for range in scan {
            range.end = range.end.min(self.scan_end);
            if range.start >= range.end {
                continue;
            }
            let (batch, count) = self.batch_at(range.start, range.len());
            range.start += count;
            self.scan_cursor = if range.start == self.scan_end {
                0
            } else {
                range.start
            };
            return (batch, count);
        }
        ([const { None }; REGISTRY_BATCH], 0)
    }
}

static TMPFS_SWAP_REGISTRY: spin::Mutex<InodeRegistry> = spin::Mutex::new(InodeRegistry::new());
static RAMFS_CGROUP_REGISTRY: spin::Mutex<InodeRegistry> = spin::Mutex::new(InodeRegistry::new());

/// Exact global count of currently live `RamFsPage::Swapped` entries across all
/// inodes (incremented on swap-out commit, decremented in `RamFsPage::drop`).
static TOTAL_SWAPPED_RAMFS_PAGES: AtomicUsize = AtomicUsize::new(0);

/// Lock-free fast check used by `delete_cgroup()` to decide whether swapped-out
/// `RamFsPage::Swapped` owner tags must be reparented even when `mem_pinned == 0`.
#[inline]
pub fn has_swapped_ramfs_pages() -> bool {
    TOTAL_SWAPPED_RAMFS_PAGES.load(Ordering::Acquire) > 0
}

/// Reparent all `RamFsPage` charges (`Resident` and `Swapped` owner tags)
/// currently belonging to dying cgroup `from_id` to `to_parent_id`.
pub fn reparent_ramfs_cgroup_pages(from_id: u64, to_parent_id: u64) {
    #[cfg(any(test, feature = "host_harness"))]
    {
        let _ = (from_id, to_parent_id);
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        if from_id == 0 || from_id == to_parent_id {
            return;
        }
        let mut cursor = 0usize;
        loop {
            let (batch, scanned) = RAMFS_CGROUP_REGISTRY.lock().batch(cursor, REGISTRY_BATCH);
            if scanned == 0 {
                break;
            }
            cursor += scanned;
            for inode in batch.iter().flatten() {
                let NodeKind::File { state: state_lock } = &inode.kind else {
                    continue;
                };
                let mut state = state_lock.write();
                let mut resident_bytes = 0u64;
                for (_, page) in state.pages.iter_mut() {
                    match page {
                        RamFsPage::Resident { cgroup_id, .. } if *cgroup_id == from_id => {
                            *cgroup_id = to_parent_id;
                            resident_bytes = resident_bytes.saturating_add(RAMFS_PAGE_SIZE as u64);
                        }
                        RamFsPage::Swapped { cgroup_id, .. } if *cgroup_id == from_id => {
                            *cgroup_id = to_parent_id;
                        }
                        _ => {}
                    }
                }
                if resident_bytes > 0 {
                    // Hold `state_lock.write()` across `reparent_memory_charge` so no
                    // concurrent truncate/drop can uncharge `to_parent_id` before the
                    // origin pin moves from `from_id` to `to_parent_id`.
                    kernel_core::cgroup::reparent_memory_charge(
                        from_id,
                        to_parent_id,
                        resident_bytes,
                    );
                }
            }
        }
    }
}

/// Swap out up to `target_pages` cold unmapped `tmpfs` regular-file pages
/// under global (`cgroup_filter = None`) or targeted per-cgroup
/// (`cgroup_filter = Some(ids)`) memory pressure.
///
/// Returns `(swapped_out_pages, low_protected_skipped)`.
pub fn reclaim_tmpfs_pages(
    cgroup_filter: Option<&[u64]>,
    target_pages: usize,
    ignore_low_protection: bool,
) -> (usize, usize) {
    #[cfg(any(test, feature = "host_harness"))]
    {
        let _ = (cgroup_filter, target_pages, ignore_low_protection);
        (0, 0)
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        if target_pages == 0 || !kernel_core::swap::has_active_swap() {
            return (0, 0);
        }
        let mut swapped = 0usize;
        let mut low_skipped = 0usize;
        let mut scan = TMPFS_SWAP_REGISTRY.lock().reclaim_scan();
        while swapped < target_pages {
            let (batch, scanned) = TMPFS_SWAP_REGISTRY.lock().next_batch(&mut scan);
            if scanned == 0 {
                break;
            }
            for inode in batch.iter().flatten() {
                if swapped >= target_pages || !kernel_core::swap::has_active_swap() {
                    break;
                }
                let (s, l) = inode.swap_out_cold_pages(
                    cgroup_filter,
                    target_pages - swapped,
                    ignore_low_protection,
                );
                swapped = swapped.saturating_add(s);
                low_skipped = low_skipped.saturating_add(l);
            }
        }
        (swapped, low_skipped)
    }
}

/// Recall every swapped-out `tmpfs` page backed by `swap_type` back into RAM
/// so `swapoff(168)` can safely deactivate and free the swap area.
pub fn swapoff_recall_tmpfs_pages(swap_type: u8) -> Result<usize, kernel_core::SyscallError> {
    #[cfg(any(test, feature = "host_harness"))]
    {
        let _ = swap_type;
        Ok(0)
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        let mut recalled = 0usize;
        let mut cursor = 0usize;
        loop {
            let (batch, scanned) = TMPFS_SWAP_REGISTRY.lock().batch(cursor, REGISTRY_BATCH);
            if scanned == 0 {
                break;
            }
            cursor += scanned;
            for inode in batch.iter().flatten() {
                if inode.swapped_pages.load(Ordering::Acquire) == 0 {
                    continue;
                }
                recalled = recalled.saturating_add(inode.recall_swapped_pages_for_area(swap_type)?);
            }
        }
        Ok(recalled)
    }
}

/// Global counter tracking total bytes used by all ramfs instances
static TOTAL_BYTES_USED: AtomicUsize = AtomicUsize::new(0);

/// Globally unique Page Cache inode-ID space for RamFS regular files
/// (top bit set so it is strictly disjoint from Ext2's `1..` cache IDs).
static NEXT_RAMFS_CACHE_ID: AtomicU64 = AtomicU64::new((1u64 << 63) | 1);

#[inline]
fn alloc_ramfs_cache_id() -> Result<u64, FsError> {
    NEXT_RAMFS_CACHE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| FsError::NoSpace)
}

#[cfg(test)]
static RECORD_DROP_STACK: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static DROP_STACK_LOW: AtomicUsize = AtomicUsize::new(usize::MAX);
#[cfg(test)]
static DROP_STACK_HIGH: AtomicUsize = AtomicUsize::new(0);

/// Try to allocate bytes from the global quota
///
/// Returns true if allocation succeeded, false if would exceed quota.
fn quota_try_alloc(bytes: usize) -> bool {
    let mut current = TOTAL_BYTES_USED.load(Ordering::SeqCst);
    loop {
        let new_total = match current.checked_add(bytes) {
            Some(t) => t,
            None => return false, // overflow
        };
        if new_total > runtime_max_total_bytes() {
            return false; // would exceed quota
        }
        match TOTAL_BYTES_USED.compare_exchange_weak(
            current,
            new_total,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}

/// Release bytes back to the global quota
fn quota_release(bytes: usize) {
    // Use fetch_update for atomic saturating subtraction to avoid race conditions
    let _ = TOTAL_BYTES_USED.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
        Some(current.saturating_sub(bytes))
    });
}

/// Default per-mount `tmpfs` byte limit (32 MiB, half of global ramfs budget).
pub const DEFAULT_TMPFS_MAX_BYTES: usize = MAX_TOTAL_BYTES / 2;

/// Default per-mount `tmpfs` inode limit.
pub const DEFAULT_TMPFS_MAX_INODES: u64 = 65_536;

/// Per-mount byte and inode quota tracker for `tmpfs` mounts.
pub struct TmpfsQuota {
    max_bytes: usize,
    used_bytes: AtomicUsize,
    max_inodes: u64,
    used_inodes: AtomicU64,
    _heap_charge: HeapCharge,
}

impl TmpfsQuota {
    fn try_new(max_bytes: usize, max_inodes: u64) -> Result<Arc<Self>, FsError> {
        let charge_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, charge_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        Arc::try_new(Self {
            max_bytes,
            used_bytes: AtomicUsize::new(0),
            max_inodes,
            used_inodes: AtomicU64::new(0),
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoSpace)
    }

    fn try_alloc_bytes(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut current = self.used_bytes.load(Ordering::SeqCst);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return false;
            };
            if next > self.max_bytes {
                return false;
            }
            match self.used_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn release_bytes(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let _ = self
            .used_bytes
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }

    fn try_alloc_inode(&self) -> bool {
        let mut current = self.used_inodes.load(Ordering::SeqCst);
        loop {
            let Some(next) = current.checked_add(1) else {
                return false;
            };
            if next > self.max_inodes {
                return false;
            }
            match self.used_inodes.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn release_inode(&self) {
        let _ = self
            .used_inodes
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                Some(cur.saturating_sub(1))
            });
    }
}

/// Transactional per-mount inode quota guard for `tmpfs`.
#[must_use = "the inode quota charge rolls back unless committed"]
struct InodeQuotaGuard {
    quota: Option<Arc<TmpfsQuota>>,
}

impl InodeQuotaGuard {
    fn try_new(quota: Option<&Arc<TmpfsQuota>>) -> Result<Self, FsError> {
        let Some(q) = quota else {
            return Ok(Self { quota: None });
        };
        if !q.try_alloc_inode() {
            return Err(FsError::NoSpace);
        }
        Ok(Self {
            quota: Some(Arc::clone(q)),
        })
    }

    fn commit(mut self) -> Option<Arc<TmpfsQuota>> {
        self.quota.take()
    }
}

impl Drop for InodeQuotaGuard {
    fn drop(&mut self) {
        if let Some(q) = self.quota.take() {
            q.release_inode();
        }
    }
}

/// Transactional global + per-mount byte quota charge.
///
/// Charges quota FIRST via this guard, then performs fallible in-place capacity
/// reservation. Automatically releases both charges unless `commit()` is called.
#[must_use = "the quota charge rolls back unless committed"]
struct QuotaGuard<'a> {
    bytes: usize,
    mount_quota: Option<&'a TmpfsQuota>,
    committed: bool,
}

impl<'a> QuotaGuard<'a> {
    fn try_new(bytes: usize, mount_quota: Option<&'a TmpfsQuota>) -> Result<Self, FsError> {
        if !quota_try_alloc(bytes) {
            return Err(FsError::NoSpace);
        }
        if let Some(q) = mount_quota {
            if !q.try_alloc_bytes(bytes) {
                quota_release(bytes);
                return Err(FsError::NoSpace);
            }
        }

        Ok(Self {
            bytes,
            mount_quota,
            committed: false,
        })
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for QuotaGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(q) = self.mount_quota {
                q.release_bytes(self.bytes);
            }
            quota_release(self.bytes);
        }
    }
}

/// Get current total bytes used by ramfs
#[allow(dead_code)]
pub fn ramfs_bytes_used() -> usize {
    TOTAL_BYTES_USED.load(Ordering::SeqCst)
}

/// Get maximum allowed bytes for ramfs
#[allow(dead_code)]
pub fn ramfs_max_bytes() -> usize {
    runtime_max_total_bytes()
}

/// Inode metadata
struct Meta {
    mode: FileMode,
    nlink: u32,
    size: u64,
    uid: u32,
    gid: u32,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
}

impl Meta {
    fn new(mode: FileMode, uid: u32, gid: u32) -> Self {
        let now = TimeSpec::now();
        let initial_nlink = if mode.is_dir() { 2 } else { 1 };
        Self {
            mode,
            nlink: initial_nlink,
            size: 0,
            uid,
            gid,
            atime: now,
            mtime: now,
            ctime: now,
        }
    }
}

struct DirectoryEntry {
    child: Edge<RamFsInode>,
    /// Monotonic Linux `simple_offset` cookie (`>= 2`), never reused after unlink.
    cookie: u32,
}

type DirectoryMap = FallibleOrderedMap<String, DirectoryEntry>;
type DirectoryBacking = PreparedOrderedMapBacking<String, DirectoryEntry>;

/// Page chunk size for `RamFs` regular-file backing (mirrors Linux `mm/shmem.c`
/// 4 KiB page granularity).
const RAMFS_PAGE_SIZE: usize = mm::PAGE_SIZE;

/// Physical 4 KiB page frame backing a single `RamFs`/`tmpfs`/`memfd` data page
/// on bare-metal kernels (matching Linux `mm/shmem.c`).
///
/// Backing file data with order-0 buddy frames keeps multi-megabyte `tmpfs` and
/// `memfd_create` payloads (e.g., `runc` 13.6 MiB self-clone, compiler outputs)
/// completely off the kernel slab heap while retaining `HeapClass::RamFs` +
/// `HeapOwner` admission on the compact `8 B / 4 KiB` page-index vector and
/// strict global/`TmpfsQuota` byte accounting.
#[cfg(not(any(test, feature = "host_harness")))]
enum RamFsPage {
    Resident {
        frame: mm::PhysFrame,
        cgroup_id: u64,
    },
    Swapped {
        swap_key: u64,
        cgroup_id: u64,
    },
}

#[cfg(not(any(test, feature = "host_harness")))]
enum RamFsPageAllocError {
    CgroupDeleted,
    NoMem,
}

#[cfg(not(any(test, feature = "host_harness")))]
impl RamFsPage {
    fn try_alloc_zeroed_strict(cgroup_id: u64) -> Result<Self, RamFsPageAllocError> {
        match kernel_core::cgroup::try_charge_memory(cgroup_id, RAMFS_PAGE_SIZE as u64) {
            Ok(()) => {}
            Err(kernel_core::cgroup::CgroupError::NotFound) if cgroup_id != 0 => {
                return Err(RamFsPageAllocError::CgroupDeleted);
            }
            Err(_) => return Err(RamFsPageAllocError::NoMem),
        }
        let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) else {
            kernel_core::cgroup::uncharge_memory(cgroup_id, RAMFS_PAGE_SIZE as u64);
            return Err(RamFsPageAllocError::NoMem);
        };
        let Some(virt) = mm::try_phys_to_virt(frame.start_address(), RAMFS_PAGE_SIZE as u64) else {
            mm::buddy_allocator::free_physical_pages(frame, 1);
            kernel_core::cgroup::uncharge_memory(cgroup_id, RAMFS_PAGE_SIZE as u64);
            return Err(RamFsPageAllocError::NoMem);
        };
        // SAFETY: `frame` is an exclusively owned 4 KiB physical page validated
        // through `mm::try_phys_to_virt`.
        unsafe {
            core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, RAMFS_PAGE_SIZE);
        }
        Ok(Self::Resident { frame, cgroup_id })
    }

    fn try_alloc_zeroed(cgroup_id: u64) -> Result<Self, FsError> {
        match Self::try_alloc_zeroed_strict(cgroup_id) {
            Ok(page) => Ok(page),
            Err(RamFsPageAllocError::CgroupDeleted) => {
                // Concurrent cgroup deletion during regular allocation: fall
                // back to the root cgroup rather than failing with spurious ENOMEM.
                Self::try_alloc_zeroed_strict(0).map_err(|_| FsError::NoMem)
            }
            Err(RamFsPageAllocError::NoMem) => Err(FsError::NoMem),
        }
    }

    #[inline]
    fn is_swapped(&self) -> bool {
        matches!(self, Self::Swapped { .. })
    }

    #[inline]
    fn swapped_info(&self) -> Option<(u64, u64)> {
        match *self {
            Self::Swapped {
                swap_key,
                cgroup_id,
            } => Some((swap_key, cgroup_id)),
            Self::Resident { .. } => None,
        }
    }

    #[inline]
    fn resident_info(&self) -> Option<(mm::PhysFrame, u64)> {
        match *self {
            Self::Resident { frame, cgroup_id } => Some((frame, cgroup_id)),
            Self::Swapped { .. } => None,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match *self {
            Self::Resident { frame, .. } => {
                mm::try_phys_to_virt(frame.start_address(), RAMFS_PAGE_SIZE as u64)
                    .expect("RamFsPage direct-map validated on allocation")
                    .as_ptr()
            }
            Self::Swapped { .. } => unreachable!("RamFsPage must be resident before data access"),
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match *self {
            Self::Resident { frame, .. } => {
                mm::try_phys_to_virt(frame.start_address(), RAMFS_PAGE_SIZE as u64)
                    .expect("RamFsPage direct-map validated on allocation")
                    .as_mut_ptr()
            }
            Self::Swapped { .. } => unreachable!("RamFsPage must be resident before data access"),
        }
    }

    #[inline]
    fn as_mut_page_array(&mut self) -> &mut [u8; RAMFS_PAGE_SIZE] {
        // SAFETY: Exclusively owned direct-mapped 4 KiB frame.
        unsafe { &mut *(self.as_mut_ptr() as *mut [u8; RAMFS_PAGE_SIZE]) }
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= RAMFS_PAGE_SIZE);
        // SAFETY: Exclusively owned direct-mapped 4 KiB frame.
        unsafe { core::slice::from_raw_parts(self.as_ptr(), len) }
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= RAMFS_PAGE_SIZE);
        // SAFETY: Exclusively owned direct-mapped 4 KiB frame.
        unsafe { core::slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }
}

#[cfg(not(any(test, feature = "host_harness")))]
impl Drop for RamFsPage {
    fn drop(&mut self) {
        match *self {
            Self::Resident { frame, cgroup_id } => {
                mm::buddy_allocator::free_physical_pages(frame, 1);
                kernel_core::cgroup::uncharge_memory(cgroup_id, RAMFS_PAGE_SIZE as u64);
            }
            Self::Swapped { swap_key, .. } => {
                TOTAL_SWAPPED_RAMFS_PAGES.fetch_sub(1, Ordering::AcqRel);
                kernel_core::swap::free_kernel_swap_slot(swap_key);
            }
        }
    }
}

/// Transient 4 KiB buddy frame used to stage tmpfs swap-out I/O off the kernel
/// stack and off the slab heap. Freed automatically on drop.
#[cfg(not(any(test, feature = "host_harness")))]
struct TempSwapFrame {
    frame: mm::PhysFrame,
}

#[cfg(not(any(test, feature = "host_harness")))]
impl TempSwapFrame {
    fn try_alloc() -> Option<Self> {
        let frame = mm::buddy_allocator::alloc_physical_pages(1)?;
        if mm::try_phys_to_virt(frame.start_address(), RAMFS_PAGE_SIZE as u64).is_none() {
            mm::buddy_allocator::free_physical_pages(frame, 1);
            return None;
        }
        Some(Self { frame })
    }

    #[inline]
    fn as_page_array(&self) -> &[u8; RAMFS_PAGE_SIZE] {
        let ptr = mm::try_phys_to_virt(self.frame.start_address(), RAMFS_PAGE_SIZE as u64)
            .expect("TempSwapFrame direct-map validated")
            .as_ptr::<u8>();
        unsafe { &*(ptr as *const [u8; RAMFS_PAGE_SIZE]) }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        mm::try_phys_to_virt(self.frame.start_address(), RAMFS_PAGE_SIZE as u64)
            .expect("TempSwapFrame direct-map validated")
            .as_mut_ptr()
    }
}

#[cfg(not(any(test, feature = "host_harness")))]
impl Drop for TempSwapFrame {
    fn drop(&mut self) {
        mm::buddy_allocator::free_physical_pages(self.frame, 1);
    }
}

/// Linux `mm/shmem.c`-style sparse 4 KiB page-indexed regular-file storage
/// backed by `FallibleOrderedMap<u64, RamFsPage>` (never panicking on OOM).
/// Holes consume zero physical frames, zero tmpfs quota, and zero cgroup
/// memory until written or explicitly preallocated via `fallocate(2)`.
#[cfg(not(any(test, feature = "host_harness")))]
struct FileState {
    pages: FallibleOrderedMap<u64, RamFsPage>,
    len: u64,
    heap_charge: HeapCharge,
}

#[cfg(not(any(test, feature = "host_harness")))]
impl FileState {
    fn new(heap_charge: HeapCharge) -> Self {
        Self {
            pages: FallibleOrderedMap::new(),
            len: 0,
            heap_charge,
        }
    }

    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    #[inline]
    fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.pages.len().saturating_mul(RAMFS_PAGE_SIZE)
    }

    #[inline]
    fn has_page(&self, page_idx: u64) -> bool {
        self.pages.contains_key(&page_idx)
    }

    #[inline]
    fn page_target_len(page_idx: u64, total_len: u64) -> usize {
        let start = page_idx.saturating_mul(RAMFS_PAGE_SIZE as u64);
        total_len.saturating_sub(start).min(RAMFS_PAGE_SIZE as u64) as usize
    }

    #[inline]
    fn page_slice(&self, page_idx: u64) -> Option<&[u8]> {
        let page = self.pages.get(&page_idx)?;
        if page.is_swapped() {
            return None;
        }
        Some(page.as_slice(Self::page_target_len(page_idx, self.len)))
    }

    #[inline]
    fn first_swapped_in_range(&self, start_page: u64, end_page: u64) -> Option<u64> {
        if start_page >= end_page || self.pages.is_empty() {
            return None;
        }
        for (&idx, page) in self.pages.range(start_page..end_page) {
            if page.is_swapped() {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn is_page_swapped(&self, page_idx: u64) -> bool {
        self.pages.get(&page_idx).is_some_and(RamFsPage::is_swapped)
    }

    fn read_slice(&self, offset: u64, dst: &mut [u8]) {
        let mut done = 0usize;
        while done < dst.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (dst.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            if let Some(page) = self.pages.get(&page_idx) {
                let slice = page.as_slice(RAMFS_PAGE_SIZE);
                dst[done..done + chunk].copy_from_slice(&slice[page_off..page_off + chunk]);
            } else {
                dst[done..done + chunk].fill(0);
            }
            done += chunk;
        }
    }

    fn read_uninit(&self, offset: u64, dst: &mut [core::mem::MaybeUninit<u8>]) {
        let mut done = 0usize;
        while done < dst.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (dst.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            if let Some(page) = self.pages.get(&page_idx) {
                // SAFETY: `done + chunk <= dst.len()` and `page_off + chunk <= RAMFS_PAGE_SIZE`.
                unsafe {
                    fast_copy_bytes_nonoverlapping(
                        dst.as_mut_ptr().cast::<u8>().add(done),
                        page.as_ptr().add(page_off),
                        chunk,
                    );
                }
            } else {
                // SAFETY: `done + chunk <= dst.len()`.
                unsafe {
                    core::ptr::write_bytes(dst.as_mut_ptr().cast::<u8>().add(done), 0, chunk);
                }
            }
            done += chunk;
        }
    }

    fn write_slice(&mut self, offset: u64, src: &[u8]) {
        let mut done = 0usize;
        while done < src.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (src.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            let page = self
                .pages
                .get_mut(&page_idx)
                .expect("write_slice target page must be allocated");
            // SAFETY: `page_off + chunk <= RAMFS_PAGE_SIZE` and `done + chunk <= src.len()`.
            unsafe {
                fast_copy_bytes_nonoverlapping(
                    page.as_mut_ptr().add(page_off),
                    src.as_ptr().add(done),
                    chunk,
                );
            }
            done += chunk;
        }
    }

    fn zero_existing(&mut self, start: u64, end: u64) -> bool {
        if start >= end || self.pages.is_empty() {
            return false;
        }
        let start_pg = start / RAMFS_PAGE_SIZE as u64;
        let end_pg = end.div_ceil(RAMFS_PAGE_SIZE as u64);
        let mut mutated = false;
        for (&pg, page) in self.pages.range_mut(start_pg..end_pg) {
            let pg_start = pg.saturating_mul(RAMFS_PAGE_SIZE as u64);
            let z_from = start.saturating_sub(pg_start) as usize;
            let z_to = end
                .min(pg_start.saturating_add(RAMFS_PAGE_SIZE as u64))
                .saturating_sub(pg_start) as usize;
            if z_from < z_to {
                page.as_mut_slice(RAMFS_PAGE_SIZE)[z_from..z_to].fill(0);
                mutated = true;
            }
        }
        mutated
    }

    /// Ensure every page index in `[start_page, end_page)` has an allocated
    /// backing page, enforcing `runtime_max_file_size()` on allocated bytes,
    /// `TmpfsQuota`/`TOTAL_BYTES_USED`, `HeapOwner` map admission, and cgroup
    /// memory limits transactionally.
    fn ensure_pages_allocated(
        &mut self,
        start_page: u64,
        end_page: u64,
        mount_quota: Option<&TmpfsQuota>,
        charge_cgroup_id: u64,
    ) -> Result<(), FsError> {
        if start_page >= end_page {
            return Ok(());
        }
        let max_pages = runtime_max_file_size() / RAMFS_PAGE_SIZE;
        let span = end_page - start_page;
        if span > (max_pages as u64).saturating_add(self.pages.len() as u64) {
            return Err(FsError::NoSpace);
        }
        let present = self.pages.range(start_page..end_page).count() as u64;
        let missing =
            usize::try_from(span.saturating_sub(present)).map_err(|_| FsError::NoSpace)?;
        if missing == 0 {
            return self.claim_for_write();
        }
        let target_pages = self
            .pages
            .len()
            .checked_add(missing)
            .ok_or(FsError::NoSpace)?;
        if target_pages > max_pages {
            return Err(FsError::NoSpace);
        }
        let added_bytes = missing
            .checked_mul(RAMFS_PAGE_SIZE)
            .ok_or(FsError::NoSpace)?;
        let growth_quota = QuotaGuard::try_new(added_bytes, mount_quota)?;

        let owner = self.heap_charge.growth_owner();
        let transfer = heap_no_space(self.heap_charge.prepare_owner_transfer(owner.clone()))?;

        let need_index_grow = target_pages > self.pages.capacity();
        let reservation = if need_index_grow {
            let target_cap = target_pages
                .max(self.pages.capacity().saturating_mul(2))
                .max(8)
                .min(max_pages);
            let idx_est = heap_no_space(mm::vec_charge_bytes::<(u64, RamFsPage)>(target_cap))?;
            let mut res = heap_no_space(mm::heap_admission::try_reserve_owned(
                HeapClass::RamFs,
                idx_est,
                owner.clone(),
            ))?;
            let prepared =
                FallibleOrderedMap::<u64, RamFsPage>::try_prepare_backing_exact(target_cap)
                    .map_err(|_| FsError::NoMem)?;
            let idx_actual = heap_no_space(mm::vec_charge_bytes::<(u64, RamFsPage)>(
                prepared.capacity(),
            ))?;
            heap_no_space(res.resize(idx_actual))?;
            Some((res, prepared))
        } else {
            None
        };

        let transient_added_charge =
            heap_no_space(mm::vec_charge_bytes::<(u64, RamFsPage)>(missing))?;
        let transient_added_res = heap_no_space(mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            transient_added_charge,
            owner,
        ))?;
        let mut allocated: Vec<(u64, RamFsPage)> = Vec::new();
        allocated
            .try_reserve_exact(missing)
            .map_err(|_| FsError::NoMem)?;
        for pg in start_page..end_page {
            if !self.pages.contains_key(&pg) {
                let page = RamFsPage::try_alloc_zeroed(charge_cgroup_id)?;
                allocated.push((pg, page));
            }
        }

        transfer
            .commit(&mut self.heap_charge)
            .expect("RAMFS stable owner transfer");
        if let Some((res, prepared)) = reservation {
            absorb_prepared(&mut self.heap_charge, res);
            let old_cap = self
                .pages
                .replace_backing(prepared)
                .unwrap_or_else(|_| panic!("pre-sized RamFsPage map backing"));
            if old_cap > 0 {
                let old_idx_charge = mm::vec_charge_bytes::<(u64, RamFsPage)>(old_cap)
                    .expect("valid old index capacity");
                release_deallocated(&mut self.heap_charge, old_idx_charge);
            }
        }
        for (pg, page) in allocated.drain(..) {
            let prev = self
                .pages
                .try_insert(pg, page)
                .expect("pre-reserved RamFsPage map insert");
            debug_assert!(prev.is_none());
        }
        drop(allocated);
        drop(transient_added_res);
        growth_quota.commit();
        Ok(())
    }

    fn compact_map_after_remove(&mut self) {
        if self.pages.is_empty() {
            let old_cap = self.pages.capacity();
            if old_cap > 0 {
                self.pages.release_empty_capacity();
                let old_idx_charge = mm::vec_charge_bytes::<(u64, RamFsPage)>(old_cap)
                    .expect("valid old index capacity");
                release_deallocated(&mut self.heap_charge, old_idx_charge);
            }
            return;
        }
        let cur_len = self.pages.len();
        if self.pages.capacity() <= cur_len.saturating_mul(2) {
            return;
        }
        let owner = self.heap_charge.owner();
        if let Ok(idx_est) = mm::vec_charge_bytes::<(u64, RamFsPage)>(cur_len) {
            if let Ok(mut res) =
                mm::heap_admission::try_reserve_owned(HeapClass::RamFs, idx_est, owner)
            {
                if let Ok(prepared) =
                    FallibleOrderedMap::<u64, RamFsPage>::try_prepare_backing_exact(cur_len)
                {
                    if let Ok(idx_actual) =
                        mm::vec_charge_bytes::<(u64, RamFsPage)>(prepared.capacity())
                    {
                        if res.resize(idx_actual).is_ok() {
                            absorb_prepared(&mut self.heap_charge, res);
                            let old_cap = self
                                .pages
                                .replace_backing(prepared)
                                .unwrap_or_else(|_| panic!("compact RamFsPage map backing"));
                            if old_cap > 0 {
                                let old_idx_charge =
                                    mm::vec_charge_bytes::<(u64, RamFsPage)>(old_cap)
                                        .expect("valid old index capacity");
                                release_deallocated(&mut self.heap_charge, old_idx_charge);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Update logical file length. Growing is O(1) sparse (zero pages allocated);
    /// shrinking frees all pages at or beyond `ceil(new_len / 4096)` and zeroes
    /// any existing partial tail page, returning the count of removed swapped pages.
    fn truncate_len(
        &mut self,
        new_len: u64,
        mount_quota: Option<&TmpfsQuota>,
    ) -> Result<usize, FsError> {
        let old_len = self.len;
        if new_len > old_len {
            self.len = new_len;
            return Ok(0);
        }

        let first_drop_pg = new_len.div_ceil(RAMFS_PAGE_SIZE as u64);
        let mut dropped_swapped = 0usize;
        let removed = self.pages.retain_range(first_drop_pg.., |_, page| {
            if page.is_swapped() {
                dropped_swapped += 1;
            }
            false
        });
        let tail_off = (new_len % RAMFS_PAGE_SIZE as u64) as usize;
        if tail_off != 0 {
            let tail_pg = new_len / RAMFS_PAGE_SIZE as u64;
            if let Some(page) = self.pages.get_mut(&tail_pg) {
                page.as_mut_slice(RAMFS_PAGE_SIZE)[tail_off..].fill(0);
            }
        }
        if removed > 0 {
            let released_bytes = removed.saturating_mul(RAMFS_PAGE_SIZE);
            if let Some(q) = mount_quota {
                q.release_bytes(released_bytes);
            }
            quota_release(released_bytes);
            self.compact_map_after_remove();
        }
        self.len = new_len;
        Ok(dropped_swapped)
    }

    /// Punch a hole in `[start, end)`: free all full aligned pages (including
    /// swapped slots without swapping them in) and zero any existing partial
    /// edge pages. Returns `(mutated, dropped_swapped)`.
    fn punch_hole(
        &mut self,
        start: u64,
        end: u64,
        mount_quota: Option<&TmpfsQuota>,
    ) -> (bool, usize) {
        if start >= end || self.pages.is_empty() {
            return (false, 0);
        }

        let mut mutated = false;
        let mut dropped_swapped = 0usize;

        let start_pg = start / RAMFS_PAGE_SIZE as u64;
        let start_off = (start % RAMFS_PAGE_SIZE as u64) as usize;
        if start_off != 0 {
            let head_end = end
                .min(
                    start_pg
                        .saturating_add(1)
                        .saturating_mul(RAMFS_PAGE_SIZE as u64),
                )
                .saturating_sub(start_pg.saturating_mul(RAMFS_PAGE_SIZE as u64))
                as usize;
            if let Some(page) = self.pages.get_mut(&start_pg) {
                page.as_mut_slice(RAMFS_PAGE_SIZE)[start_off..head_end].fill(0);
                mutated = true;
            }
        }

        let full_start_pg = start.div_ceil(RAMFS_PAGE_SIZE as u64);
        let full_end_pg = end / RAMFS_PAGE_SIZE as u64;
        if full_start_pg < full_end_pg {
            let removed = self
                .pages
                .retain_range(full_start_pg..full_end_pg, |_, page| {
                    if page.is_swapped() {
                        dropped_swapped += 1;
                    }
                    false
                });
            if removed > 0 {
                let released_bytes = removed.saturating_mul(RAMFS_PAGE_SIZE);
                if let Some(q) = mount_quota {
                    q.release_bytes(released_bytes);
                }
                quota_release(released_bytes);
                self.compact_map_after_remove();
                mutated = true;
            }
        }

        let end_off = (end % RAMFS_PAGE_SIZE as u64) as usize;
        let end_pg = end / RAMFS_PAGE_SIZE as u64;
        if end_off != 0 && (start_off == 0 || end_pg != start_pg) {
            if let Some(page) = self.pages.get_mut(&end_pg) {
                page.as_mut_slice(RAMFS_PAGE_SIZE)[..end_off].fill(0);
                mutated = true;
            }
        }

        (mutated, dropped_swapped)
    }

    fn seek_data(&self, offset: u64) -> Result<u64, FsError> {
        if offset >= self.len {
            return Err(FsError::NoDevice);
        }
        let pg = offset / RAMFS_PAGE_SIZE as u64;
        let Some((&first_pg, _)) = self.pages.range(pg..).next() else {
            return Err(FsError::NoDevice);
        };
        if first_pg == pg {
            return Ok(offset);
        }
        let data_off = first_pg.saturating_mul(RAMFS_PAGE_SIZE as u64);
        if data_off < self.len {
            Ok(data_off)
        } else {
            Err(FsError::NoDevice)
        }
    }

    fn seek_hole(&self, offset: u64) -> Result<u64, FsError> {
        if offset >= self.len {
            return Err(FsError::NoDevice);
        }
        let mut expected_pg = offset / RAMFS_PAGE_SIZE as u64;
        if !self.pages.contains_key(&expected_pg) {
            return Ok(offset);
        }
        for (&pg, _) in self.pages.range(expected_pg..) {
            if pg != expected_pg {
                break;
            }
            expected_pg = expected_pg.saturating_add(1);
            if expected_pg.saturating_mul(RAMFS_PAGE_SIZE as u64) >= self.len {
                return Ok(self.len);
            }
        }
        Ok(expected_pg
            .saturating_mul(RAMFS_PAGE_SIZE as u64)
            .min(self.len))
    }

    #[inline(always)]
    fn claim_for_write(&mut self) -> Result<(), FsError> {
        let cur = mm::heap_admission::current_owner_key();
        if cur == 0 || cur == self.heap_charge.owner_key() {
            return Ok(());
        }
        let transfer = heap_no_space(
            self.heap_charge
                .prepare_owner_transfer(self.heap_charge.growth_owner()),
        )?;
        transfer
            .commit(&mut self.heap_charge)
            .expect("RAMFS stable owner transfer");
        Ok(())
    }
}

impl FileState {
    /// Count even a large fallocate prefix without walking it on every relock.
    fn allocated_pages_in_range(&self, start_page: u64, end_page: u64) -> u64 {
        if start_page >= end_page {
            return 0;
        }
        let pages = self.pages.as_slice();
        let lo = pages.partition_point(|(pg, _)| *pg < start_page);
        let hi = pages.partition_point(|(pg, _)| *pg < end_page);
        (hi - lo) as u64
    }
}

/// Hosted-test sparse 4 KiB page-indexed regular-file storage (no physical
/// buddy allocator in `host_harness`/`test` builds; retains full `HeapOwner`
/// data charging for `ramfs_owner_tests.rs`).
#[cfg(any(test, feature = "host_harness"))]
struct FileState {
    pages: FallibleOrderedMap<u64, Vec<u8>>,
    len: u64,
    heap_charge: HeapCharge,
}

#[cfg(any(test, feature = "host_harness"))]
impl FileState {
    fn new(heap_charge: HeapCharge) -> Self {
        Self {
            pages: FallibleOrderedMap::new(),
            len: 0,
            heap_charge,
        }
    }

    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    #[inline]
    fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.pages.len().saturating_mul(RAMFS_PAGE_SIZE)
    }

    #[inline]
    fn has_page(&self, page_idx: u64) -> bool {
        self.pages.contains_key(&page_idx)
    }

    #[inline]
    #[allow(dead_code)]
    fn page_slice(&self, page_idx: u64) -> Option<&[u8]> {
        let page = self.pages.get(&page_idx)?;
        let start = page_idx.saturating_mul(RAMFS_PAGE_SIZE as u64);
        let valid = self.len.saturating_sub(start).min(RAMFS_PAGE_SIZE as u64) as usize;
        Some(&page[..valid.min(page.len())])
    }

    #[inline]
    fn first_swapped_in_range(&self, _start_page: u64, _end_page: u64) -> Option<u64> {
        None
    }

    #[inline]
    fn is_page_swapped(&self, _page_idx: u64) -> bool {
        false
    }

    fn read_slice(&self, offset: u64, dst: &mut [u8]) {
        let mut done = 0usize;
        while done < dst.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (dst.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            if let Some(page) = self.pages.get(&page_idx) {
                dst[done..done + chunk].copy_from_slice(&page[page_off..page_off + chunk]);
            } else {
                dst[done..done + chunk].fill(0);
            }
            done += chunk;
        }
    }

    fn read_uninit(&self, offset: u64, dst: &mut [core::mem::MaybeUninit<u8>]) {
        let mut done = 0usize;
        while done < dst.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (dst.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            if let Some(page) = self.pages.get(&page_idx) {
                // SAFETY: `done + chunk <= dst.len()` and `page_off + chunk <= page.len()`.
                unsafe {
                    fast_copy_bytes_nonoverlapping(
                        dst.as_mut_ptr().cast::<u8>().add(done),
                        page.as_ptr().add(page_off),
                        chunk,
                    );
                }
            } else {
                // SAFETY: `done + chunk <= dst.len()`.
                unsafe {
                    core::ptr::write_bytes(dst.as_mut_ptr().cast::<u8>().add(done), 0, chunk);
                }
            }
            done += chunk;
        }
    }

    fn write_slice(&mut self, offset: u64, src: &[u8]) {
        let mut done = 0usize;
        while done < src.len() {
            let cursor = offset + done as u64;
            let page_idx = cursor / RAMFS_PAGE_SIZE as u64;
            let page_off = (cursor % RAMFS_PAGE_SIZE as u64) as usize;
            let chunk = (src.len() - done).min(RAMFS_PAGE_SIZE - page_off);
            let page = self
                .pages
                .get_mut(&page_idx)
                .expect("write_slice target page must be allocated");
            // SAFETY: `page_off + chunk <= page.len()` and `done + chunk <= src.len()`.
            unsafe {
                fast_copy_bytes_nonoverlapping(
                    page.as_mut_ptr().add(page_off),
                    src.as_ptr().add(done),
                    chunk,
                );
            }
            done += chunk;
        }
    }

    fn zero_existing(&mut self, start: u64, end: u64) -> bool {
        if start >= end || self.pages.is_empty() {
            return false;
        }
        let start_pg = start / RAMFS_PAGE_SIZE as u64;
        let end_pg = end.div_ceil(RAMFS_PAGE_SIZE as u64);
        let mut mutated = false;
        for (&pg, page) in self.pages.range_mut(start_pg..end_pg) {
            let pg_start = pg.saturating_mul(RAMFS_PAGE_SIZE as u64);
            let z_from = start.saturating_sub(pg_start) as usize;
            let z_to = end
                .min(pg_start.saturating_add(RAMFS_PAGE_SIZE as u64))
                .saturating_sub(pg_start) as usize;
            if z_from < z_to {
                page[z_from..z_to].fill(0);
                mutated = true;
            }
        }
        mutated
    }

    /// Allocate any missing 4 KiB pages in `[start_page, end_page)` with full
    /// transactional `HeapOwner` + `TmpfsQuota` rollback on OOM / `NoSpace`.
    fn ensure_pages_allocated(
        &mut self,
        start_page: u64,
        end_page: u64,
        mount_quota: Option<&TmpfsQuota>,
        charge_cgroup_id: u64,
    ) -> Result<(), FsError> {
        let _ = charge_cgroup_id;
        if start_page >= end_page {
            return Ok(());
        }
        let max_pages = runtime_max_file_size() / RAMFS_PAGE_SIZE;
        let span = end_page - start_page;
        if span > (max_pages as u64).saturating_add(self.pages.len() as u64) {
            return Err(FsError::NoSpace);
        }
        let present = self.pages.range(start_page..end_page).count() as u64;
        let missing =
            usize::try_from(span.saturating_sub(present)).map_err(|_| FsError::NoSpace)?;
        if missing == 0 {
            return self.claim_for_write();
        }
        let target_pages = self
            .pages
            .len()
            .checked_add(missing)
            .ok_or(FsError::NoSpace)?;
        if target_pages > max_pages {
            return Err(FsError::NoSpace);
        }
        let added_bytes = missing
            .checked_mul(RAMFS_PAGE_SIZE)
            .ok_or(FsError::NoSpace)?;
        let growth_quota = QuotaGuard::try_new(added_bytes, mount_quota)?;

        let owner = self.heap_charge.growth_owner();
        let transfer = heap_no_space(self.heap_charge.prepare_owner_transfer(owner.clone()))?;

        let need_index_grow = target_pages > self.pages.capacity();
        let target_cap = if need_index_grow {
            target_pages
                .max(self.pages.capacity().saturating_mul(2))
                .max(8)
                .min(max_pages)
        } else {
            0
        };

        let mut est_charge = 0usize;
        if need_index_grow {
            let idx_est = heap_no_space(mm::vec_charge_bytes::<(u64, Vec<u8>)>(target_cap))?;
            est_charge = est_charge.checked_add(idx_est).ok_or(FsError::NoSpace)?;
        }
        let per_page_est = string_buffer_charge(RAMFS_PAGE_SIZE)?;
        let pages_est = per_page_est.checked_mul(missing).ok_or(FsError::NoSpace)?;
        est_charge = est_charge.checked_add(pages_est).ok_or(FsError::NoSpace)?;

        let transient_added_charge =
            heap_no_space(mm::vec_charge_bytes::<(u64, Vec<u8>)>(missing))?;
        let mut reservation = heap_no_space(mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            est_charge,
            owner.clone(),
        ))?;
        let transient_added_res = heap_no_space(mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            transient_added_charge,
            owner,
        ))?;

        let prepared_backing = if need_index_grow {
            Some(
                FallibleOrderedMap::<u64, Vec<u8>>::try_prepare_backing_exact(target_cap)
                    .map_err(|_| FsError::NoMem)?,
            )
        } else {
            None
        };

        let mut added_pages: Vec<(u64, Vec<u8>)> = Vec::new();
        added_pages
            .try_reserve_exact(missing)
            .map_err(|_| FsError::NoMem)?;
        for pg in start_page..end_page {
            if !self.pages.contains_key(&pg) {
                let mut buf = Vec::new();
                buf.try_reserve_exact(RAMFS_PAGE_SIZE)
                    .map_err(|_| FsError::NoMem)?;
                buf.resize(RAMFS_PAGE_SIZE, 0);
                added_pages.push((pg, buf));
            }
        }

        let mut actual_charge = 0usize;
        if let Some(ref prepared) = prepared_backing {
            let idx_actual =
                heap_no_space(mm::vec_charge_bytes::<(u64, Vec<u8>)>(prepared.capacity()))?;
            actual_charge = actual_charge
                .checked_add(idx_actual)
                .ok_or(FsError::NoSpace)?;
        }
        for (_, buf) in &added_pages {
            let p_actual = string_buffer_charge(buf.capacity())?;
            actual_charge = actual_charge
                .checked_add(p_actual)
                .ok_or(FsError::NoSpace)?;
        }
        heap_no_space(reservation.resize(actual_charge))?;

        transfer
            .commit(&mut self.heap_charge)
            .expect("RAMFS stable owner transfer");
        absorb_prepared(&mut self.heap_charge, reservation);

        if let Some(prepared) = prepared_backing {
            let old_cap = self
                .pages
                .replace_backing(prepared)
                .unwrap_or_else(|_| panic!("pre-sized hosted page map backing"));
            if old_cap > 0 {
                let old_idx_charge = mm::vec_charge_bytes::<(u64, Vec<u8>)>(old_cap)
                    .expect("valid old index capacity");
                release_deallocated(&mut self.heap_charge, old_idx_charge);
            }
        }
        for (pg, buf) in added_pages.drain(..) {
            let prev = self
                .pages
                .try_insert(pg, buf)
                .expect("pre-reserved hosted page map insert");
            debug_assert!(prev.is_none());
        }
        drop(added_pages);
        drop(transient_added_res);
        growth_quota.commit();
        Ok(())
    }

    fn compact_map_after_remove(&mut self) {
        if self.pages.is_empty() {
            let old_cap = self.pages.capacity();
            if old_cap > 0 {
                self.pages.release_empty_capacity();
                let old_idx_charge = mm::vec_charge_bytes::<(u64, Vec<u8>)>(old_cap)
                    .expect("valid old index capacity");
                release_deallocated(&mut self.heap_charge, old_idx_charge);
            }
            return;
        }
        let cur_len = self.pages.len();
        if self.pages.capacity() <= cur_len.saturating_mul(2) {
            return;
        }
        let owner = self.heap_charge.owner();
        if let Ok(idx_est) = mm::vec_charge_bytes::<(u64, Vec<u8>)>(cur_len) {
            if let Ok(mut res) =
                mm::heap_admission::try_reserve_owned(HeapClass::RamFs, idx_est, owner)
            {
                if let Ok(prepared) =
                    FallibleOrderedMap::<u64, Vec<u8>>::try_prepare_backing_exact(cur_len)
                {
                    if let Ok(idx_actual) =
                        mm::vec_charge_bytes::<(u64, Vec<u8>)>(prepared.capacity())
                    {
                        if res.resize(idx_actual).is_ok() {
                            absorb_prepared(&mut self.heap_charge, res);
                            let old_cap = self
                                .pages
                                .replace_backing(prepared)
                                .unwrap_or_else(|_| panic!("compact hosted page map backing"));
                            if old_cap > 0 {
                                let old_idx_charge =
                                    mm::vec_charge_bytes::<(u64, Vec<u8>)>(old_cap)
                                        .expect("valid old index capacity");
                                release_deallocated(&mut self.heap_charge, old_idx_charge);
                            }
                        }
                    }
                }
            }
        }
    }

    fn truncate_len(
        &mut self,
        new_len: u64,
        mount_quota: Option<&TmpfsQuota>,
    ) -> Result<usize, FsError> {
        let old_len = self.len;
        if new_len > old_len {
            self.len = new_len;
            return Ok(0);
        }

        let first_drop_pg = new_len.div_ceil(RAMFS_PAGE_SIZE as u64);
        let mut released_heap = 0usize;
        let removed = self.pages.retain_range(first_drop_pg.., |_, buf| {
            released_heap += string_buffer_charge(buf.capacity()).expect("valid page capacity");
            false
        });
        let tail_off = (new_len % RAMFS_PAGE_SIZE as u64) as usize;
        if tail_off != 0 {
            let tail_pg = new_len / RAMFS_PAGE_SIZE as u64;
            if let Some(page) = self.pages.get_mut(&tail_pg) {
                page[tail_off..].fill(0);
            }
        }
        if released_heap > 0 {
            release_deallocated(&mut self.heap_charge, released_heap);
        }
        if removed > 0 {
            let released_bytes = removed.saturating_mul(RAMFS_PAGE_SIZE);
            if let Some(q) = mount_quota {
                q.release_bytes(released_bytes);
            }
            quota_release(released_bytes);
            self.compact_map_after_remove();
        }
        self.len = new_len;
        Ok(0)
    }

    fn punch_hole(
        &mut self,
        start: u64,
        end: u64,
        mount_quota: Option<&TmpfsQuota>,
    ) -> (bool, usize) {
        if start >= end || self.pages.is_empty() {
            return (false, 0);
        }

        let mut mutated = false;
        let start_pg = start / RAMFS_PAGE_SIZE as u64;
        let start_off = (start % RAMFS_PAGE_SIZE as u64) as usize;
        if start_off != 0 {
            let head_end = end
                .min(
                    start_pg
                        .saturating_add(1)
                        .saturating_mul(RAMFS_PAGE_SIZE as u64),
                )
                .saturating_sub(start_pg.saturating_mul(RAMFS_PAGE_SIZE as u64))
                as usize;
            if let Some(page) = self.pages.get_mut(&start_pg) {
                page[start_off..head_end].fill(0);
                mutated = true;
            }
        }

        let full_start_pg = start.div_ceil(RAMFS_PAGE_SIZE as u64);
        let full_end_pg = end / RAMFS_PAGE_SIZE as u64;
        if full_start_pg < full_end_pg {
            let mut released_heap = 0usize;
            let removed = self
                .pages
                .retain_range(full_start_pg..full_end_pg, |_, buf| {
                    released_heap +=
                        string_buffer_charge(buf.capacity()).expect("valid page capacity");
                    false
                });
            if released_heap > 0 {
                release_deallocated(&mut self.heap_charge, released_heap);
            }
            if removed > 0 {
                let released_bytes = removed.saturating_mul(RAMFS_PAGE_SIZE);
                if let Some(q) = mount_quota {
                    q.release_bytes(released_bytes);
                }
                quota_release(released_bytes);
                self.compact_map_after_remove();
                mutated = true;
            }
        }

        let end_off = (end % RAMFS_PAGE_SIZE as u64) as usize;
        let end_pg = end / RAMFS_PAGE_SIZE as u64;
        if end_off != 0 && (start_off == 0 || end_pg != start_pg) {
            if let Some(page) = self.pages.get_mut(&end_pg) {
                page[..end_off].fill(0);
                mutated = true;
            }
        }

        (mutated, 0)
    }

    fn seek_data(&self, offset: u64) -> Result<u64, FsError> {
        if offset >= self.len {
            return Err(FsError::NoDevice);
        }
        let pg = offset / RAMFS_PAGE_SIZE as u64;
        let Some((&first_pg, _)) = self.pages.range(pg..).next() else {
            return Err(FsError::NoDevice);
        };
        if first_pg == pg {
            return Ok(offset);
        }
        let data_off = first_pg.saturating_mul(RAMFS_PAGE_SIZE as u64);
        if data_off < self.len {
            Ok(data_off)
        } else {
            Err(FsError::NoDevice)
        }
    }

    fn seek_hole(&self, offset: u64) -> Result<u64, FsError> {
        if offset >= self.len {
            return Err(FsError::NoDevice);
        }
        let mut expected_pg = offset / RAMFS_PAGE_SIZE as u64;
        if !self.pages.contains_key(&expected_pg) {
            return Ok(offset);
        }
        for (&pg, _) in self.pages.range(expected_pg..) {
            if pg != expected_pg {
                break;
            }
            expected_pg = expected_pg.saturating_add(1);
            if expected_pg.saturating_mul(RAMFS_PAGE_SIZE as u64) >= self.len {
                return Ok(self.len);
            }
        }
        Ok(expected_pg
            .saturating_mul(RAMFS_PAGE_SIZE as u64)
            .min(self.len))
    }

    /// In-place writes must adopt existing boot capacity as well. All fallible
    /// preparation is complete before the caller changes any file bytes.
    #[inline(always)]
    fn claim_for_write(&mut self) -> Result<(), FsError> {
        let cur = mm::heap_admission::current_owner_key();
        if cur == 0 || cur == self.heap_charge.owner_key() {
            return Ok(());
        }
        let transfer = heap_no_space(
            self.heap_charge
                .prepare_owner_transfer(self.heap_charge.growth_owner()),
        )?;
        transfer
            .commit(&mut self.heap_charge)
            .expect("RAMFS stable owner transfer");
        Ok(())
    }
}

/// Directory storage and its aggregate lifetime charge: map backing plus every
/// retained String-key buffer. The inode/control-block charge is held separately
/// by `allocation_owner` so Weak parent links preserve its exact lifetime.
struct DirectoryState {
    entries: DirectoryMap,
    /// Persistent cookie-ordered index `(cookie, entries_slice_idx)`, kept
    /// strictly ascending by monotonic `cookie` and sized/charged in lockstep
    /// with `entries` via `PreparedDirectoryCapacity`. Boxed (`Option<Box<_>>` =
    /// 8 bytes) so `DirectoryState` stays within `size_of::<FileState>()` and
    /// empty directories allocate zero bytes.
    cookie_order: Option<Box<Vec<(u32, u32)>>>,
    heap_charge: HeapCharge,
}

impl DirectoryState {
    #[inline]
    fn cookie_order_capacity(&self) -> usize {
        self.cookie_order.as_ref().map_or(0, |v| v.capacity())
    }

    #[inline]
    fn inserts_at_end(&self, new_name: &str) -> bool {
        self.entries
            .as_slice()
            .last()
            .is_none_or(|(last_k, _)| new_name > last_k.as_str())
    }

    #[inline]
    fn inserts_at_end_excluding(&self, new_name: &str, excluded_name: &str) -> bool {
        let slice = self.entries.as_slice();
        let last = match slice.last() {
            Some((k, _)) if k.as_str() == excluded_name => {
                if slice.len() >= 2 {
                    Some(&slice[slice.len() - 2])
                } else {
                    None
                }
            }
            other => other,
        };
        last.is_none_or(|(last_k, _)| new_name > last_k.as_str())
    }
}

const _: () = assert!(core::mem::size_of::<DirectoryState>() <= core::mem::size_of::<FileState>());

/// Symlink target storage and the lifetime charge covering the inode Arc plus
/// the target String's actual allocator capacity.
struct SymlinkState {
    target: String,
    _heap_charge: HeapCharge,
}

/// Bounded FIFO (named pipe) ring buffer capacity (1x baseline = 4 KiB;
/// RAM-scaled guests use Linux's 64 KiB pipe/FIFO default).
pub(crate) const PIPE_BUF: usize = 4096;
const FIFO_CAPACITY: usize = PIPE_BUF;
const FIFO_CAPACITY_SCALED: usize = 65_536;

#[inline]
fn runtime_fifo_capacity() -> usize {
    if mm::heap_admission::admission_scale() >= 2 {
        FIFO_CAPACITY_SCALED
    } else {
        FIFO_CAPACITY
    }
}

struct FifoBuffer {
    buf: Vec<u8>,
    read_pos: usize,
    write_pos: usize,
    len: usize,
    readers: usize,
    writers: usize,
    // An open can satisfy a blocked peer even if it closes before the peer runs.
    reader_opens: u64,
    writer_opens: u64,
    // The reserved prefix stays in the ring until copyout succeeds.
    read_pending: bool,
}

/// Shared FIFO channel owned by a `NodeKind::Fifo` inode and all open
/// `FifoEnd` handles referencing it.
pub(crate) struct FifoChannel {
    key_id: u64,
    inner: spin::Mutex<FifoBuffer>,
    wait: WaitQueue,
    /// Lifetime charge for the ring buffer + `FifoChannel` Arc.
    _heap_charge: HeapCharge,
}

static NEXT_FIFO_WAIT_KEY_ID: AtomicU64 = AtomicU64::new(1);

impl FifoChannel {
    fn try_new() -> Result<Arc<Self>, FsError> {
        let key_id = NEXT_FIFO_WAIT_KEY_ID
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            .map_err(|_| FsError::NoSpace)?;
        let cap = runtime_fifo_capacity();
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let est_buf = string_buffer_charge(cap)?;
        let mut reservation = heap_no_space(try_reserve_heap(
            HeapClass::RamFs,
            checked_charge_add(arc_bytes, est_buf)?,
        ))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(cap).map_err(|_| FsError::NoSpace)?;
        buf.resize(cap, 0);
        let actual_buf = string_buffer_charge(buf.capacity())?;
        heap_no_space(reservation.resize(checked_charge_add(arc_bytes, actual_buf)?))?;
        let charge = heap_no_space(reservation.commit())?;
        Arc::try_new(Self {
            key_id,
            inner: spin::Mutex::new(FifoBuffer {
                buf,
                read_pos: 0,
                write_pos: 0,
                len: 0,
                readers: 0,
                writers: 0,
                reader_opens: 0,
                writer_opens: 0,
                read_pending: false,
            }),
            wait: WaitQueue::new_const(),
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoSpace)
    }

    #[inline]
    fn notify_wait_key(&self) {
        // Call only after dropping inner. Wakes and poll probes may take other locks.
        self.wait.wake_all();
        kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::Fifo(self.key_id));
    }

    fn wait_since(&self, epoch: u64) -> Result<(), FsError> {
        if fifo_should_interrupt() {
            return Err(FsError::Interrupted);
        }
        match self.wait.wait_since(epoch, None) {
            WaitOutcome::Woken => Ok(()),
            WaitOutcome::Interrupted => Err(FsError::Interrupted),
            // No scheduler hooks or process context to park this caller.
            WaitOutcome::TimedOut | WaitOutcome::NoProcess | WaitOutcome::Closed => {
                Err(FsError::Again)
            }
        }
    }

    fn poll_status_read_inner(&self) -> kernel_core::poll::PollStatus {
        let g = self.inner.lock();
        kernel_core::poll::PollStatus {
            readable: g.len > 0 && !g.read_pending,
            writable: false,
            hup: g.writers == 0,
            err: false,
            rdhup: false,
        }
    }

    fn poll_status_write_inner(&self) -> kernel_core::poll::PollStatus {
        let g = self.inner.lock();
        let cap = g.buf.len();
        kernel_core::poll::PollStatus {
            readable: false,
            writable: g.readers > 0 && g.len < cap,
            hup: false,
            err: g.readers == 0,
            rdhup: false,
        }
    }

    fn poll_status_rdwr_inner(&self) -> kernel_core::poll::PollStatus {
        let g = self.inner.lock();
        let cap = g.buf.len();
        kernel_core::poll::PollStatus {
            readable: g.len > 0 && !g.read_pending,
            writable: g.readers > 0 && g.len < cap,
            hup: g.writers == 0,
            err: g.readers == 0,
            rdhup: false,
        }
    }
}

/// Open endpoint guard for a named FIFO. Cloning increments active
/// reader/writer counts; dropping decrements them.
pub(crate) struct FifoEnd {
    channel: Arc<FifoChannel>,
    is_reader: bool,
    is_writer: bool,
}

impl Clone for FifoEnd {
    fn clone(&self) -> Self {
        {
            let mut g = self.channel.inner.lock();
            if self.is_reader {
                g.readers = g.readers.saturating_add(1);
            }
            if self.is_writer {
                g.writers = g.writers.saturating_add(1);
            }
        }
        Self {
            channel: Arc::clone(&self.channel),
            is_reader: self.is_reader,
            is_writer: self.is_writer,
        }
    }
}

impl Drop for FifoEnd {
    fn drop(&mut self) {
        let (no_readers, no_writers) = {
            let mut g = self.channel.inner.lock();
            if self.is_reader {
                g.readers = g.readers.saturating_sub(1);
            }
            if self.is_writer {
                g.writers = g.writers.saturating_sub(1);
            }
            (
                self.is_reader && g.readers == 0,
                self.is_writer && g.writers == 0,
            )
        };
        self.channel.notify_wait_key();
        let wk = kernel_core::wait_key::WaitKey::Fifo(self.channel.key_id);
        if no_readers {
            kernel_core::epoll::detach_watches_for_wait_key_end(wk, false);
        }
        if no_writers {
            kernel_core::epoll::detach_watches_for_wait_key_end(wk, true);
        }
    }
}

#[inline]
fn fifo_should_interrupt() -> bool {
    if let Some(pid) = kernel_core::current_pid() {
        kernel_core::syscall::should_interrupt_blocking_wait(pid)
    } else {
        false
    }
}

impl FifoEnd {
    fn open(channel: Arc<FifoChannel>, flags: OpenFlags) -> Result<Self, FsError> {
        let (end, peer_epoch) = Self::register_open(channel, flags)?;
        if let Some(epoch) = peer_epoch {
            end.wait_for_peer(epoch)?;
        }
        Ok(end)
    }

    fn register_open(
        channel: Arc<FifoChannel>,
        flags: OpenFlags,
    ) -> Result<(Self, Option<u64>), FsError> {
        let is_reader = flags.is_readable();
        let is_writer = flags.is_writable();
        let mut g = channel.inner.lock();
        if !is_reader && is_writer && flags.is_nonblock() && g.readers == 0 {
            return Err(FsError::NoDevice);
        }
        // #466 vfs-otherfs-7: snapshot the missing peer's open generation
        // under the same lock that publishes our endpoint. O_RDWR never waits.
        let peer_epoch = if flags.is_nonblock() || is_reader == is_writer {
            None
        } else if is_reader && g.writers == 0 {
            Some(g.writer_opens)
        } else if is_writer && g.readers == 0 {
            Some(g.reader_opens)
        } else {
            None
        };
        if is_reader {
            g.readers += 1;
            g.reader_opens = g.reader_opens.wrapping_add(1);
        }
        if is_writer {
            g.writers += 1;
            g.writer_opens = g.writer_opens.wrapping_add(1);
        }
        drop(g);
        channel.notify_wait_key();
        Ok((
            Self {
                channel,
                is_reader,
                is_writer,
            },
            peer_epoch,
        ))
    }

    fn wait_for_peer(&self, initial: u64) -> Result<(), FsError> {
        loop {
            let epoch = self.channel.wait.wake_epoch();
            let g = self.channel.inner.lock();
            let current = if self.is_reader {
                g.writer_opens
            } else {
                g.reader_opens
            };
            if current != initial {
                return Ok(());
            }
            drop(g);
            self.channel.wait_since(epoch)?;
        }
    }

    pub(crate) fn read_with_commit(
        &self,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        if !self.is_reader {
            return Err(FsError::BadFd);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let epoch = self.channel.wait.wake_epoch();
            let mut g = self.channel.inner.lock();
            if g.len > 0 && !g.read_pending {
                let cap = g.buf.len();
                let n = buf.len().min(g.len);
                let first = n.min(cap - g.read_pos);
                buf[..first].copy_from_slice(&g.buf[g.read_pos..g.read_pos + first]);
                if n > first {
                    buf[first..n].copy_from_slice(&g.buf[..n - first]);
                }
                // Serialize readers without holding a spinlock across copyout.
                // Writers may append but cannot reuse the occupied prefix.
                g.read_pending = true;
                drop(g);
                let result = commit(&buf[..n]);
                let mut g = self.channel.inner.lock();
                if result.is_ok() {
                    g.read_pos = (g.read_pos + n) % cap;
                    g.len -= n;
                }
                g.read_pending = false;
                drop(g);
                self.channel.notify_wait_key();
                return result.map(|()| n);
            }
            if g.len == 0 && g.writers == 0 {
                return Ok(0); // EOF
            }
            drop(g);
            if nonblock {
                return Err(FsError::Again);
            }
            self.channel.wait_since(epoch)?;
        }
    }

    pub(crate) fn write(&self, data: &[u8], nonblock: bool) -> Result<usize, FsError> {
        self.write_with_atomicity(data, nonblock, true)
    }

    pub(crate) fn write_with_atomicity(
        &self,
        data: &[u8],
        nonblock: bool,
        atomic_small: bool,
    ) -> Result<usize, FsError> {
        if !self.is_writer {
            return Err(FsError::BadFd);
        }
        loop {
            let epoch = self.channel.wait.wake_epoch();
            let mut g = self.channel.inner.lock();
            if g.readers == 0 {
                drop(g);
                if let Some(pid) = kernel_core::current_pid() {
                    let _ = kernel_core::signal::send_signal_kernel_thread(
                        pid,
                        kernel_core::signal::Signal::SIGPIPE,
                    );
                }
                return Err(FsError::Pipe);
            }
            if data.is_empty() {
                return Ok(0);
            }
            let cap = g.buf.len();
            let space = cap.saturating_sub(g.len);
            // Small records must fit in full, including across the wrap point.
            // Large vectored writes (total > PIPE_BUF) pass `atomic_small = false`
            // so individual chunks preserve partial-progress semantics.
            if space >= data.len() || ((!atomic_small || data.len() > PIPE_BUF) && space > 0) {
                let n = data.len().min(space);
                let write_pos = g.write_pos;
                let first = n.min(cap - write_pos);
                g.buf[write_pos..write_pos + first].copy_from_slice(&data[..first]);
                if n > first {
                    g.buf[..n - first].copy_from_slice(&data[first..n]);
                }
                g.write_pos = (write_pos + n) % cap;
                g.len += n;
                drop(g);
                self.channel.notify_wait_key();
                return Ok(n);
            }
            drop(g);
            if nonblock {
                return Err(FsError::Again);
            }
            self.channel.wait_since(epoch)?;
        }
    }

    pub(crate) fn poll_arm(&self) -> kernel_core::poll::PollArm {
        unsafe fn probe_read(ptr: *const ()) -> kernel_core::poll::PollStatus {
            let ch = unsafe { &*(ptr as *const FifoChannel) };
            ch.poll_status_read_inner()
        }
        unsafe fn probe_write(ptr: *const ()) -> kernel_core::poll::PollStatus {
            let ch = unsafe { &*(ptr as *const FifoChannel) };
            ch.poll_status_write_inner()
        }
        unsafe fn probe_rdwr(ptr: *const ()) -> kernel_core::poll::PollStatus {
            let ch = unsafe { &*(ptr as *const FifoChannel) };
            ch.poll_status_rdwr_inner()
        }
        unsafe fn clone_ch(ptr: *const ()) -> *const () {
            let borrowed =
                core::mem::ManuallyDrop::new(unsafe { Arc::from_raw(ptr as *const FifoChannel) });
            Arc::into_raw(Arc::clone(&borrowed)) as *const ()
        }
        unsafe fn drop_ch(ptr: *const ()) {
            unsafe {
                drop(Arc::from_raw(ptr as *const FifoChannel));
            }
        }
        let raw = Arc::into_raw(Arc::clone(&self.channel)) as *const ();
        let (read_fn, write_end): (unsafe fn(*const ()) -> kernel_core::poll::PollStatus, bool) =
            if self.is_reader && self.is_writer {
                (probe_rdwr, false)
            } else if self.is_writer {
                (probe_read, true)
            } else {
                (probe_read, false)
            };
        let probe = unsafe {
            kernel_core::poll::OwnedPollProbe::from_raw_owned(
                raw,
                read_fn,
                probe_write,
                clone_ch,
                drop_ch,
            )
        };
        kernel_core::poll::PollArm::Dyn {
            probe,
            write_end,
            wait_key: Some(kernel_core::wait_key::WaitKey::Fifo(self.channel.key_id)),
        }
    }
}

/// Node kind: file, directory, symlink, or FIFO (named pipe).
enum NodeKind {
    File {
        state: RwLock<FileState>,
    },
    Dir {
        // Keep these beside directory state so registry indices do not enlarge
        // every inode. `next_cookie` (4B) fits in the alignment padding after
        // `detached` (1B), so `size_of::<NodeKind>()` and `size_of::<RamFsInode>()`
        // do not grow.
        detached: AtomicBool,
        next_cookie: AtomicU32,
        state: RwLock<DirectoryState>,
    },
    Symlink {
        state: RwLock<SymlinkState>,
    },
    Fifo {
        channel: Arc<FifoChannel>,
        _heap_charge: HeapCharge,
    },
    /// Unix domain socket filesystem anchor (`S_IFSOCK`).
    Socket {
        _heap_charge: HeapCharge,
    },
    /// Character device node (`S_IFCHR`), used e.g. for OverlayFS `0:0` whiteouts.
    CharDevice {
        rdev: u64,
        _heap_charge: HeapCharge,
    },
}

#[inline]
fn heap_no_space<T>(result: Result<T, mm::HeapAdmissionError>) -> Result<T, FsError> {
    result.map_err(|_| FsError::NoSpace)
}

#[inline]
fn checked_charge_add(left: usize, right: usize) -> Result<usize, FsError> {
    left.checked_add(right).ok_or(FsError::NoSpace)
}

#[inline]
fn string_buffer_charge(capacity: usize) -> Result<usize, FsError> {
    heap_no_space(vec_charge_bytes::<u8>(capacity))
}

#[inline]
fn directory_backing_charge(capacity: usize) -> Result<usize, FsError> {
    heap_no_space(vec_charge_bytes::<(String, DirectoryEntry)>(capacity))
}

#[inline]
fn cookie_order_charge(capacity: usize) -> Result<usize, FsError> {
    if capacity == 0 {
        return Ok(0);
    }
    let box_bytes = heap_no_space(vec_charge_bytes::<Vec<(u32, u32)>>(1))?;
    let vec_bytes = heap_no_space(vec_charge_bytes::<(u32, u32)>(capacity))?;
    box_bytes.checked_add(vec_bytes).ok_or(FsError::NoSpace)
}

/// A detached, admitted directory key. The reservation remains rollback-armed
/// until the caller has completed every fallible preparation step.
struct PreparedDirectoryKey {
    key: String,
    reservation: HeapReservation,
    charge_bytes: usize,
}

impl PreparedDirectoryKey {
    fn try_new(
        name: &str,
        owner: Option<Arc<mm::heap_admission::HeapOwner>>,
    ) -> Result<Self, FsError> {
        let estimated = string_buffer_charge(name.len())?;
        let mut reservation = heap_no_space(mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            estimated,
            owner,
        ))?;
        let mut key = String::new();
        key.try_reserve_exact(name.len())
            .map_err(|_| FsError::NoSpace)?;
        let actual = string_buffer_charge(key.capacity())?;
        heap_no_space(reservation.resize(actual))?;
        key.push_str(name);
        Ok(Self {
            key,
            reservation,
            charge_bytes: actual,
        })
    }
}

/// Detached replacement backing for a directory. The full new allocation is
/// reserved (rather than only the delta) because old and new backing vectors
/// coexist during preparation.
struct PreparedDirectoryCapacity {
    backing: Option<DirectoryBacking>,
    cookie_order: Option<Box<Vec<(u32, u32)>>>,
    clear_cookie_order: bool,
    reservation: HeapReservation,
}

struct AdmittedDirectoryCapacity {
    backing: Option<DirectoryBacking>,
    cookie_order: Option<Box<Vec<(u32, u32)>>>,
    clear_cookie_order: bool,
}

impl PreparedDirectoryCapacity {
    #[inline]
    fn cookie_capacity(&self) -> usize {
        self.cookie_order.as_ref().map_or(0, |v| v.capacity())
    }

    fn try_new_parts(
        entries_capacity: Option<usize>,
        cookie_capacity: Option<usize>,
        clear_cookie_order: bool,
        owner: Option<Arc<mm::heap_admission::HeapOwner>>,
    ) -> Result<Self, FsError> {
        let est_entries = match entries_capacity {
            Some(cap) => directory_backing_charge(cap)?,
            None => 0,
        };
        let est_cookie = match cookie_capacity {
            Some(cap) => cookie_order_charge(cap)?,
            None => 0,
        };
        let estimated = est_entries
            .checked_add(est_cookie)
            .ok_or(FsError::NoSpace)?;
        let mut reservation = heap_no_space(mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            estimated,
            owner,
        ))?;
        let backing = match entries_capacity {
            Some(cap) => {
                Some(DirectoryMap::try_prepare_backing_exact(cap).map_err(|_| FsError::NoSpace)?)
            }
            None => None,
        };
        let cookie_order = match cookie_capacity {
            Some(cap) if cap > 0 => {
                let mut order = Vec::<(u32, u32)>::new();
                order.try_reserve_exact(cap).map_err(|_| FsError::NoSpace)?;
                Some(Box::try_new(order).map_err(|_| FsError::NoSpace)?)
            }
            _ => None,
        };
        let actual_entries = match backing.as_ref() {
            Some(b) => directory_backing_charge(b.capacity())?,
            None => 0,
        };
        let actual_cookie = match cookie_order.as_ref() {
            Some(v) => cookie_order_charge(v.capacity())?,
            None => 0,
        };
        let actual = actual_entries
            .checked_add(actual_cookie)
            .ok_or(FsError::NoSpace)?;
        heap_no_space(reservation.resize(actual))?;
        Ok(Self {
            backing,
            cookie_order,
            clear_cookie_order,
            reservation,
        })
    }
}

#[inline]
fn absorb_prepared(charge: &mut HeapCharge, reservation: HeapReservation) {
    // A same-class, successfully acquired reservation cannot fail to commit
    // unless the global ledger is corrupt. Continuing after that would make
    // every subsequent admission unsound, so fail closed as an invariant fault.
    charge
        .absorb(reservation)
        .expect("R180 RAMFS heap ledger corrupt during commit");
}

#[inline]
fn release_deallocated(charge: &mut HeapCharge, bytes: usize) {
    charge
        .release_after_deallocation(bytes)
        .expect("R180 RAMFS heap ledger corrupt during release");
}

/// Install already-admitted backing and release the old backing charge only
/// after its allocation has been deallocated by `replace_backing`.
fn admit_directory_backing(
    state: &mut DirectoryState,
    prepared: PreparedDirectoryCapacity,
) -> AdmittedDirectoryCapacity {
    absorb_prepared(&mut state.heap_charge, prepared.reservation);
    AdmittedDirectoryCapacity {
        backing: prepared.backing,
        cookie_order: prepared.cookie_order,
        clear_cookie_order: prepared.clear_cookie_order,
    }
}

fn install_admitted_backing(state: &mut DirectoryState, admitted: AdmittedDirectoryCapacity) {
    if let Some(new_backing) = admitted.backing {
        let expected_old_capacity = state.entries.capacity();
        let old_capacity = state
            .entries
            .replace_backing(new_backing)
            .unwrap_or_else(|_| panic!("R180 RAMFS prepared backing too small"));
        debug_assert_eq!(old_capacity, expected_old_capacity);
        let old_charge =
            directory_backing_charge(old_capacity).expect("R180 RAMFS old backing charge overflow");
        release_deallocated(&mut state.heap_charge, old_charge);
    }
    if let Some(mut new_order) = admitted.cookie_order {
        let old_cookie_capacity = state.cookie_order_capacity();
        if let Some(old_order) = state.cookie_order.as_ref() {
            debug_assert!(new_order.capacity() >= old_order.len());
            // lint-fallible: PREALLOCATED(PreparedDirectoryCapacity reserved at least entries.len() slots)
            new_order.extend_from_slice(old_order.as_slice());
        } else {
            let slice = state.entries.as_slice();
            debug_assert!(new_order.capacity() >= slice.len());
            for (idx, (_, entry)) in slice.iter().enumerate() {
                // lint-fallible: PREALLOCATED(PreparedDirectoryCapacity reserved at least entries.len() slots)
                new_order.push((entry.cookie, idx as u32));
            }
        }
        let old_order = state.cookie_order.replace(new_order);
        drop(old_order);
        if old_cookie_capacity > 0 {
            let old_cookie_charge = cookie_order_charge(old_cookie_capacity)
                .expect("R180 RAMFS old cookie_order charge overflow");
            release_deallocated(&mut state.heap_charge, old_cookie_charge);
        }
    } else if admitted.clear_cookie_order {
        debug_assert!(state.entries.is_empty());
        let old_cookie_capacity = state.cookie_order_capacity();
        let old_order = state.cookie_order.take();
        drop(old_order);
        if old_cookie_capacity > 0 {
            let old_cookie_charge = cookie_order_charge(old_cookie_capacity)
                .expect("R180 RAMFS old cookie_order charge overflow");
            release_deallocated(&mut state.heap_charge, old_cookie_charge);
        }
    }
}

fn directory_growth_capacity(capacity: usize, required: usize) -> usize {
    // A one-child directory must stay small even in a deep tree.
    capacity.checked_mul(2).unwrap_or(required).max(required)
}

/// Keep the destination's ownership reservation live while preparing its
/// backing and any optional source compaction for a cross-directory move.
struct PreparedDirectoryGrowth {
    backing: Option<PreparedDirectoryCapacity>,
    transfer: DirectoryOwnerTransfer,
}

impl PreparedDirectoryGrowth {
    fn commit(
        self,
        directory: &RamFsInode,
        state: &mut DirectoryState,
    ) -> Option<PreparedDirectoryCapacity> {
        self.transfer.commit(directory, state);
        self.backing
    }
}

fn prepare_directory_growth(
    directory: &RamFsInode,
    owner: Option<Arc<mm::heap_admission::HeapOwner>>,
) -> Result<PreparedDirectoryGrowth, FsError> {
    prepare_directory_growth_for_name(directory, None, None, owner)
}

fn prepare_directory_growth_for_name(
    directory: &RamFsInode,
    new_name: Option<&str>,
    excluded_name: Option<&str>,
    owner: Option<Arc<mm::heap_admission::HeapOwner>>,
) -> Result<PreparedDirectoryGrowth, FsError> {
    let (required, entries_cap, cookie_cap, need_cookie_index, transfer) = {
        let state = directory.dir_entries().ok_or(FsError::NotDir)?.read();
        let required = if excluded_name.is_some() {
            state.entries.len()
        } else {
            state.entries.len().checked_add(1).ok_or(FsError::NoSpace)?
        };
        let need_cookie_index = state.cookie_order.is_some()
            || match new_name {
                Some(name) => match excluded_name {
                    Some(excl) => !state.inserts_at_end_excluding(name, excl),
                    None => !state.inserts_at_end(name),
                },
                None => false,
            };
        let transfer = DirectoryOwnerTransfer::prepare(directory, &state, owner.clone())?;
        (
            required,
            state.entries.capacity(),
            state.cookie_order_capacity(),
            need_cookie_index,
            transfer,
        )
    };
    let need_entries = entries_cap < required;
    let need_cookie = need_cookie_index && cookie_cap < required;
    let backing = if need_entries || need_cookie {
        let pref_entries = need_entries.then(|| directory_growth_capacity(entries_cap, required));
        let pref_cookie = need_cookie.then(|| {
            directory_growth_capacity(cookie_cap, required).max(pref_entries.unwrap_or(entries_cap))
        });
        let exact_entries = need_entries.then_some(required);
        let exact_cookie = need_cookie.then_some(required);
        Some(
            match PreparedDirectoryCapacity::try_new_parts(
                pref_entries,
                pref_cookie,
                false,
                owner.clone(),
            ) {
                Err(FsError::NoSpace)
                    if pref_entries != exact_entries || pref_cookie != exact_cookie =>
                {
                    PreparedDirectoryCapacity::try_new_parts(
                        exact_entries,
                        exact_cookie,
                        false,
                        owner,
                    )?
                }
                result => result?,
            },
        )
    } else {
        None
    };
    Ok(PreparedDirectoryGrowth { backing, transfer })
}

/// Publish a fully prepared directory insertion. No allocation occurs here.
fn commit_directory_insert(
    dir_next_cookie: &AtomicU32,
    state: &mut DirectoryState,
    prepared_key: PreparedDirectoryKey,
    prepared_backing: Option<PreparedDirectoryCapacity>,
    child: Edge<RamFsInode>,
) -> Result<(), FsError> {
    let cookie = dir_next_cookie.load(Ordering::Relaxed);
    let next_cookie = cookie.checked_add(1).ok_or(FsError::NoSpace)?;
    let insert_pos = state
        .entries
        .as_slice()
        .partition_point(|(k, _)| k.as_str() < prepared_key.key.as_str());
    let insert_pos_u32 = u32::try_from(insert_pos).map_err(|_| FsError::NoSpace)?;

    if let Some(prepared) = prepared_backing {
        let admitted = admit_directory_backing(state, prepared);
        install_admitted_backing(state, admitted);
    }

    let PreparedDirectoryKey {
        key,
        reservation,
        charge_bytes,
    } = prepared_key;
    absorb_prepared(&mut state.heap_charge, reservation);
    if let Err((key, entry)) = state
        .entries
        .insert_unique_reserved(key, DirectoryEntry { child, cookie })
    {
        drop(key);
        drop(entry);
        release_deallocated(&mut state.heap_charge, charge_bytes);
        return Err(FsError::NoSpace);
    }
    if let Some(order) = state.cookie_order.as_mut() {
        debug_assert!(order.len() < order.capacity());
        if insert_pos < order.len() {
            for (_, idx) in order.iter_mut() {
                if *idx >= insert_pos_u32 {
                    *idx += 1;
                }
            }
        }
        // lint-fallible: PREALLOCATED(PreparedDirectoryCapacity reserves matching cookie_order capacity)
        order.push((cookie, insert_pos_u32));
    } else {
        debug_assert_eq!(
            insert_pos + 1,
            state.entries.len(),
            "R180 RAMFS out-of-order insert without cookie_order index"
        );
    }
    dir_next_cookie.store(next_cookie, Ordering::Relaxed);
    Ok(())
}

/// Remove an entry without making deletion depend on fresh heap capacity.
///
/// A compact replacement is best-effort for non-empty directories: if its
/// detached allocation could not be admitted, the old high-water backing stays
/// live *and charged* until a later mutation can compact it. Empty-directory
/// compaction needs zero bytes and therefore always succeeds. This prevents a
/// full RAMFS class from refusing the unlink/rmdir operations needed to release
/// memory while retaining exact deallocation-before-uncharge ordering.
fn commit_directory_remove(
    state: &mut DirectoryState,
    name: &str,
    prepared: Option<PreparedDirectoryCapacity>,
) -> Edge<RamFsInode> {
    let admitted = prepared.map(|prepared| admit_directory_backing(state, prepared));
    let remove_pos_u32 = if state.cookie_order.is_some() {
        state
            .entries
            .as_slice()
            .binary_search_by(|(k, _)| k.as_str().cmp(name))
            .expect("R180 RAMFS remove precondition changed under write lock") as u32
    } else {
        0
    };
    let (key, entry) = state
        .entries
        .remove_entry(name)
        .expect("R180 RAMFS remove precondition changed under write lock");
    if let Some(order) = state.cookie_order.as_mut() {
        let order_pos = order
            .binary_search_by_key(&entry.cookie, |&(c, _)| c)
            .expect("R180 RAMFS cookie_order out of sync on remove");
        order.remove(order_pos);
        for (_, idx) in order.iter_mut() {
            if *idx > remove_pos_u32 {
                *idx -= 1;
            }
        }
    }
    let key_charge =
        string_buffer_charge(key.capacity()).expect("R180 RAMFS key charge overflow during remove");
    drop(key);
    if let Some(admitted) = admitted {
        install_admitted_backing(state, admitted);
    }
    release_deallocated(&mut state.heap_charge, key_charge);
    entry.child
}

/// Prepare compaction without turning a resource-releasing mutation into an
/// allocation-dependent operation. A zero-entry backing performs no allocation
/// and must always be available once heap admission is published.
fn prepare_directory_compaction(
    target_len: usize,
    has_cookie_order: bool,
    owner: Option<Arc<mm::heap_admission::HeapOwner>>,
) -> Option<PreparedDirectoryCapacity> {
    let result = if target_len == 0 {
        PreparedDirectoryCapacity::try_new_parts(Some(0), None, true, owner)
    } else {
        PreparedDirectoryCapacity::try_new_parts(
            Some(target_len),
            has_cookie_order.then_some(target_len),
            false,
            owner,
        )
    };
    match result {
        Ok(prepared) => Some(prepared),
        Err(_) if target_len == 0 => {
            panic!("R180 RAMFS zero-capacity compaction unexpectedly failed")
        }
        Err(_) => None,
    }
}

/// Linux `fcntl(F_ADD_SEALS / F_GET_SEALS)` seal bits for `memfd_create(2)`.
pub const F_SEAL_SEAL: u32 = 0x0001;
pub const F_SEAL_SHRINK: u32 = 0x0002;
pub const F_SEAL_GROW: u32 = 0x0004;
pub const F_SEAL_WRITE: u32 = 0x0008;
pub const F_SEAL_FUTURE_WRITE: u32 = 0x0010;
pub const F_SEAL_EXEC: u32 = 0x0020;
const F_SEAL_ALL_KNOWN: u32 =
    F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE | F_SEAL_EXEC;

/// Per-memfd seal and active writable `MAP_SHARED` mapping state.
/// Serialized by a per-inode mutex so `F_ADD_SEALS(F_SEAL_WRITE)` and
/// `mmap(MAP_SHARED, PROT_WRITE)` / `mprotect(..., PROT_WRITE)` cannot race.
struct MemfdSealState {
    seals: u32,
    writable_shared_maps: u32,
}

/// RAM filesystem inode
pub struct RamFsInode {
    fs_id: u64,
    ino: u64,
    /// Disjoint page-cache key for `MAP_SHARED` file mappings.
    cache_id: u64,
    /// Fast-path gate; stays `false` until a shared mapping loads a page.
    has_cached_pages: AtomicBool,
    /// Serialize shared PTE publication with removal of charged file pages.
    mmap_invalidate: spin::Mutex<()>,
    /// Page index provisionally allocated by an in-flight `mmap_prepare_fault`
    /// (`u64::MAX` when none). Serialized by `mmap_invalidate` and cleared on
    /// commit, rollback, or any concurrent `write_at`/`fallocate` covering it.
    provisional_fault_page: AtomicU64,
    /// Number of live writable `MAP_SHARED` mappings on this inode (all RamFS
    /// files, not just memfds) so `ExecImageCache` stays coherent across direct
    /// userspace stores.
    writable_shared_maps: AtomicU32,
    /// Linux `i_writecount`: `> 0` for writable open FDs, `< 0` while write-denied
    /// by active demand-paged executable mappings.
    write_count: core::sync::atomic::AtomicI32,
    meta: RwLock<Meta>,
    /// Lock-free atomic mirrors of `meta.mode.perm` and `(meta.uid, meta.gid)`
    /// updated under `self.meta.write()` in `setattr()` for zero-lock directory
    /// traversal DAC checks (`dac_meta()`).
    dac_perm: core::sync::atomic::AtomicU16,
    /// Active loop-device residency pins (`u16` fits in existing sub-word
    /// alignment padding so `size_of::<RamFsInode>()` stays unchanged).
    /// While non-zero, `swap_out_cold_pages` skips this inode so stacked
    /// filesystem -> DM -> loop I/O beneath spinlocks can never recurse into
    /// `swap_in_kernel_page`.
    loop_backing_pins: core::sync::atomic::AtomicU16,
    dac_uid_gid: AtomicU64,
    /// Cached millisecond timestamp of the last `write_at` metadata update
    /// (`u64::MAX` = invalidated) so same-ms in-place overwrites skip `meta.write()`.
    cached_write_ms: AtomicU64,
    /// Number of data pages in this tmpfs regular file currently swapped out (`0` = fast path).
    swapped_pages: AtomicU32,
    /// Monotonic mutation sequence bumped under `state.write()` so lockless tmpfs
    /// swap-out aborts cleanly if a concurrent write/truncate raced.
    swap_write_seq: AtomicU64,
    /// Monotonic page-discard sequence bumped under `state.write()` whenever
    /// backing pages are removed by truncate, punch-hole, or provisional fault
    /// rollback so chunked `fallocate` detects discard-and-replace races.
    discard_seq: AtomicU32,
    /// Stable registry positions, published only after successful insertion.
    swap_slot: AtomicU32,
    cgroup_slot: AtomicU32,
    /// Exact count of currently allocated backing pages for regular files
    /// (`st_blocks == allocated_pages * 8`), updated under `state.write()`.
    allocated_pages: AtomicU64,
    kind: NodeKind,
    /// `true` for an unnamed `O_TMPFILE` regular file (opened without `O_EXCL`)
    /// until it is materialized via `link()`, preventing resurrection of normal
    /// unlinked files (`nlink == 0`) while allowing `linkat` of `O_TMPFILE`.
    tmpfile_linkable: AtomicBool,
    parent: RwLock<Option<ParentState>>,
    self_weak: spin::Once<Weak<RamFsInode>>,
    retirement: Option<Arc<Retirement<RamFsInode>>>,
    /// Weak parent references retain this charge through the allocation's tail.
    allocation_owner: Option<Arc<spin::Mutex<HeapCharge>>>,
    /// Present only on `memfd_create(2)` anonymous inodes (`None` for ordinary RamFS).
    memfd_seals: Option<spin::Mutex<MemfdSealState>>,
    /// Present on `tmpfs` mounts to enforce per-mount byte and inode quotas.
    mount_quota: Option<Arc<TmpfsQuota>>,
}

struct ParentState {
    parent: Weak<RamFsInode>,
    name: mm::AdmittedString,
    retained: Option<Edge<RamFsInode>>,
    // Declared after Weak so the allocation is freed before this owner releases.
    _parent_allocation: Arc<spin::Mutex<HeapCharge>>,
}

/// Aggregate ownership follows a successful inserting/growing task. Reserve
/// both directory storage and an ownerless inode control block before either
/// charge changes. Parent Weak references continue to pin the allocation charge.
struct DirectoryOwnerTransfer {
    contents: mm::heap_admission::HeapOwnerTransfer,
    allocation: mm::heap_admission::HeapOwnerTransfer,
}

impl DirectoryOwnerTransfer {
    fn prepare(
        inode: &RamFsInode,
        state: &DirectoryState,
        owner: Option<Arc<mm::heap_admission::HeapOwner>>,
    ) -> Result<Self, FsError> {
        let contents = heap_no_space(state.heap_charge.prepare_owner_transfer(owner.clone()))?;
        let allocation = inode
            .allocation_owner
            .as_ref()
            .ok_or(FsError::NotDir)?
            .lock();
        // An existing inode allocation does not grow. Only boot-owned metadata
        // needs adoption; the mutable contents above follow the current writer.
        let allocation =
            heap_no_space(allocation.prepare_owner_transfer(allocation.owner().or(owner)))?;
        Ok(Self {
            contents,
            allocation,
        })
    }

    fn commit(self, inode: &RamFsInode, state: &mut DirectoryState) {
        let mut allocation = inode
            .allocation_owner
            .as_ref()
            .expect("directory allocation")
            .lock();
        self.allocation
            .commit(&mut allocation)
            .expect("RAMFS stable allocation transfer");
        self.contents
            .commit(&mut state.heap_charge)
            .expect("RAMFS stable contents transfer");
    }
}

impl RamFsInode {
    /// Propagate bytes written via `write_at`/`append_write` into any
    /// resident `PAGE_CACHE` pages so `MAP_SHARED` mappings observe them immediately.
    #[inline(always)]
    fn publish_write_to_page_cache(&self, offset: u64, data: &[u8]) {
        if !self.has_cached_pages.load(Ordering::Acquire) || self.cache_id == 0 || data.is_empty() {
            return;
        }
        let mut cursor = offset;
        let mut pos = 0usize;
        while pos < data.len() {
            let page_index = cursor / mm::PAGE_SIZE as u64;
            let page_off = (cursor % mm::PAGE_SIZE as u64) as usize;
            let chunk = (data.len() - pos).min(mm::PAGE_SIZE - page_off);
            if let Some(page) = mm::PAGE_CACHE.find_get_page(self.cache_id, page_index) {
                if page.is_uptodate() {
                    #[cfg(not(any(test, feature = "host_harness")))]
                    {
                        let virt = (page.physical_address()
                            + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                            as *mut u8;
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                data[pos..].as_ptr(),
                                virt.add(page_off),
                                chunk,
                            );
                        }
                    }
                }
                page.put();
            }
            pos += chunk;
            cursor += chunk as u64;
        }
    }

    /// Exclude new faults through the actual discard. Never walk page
    /// tables with the inode state locked. A busy address space leaves
    /// storage charged and the operation retryable.
    fn invalidate_mmap_pages(
        &self,
        mut first: u64,
        end: u64,
    ) -> Result<Option<spin::MutexGuard<'_, ()>>, FsError> {
        const MAX_INVALIDATE_RETRIES: usize = 64;
        let Some(lock) = self.mmap_fault_lock() else {
            return Ok(None);
        };
        if first >= end {
            return Ok(None);
        }
        let mut guard = None;
        for _ in 0..MAX_INVALIDATE_RETRIES {
            if let Some(g) = lock.try_lock() {
                guard = Some(g);
                break;
            }
            kernel_core::scheduler_hook::cond_resched();
        }
        let guard = guard.ok_or(FsError::Again)?;
        if self.has_cached_pages.load(Ordering::Acquire) {
            while let Some(page) = mm::PAGE_CACHE.next_inode_page(self.cache_id, first, end - 1) {
                let mut revoked = false;
                for _ in 0..MAX_INVALIDATE_RETRIES {
                    // The walk returns an Arc, not a get()/put() pin.
                    if kernel_core::fork::invalidate_shared_file_page(&page) {
                        revoked = true;
                        break;
                    }
                    kernel_core::scheduler_hook::cond_resched();
                }
                if !revoked {
                    return Err(FsError::Again);
                }
                first = page.index + 1;
            }
        }
        Ok(Some(guard))
    }

    /// Phase 2 of discard: after `truncate`/`punch_hole` commits and zeroes
    /// discarded pages (while `mmap_invalidate` is still held), release any
    /// `SharedFilePages` owner pins and evict the now-clean pages from
    /// `PAGE_CACHE` so their physical frames are immediately reclaimable.
    fn release_discarded_mmap_pages(&self, mut first: u64, end: u64) {
        if first >= end
            || self.mount_quota.is_none()
            || !self.has_cached_pages.load(Ordering::Acquire)
            || self.cache_id == 0
        {
            return;
        }
        let range_first = first;
        while let Some(page) = mm::PAGE_CACHE.next_inode_page(self.cache_id, first, end - 1) {
            #[cfg(any(test, feature = "host_harness"))]
            {
                for _ in 0..64 {
                    if kernel_core::fork::release_discarded_shared_file_page(&page) {
                        break;
                    }
                    kernel_core::scheduler_hook::cond_resched();
                }
            }
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                // `unmap_vma_pt_range` never acquires `mmap_invalidate`, so waiting
                // for an in-flight unmap to finish its `PAGE_REF_COUNT.release` is
                // deadlock-free and prevents abandoning a discarded frame pin.
                while !kernel_core::fork::release_discarded_shared_file_page(&page) {
                    kernel_core::scheduler_hook::cond_resched();
                }
            }
            first = page.index + 1;
        }
        let _ = mm::PAGE_CACHE.invalidate_range(self.cache_id, range_first, end - 1);
    }

    /// Preflight the full remaining range. QuotaGuard still reserves each
    /// chunk atomically against concurrent users of the mount and global cap.
    fn check_allocation_limits(
        &self,
        file: &FileState,
        start_page: u64,
        end_page: u64,
    ) -> Result<(), FsError> {
        let max_pages = runtime_max_file_size() / RAMFS_PAGE_SIZE;
        let span = end_page - start_page;
        let present = file.allocated_pages_in_range(start_page, end_page);
        let missing =
            usize::try_from(span.saturating_sub(present)).map_err(|_| FsError::NoSpace)?;
        if file
            .allocated_pages()
            .checked_add(missing)
            .is_none_or(|t| t > max_pages)
        {
            return Err(FsError::NoSpace);
        }
        let needed = missing
            .checked_mul(RAMFS_PAGE_SIZE)
            .ok_or(FsError::NoSpace)?;
        if TOTAL_BYTES_USED
            .load(Ordering::Acquire)
            .checked_add(needed)
            .is_none_or(|total| total > runtime_max_total_bytes())
        {
            return Err(FsError::NoSpace);
        }
        if let Some(ref quota) = self.mount_quota {
            if quota
                .used_bytes
                .load(Ordering::Acquire)
                .checked_add(needed)
                .is_none_or(|total| total > quota.max_bytes)
            {
                return Err(FsError::NoSpace);
            }
        }
        Ok(())
    }

    fn check_fallocate_seals(&self, beyond_eof: bool) -> Result<(), FsError> {
        if let Some(ref seal_lock) = self.memfd_seals {
            let seals = seal_lock.lock().seals;
            if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0
                || (beyond_eof && seals & F_SEAL_GROW != 0)
            {
                return Err(FsError::NotPermitted);
            }
        }
        Ok(())
    }

    fn check_fatal_signal() -> Result<(), FsError> {
        if let Some(pid) = kernel_core::current_pid() {
            if kernel_core::signal::pending_fatal_signal(pid).is_some() {
                return Err(FsError::Interrupted);
            }
        }
        Ok(())
    }

    fn update_fallocate_meta(&self, size: u64, allocated_pages: Option<u64>) {
        let mut meta = self.meta.write();
        if let Some(pages) = allocated_pages {
            self.allocated_pages.store(pages, Ordering::Release);
        }
        meta.size = size;
        let now = TimeSpec::now();
        meta.mtime = now;
        meta.ctime = now;
        self.cached_write_ms.store(u64::MAX, Ordering::Release);
    }

    /// Commit at most CHUNK_PAGES pages per lock hold. Until the last chunk,
    /// newly allocated pages are charged like KEEP_SIZE preallocations. They
    /// remain usable on retry even if interrupted or sealed between chunks.
    /// When `zero_range` is set, Phase 1 finishes all fallible page allocations
    /// before Phase 2 zeroes any existing data.
    fn preallocate<const CHUNK_PAGES: u64>(
        &self,
        state_lock: &RwLock<FileState>,
        range: core::ops::Range<u64>,
        keep_size: bool,
        zero_range: bool,
        mut between_chunks: impl FnMut() -> Result<(), FsError>,
    ) -> Result<(), FsError> {
        const {
            assert!(CHUNK_PAGES > 0);
        }
        let page_size = RAMFS_PAGE_SIZE as u64;
        let first = range.start / page_size;
        let end = range.end.div_ceil(page_size);
        let multi_chunk = end.saturating_sub(first) > CHUNK_PAGES;
        let mut start_pg = first;
        let mut seen_discard_seq: Option<u32> = None;
        let mut allocated_any = false;

        // Phase 1: Chunked page allocation. Never modifies existing file bytes.
        loop {
            let end_pg = (start_pg + CHUNK_PAGES).min(end);
            let is_last = end_pg == end;
            let cgroup = kernel_core::process::current_cgroup_id().unwrap_or(0);
            if cgroup != 0 {
                self.ensure_registered_for_cgroup_reparent()?;
            }

            let mut state = state_lock.write();
            // Linux `shmem_fallocate` enforces `F_SEAL_GROW` whenever the
            // requested end exceeds current `i_size`, even with `KEEP_SIZE`.
            self.check_fallocate_seals(range.end > state.len())?;

            if let Some(expected_seq) = seen_discard_seq {
                if self.discard_seq.load(Ordering::Acquire) != expected_seq
                    || state.allocated_pages_in_range(first, start_pg) != start_pg - first
                {
                    return Err(FsError::Again);
                }
            }

            let remaining_present = state.allocated_pages_in_range(start_pg, end);
            if remaining_present == end - start_pg {
                if !zero_range {
                    state.claim_for_write()?;
                    self.claim_provisional_fault_range(first, end);
                    let grow = !keep_size && range.end > state.len();
                    if grow {
                        state.len = range.end;
                        self.update_fallocate_meta(state.len(), None);
                    }
                    return Ok(());
                }
                seen_discard_seq = Some(self.discard_seq.load(Ordering::Acquire));
                drop(state);
                break;
            }

            if !is_last {
                self.check_allocation_limits(&state, start_pg, end)?;
            }
            let chunk_present = state.allocated_pages_in_range(start_pg, end_pg);
            let need_alloc = chunk_present < (end_pg - start_pg);
            let before = state.allocated_pages();
            // Defer ownership adoption on an already-populated non-final chunk
            // so a later chunk's admission failure leaves the prior owner intact.
            if need_alloc || (is_last && !zero_range) {
                state.ensure_pages_allocated(
                    start_pg,
                    end_pg,
                    self.mount_quota.as_deref(),
                    cgroup,
                )?;
            }
            // Claim provisional shared-fault pages across the entire validated
            // prefix plus this chunk so a failing fault cannot undo earlier work.
            self.claim_provisional_fault_range(first, end_pg);
            let grew_pages = state.allocated_pages() != before;
            allocated_any |= grew_pages;
            let grow = !zero_range && !keep_size && is_last && range.end > state.len();
            if grow {
                state.len = range.end;
            }
            if grew_pages || grow {
                self.update_fallocate_meta(
                    state.len(),
                    grew_pages.then_some(state.allocated_pages() as u64),
                );
            }
            let cur_discard_seq = self.discard_seq.load(Ordering::Acquire);
            drop(state);
            if grew_pages {
                self.ensure_registered_for_swap();
            }
            seen_discard_seq = Some(cur_discard_seq);
            if is_last {
                break;
            }
            between_chunks()?;
            start_pg = end_pg;
        }

        if !zero_range {
            return Ok(());
        }
        if multi_chunk && allocated_any {
            between_chunks()?;
        }

        // Phase 2: All target pages are allocated; zero in bounded chunks.
        let mut start = range.start;
        loop {
            let chunk_start_pg = start / page_size;
            let chunk_end_pg = (chunk_start_pg + CHUNK_PAGES).min(end);
            let chunk_end = (chunk_end_pg * page_size).min(range.end);
            let is_last = chunk_end_pg == end;

            let mut state = loop {
                let guard = state_lock.write();
                self.check_fallocate_seals(range.end > guard.len())?;
                if self.swapped_pages.load(Ordering::Acquire) > 0 {
                    // KEEP_SIZE may have left swapped pages beyond EOF.
                    if let Some(idx) = guard.first_swapped_in_range(chunk_start_pg, chunk_end_pg) {
                        drop(guard);
                        self.swap_in_single_page(idx)?;
                        between_chunks()?;
                        continue;
                    }
                }
                break guard;
            };

            if let Some(expected_seq) = seen_discard_seq {
                if self.discard_seq.load(Ordering::Acquire) != expected_seq
                    || state.allocated_pages_in_range(first, end) != end - first
                {
                    return Err(FsError::Again);
                }
            }
            state.claim_for_write()?;
            self.claim_provisional_fault_range(first, end);
            let grow = !keep_size && is_last && range.end > state.len();
            if grow {
                state.len = range.end;
            }
            self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
            state.zero_existing(start, chunk_end);
            self.zero_page_cache_range(start, chunk_end, false);
            self.update_fallocate_meta(state.len(), None);
            let cur_discard_seq = self.discard_seq.load(Ordering::Acquire);
            drop(state);
            seen_discard_seq = Some(cur_discard_seq);
            if is_last {
                return Ok(());
            }
            between_chunks()?;
            start = chunk_end;
        }
    }

    /// Mark any provisional shared-fault page covered by `[start_pg, end_pg)`
    /// as permanently claimed by a concurrent `write_at`/`fallocate` so a
    /// failing fault never rolls back user data or a successful preallocation.
    #[inline]
    fn claim_provisional_fault_range(&self, start_pg: u64, end_pg: u64) {
        let prov = self.provisional_fault_page.load(Ordering::Acquire);
        if prov != u64::MAX && prov >= start_pg && prov < end_pg {
            let _ = self.provisional_fault_page.compare_exchange(
                prov,
                u64::MAX,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Zero bytes `[start, end)` in any resident `PAGE_CACHE` pages on truncate or punch-hole.
    fn zero_page_cache_range(&self, start: u64, end: u64, clear_discarded_tail: bool) {
        if !self.has_cached_pages.load(Ordering::Acquire) || self.cache_id == 0 || start >= end {
            return;
        }
        let start_u64 = start;
        let end_u64 = end;
        let first = start_u64 / mm::PAGE_SIZE as u64;
        let last = (end_u64 - 1) / mm::PAGE_SIZE as u64;
        for page in mm::PAGE_CACHE.inode_pages(self.cache_id, first, last) {
            let page_index = page.index;
            let page_start = page_index * mm::PAGE_SIZE as u64;
            let from = (start_u64.max(page_start) - page_start) as usize;
            let to = (end_u64.min(page_start + mm::PAGE_SIZE as u64) - page_start) as usize;
            let snap_gen = page.dirty_generation();
            if page.is_uptodate() {
                #[cfg(not(any(test, feature = "host_harness")))]
                {
                    let virt = (page.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                        as *mut u8;
                    unsafe {
                        core::ptr::write_bytes(virt.add(from), 0, to - from);
                    }
                }
            }
            // Clear dirty only if no concurrent MAP_SHARED dirty-bit harvest
            // advanced the page's dirty generation after we started zeroing.
            if from == 0 && (to == mm::PAGE_SIZE || clear_discarded_tail) {
                if let Some(gen) = snap_gen {
                    let _ = mm::PAGE_CACHE.clear_dirty_if_gen(&page, gen);
                }
            }
        }
    }

    fn parent_record(&self, name: &str) -> Result<ParentState, FsError> {
        Ok(ParentState {
            parent: self.self_weak.get().ok_or(FsError::NotDir)?.clone(),
            name: mm::AdmittedString::try_from_str(HeapClass::RamFs, name)
                .map_err(|_| FsError::NoSpace)?,
            retained: None,
            _parent_allocation: self
                .allocation_owner
                .as_ref()
                .ok_or(FsError::NotDir)?
                .clone(),
        })
    }

    fn retain_detached(&self, mut edge: Edge<RamFsInode>) {
        let child = edge.target().clone();
        if child.is_dir() {
            let parent = self
                .self_weak
                .get()
                .and_then(Weak::upgrade)
                .expect("live RAMFS parent lost self identity");
            let former = edge.replace_target(parent);
            debug_assert!(Arc::ptr_eq(&former, &child));
            let mut metadata = child.parent.write();
            let metadata = metadata
                .as_mut()
                .expect("published RAMFS directory lost parent metadata");
            assert!(metadata.retained.is_none());
            metadata.retained = Some(edge);
            child.mark_detached_dir();
        }
    }
    /// Create a new directory inode
    pub(crate) fn new_dir(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        retirement: &Arc<Retirement<RamFsInode>>,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::directory(perm);
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let owner_bytes = heap_no_space(arc_charge_bytes::<spin::Mutex<HeapCharge>>())?;
        let allocation = heap_no_space(try_reserve_heap(
            HeapClass::RamFs,
            checked_charge_add(arc_bytes, owner_bytes)?,
        ))?;
        let allocation_owner = Arc::try_new(spin::Mutex::new(heap_no_space(allocation.commit())?))
            .map_err(|_| FsError::NoSpace)?;
        let charge = heap_no_space(heap_no_space(try_reserve_heap(HeapClass::RamFs, 0))?.commit())?;
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id: 0,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::Dir {
                detached: AtomicBool::new(false),
                next_cookie: AtomicU32::new(2),
                state: RwLock::new(DirectoryState {
                    entries: FallibleOrderedMap::new(),
                    cookie_order: None,
                    heap_charge: charge,
                }),
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: Some(retirement.clone()),
            allocation_owner: Some(allocation_owner),
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        Ok(inode)
    }

    /// Create a new file inode
    pub fn new_file(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Self>, FsError> {
        Self::new_file_with_quota(fs_id, ino, perm, uid, gid, None)
    }

    fn new_file_with_quota(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::regular(perm);
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, arc_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        let cache_id = alloc_ramfs_cache_id()?;
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::File {
                state: RwLock::new(FileState::new(charge)),
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        inode.ensure_registered_for_swap();
        Ok(inode)
    }

    fn new_tmpfile_with_quota(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        linkable: bool,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::regular(perm);
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, arc_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        let cache_id = alloc_ramfs_cache_id()?;
        let committed_quota = inode_quota.commit();
        let mut meta = Meta::new(mode, uid, gid);
        meta.nlink = 0;
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(meta),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::File {
                state: RwLock::new(FileState::new(charge)),
            },
            tmpfile_linkable: AtomicBool::new(linkable),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        inode.ensure_registered_for_swap();
        Ok(inode)
    }

    /// Ensure a `tmpfs` regular file that previously skipped registration under
    /// transient heap pressure is registered once it holds resident pages.
    #[inline]
    fn ensure_registered_for_swap(&self) {
        if self.mount_quota.is_some() {
            let _ = InodeRegistry::register(&TMPFS_SWAP_REGISTRY, self, &self.swap_slot);
        }
    }

    /// Registration must succeed before charging any non-root cgroup page.
    #[inline]
    fn ensure_registered_for_cgroup_reparent(&self) -> Result<(), FsError> {
        InodeRegistry::register(&RAMFS_CGROUP_REGISTRY, self, &self.cgroup_slot)
    }

    /// Swap in a single swapped-out tmpfs page without holding `state` locks
    /// across swap I/O or physical frame allocation.
    ///
    /// Pins the swap slot (`dup_kernel_swap_slot`) while STILL holding
    /// `state_lock.read()` so a racing swap-in that installs a resident frame
    /// and drops the `Swapped` entry cannot release the slot before our read
    /// and revalidation complete.
    fn swap_in_single_page(&self, page_idx: u64) -> Result<(), FsError> {
        #[cfg(any(test, feature = "host_harness"))]
        {
            let _ = page_idx;
            Ok(())
        }
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            struct KernelSwapPin(u64);
            impl Drop for KernelSwapPin {
                fn drop(&mut self) {
                    kernel_core::swap::free_kernel_swap_slot(self.0);
                }
            }

            let NodeKind::File { state: state_lock } = &self.kind else {
                return Ok(());
            };
            let mut delete_race_retries = 0u32;
            loop {
                let (swap_key, cgroup_id, _slot_pin) = {
                    let state = state_lock.read();
                    let Some(page) = state.pages.get(&page_idx) else {
                        return Ok(());
                    };
                    let Some((key, cg)) = page.swapped_info() else {
                        return Ok(());
                    };
                    if !kernel_core::swap::dup_kernel_swap_slot(key) {
                        return Err(FsError::Again);
                    }
                    (key, cg, KernelSwapPin(key))
                };
                let (mut resident, fallback_to_root) =
                    match RamFsPage::try_alloc_zeroed_strict(cgroup_id) {
                        Ok(page) => (page, false),
                        Err(RamFsPageAllocError::CgroupDeleted) => {
                            // `delete_cgroup(cgroup_id)` is concurrently reparenting
                            // swapped tags to the parent cgroup. Yield briefly and
                            // re-read the slot so we charge the authoritative parent
                            // instead of escaping to root (0).
                            if delete_race_retries < 64 {
                                delete_race_retries += 1;
                                drop(_slot_pin);
                                kernel_core::scheduler_hook::cond_resched();
                                continue;
                            }
                            (RamFsPage::try_alloc_zeroed(0)?, true)
                        }
                        Err(RamFsPageAllocError::NoMem) => return Err(FsError::NoMem),
                    };
                kernel_core::swap::swap_in_kernel_page(swap_key, resident.as_mut_page_array())
                    .map_err(|e| match e {
                        kernel_core::SyscallError::ENOMEM => FsError::NoMem,
                        _ => FsError::Io,
                    })?;
                let retry_reparented = {
                    let mut state = state_lock.write();
                    match state.pages.get_mut(&page_idx) {
                        Some(slot) => match slot.swapped_info() {
                            Some((k, cg)) if k == swap_key => {
                                let resident_cg =
                                    resident.resident_info().map(|(_, rcg)| rcg).unwrap_or(0);
                                if cg == resident_cg || (fallback_to_root && cg == cgroup_id) {
                                    // Replace Swapped slot; its Drop releases the inode's refcount,
                                    // and `_slot_pin` releases our transient pin on scope exit.
                                    *slot = resident;
                                    self.swapped_pages.fetch_sub(1, Ordering::AcqRel);
                                    self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                                    false
                                } else {
                                    // Concurrent `delete_cgroup` reparented this swapped slot
                                    // from `cgroup_id` to `cg`; drop `resident` (uncharging
                                    // the old cgroup) and retry against `cg`.
                                    true
                                }
                            }
                            _ => false,
                        },
                        None => false,
                    }
                };
                if retry_reparented {
                    continue;
                }
                return Ok(());
            }
        }
    }

    #[cfg(not(any(test, feature = "host_harness")))]
    fn swap_out_cold_pages(
        &self,
        cgroup_filter: Option<&[u64]>,
        target: usize,
        ignore_low_protection: bool,
    ) -> (usize, usize) {
        if target == 0
            || self.has_cached_pages.load(Ordering::Acquire)
            || self.writable_shared_maps.load(Ordering::Acquire) > 0
            || self.loop_backing_pins.load(Ordering::Acquire) > 0
            || kernel_core::swap::is_active_swap_inode(self.fs_id, self.ino)
        {
            return (0, 0);
        }
        let NodeKind::File { state: state_lock } = &self.kind else {
            return (0, 0);
        };
        let Some(mut temp) = TempSwapFrame::try_alloc() else {
            return (0, 0);
        };

        let mut swapped = 0usize;
        let mut low_skipped = 0usize;
        let mut next_page_idx: Option<u64> = Some(0);
        while swapped < target {
            if self.has_cached_pages.load(Ordering::Acquire)
                || self.writable_shared_maps.load(Ordering::Acquire) > 0
                || self.loop_backing_pins.load(Ordering::Acquire) > 0
            {
                break;
            }
            let Some(lo) = next_page_idx else {
                break;
            };
            let cand = {
                let Some(state) = state_lock.try_read() else {
                    break;
                };
                let mut found = None;
                let mut last_seen = None;
                for (&idx, page) in state.pages.range(lo..) {
                    last_seen = Some(idx);
                    let Some((frame, cgroup_id)) = page.resident_info() else {
                        continue;
                    };
                    if let Some(owners) = cgroup_filter {
                        if !owners.contains(&cgroup_id) {
                            continue;
                        }
                    }
                    // N-23: Always enforce child cgroup memory.min/memory.low
                    // protection even during hierarchical subtree reclaim.
                    match kernel_core::cgroup::memory_protection_state(cgroup_id) {
                        kernel_core::cgroup::MemoryProtection::MinProtected => continue,
                        kernel_core::cgroup::MemoryProtection::LowProtected
                            if !ignore_low_protection =>
                        {
                            low_skipped = low_skipped.saturating_add(1);
                            continue;
                        }
                        _ => {}
                    }
                    let seq = self.swap_write_seq.load(Ordering::Acquire);
                    // SAFETY: Both `page` and `temp` are valid 4 KiB direct-mapped frames.
                    unsafe {
                        fast_copy_bytes_nonoverlapping(
                            temp.as_mut_ptr(),
                            page.as_ptr(),
                            RAMFS_PAGE_SIZE,
                        );
                    }
                    found = Some((idx, frame, cgroup_id, seq));
                    break;
                }
                next_page_idx = last_seen.and_then(|k| k.checked_add(1));
                found
            };
            let Some((idx, orig_frame, cgroup_id, seq)) = cand else {
                break;
            };
            let Ok(swap_key) = kernel_core::swap::swap_out_kernel_page(temp.as_page_array()) else {
                break;
            };
            let committed = {
                let mut state = state_lock.write();
                let still_eligible = self.swap_write_seq.load(Ordering::Acquire) == seq
                    && !self.has_cached_pages.load(Ordering::Acquire)
                    && self.writable_shared_maps.load(Ordering::Acquire) == 0
                    && self.loop_backing_pins.load(Ordering::Acquire) == 0
                    && state
                        .pages
                        .get(&idx)
                        .and_then(RamFsPage::resident_info)
                        .is_some_and(|(f, cg)| f == orig_frame && cg == cgroup_id);
                if still_eligible {
                    // Replace Resident with Swapped; old Resident drops -> frees frame & uncharges cgroup.
                    TOTAL_SWAPPED_RAMFS_PAGES.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (global tmpfs swapped page count)
                    if let Some(slot) = state.pages.get_mut(&idx) {
                        *slot = RamFsPage::Swapped {
                            swap_key,
                            cgroup_id,
                        };
                    }
                    self.swapped_pages.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (tmpfs swapped page count)
                    true
                } else {
                    false
                }
            };
            if committed {
                if kernel_core::cgroup::memory_protection_state(cgroup_id)
                    == kernel_core::cgroup::MemoryProtection::LowProtected
                {
                    kernel_core::cgroup::record_memory_low_event(cgroup_id);
                }
                swapped += 1;
            } else {
                kernel_core::swap::free_kernel_swap_slot(swap_key);
            }
        }
        (swapped, low_skipped)
    }

    #[cfg(not(any(test, feature = "host_harness")))]
    fn recall_swapped_pages_for_area(
        &self,
        swap_type: u8,
    ) -> Result<usize, kernel_core::SyscallError> {
        let NodeKind::File { state: state_lock } = &self.kind else {
            return Ok(0);
        };
        let mut recalled = 0usize;
        let mut next_cursor: Option<u64> = Some(0);
        while let Some(lo) = next_cursor {
            if self.swapped_pages.load(Ordering::Acquire) == 0 {
                break;
            }
            let next_idx = {
                let state = state_lock.read();
                let mut found = None;
                let mut last_seen = None;
                for (&idx, page) in state.pages.range(lo..) {
                    last_seen = Some(idx);
                    if let Some((key, _)) = page.swapped_info() {
                        if kernel_core::swap::decode_kernel_swap_key(key)
                            .is_some_and(|(t, _)| t == swap_type)
                        {
                            found = Some(idx);
                            break;
                        }
                    }
                }
                next_cursor = last_seen.and_then(|k| k.checked_add(1));
                found
            };
            let Some(idx) = next_idx else {
                break;
            };
            self.swap_in_single_page(idx).map_err(|e| match e {
                FsError::NoMem => kernel_core::SyscallError::ENOMEM,
                _ => kernel_core::SyscallError::EIO,
            })?;
            recalled += 1;
        }
        Ok(recalled)
    }

    #[cfg(not(any(test, feature = "host_harness")))]
    fn recall_all_swapped_pages(&self) -> Result<(), FsError> {
        let NodeKind::File { state: state_lock } = &self.kind else {
            return Ok(());
        };
        let mut again_retries = 0u32;
        let mut next_cursor: Option<u64> = Some(0);
        while let Some(lo) = next_cursor {
            if self.swapped_pages.load(Ordering::Acquire) == 0 {
                break;
            }
            Self::check_fatal_signal()?;
            let next_idx = {
                let state = state_lock.read();
                let mut found = None;
                let mut last_seen = None;
                for (&idx, page) in state.pages.range(lo..) {
                    last_seen = Some(idx);
                    if page.swapped_info().is_some() {
                        found = Some(idx);
                        break;
                    }
                }
                next_cursor = last_seen.and_then(|k| k.checked_add(1));
                found
            };
            let Some(idx) = next_idx else {
                break;
            };
            match self.swap_in_single_page(idx) {
                Ok(()) => {
                    again_retries = 0;
                    kernel_core::scheduler_hook::cond_resched();
                }
                Err(FsError::Again) => {
                    again_retries = again_retries.saturating_add(1);
                    if again_retries > 64 {
                        return Err(FsError::Again);
                    }
                    // Retry the same page index after yielding and checking signals.
                    next_cursor = Some(idx);
                    kernel_core::scheduler_hook::cond_resched();
                    Self::check_fatal_signal()?;
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn loop_backing_pin_count(&self) -> u32 {
        u32::from(self.loop_backing_pins.load(Ordering::Acquire))
    }

    /// Create an anonymous `memfd_create(2)` regular-file inode with sealing state.
    pub fn new_memfd(
        fs_id: u64,
        ino: u64,
        allow_sealing: bool,
        noexec_seal: bool,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Self>, FsError> {
        let perm = if noexec_seal { 0o666 } else { 0o777 };
        // Linux 6.6+ `mm/memfd.c`: `MFD_NOEXEC_SEAL` implies `MFD_ALLOW_SEALING`
        // (sets `F_SEAL_EXEC` without `F_SEAL_SEAL` so further seals remain allowed).
        let mut initial_seals = if allow_sealing || noexec_seal {
            0
        } else {
            F_SEAL_SEAL
        };
        if noexec_seal {
            initial_seals |= F_SEAL_EXEC;
        }
        let mode = FileMode::regular(perm);
        let arc_bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let reservation =
            try_reserve_heap(HeapClass::RamFs, arc_bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let cache_id = alloc_ramfs_cache_id().map_err(|_| FsError::NoMem)?;
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::File {
                state: RwLock::new(FileState::new(charge)),
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: Some(spin::Mutex::new(MemfdSealState {
                seals: initial_seals,
                writable_shared_maps: 0,
            })),
            mount_quota: None,
        })
        .map_err(|_| FsError::NoMem)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        Ok(inode)
    }

    /// Create a new FIFO (named pipe) inode.
    pub fn new_fifo(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::fifo(perm);
        let channel = FifoChannel::try_new()?;
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, arc_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id: 0,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::Fifo {
                channel,
                _heap_charge: charge,
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        Ok(inode)
    }

    /// Create a new Unix domain socket (`S_IFSOCK`) inode.
    pub fn new_socket(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::socket(perm);
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, arc_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id: 0,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::Socket {
                _heap_charge: charge,
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        Ok(inode)
    }

    /// Open a FIFO endpoint directly without finalizing a `PreparedFileHandle`.
    /// Used by stacked filesystems (OverlayFS) to bind the endpoint to their own
    /// overlay inode identity while preserving FIFO channel semantics.
    pub(crate) fn open_fifo_end(&self, flags: OpenFlags) -> Result<FifoEnd, FsError> {
        if let NodeKind::Fifo { channel, .. } = &self.kind {
            FifoEnd::open(Arc::clone(channel), flags)
        } else {
            Err(FsError::NotSupported)
        }
    }

    /// Create a character device inode (`S_IFCHR`, e.g. OverlayFS `0:0` whiteout).
    pub fn new_char_device(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        rdev: u64,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::char_device(perm);
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, arc_bytes))?;
        let charge = heap_no_space(reservation.commit())?;
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id: 0,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::CharDevice {
                rdev,
                _heap_charge: charge,
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        Ok(inode)
    }

    /// Create a new symlink inode
    pub fn new_symlink(
        fs_id: u64,
        ino: u64,
        perm: u16,
        uid: u32,
        gid: u32,
        target: &str,
        mount_quota: Option<&Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let inode_quota = InodeQuotaGuard::try_new(mount_quota)?;
        let mode = FileMode::symlink(perm);
        let target_len = target.len() as u64;
        let arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let estimated_target = string_buffer_charge(target.len())?;
        let estimated_total = checked_charge_add(arc_bytes, estimated_target)?;
        let mut reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, estimated_total))?;
        let quota_guard = QuotaGuard::try_new(target.len(), mount_quota.map(|q| q.as_ref()))?;

        let mut target_owned = String::new();
        target_owned
            .try_reserve_exact(target.len())
            .map_err(|_| FsError::NoSpace)?;
        let actual_target = string_buffer_charge(target_owned.capacity())?;
        let actual_total = checked_charge_add(arc_bytes, actual_target)?;
        heap_no_space(reservation.resize(actual_total))?;
        target_owned.push_str(target);

        let charge = heap_no_space(reservation.commit())?;
        // From this point the inode value owns the quota charge. Arc failure
        // drops the value and releases both quota and heap charge exactly once.
        quota_guard.commit();
        let committed_quota = inode_quota.commit();
        let inode = Arc::try_new(Self {
            fs_id,
            ino,
            cache_id: 0,
            has_cached_pages: AtomicBool::new(false),
            mmap_invalidate: spin::Mutex::new(()),
            provisional_fault_page: AtomicU64::new(u64::MAX),
            writable_shared_maps: AtomicU32::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
            meta: RwLock::new(Meta::new(mode, uid, gid)),
            dac_perm: core::sync::atomic::AtomicU16::new(mode.perm),
            loop_backing_pins: core::sync::atomic::AtomicU16::new(0),
            dac_uid_gid: AtomicU64::new(((uid as u64) << 32) | (gid as u64)),
            cached_write_ms: AtomicU64::new(u64::MAX),
            swapped_pages: AtomicU32::new(0),
            swap_write_seq: AtomicU64::new(0),
            discard_seq: AtomicU32::new(0),
            swap_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            cgroup_slot: AtomicU32::new(NO_REGISTRY_SLOT),
            allocated_pages: AtomicU64::new(0),
            kind: NodeKind::Symlink {
                state: RwLock::new(SymlinkState {
                    target: target_owned,
                    _heap_charge: charge,
                }),
            },
            tmpfile_linkable: AtomicBool::new(false),
            parent: RwLock::new(None),
            self_weak: spin::Once::new(),
            retirement: None,
            allocation_owner: None,
            memfd_seals: None,
            mount_quota: committed_quota,
        })
        .map_err(|_| FsError::NoSpace)?;
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        // Set symlink size to target path length
        inode.meta.write().size = target_len;
        Ok(inode)
    }

    /// Look up a child entry in directory
    fn lookup_child(&self, name: &str) -> Result<Arc<RamFsInode>, FsError> {
        match &self.kind {
            NodeKind::Dir { state, .. } => state
                .read()
                .entries
                .get(name)
                .map(|entry| entry.child.target().clone())
                .ok_or(FsError::NotFound),
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => Err(FsError::NotDir),
        }
    }

    /// Add a child entry to directory
    fn add_child(&self, name: &str, child: Arc<RamFsInode>) -> Result<(), FsError> {
        // Validate name
        if name.is_empty() || name.len() > 255 || name.contains('/') {
            return Err(FsError::NameTooLong);
        }
        if name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        let prepared_parent = if child.is_dir() {
            Some(self.parent_record(name)?)
        } else {
            None
        };
        let edge = Edge::try_new(
            child.clone(),
            self.retirement.as_ref().ok_or(FsError::NotDir)?,
        )?;

        match &self.kind {
            NodeKind::Dir {
                next_cookie, state, ..
            } => {
                // Key bytes and any new map backing are reserved
                // and allocated while detached and without a directory spin
                // lock held. Revalidate under the write lock before the
                // allocation-free publication step; retry if a nonstandard
                // direct caller changed capacity outside the topology mutex.
                loop {
                    let (needs_growth, owner) = {
                        let state = state.read();
                        if state.entries.contains_key(name) {
                            return Err(FsError::Exists);
                        }
                        let need_entries = state.entries.len() == state.entries.capacity();
                        let need_cookie = (state.cookie_order.is_some()
                            || !state.inserts_at_end(name))
                            && state.cookie_order_capacity() <= state.entries.len();
                        (
                            need_entries || need_cookie,
                            state.heap_charge.growth_owner(),
                        )
                    };
                    let prepared_key = PreparedDirectoryKey::try_new(name, owner.clone())?;
                    let prepared_backing = if needs_growth {
                        // A direct add revalidates the live owner under the write
                        // lock, so only keep the detached backing here.
                        prepare_directory_growth_for_name(self, Some(name), None, owner.clone())?
                            .backing
                    } else {
                        None
                    };

                    let mut state = state.write();
                    if state.entries.contains_key(name) {
                        return Err(FsError::Exists);
                    }
                    let current_target =
                        state.entries.len().checked_add(1).ok_or(FsError::NoSpace)?;
                    let needs_cookie = state.cookie_order.is_some() || !state.inserts_at_end(name);
                    let entries_ok =
                        match prepared_backing.as_ref().and_then(|p| p.backing.as_ref()) {
                            Some(backing) => backing.capacity() >= current_target,
                            None => state.entries.capacity() >= current_target,
                        };
                    let cookie_ok = !needs_cookie
                        || match prepared_backing
                            .as_ref()
                            .filter(|p| p.cookie_order.is_some())
                        {
                            Some(p) => p.cookie_capacity() >= current_target,
                            None => state.cookie_order_capacity() >= current_target,
                        };
                    if !entries_ok || !cookie_ok {
                        drop(state);
                        drop(prepared_key);
                        drop(prepared_backing);
                        continue;
                    }

                    if next_cookie.load(Ordering::Relaxed) == u32::MAX {
                        return Err(FsError::NoSpace);
                    }
                    let transfer = DirectoryOwnerTransfer::prepare(self, &state, owner)?;
                    transfer.commit(self, &mut state);
                    commit_directory_insert(
                        next_cookie,
                        &mut state,
                        prepared_key,
                        prepared_backing,
                        edge,
                    )?;
                    *child.parent.write() = prepared_parent;
                    break;
                }

                // Update parent directory timestamps
                let mut meta = self.meta.write();
                let now = TimeSpec::now();
                meta.mtime = now;
                meta.ctime = now;

                Ok(())
            }
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => Err(FsError::NotDir),
        }
    }

    /// Get directory entry count
    fn child_count(&self) -> usize {
        match &self.kind {
            NodeKind::Dir { state, .. } => state.read().entries.len(),
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => 0,
        }
    }

    /// Increment link count
    fn inc_nlink(&self) {
        let mut meta = self.meta.write();
        meta.nlink += 1;
        meta.ctime = TimeSpec::now();
    }

    /// Decrement link count
    fn dec_nlink(&self) {
        let mut meta = self.meta.write();
        if meta.nlink > 0 {
            meta.nlink -= 1;
        }
        meta.ctime = TimeSpec::now();
    }

    /// Update ctime without changing other metadata
    fn touch_ctime(&self) {
        self.meta.write().ctime = TimeSpec::now();
    }

    /// Update mtime+ctime (a directory was structurally modified). M0-6 slice 2: the
    /// atomic rename path mutates the raw `entries` map directly (bypassing
    /// add_child/remove_child), so it must touch the parent dir timestamps itself.
    fn touch_mtime_ctime(&self) {
        let mut meta = self.meta.write();
        let now = TimeSpec::now();
        meta.mtime = now;
        meta.ctime = now;
    }

    /// Borrow the raw directory `entries` lock so the atomic rename can hold
    /// a SINGLE spanning write guard across the whole transaction (the self-locking
    /// add_child/remove_child each take their own lock — a two-lock atomicity gap that
    /// allowed a half-mutation when an insert failed after a remove). Returns None for files.
    fn dir_entries(&self) -> Option<&RwLock<DirectoryState>> {
        match &self.kind {
            NodeKind::Dir { state, .. } => Some(state),
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => None,
        }
    }

    fn dir_next_cookie(&self) -> Option<&AtomicU32> {
        match &self.kind {
            NodeKind::Dir { next_cookie, .. } => Some(next_cookie),
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => None,
        }
    }

    /// Reject mutations through an open handle to an unlinked directory.
    fn ensure_attached_dir(&self) -> Result<(), FsError> {
        let NodeKind::Dir { detached, .. } = &self.kind else {
            return Err(FsError::NotDir);
        };
        if detached.load(Ordering::Acquire) {
            return Err(FsError::NotFound);
        }
        Ok(())
    }

    fn mark_detached_dir(&self) {
        let NodeKind::Dir { detached, .. } = &self.kind else {
            unreachable!("detaching a non-directory");
        };
        detached.store(true, Ordering::Release);
    }
}

/// Serialize every RAMFS topology mutation. This is the authority
/// for directory emptiness, detach, and ancestry, so callers never need to nest
/// a child `entries` lock under a parent lock. It also linearizes the detached
/// tombstone with mutations through retained directory handles.
static RAMFS_TOPOLOGY_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Under the spanning lock, bind the manager's DAC/sticky/LSM decision (made
/// on `expected_src_ino` / `expected_dest_ino`) to the inode actually moved. A concurrent
/// create/unlink could swap a name between the manager's revalidation and this lock; if the
/// identity no longer matches, fail closed (PermDenied) rather than mutate an unauthorized
/// inode.
fn verify_rename_identity(
    inode: &Arc<RamFsInode>,
    dest: &Option<Arc<RamFsInode>>,
    expected_src_ino: u64,
    expected_dest_ino: Option<u64>,
) -> Result<(), FsError> {
    if inode.ino() != expected_src_ino {
        return Err(FsError::PermDenied);
    }
    match (dest.as_ref().map(|d| d.ino()), expected_dest_ino) {
        (Some(now), Some(exp)) if now == exp => Ok(()),
        (None, None) => Ok(()),
        _ => Err(FsError::PermDenied),
    }
}

/// The rename commit decision, computed UNDER the spanning lock from the
/// source inode + the (optional) destination inode, so the type/emptiness/noreplace checks
/// and the move are one atomic observation (no TOCTOU between the check and the mutation).
enum RenameDecision {
    /// Source and destination are the SAME inode — nothing to do.
    NoOp,
    /// Destination is absent — plain move.
    Move,
    /// Destination exists and will be overwritten (the victim is recovered from the
    /// commit insert's return value, under the same held lock).
    Replace,
}

/// Decide the rename outcome from the source inode and destination slot read under
/// the parent guard. Directory emptiness is the topology-locked preflight result.
fn rename_decide(
    inode: &Arc<RamFsInode>,
    inode_is_dir: bool,
    dest: Option<Arc<RamFsInode>>,
    dest_dir_empty: Option<bool>,
    noreplace: bool,
    old_parent: &RamFsInode,
    new_parent: &RamFsInode,
) -> Result<RenameDecision, FsError> {
    match dest {
        None => Ok(RenameDecision::Move),
        Some(existing) => {
            // RENAME_NOREPLACE rejects ANY existing destination NAME, even the
            // same inode (Linux gates the flag in may_create/vfs_rename BEFORE the
            // source==target no-op). Hoisted ABOVE the ptr_eq no-op so a self-target
            // renameat2(RENAME_NOREPLACE) returns EEXIST, not 0.
            if noreplace {
                return Err(FsError::Exists);
            }
            // Renaming an entry onto itself (same inode) is a no-op (without NOREPLACE).
            if Arc::ptr_eq(inode, &existing) {
                return Ok(RenameDecision::NoOp);
            }
            // Overwriting either parent would orphan or cycle the
            // subtree. Reject it by identity, independent of lexical path checks.
            let ep: *const RamFsInode = Arc::as_ptr(&existing);
            if core::ptr::eq(ep, old_parent as *const RamFsInode)
                || core::ptr::eq(ep, new_parent as *const RamFsInode)
            {
                return Err(FsError::Invalid);
            }
            if existing.is_dir() {
                // A directory may only be replaced by a directory, and only if empty.
                if !inode_is_dir {
                    return Err(FsError::IsDir);
                }
                // Emptiness was sampled before parent write locks
                // under RAMFS_TOPOLOGY_LOCK. Do not nest a child read here.
                if dest_dir_empty != Some(true) {
                    return Err(FsError::NotEmpty);
                }
            } else if inode_is_dir {
                // A file may not be replaced by a directory.
                return Err(FsError::NotDir);
            }
            Ok(RenameDecision::Replace)
        }
    }
}

/// Post-commit nlink / timestamp fixups (separate `meta` locks; run AFTER the spanning
/// `entries` guard(s) are released — lock order is always entries -> meta).
fn rename_apply_accounting(
    old_parent: &RamFsInode,
    new_parent: &RamFsInode,
    inode: &Arc<RamFsInode>,
    inode_is_dir: bool,
    victim: &Option<Arc<RamFsInode>>,
    same_parent: bool,
) {
    if let Some(victim) = victim {
        // An evicted directory removes its `..` link from the (new) parent.
        if victim.is_dir() {
            new_parent.dec_nlink();
        }
        victim.dec_nlink();
    }
    // A directory moved across parents re-homes its `..` link.
    if inode_is_dir && !same_parent {
        old_parent.dec_nlink();
        new_parent.inc_nlink();
    }
    inode.touch_ctime();
    old_parent.touch_mtime_ctime();
    if !same_parent {
        new_parent.touch_mtime_ctime();
    }
}

impl RamFsInode {
    fn append_write_inner(
        &self,
        data_in: &[u8],
        direct_align: Option<usize>,
        eof_align: Option<u64>,
        max_file_size: Option<u64>,
    ) -> Result<Option<(usize, u64)>, FsError> {
        if let Some(align) = direct_align {
            if !data_in.is_empty() && !data_in.len().is_multiple_of(align) {
                return Err(FsError::Invalid);
            }
        }
        if let Some(align) = eof_align {
            if align == 0 {
                return Err(FsError::Invalid);
            }
        }
        match &self.kind {
            NodeKind::File { state: state_lock } => {
                let charge_cgroup_id = kernel_core::process::current_cgroup_id().unwrap_or(0);
                if charge_cgroup_id != 0 && !data_in.is_empty() {
                    self.ensure_registered_for_cgroup_reparent()?;
                }
                // Lock file data (inode-level) for atomic EOF + RLIMIT_FSIZE + write
                let (mut state, data_in) = loop {
                    let guard = state_lock.write();
                    let off = guard.len();
                    if let Some(align) = direct_align {
                        if !data_in.is_empty() && !off.is_multiple_of(align as u64) {
                            return Err(FsError::Invalid);
                        }
                    }
                    if let Some(align) = eof_align {
                        if !data_in.is_empty() && !off.is_multiple_of(align) {
                            return Err(FsError::Io);
                        }
                    }
                    // Enforce memfd write/grow seals BEFORE RLIMIT_FSIZE clamping
                    // so sealed memfds return EPERM instead of EFBIG + SIGXFSZ.
                    if let Some(ref seal_lock) = self.memfd_seals {
                        let seals = seal_lock.lock().seals;
                        if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
                            return Err(FsError::NotPermitted);
                        }
                        if !data_in.is_empty() && (seals & F_SEAL_GROW) != 0 {
                            return Err(FsError::NotPermitted);
                        }
                    }
                    let slice = if let Some(limit) = max_file_size {
                        let Some(allowed) = crate::traits::rlimit_fsize_clamp_len(
                            limit,
                            off,
                            data_in.len(),
                            direct_align,
                        ) else {
                            return Ok(None);
                        };
                        &data_in[..allowed]
                    } else {
                        data_in
                    };
                    if !slice.is_empty() && self.swapped_pages.load(Ordering::Acquire) > 0 {
                        let end = off
                            .checked_add(slice.len() as u64)
                            .ok_or(FsError::Invalid)?;
                        let start_pg = off / RAMFS_PAGE_SIZE as u64;
                        let end_pg = end.div_ceil(RAMFS_PAGE_SIZE as u64);
                        if let Some(swapped_idx) = guard.first_swapped_in_range(start_pg, end_pg) {
                            drop(guard);
                            self.swap_in_single_page(swapped_idx)?;
                            continue;
                        }
                    }
                    break (guard, slice);
                };
                let offset = state.len();
                let required_len = offset
                    .checked_add(data_in.len() as u64)
                    .ok_or(FsError::Invalid)?;
                if required_len > i64::MAX as u64 {
                    return Err(FsError::Invalid);
                }

                // Enforce memfd write/grow seals atomically under FileState write lock.
                if let Some(ref seal_lock) = self.memfd_seals {
                    let seals = seal_lock.lock().seals;
                    if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                    if required_len > offset && (seals & F_SEAL_GROW) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                }

                let mut grew_pages = false;
                if !data_in.is_empty() {
                    let pages_before = state.allocated_pages();
                    let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                    let end_pg = required_len.div_ceil(RAMFS_PAGE_SIZE as u64);
                    state.ensure_pages_allocated(
                        start_pg,
                        end_pg,
                        self.mount_quota.as_deref(),
                        charge_cgroup_id,
                    )?;
                    let pages_after = state.allocated_pages();
                    if pages_after != pages_before {
                        self.allocated_pages
                            .store(pages_after as u64, Ordering::Release);
                        grew_pages = true;
                    }

                    // Write data at EOF
                    self.claim_provisional_fault_range(start_pg, end_pg);
                    self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                    state.write_slice(offset, data_in);
                    state.len = required_len;
                    self.publish_write_to_page_cache(offset, data_in);

                    // Update metadata
                    let mut meta = self.meta.write();
                    meta.size = state.len();
                    let now = TimeSpec::now();
                    meta.mtime = now;
                    meta.ctime = now;
                    self.cached_write_ms.store(u64::MAX, Ordering::Release);
                }
                drop(state);
                if grew_pages {
                    self.ensure_registered_for_swap();
                }

                Ok(Some((data_in.len(), required_len)))
            }
            NodeKind::CharDevice { rdev, .. } => match crate::devfs::decode_linux_dev(*rdev) {
                (1, 3) | (1, 5) | (1, 8) | (1, 9) => Ok(Some((data_in.len(), 0))),
                (1, 7) => Err(FsError::NoSpace),
                (5, 0) | (5, 1) => {
                    crate::devfs::write_console_inode_bytes(data_in, false).map(|n| Some((n, 0)))
                }
                _ => Err(FsError::NoDevice),
            },
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::Symlink { .. } | NodeKind::Fifo { .. } | NodeKind::Socket { .. } => {
                Err(FsError::Invalid)
            }
        }
    }
}

/// Release quota when file inode is dropped
impl Drop for RamFsInode {
    fn drop(&mut self) {
        #[cfg(test)]
        if RECORD_DROP_STACK.load(Ordering::Relaxed) {
            let sample = 0u8;
            let address = &sample as *const u8 as usize;
            DROP_STACK_LOW.fetch_min(address, Ordering::Relaxed);
            DROP_STACK_HIGH.fetch_max(address, Ordering::Relaxed);
        }
        InodeRegistry::retire(
            &TMPFS_SWAP_REGISTRY,
            self.swap_slot.load(Ordering::Relaxed),
            self,
        );
        InodeRegistry::retire(
            &RAMFS_CGROUP_REGISTRY,
            self.cgroup_slot.load(Ordering::Relaxed),
            self,
        );
        // Purge in-memory xattrs and retire fs-notify watches only when
        // the inode itself is truly reclaimed (last link and last open handle gone).
        crate::xattr::purge_inode_xattrs(self.fs_id, self.ino);
        kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, self.ino);
        // Retire any resident page-cache pages before dropping file data.
        if self.has_cached_pages.load(Ordering::Acquire) && self.cache_id != 0 {
            mm::PAGE_CACHE.retire_inode(self.cache_id);
        }
        // Release byte and inode quota when inode is freed
        match &self.kind {
            NodeKind::File { state } => {
                let state = state.read();
                let allocated = state.allocated_bytes();
                if allocated > 0 {
                    if let Some(ref q) = self.mount_quota {
                        q.release_bytes(allocated);
                    }
                    quota_release(allocated);
                }
            }
            NodeKind::Symlink { state } => {
                let state = state.read();
                if !state.target.is_empty() {
                    if let Some(ref q) = self.mount_quota {
                        q.release_bytes(state.target.len());
                    }
                    quota_release(state.target.len());
                }
            }
            NodeKind::Dir { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => {}
        }
        if let Some(ref q) = self.mount_quota {
            q.release_inode();
        }
    }
}

impl Inode for RamFsInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let meta = self.meta.read();
        let rdev = match &self.kind {
            NodeKind::CharDevice { rdev, .. } => *rdev as u32,
            _ => 0,
        };
        let blocks = match &self.kind {
            NodeKind::File { .. } => self
                .allocated_pages
                .load(Ordering::Acquire)
                .saturating_mul((RAMFS_PAGE_SIZE / 512) as u64),
            _ => (meta.size + 511) / 512,
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: meta.mode,
            nlink: meta.nlink,
            uid: meta.uid,
            gid: meta.gid,
            rdev,
            size: meta.size,
            blksize: 4096,
            blocks,
            atime: meta.atime,
            mtime: meta.mtime,
            ctime: meta.ctime,
        })
    }

    #[inline]
    fn stat_into_vfs(
        &self,
        out: &mut kernel_core::VfsStat,
    ) -> Result<(), kernel_core::SyscallError> {
        let meta = self.meta.read();
        let blocks = match &self.kind {
            NodeKind::File { .. } => self
                .allocated_pages
                .load(Ordering::Acquire)
                .saturating_mul((RAMFS_PAGE_SIZE / 512) as u64),
            _ => (meta.size + 511) / 512,
        };
        if meta.size > i64::MAX as u64 || blocks > i64::MAX as u64 {
            return Err(kernel_core::SyscallError::EOVERFLOW);
        }
        let rdev = match &self.kind {
            NodeKind::CharDevice { rdev, .. } => *rdev,
            _ => 0,
        };
        out.dev = self.fs_id;
        out.ino = self.ino;
        out.nlink = u64::from(meta.nlink);
        out.mode = meta.mode.to_raw();
        out.uid = meta.uid;
        out.gid = meta.gid;
        out.pad0 = 0;
        out.rdev = rdev;
        out.size = meta.size as i64;
        out.blksize = 4096;
        out.blocks = blocks as i64;
        out.atime_sec = meta.atime.sec;
        out.atime_nsec = meta.atime.nsec;
        out.mtime_sec = meta.mtime.sec;
        out.mtime_nsec = meta.mtime.nsec;
        out.ctime_sec = meta.ctime.sec;
        out.ctime_nsec = meta.ctime.nsec;
        out.unused0 = 0;
        out.unused1 = 0;
        out.unused2 = 0;
        Ok(())
    }

    #[inline]
    fn stat_is_leaf_safe(&self) -> bool {
        !self.is_console_device()
    }

    #[inline]
    fn dac_meta(&self) -> Result<crate::traits::DacMeta, FsError> {
        let ug = self.dac_uid_gid.load(Ordering::Acquire);
        let perm = self.dac_perm.load(Ordering::Acquire);
        Ok(crate::traits::DacMeta {
            perm,
            uid: (ug >> 32) as u32,
            gid: ug as u32,
        })
    }

    #[inline]
    fn open_stat(&self) -> Result<crate::traits::OpenStat, FsError> {
        let file_type = match &self.kind {
            NodeKind::File { .. } => FileType::Regular,
            NodeKind::Dir { .. } => FileType::Directory,
            NodeKind::Symlink { .. } => FileType::Symlink,
            NodeKind::Fifo { .. } => FileType::Fifo,
            NodeKind::Socket { .. } => FileType::Socket,
            NodeKind::CharDevice { .. } => FileType::CharDevice,
        };
        Ok(crate::traits::OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type,
            dac: self.dac_meta()?,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if matches!(self.kind, NodeKind::Dir { .. }) {
            if flags.is_writable() {
                return Err(FsError::IsDir);
            }
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }

        if let NodeKind::Fifo { channel, .. } = &self.kind {
            if flags.is_path() {
                let inode: Arc<dyn Inode> = self;
                return Ok(prepared.finalize(inode, flags, false));
            }
            let prepared = prepared.try_reserve_extra()?;
            let end = FifoEnd::open(Arc::clone(channel), flags)?;
            let inode: Arc<dyn Inode> = self;
            return prepared.finalize_fifo(inode, flags, end);
        }

        if matches!(self.kind, NodeKind::Socket { .. }) {
            if flags.is_path() {
                let inode: Arc<dyn Inode> = self;
                return Ok(prepared.finalize(inode, flags, false));
            }
            // Linux ABI: open(2) on an S_IFSOCK inode fails with ENXIO.
            return Err(FsError::NoDevice);
        }

        if let NodeKind::CharDevice { rdev, .. } = &self.kind {
            if flags.is_path() {
                let inode: Arc<dyn Inode> = self;
                return Ok(prepared.finalize(inode, flags, false));
            }
            let (major, minor) = crate::devfs::decode_linux_dev(*rdev);
            return match (major, minor) {
                // Standard virtual character devices (/dev/null, zero, full, random, urandom, console).
                (1, 3 | 5 | 7 | 8 | 9) | (5, 1) => {
                    let inode: Arc<dyn Inode> = self;
                    Ok(prepared.finalize(inode, flags, false))
                }
                // /dev/tty (5, 0): bind to caller's controlling terminal.
                (5, 0) => {
                    let pid = kernel_core::current_pid().ok_or(FsError::NoDevice)?;
                    let proc_arc = kernel_core::get_process(pid).ok_or(FsError::NoDevice)?;
                    let (ctty_raw, caller_sid) = {
                        let proc = proc_arc.lock();
                        (proc.thread_group.ctty_raw(), proc.thread_group.sid())
                    };
                    if ctty_raw == kernel_core::process::ThreadGroup::CTTY_NONE {
                        return Err(FsError::NoDevice);
                    }
                    if ctty_raw >= 2 {
                        let prepared = prepared.try_reserve_extra()?;
                        let endpoint =
                            kernel_core::pty::open_slave_by_generation(ctty_raw, caller_sid)
                                .map_err(crate::devpts::syscall_to_fs_error)?;
                        let inode: Arc<dyn Inode> = self;
                        return prepared.finalize_pty(inode, flags, endpoint);
                    }
                    let inode: Arc<dyn Inode> = self;
                    Ok(prepared.finalize(inode, flags, false))
                }
                // /dev/ptmx (5, 2): allocate a new PTY master endpoint.
                (5, 2) => {
                    let mut prepared = prepared;
                    let binding = prepared.take_devpts_binding();
                    let (fs, parent_mount, parent_inode, ptmx_inode, ptmx_track, bind_mount) =
                        match binding {
                            crate::traits::DevPtsOpenBinding::Instance {
                                fs,
                                parent_mount,
                                parent_inode,
                                ptmx_inode,
                                ptmx_track,
                                bind_mount,
                            } => (
                                fs,
                                parent_mount,
                                parent_inode,
                                ptmx_inode,
                                ptmx_track,
                                bind_mount,
                            ),
                            crate::traits::DevPtsOpenBinding::Error(err) => return Err(err),
                            crate::traits::DevPtsOpenBinding::SingleFileParent { .. }
                            | crate::traits::DevPtsOpenBinding::Unbound => {
                                return Err(FsError::NoSuchDevice)
                            }
                        };
                    let prepared = prepared.try_reserve_extra()?;
                    let (uid, gid) = crate::context::ptmx_owner(
                        kernel_core::current_pid().ok_or(FsError::PermDenied)?,
                    )?;
                    let endpoint = fs.allocate_master_external(
                        uid,
                        gid,
                        parent_mount,
                        parent_inode,
                        ptmx_inode,
                        ptmx_track,
                        bind_mount,
                    )?;
                    let inode: Arc<dyn Inode> = self;
                    prepared.finalize_pty(inode, flags, endpoint)
                }
                // Unknown device numbers (including OverlayFS 0:0 whiteouts) fail closed with ENXIO.
                _ => Err(FsError::NoDevice),
            };
        }

        let inode: Arc<dyn Inode> = self;
        let prepared = if flags.is_writable() && !flags.is_path() {
            let guard = crate::traits::InodeWriteGuard::try_acquire(&inode)?;
            prepared.with_inode_write_guard(Some(guard))
        } else {
            prepared
        };
        Ok(prepared.finalize(inode, flags, true))
    }

    fn is_dir(&self) -> bool {
        matches!(self.kind, NodeKind::Dir { .. })
    }

    fn is_file(&self) -> bool {
        matches!(self.kind, NodeKind::File { .. })
    }

    fn is_symlink(&self) -> bool {
        matches!(self.kind, NodeKind::Symlink { .. })
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match &self.kind {
            NodeKind::Dir { state, .. } => {
                let state = state.read();
                let entries = &state.entries;

                // Handle "." and ".." at offsets 0 and 1
                if offset == 0 {
                    return Ok(Some((
                        1,
                        DirEntry {
                            // Fallible even for a 1-byte literal — a small
                            // allocation still aborts on an exhausted heap, and
                            // "bounded" is not the same property as "fallible".
                            name: crate::types::try_dirent_name(".")?,
                            ino: self.ino,
                            file_type: FileType::Directory,
                        },
                    )));
                }
                if offset == 1 {
                    // ".." points to self for root, otherwise would need parent reference
                    return Ok(Some((
                        2,
                        DirEntry {
                            name: crate::types::try_dirent_name("..")?,
                            ino: self.ino,
                            file_type: FileType::Directory,
                        },
                    )));
                }

                // Real entries carry stable monotonic cookies >= 2 (Linux `simple_offset`).
                // When `cookie_order` is `None`, `entries` is already sorted ascending by
                // cookie; otherwise `cookie_order` provides the O(log N) sorted index.
                let min_cookie = offset as u64;
                let slice = entries.as_slice();
                let entry = if let Some(order) = state.cookie_order.as_deref() {
                    let idx = order.partition_point(|&(cookie, _)| (cookie as u64) < min_cookie);
                    order.get(idx).map(|&(cookie, entry_idx)| {
                        let (name, dir_entry) = &slice[entry_idx as usize];
                        debug_assert_eq!(dir_entry.cookie, cookie);
                        (name, dir_entry)
                    })
                } else {
                    let idx = slice.partition_point(|(_, e)| (e.cookie as u64) < min_cookie);
                    slice.get(idx).map(|(name, dir_entry)| (name, dir_entry))
                };

                match entry {
                    Some((name, dir_entry)) => {
                        let inode = dir_entry.child.target();
                        let next_cookie = (dir_entry.cookie as u64)
                            .checked_add(1)
                            .and_then(|v| usize::try_from(v).ok())
                            .ok_or(FsError::Invalid)?;
                        let file_type = match &inode.kind {
                            NodeKind::Dir { .. } => FileType::Directory,
                            NodeKind::Symlink { .. } => FileType::Symlink,
                            NodeKind::Fifo { .. } => FileType::Fifo,
                            NodeKind::Socket { .. } => FileType::Socket,
                            NodeKind::CharDevice { .. } => FileType::CharDevice,
                            NodeKind::File { .. } => FileType::Regular,
                        };
                        Ok(Some((
                            next_cookie,
                            DirEntry {
                                // attacker-influenced length — the old
                                // String::clone aborted the kernel on OOM.
                                name: crate::types::try_dirent_name(name)?,
                                ino: inode.ino,
                                file_type,
                            },
                        )))
                    }
                    None => Ok(None),
                }
            }
            NodeKind::File { .. }
            | NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => Err(FsError::NotDir),
        }
    }

    fn find_child_name_by_ino(&self, target_ino: u64) -> Option<Result<Option<String>, FsError>> {
        let NodeKind::Dir { state, .. } = &self.kind else {
            return Some(Err(FsError::NotDir));
        };
        let guard = state.read();
        for (name, dir_entry) in guard.entries.as_slice() {
            if dir_entry.child.target().ino == target_ino {
                return Some(crate::types::try_dirent_name(name).map(Some));
            }
        }
        Some(Ok(None))
    }

    fn contains_child_ino(&self, target_ino: u64) -> Option<bool> {
        let NodeKind::Dir { state, .. } = &self.kind else {
            return Some(false);
        };
        let guard = state.read();
        Some(
            guard
                .entries
                .as_slice()
                .iter()
                .any(|(_, dir_entry)| dir_entry.child.target().ino == target_ino),
        )
    }

    fn collect_child_dirs(
        &self,
        max_dirs: usize,
        out: &mut alloc::collections::VecDeque<Arc<dyn Inode>>,
    ) -> Option<Result<(), FsError>> {
        let NodeKind::Dir { state, .. } = &self.kind else {
            return Some(Ok(()));
        };
        if max_dirs == 0 {
            return Some(Ok(()));
        }
        let guard = state.read();
        let mut pushed = 0usize;
        for (_, dir_entry) in guard.entries.as_slice() {
            if pushed >= max_dirs {
                break;
            }
            let child = dir_entry.child.target();
            if matches!(child.kind, NodeKind::Dir { .. }) {
                if out.try_reserve(1).is_err() {
                    return Some(Err(FsError::NoMem));
                }
                // lint-fallible: PREALLOCATED(out.try_reserve(1) immediately above)
                out.push_back(Arc::clone(child) as Arc<dyn Inode>);
                pushed += 1;
            }
        }
        Some(Ok(()))
    }

    fn supports_dirent64_batch(&self) -> bool {
        matches!(self.kind, NodeKind::Dir { .. })
    }

    fn direct_io_align(&self) -> Option<usize> {
        if matches!(self.kind, NodeKind::File { .. }) {
            Some(512)
        } else {
            None
        }
    }

    fn readdir_dirent64_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        const HEADER: usize = kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET;
        const DT_REG: u8 = 8;
        const DT_DIR: u8 = 4;
        const DT_LNK: u8 = 10;
        const DT_FIFO: u8 = 1;
        const DT_SOCK: u8 = 12;

        let NodeKind::Dir { state, .. } = &self.kind else {
            return Some(Err(FsError::NotDir));
        };

        if i64::try_from(start_offset.saturating_add(2)).is_err() {
            return None;
        }
        let mut pos = 0usize;
        let mut offset = start_offset;
        let write_rec = |dst: &mut [core::mem::MaybeUninit<u8>],
                         pos: &mut usize,
                         ino: u64,
                         next: usize,
                         d_type: u8,
                         name: &[u8]|
         -> Result<bool, FsError> {
            let next_cookie = i64::try_from(next).map_err(|_| FsError::Invalid)?;
            let reclen = (HEADER + name.len() + 1 + 7) & !7;
            if reclen > u16::MAX as usize {
                return Err(FsError::Invalid);
            }
            if *pos == 0 && reclen > dst.len() {
                return Err(FsError::Invalid);
            }
            if *pos + reclen > dst.len() {
                return Ok(false);
            }
            // SAFETY: `*pos + reclen <= dst.len()`; we initialize every single
            // byte in `[0..reclen)` (header + name + NUL + alignment padding).
            // Since `reclen = (19 + name.len() + 1 + 7) & !7 >= 24`, the trailing
            // NUL+padding spans 1..=8 bytes, so zeroing the final 8-byte word
            // first covers all trailing zero bytes in one store with no `memset`.
            unsafe {
                let p = dst.as_mut_ptr().add(*pos).cast::<u8>();
                core::ptr::write_unaligned(p.add(reclen - 8).cast::<u64>(), 0u64);
                core::ptr::write_unaligned(p.cast::<u64>(), ino);
                core::ptr::write_unaligned(p.add(8).cast::<i64>(), next_cookie);
                core::ptr::write_unaligned(p.add(16).cast::<u16>(), reclen as u16);
                p.add(18).write(d_type);
                let nlen = name.len();
                let np = name.as_ptr();
                let dp = p.add(HEADER);
                if nlen <= 8 {
                    for i in 0..nlen {
                        dp.add(i).write(*np.add(i));
                    }
                } else {
                    // lint-repr-c-copy: allow (raw filename bytes)
                    core::ptr::copy_nonoverlapping(np, dp, nlen);
                }
            }
            *pos += reclen;
            Ok(true)
        };

        let state = state.read();
        if offset == 0 {
            match write_rec(dst, &mut pos, self.ino, 1, DT_DIR, b".") {
                Ok(true) => offset = 1,
                Ok(false) => return Some(Ok((pos, offset))),
                Err(e) => return Some(Err(e)),
            }
        }
        if offset == 1 {
            match write_rec(dst, &mut pos, self.ino, 2, DT_DIR, b"..") {
                Ok(true) => offset = 2,
                Ok(false) => return Some(Ok((pos, offset))),
                Err(e) => return Some(Err(e)),
            }
        }
        let inode_d_type = |inode: &RamFsInode| -> u8 {
            match &inode.kind {
                NodeKind::Dir { .. } => DT_DIR,
                NodeKind::Symlink { .. } => DT_LNK,
                NodeKind::Fifo { .. } => DT_FIFO,
                NodeKind::Socket { .. } => DT_SOCK,
                NodeKind::CharDevice { .. } => 2, // DT_CHR
                NodeKind::File { .. } => DT_REG,
            }
        };
        let min_cookie = offset as u64;
        let slice = state.entries.as_slice();
        if let Some(order) = state.cookie_order.as_deref() {
            let start_idx = order.partition_point(|&(cookie, _)| (cookie as u64) < min_cookie);
            for &(cookie, entry_idx) in &order[start_idx..] {
                let (name, dir_entry) = &slice[entry_idx as usize];
                debug_assert_eq!(dir_entry.cookie, cookie);
                let next = match (cookie as u64)
                    .checked_add(1)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    Some(n) => n,
                    None => return Some(Err(FsError::Invalid)),
                };
                let inode = dir_entry.child.target();
                match write_rec(
                    dst,
                    &mut pos,
                    inode.ino,
                    next,
                    inode_d_type(inode),
                    name.as_bytes(),
                ) {
                    Ok(true) => offset = next,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        } else {
            let start_idx = slice.partition_point(|(_, e)| (e.cookie as u64) < min_cookie);
            for (name, dir_entry) in &slice[start_idx..] {
                let next = match (dir_entry.cookie as u64)
                    .checked_add(1)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    Some(n) => n,
                    None => return Some(Err(FsError::Invalid)),
                };
                let inode = dir_entry.child.target();
                match write_rec(
                    dst,
                    &mut pos,
                    inode.ino,
                    next,
                    inode_d_type(inode),
                    name.as_bytes(),
                ) {
                    Ok(true) => offset = next,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        }
        Some(Ok((pos, offset)))
    }

    fn readdir_dirent_legacy_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        // Linux x86-64 `struct linux_dirent`:
        //   0..8:   d_ino (u64)
        //   8..16:  d_off (i64)
        //   16..18: d_reclen (u16, 8-byte aligned)
        //   18..:   d_name (NUL-terminated) + zero padding + d_type (u8 at reclen - 1)
        const HEADER: usize = 18;
        const DT_REG: u8 = 8;
        const DT_DIR: u8 = 4;
        const DT_LNK: u8 = 10;
        const DT_FIFO: u8 = 1;
        const DT_SOCK: u8 = 12;

        let NodeKind::Dir { state, .. } = &self.kind else {
            return Some(Err(FsError::NotDir));
        };

        if i64::try_from(start_offset.saturating_add(2)).is_err() {
            return None;
        }
        let mut pos = 0usize;
        let mut offset = start_offset;
        let write_rec = |dst: &mut [core::mem::MaybeUninit<u8>],
                         pos: &mut usize,
                         ino: u64,
                         next: usize,
                         d_type: u8,
                         name: &[u8]|
         -> Result<bool, FsError> {
            let next_cookie = i64::try_from(next).map_err(|_| FsError::Invalid)?;
            let raw_len = HEADER
                .checked_add(name.len())
                .and_then(|v| v.checked_add(2))
                .ok_or(FsError::Invalid)?;
            let reclen = (raw_len + 7) & !7;
            if reclen > u16::MAX as usize {
                return Err(FsError::Invalid);
            }
            if *pos == 0 && reclen > dst.len() {
                return Err(FsError::Invalid);
            }
            if *pos + reclen > dst.len() {
                return Ok(false);
            }
            // SAFETY: `*pos + reclen <= dst.len()`; we initialize every single
            // byte in `[0..reclen)` (header + name + NUL + zero pad + d_type).
            // Since `reclen = (18 + name.len() + 2 + 7) & !7 >= 24`, trailing
            // NUL + pad + d_type spans 2..=9 bytes, so zeroing `[reclen-8..reclen)`
            // before writing the header/name and writing NUL at `18 + name.len()`
            // covers every padding byte without calling `memset`.
            unsafe {
                let p = dst.as_mut_ptr().add(*pos).cast::<u8>();
                core::ptr::write_unaligned(p.add(reclen - 8).cast::<u64>(), 0u64);
                core::ptr::write_unaligned(p.cast::<u64>(), ino);
                core::ptr::write_unaligned(p.add(8).cast::<i64>(), next_cookie);
                core::ptr::write_unaligned(p.add(16).cast::<u16>(), reclen as u16);
                let nlen = name.len();
                let np = name.as_ptr();
                let dp = p.add(HEADER);
                if nlen <= 8 {
                    for i in 0..nlen {
                        dp.add(i).write(*np.add(i));
                    }
                } else {
                    // lint-repr-c-copy: allow (raw filename bytes)
                    core::ptr::copy_nonoverlapping(np, dp, nlen);
                }
                dp.add(nlen).write(0);
                p.add(reclen - 1).write(d_type);
            }
            *pos += reclen;
            Ok(true)
        };

        let state = state.read();
        if offset == 0 {
            match write_rec(dst, &mut pos, self.ino, 1, DT_DIR, b".") {
                Ok(true) => offset = 1,
                Ok(false) => return Some(Ok((pos, offset))),
                Err(e) => return Some(Err(e)),
            }
        }
        if offset == 1 {
            match write_rec(dst, &mut pos, self.ino, 2, DT_DIR, b"..") {
                Ok(true) => offset = 2,
                Ok(false) => return Some(Ok((pos, offset))),
                Err(e) => return Some(Err(e)),
            }
        }
        let inode_d_type = |inode: &RamFsInode| -> u8 {
            match &inode.kind {
                NodeKind::Dir { .. } => DT_DIR,
                NodeKind::Symlink { .. } => DT_LNK,
                NodeKind::Fifo { .. } => DT_FIFO,
                NodeKind::Socket { .. } => DT_SOCK,
                NodeKind::CharDevice { .. } => 2, // DT_CHR
                NodeKind::File { .. } => DT_REG,
            }
        };
        let min_cookie = offset as u64;
        let slice = state.entries.as_slice();
        if let Some(order) = state.cookie_order.as_deref() {
            let start_idx = order.partition_point(|&(cookie, _)| (cookie as u64) < min_cookie);
            for &(cookie, entry_idx) in &order[start_idx..] {
                let (name, dir_entry) = &slice[entry_idx as usize];
                debug_assert_eq!(dir_entry.cookie, cookie);
                let next = match (cookie as u64)
                    .checked_add(1)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    Some(n) => n,
                    None => return Some(Err(FsError::Invalid)),
                };
                let inode = dir_entry.child.target();
                match write_rec(
                    dst,
                    &mut pos,
                    inode.ino,
                    next,
                    inode_d_type(inode),
                    name.as_bytes(),
                ) {
                    Ok(true) => offset = next,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        } else {
            let start_idx = slice.partition_point(|(_, e)| (e.cookie as u64) < min_cookie);
            for (name, dir_entry) in &slice[start_idx..] {
                let next = match (dir_entry.cookie as u64)
                    .checked_add(1)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    Some(n) => n,
                    None => return Some(Err(FsError::Invalid)),
                };
                let inode = dir_entry.child.target();
                match write_rec(
                    dst,
                    &mut pos,
                    inode.ino,
                    next,
                    inode_d_type(inode),
                    name.as_bytes(),
                ) {
                    Ok(true) => offset = next,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        }
        Some(Ok((pos, offset)))
    }

    fn is_fsync_eligible(&self) -> bool {
        matches!(
            self.kind,
            NodeKind::File { .. } | NodeKind::Dir { .. } | NodeKind::Symlink { .. }
        )
    }

    #[inline]
    fn size_and_is_file_fast(&self) -> Option<(u64, bool)> {
        let size = self.meta.read().size;
        Some((size, matches!(self.kind, NodeKind::File { .. })))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        match &self.kind {
            NodeKind::File { state: state_lock } => {
                let state = loop {
                    let guard = state_lock.read();
                    if offset >= guard.len() {
                        return Ok(0); // EOF
                    }
                    let available = guard.len() - offset;
                    let to_read = (buf.len() as u64).min(available) as usize;
                    if to_read > 0 && self.swapped_pages.load(Ordering::Acquire) > 0 {
                        let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                        let end_pg = (offset + to_read as u64).div_ceil(RAMFS_PAGE_SIZE as u64);
                        if let Some(swapped_idx) = guard.first_swapped_in_range(start_pg, end_pg) {
                            drop(guard);
                            self.swap_in_single_page(swapped_idx)?;
                            continue;
                        }
                    }
                    break guard;
                };

                let available = state.len() - offset;
                let to_read = (buf.len() as u64).min(available) as usize;
                if !self.has_cached_pages.load(Ordering::Acquire) || self.cache_id == 0 {
                    state.read_slice(offset, &mut buf[..to_read]);
                } else {
                    // Prefer resident PageCacheEntry frames so `read(2)`
                    // observes live `MAP_SHARED` writes immediately.
                    let mut done = 0usize;
                    while done < to_read {
                        let cursor = offset + done as u64;
                        let page_index = cursor / mm::PAGE_SIZE as u64;
                        let page_off = (cursor % mm::PAGE_SIZE as u64) as usize;
                        let chunk = (to_read - done).min(mm::PAGE_SIZE - page_off);
                        let mut copied_from_cache = false;
                        if let Some(page) = mm::PAGE_CACHE.find_get_page(self.cache_id, page_index)
                        {
                            if page.is_uptodate() {
                                #[cfg(not(any(test, feature = "host_harness")))]
                                {
                                    let virt = (page.physical_address()
                                        + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                                        as *const u8;
                                    unsafe {
                                        core::ptr::copy_nonoverlapping(
                                            virt.add(page_off),
                                            buf[done..].as_mut_ptr(),
                                            chunk,
                                        );
                                    }
                                    copied_from_cache = true;
                                }
                            }
                            page.put();
                        }
                        if !copied_from_cache {
                            state.read_slice(cursor, &mut buf[done..done + chunk]);
                        }
                        done += chunk;
                    }
                }

                // Update atime (optional, can be skipped for performance)
                // self.meta.write().atime = TimeSpec::now();

                Ok(to_read)
            }
            NodeKind::Symlink { state } => {
                // Read symlink target (for readlink syscall)
                let state = state.read();
                let target_bytes = state.target.as_bytes();
                let offset = usize::try_from(offset).map_err(|_| FsError::Invalid)?;

                if offset >= target_bytes.len() {
                    return Ok(0); // EOF
                }

                let available = target_bytes.len() - offset;
                let to_read = buf.len().min(available);
                buf[..to_read].copy_from_slice(&target_bytes[offset..offset + to_read]);

                Ok(to_read)
            }
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::CharDevice { rdev, .. } => match crate::devfs::decode_linux_dev(*rdev) {
                (1, 3) => Ok(0),
                (1, 5) | (1, 7) => {
                    buf.fill(0);
                    Ok(buf.len())
                }
                (1, 8) | (1, 9) => {
                    if !buf.is_empty() {
                        match security::rng::fill_random(buf) {
                            Ok(()) => {}
                            Err(security::rng::RngError::FipsBlocked) => {
                                return Err(FsError::NotPermitted);
                            }
                            Err(security::rng::RngError::NotInitialized) => {
                                security::rng::init_global().map_err(|_| FsError::Again)?;
                                security::rng::fill_random(buf).map_err(|_| FsError::Io)?;
                            }
                            Err(_) => return Err(FsError::Io),
                        }
                    }
                    Ok(buf.len())
                }
                (5, 0) | (5, 1) => {
                    kernel_core::pty::check_console_job_control(true)
                        .map_err(crate::devpts::syscall_to_fs_error)?;
                    if !kernel_core::process::console_input_allowed() {
                        return Err(FsError::NotPermitted);
                    }
                    Ok(drivers::keyboard_read(buf))
                }
                _ => Err(FsError::NoDevice),
            },
            NodeKind::Fifo { .. } | NodeKind::Socket { .. } => Err(FsError::Seek),
        }
    }

    #[inline]
    fn read_at_with_commit(
        &self,
        offset: u64,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        if let NodeKind::CharDevice { rdev, .. } = &self.kind {
            if matches!(crate::devfs::decode_linux_dev(*rdev), (5, 0) | (5, 1)) {
                kernel_core::pty::check_console_job_control(true)
                    .map_err(crate::devpts::syscall_to_fs_error)?;
                if !kernel_core::process::console_input_allowed() {
                    return Err(FsError::NotPermitted);
                }
                return drivers::keyboard::try_begin_read(None)
                    .ok_or(FsError::Again)?
                    .read_buf_with_commit(buf, commit);
            }
        }
        let count = RamFsInode::read_at(self, offset, buf)?;
        if count > 0 {
            commit(&buf[..count])?;
        }
        Ok(count)
    }

    fn read_at_uninit(
        &self,
        offset: u64,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Result<usize, FsError> {
        match &self.kind {
            NodeKind::File { state: state_lock } => {
                let state = loop {
                    let guard = state_lock.read();
                    if offset >= guard.len() {
                        return Ok(0);
                    }
                    let available = guard.len() - offset;
                    let to_read = (dst.len() as u64).min(available) as usize;
                    if to_read > 0 && self.swapped_pages.load(Ordering::Acquire) > 0 {
                        let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                        let end_pg = (offset + to_read as u64).div_ceil(RAMFS_PAGE_SIZE as u64);
                        if let Some(swapped_idx) = guard.first_swapped_in_range(start_pg, end_pg) {
                            drop(guard);
                            self.swap_in_single_page(swapped_idx)?;
                            continue;
                        }
                    }
                    break guard;
                };
                let to_read = (dst.len() as u64).min(state.len() - offset) as usize;
                if !self.has_cached_pages.load(Ordering::Acquire) || self.cache_id == 0 {
                    state.read_uninit(offset, &mut dst[..to_read]);
                    return Ok(to_read);
                }
                let mut done = 0usize;
                while done < to_read {
                    let cursor = offset + done as u64;
                    let page_index = cursor / mm::PAGE_SIZE as u64;
                    let page_off = (cursor % mm::PAGE_SIZE as u64) as usize;
                    let chunk = (to_read - done).min(mm::PAGE_SIZE - page_off);
                    let mut copied_from_cache = false;
                    if let Some(page) = mm::PAGE_CACHE.find_get_page(self.cache_id, page_index) {
                        if page.is_uptodate() {
                            #[cfg(not(any(test, feature = "host_harness")))]
                            {
                                let virt = (page.physical_address()
                                    + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                                    as *const u8;
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        virt.add(page_off),
                                        dst.as_mut_ptr().cast::<u8>().add(done),
                                        chunk,
                                    );
                                }
                                copied_from_cache = true;
                            }
                        }
                        page.put();
                    }
                    if !copied_from_cache {
                        state.read_uninit(cursor, &mut dst[done..done + chunk]);
                    }
                    done += chunk;
                }
                Ok(to_read)
            }
            NodeKind::Symlink { state } => {
                let state = state.read();
                let target_bytes = state.target.as_bytes();
                let offset = usize::try_from(offset).map_err(|_| FsError::Invalid)?;
                if offset >= target_bytes.len() {
                    return Ok(0);
                }
                let to_read = dst.len().min(target_bytes.len() - offset);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        target_bytes.as_ptr().add(offset),
                        dst.as_mut_ptr().cast::<u8>(),
                        to_read,
                    );
                }
                Ok(to_read)
            }
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::CharDevice { rdev, .. } => match crate::devfs::decode_linux_dev(*rdev) {
                (1, 3) => Ok(0),
                (1, 5) | (1, 7) => {
                    unsafe {
                        core::ptr::write_bytes(dst.as_mut_ptr().cast::<u8>(), 0, dst.len());
                    }
                    Ok(dst.len())
                }
                (1, 8) | (1, 9) => {
                    let mut done = 0usize;
                    let mut tmp = [0u8; 256];
                    while done < dst.len() {
                        let n = (dst.len() - done).min(tmp.len());
                        match security::rng::fill_random(&mut tmp[..n]) {
                            Ok(()) => {}
                            Err(security::rng::RngError::FipsBlocked) => {
                                return Err(FsError::NotPermitted);
                            }
                            Err(security::rng::RngError::NotInitialized) => {
                                security::rng::init_global().map_err(|_| FsError::Again)?;
                                security::rng::fill_random(&mut tmp[..n])
                                    .map_err(|_| FsError::Io)?;
                            }
                            Err(_) => return Err(FsError::Io),
                        }
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                tmp.as_ptr(),
                                dst.as_mut_ptr().cast::<u8>().add(done),
                                n,
                            );
                        }
                        done += n;
                    }
                    Ok(dst.len())
                }
                (5, 0) | (5, 1) => {
                    kernel_core::pty::check_console_job_control(true)
                        .map_err(crate::devpts::syscall_to_fs_error)?;
                    if !kernel_core::process::console_input_allowed() {
                        return Err(FsError::NotPermitted);
                    }
                    let mut tmp = [0u8; 256];
                    let cap = dst.len().min(tmp.len());
                    let n = drivers::keyboard_read(&mut tmp[..cap]);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            tmp.as_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            n,
                        );
                    }
                    Ok(n)
                }
                _ => Err(FsError::NoDevice),
            },
            NodeKind::Fifo { .. } | NodeKind::Socket { .. } => Err(FsError::Seek),
        }
    }

    fn write_at(&self, offset: u64, data_in: &[u8]) -> Result<usize, FsError> {
        match &self.kind {
            NodeKind::File { state: state_lock } => {
                let required_len = offset
                    .checked_add(data_in.len() as u64)
                    .ok_or(FsError::Invalid)?;
                if required_len > i64::MAX as u64 {
                    return Err(FsError::Invalid);
                }
                let charge_cgroup_id = kernel_core::process::current_cgroup_id().unwrap_or(0);
                if charge_cgroup_id != 0 && !data_in.is_empty() {
                    self.ensure_registered_for_cgroup_reparent()?;
                }
                let mut state = loop {
                    let guard = state_lock.write();
                    if !data_in.is_empty() && self.swapped_pages.load(Ordering::Acquire) > 0 {
                        let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                        let end_pg = required_len.div_ceil(RAMFS_PAGE_SIZE as u64);
                        if let Some(swapped_idx) = guard.first_swapped_in_range(start_pg, end_pg) {
                            drop(guard);
                            self.swap_in_single_page(swapped_idx)?;
                            continue;
                        }
                    }
                    break guard;
                };
                let current_len = state.len();

                // Enforce memfd write/grow seals atomically under FileState write lock.
                if let Some(ref seal_lock) = self.memfd_seals {
                    let seals = seal_lock.lock().seals;
                    if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                    if !data_in.is_empty()
                        && required_len > current_len
                        && (seals & F_SEAL_GROW) != 0
                    {
                        return Err(FsError::NotPermitted);
                    }
                }

                let mut grew_pages = false;
                if !data_in.is_empty() {
                    let pages_before = state.allocated_pages();
                    let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                    let end_pg = required_len.div_ceil(RAMFS_PAGE_SIZE as u64);
                    state.ensure_pages_allocated(
                        start_pg,
                        end_pg,
                        self.mount_quota.as_deref(),
                        charge_cgroup_id,
                    )?;
                    let pages_after = state.allocated_pages();
                    if pages_after != pages_before {
                        self.allocated_pages
                            .store(pages_after as u64, Ordering::Release);
                        grew_pages = true;
                    }

                    // Write data across 4 KiB sparse pages (in-place, no allocation)
                    self.claim_provisional_fault_range(start_pg, end_pg);
                    self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                    state.write_slice(offset, data_in);
                    if required_len > current_len {
                        state.len = required_len;
                    }
                    self.publish_write_to_page_cache(offset, data_in);

                    // Update metadata (skip `meta.write()` on same-ms in-place overwrites).
                    let now_ns = kernel_core::time::realtime_ns();
                    let now_ms = now_ns / 1_000_000;
                    if required_len > current_len
                        || self.cached_write_ms.load(Ordering::Acquire) != now_ms
                    {
                        let mut meta = self.meta.write();
                        meta.size = state.len();
                        let now = TimeSpec {
                            sec: (now_ns / 1_000_000_000) as i64,
                            nsec: (now_ns % 1_000_000_000) as i64,
                        };
                        meta.mtime = now;
                        meta.ctime = now;
                        self.cached_write_ms.store(now_ms, Ordering::Release);
                    }
                }
                drop(state);
                if grew_pages {
                    self.ensure_registered_for_swap();
                }

                Ok(data_in.len())
            }
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::Symlink { .. } => Err(FsError::Invalid), // Symlinks are immutable
            NodeKind::CharDevice { rdev, .. } => match crate::devfs::decode_linux_dev(*rdev) {
                (1, 3) | (1, 5) | (1, 8) | (1, 9) => Ok(data_in.len()),
                (1, 7) => Err(FsError::NoSpace),
                (5, 0) | (5, 1) => crate::devfs::write_console_inode_bytes(data_in, false),
                _ => Err(FsError::NoDevice),
            },
            NodeKind::Fifo { .. } | NodeKind::Socket { .. } => Err(FsError::Seek),
        }
    }

    fn write_at_nonblock(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if let NodeKind::CharDevice { rdev, .. } = &self.kind {
            if matches!(crate::devfs::decode_linux_dev(*rdev), (5, 0) | (5, 1)) {
                return crate::devfs::write_console_inode_bytes(data, true);
            }
        }
        self.write_at(offset, data)
    }

    #[inline]
    fn is_console_device(&self) -> bool {
        matches!(
            &self.kind,
            NodeKind::CharDevice { rdev, .. }
                if matches!(crate::devfs::decode_linux_dev(*rdev), (5, 0) | (5, 1))
        )
    }

    // Atomic append write with inode-level serialization
    fn check_write_seals(&self, offset: Option<u64>, len: usize) -> Result<(), FsError> {
        let Some(ref seal_lock) = self.memfd_seals else {
            return Ok(());
        };
        let seals = seal_lock.lock().seals;
        if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
            return Err(FsError::NotPermitted);
        }
        if len > 0 && (seals & F_SEAL_GROW) != 0 {
            match offset {
                None => return Err(FsError::NotPermitted),
                Some(off) => {
                    if let NodeKind::File { state: state_lock } = &self.kind {
                        let cur_size = state_lock.read().len();
                        if off.saturating_add(len as u64) > cur_size {
                            return Err(FsError::NotPermitted);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn append_write(&self, data_in: &[u8]) -> Result<(usize, u64), FsError> {
        self.append_write_inner(data_in, None, None, None)?
            .ok_or(FsError::FileTooBig)
    }

    fn append_write_aligned(&self, data_in: &[u8], align: u64) -> Result<(usize, u64), FsError> {
        self.append_write_inner(data_in, None, Some(align), None)?
            .ok_or(FsError::FileTooBig)
    }

    fn append_write_direct(&self, data: &[u8], _sync: bool) -> Result<(usize, u64), FsError> {
        self.append_write_inner(data, self.direct_io_align(), None, None)?
            .ok_or(FsError::FileTooBig)
    }

    fn append_write_limited(
        &self,
        data: &[u8],
        max_file_size: u64,
        direct_align: Option<usize>,
        _sync: bool,
    ) -> Result<Option<(usize, u64)>, FsError> {
        let align = direct_align.and_then(|_| self.direct_io_align());
        self.append_write_inner(data, align, None, Some(max_file_size))
    }

    fn check_acct_appendable(&self, record_len: u64) -> Result<(), FsError> {
        if let Some(ref seal_lock) = self.memfd_seals {
            let seals = seal_lock.lock().seals;
            if seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE | F_SEAL_GROW) != 0 {
                return Err(FsError::PermDenied);
            }
        }
        let NodeKind::File { state: state_lock } = &self.kind else {
            return Err(FsError::PermDenied);
        };
        let cur_len = state_lock.read().len();
        let required = cur_len.checked_add(record_len).ok_or(FsError::Invalid)?;
        if required > i64::MAX as u64 {
            return Err(FsError::Invalid);
        }
        Ok(())
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        match &self.kind {
            NodeKind::File { state: state_lock } => {
                // Linux MAX_LFS_FILESIZE cap; growing via truncate is sparse
                // (O(1), allocates zero backing pages).
                if len > i64::MAX as u64 {
                    return Err(FsError::Invalid);
                }

                if let Some(ref seal_lock) = self.memfd_seals {
                    let seals = seal_lock.lock().seals;
                    let cur_len = state_lock.read().len();
                    if len < cur_len && (seals & F_SEAL_SHRINK) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                    if len > cur_len && (seals & F_SEAL_GROW) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                }

                let first_discarded = len.div_ceil(RAMFS_PAGE_SIZE as u64);
                let _invalidation = self.invalidate_mmap_pages(first_discarded, u64::MAX)?;
                let mut state = loop {
                    let guard = state_lock.write();
                    let old_len = guard.len();
                    if len <= old_len
                        && len % RAMFS_PAGE_SIZE as u64 != 0
                        && self.swapped_pages.load(Ordering::Acquire) > 0
                    {
                        let tail_pg = len / RAMFS_PAGE_SIZE as u64;
                        if guard.is_page_swapped(tail_pg) {
                            drop(guard);
                            self.swap_in_single_page(tail_pg)?;
                            continue;
                        }
                    }
                    break guard;
                };
                let old_len = state.len();

                // Enforce memfd shrink/grow seals atomically under FileState write lock.
                if let Some(ref seal_lock) = self.memfd_seals {
                    let seals = seal_lock.lock().seals;
                    if len < old_len && (seals & F_SEAL_SHRINK) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                    if len > old_len && (seals & F_SEAL_GROW) != 0 {
                        return Err(FsError::NotPermitted);
                    }
                }

                self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                let pages_before = state.allocated_pages();
                let dropped_swapped = state.truncate_len(len, self.mount_quota.as_deref())?;
                let pages_after = state.allocated_pages();
                if pages_after < pages_before {
                    self.discard_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs discard race sequence)
                }
                self.allocated_pages
                    .store(pages_after as u64, Ordering::Release);
                if dropped_swapped > 0 {
                    let dropped = u32::try_from(dropped_swapped).unwrap_or(u32::MAX);
                    self.swapped_pages.fetch_sub(dropped, Ordering::AcqRel);
                }
                if len < old_len {
                    // The old partial tail can contain mapped stores past EOF.
                    // Clear those too before a retained slot can be reused.
                    let page_end = old_len.next_multiple_of(RAMFS_PAGE_SIZE as u64);
                    self.zero_page_cache_range(len, page_end, true);
                }

                // Update metadata
                let mut meta = self.meta.write();
                meta.size = len;
                let now = TimeSpec::now();
                meta.mtime = now;
                meta.ctime = now;
                self.cached_write_ms.store(u64::MAX, Ordering::Release);
                drop(meta);
                drop(state);

                if len < old_len {
                    let last_discarded = old_len.div_ceil(RAMFS_PAGE_SIZE as u64);
                    self.release_discarded_mmap_pages(first_discarded, last_discarded);
                }

                Ok(())
            }
            NodeKind::CharDevice { .. } => Ok(()),
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::Symlink { .. } | NodeKind::Fifo { .. } | NodeKind::Socket { .. } => {
                Err(FsError::Invalid)
            }
        }
    }

    fn fallocate(&self, mode: i32, offset: u64, len: u64) -> Result<(), FsError> {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
        const FALLOC_FL_ZERO_RANGE: i32 = 0x10;
        const FALLOC_FL_SUPPORTED: i32 =
            FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE | FALLOC_FL_ZERO_RANGE;

        if (mode & !FALLOC_FL_SUPPORTED) != 0 {
            return Err(FsError::OpNotSupp);
        }
        let keep_size = (mode & FALLOC_FL_KEEP_SIZE) != 0;
        let punch_hole = (mode & FALLOC_FL_PUNCH_HOLE) != 0;
        let zero_range = (mode & FALLOC_FL_ZERO_RANGE) != 0;
        if punch_hole && (!keep_size || zero_range) {
            return Err(FsError::OpNotSupp);
        }
        if len == 0 {
            return Err(FsError::Invalid);
        }

        match &self.kind {
            NodeKind::File { state: state_lock } => {
                let end_u64 = offset.checked_add(len).ok_or(FsError::Invalid)?;
                if end_u64 > i64::MAX as u64 {
                    return Err(FsError::Invalid);
                }
                if !punch_hole {
                    Self::check_fatal_signal()?;
                    return self.preallocate::<512>(
                        state_lock,
                        offset..end_u64,
                        keep_size,
                        zero_range,
                        || {
                            kernel_core::scheduler_hook::cond_resched();
                            Self::check_fatal_signal()
                        },
                    );
                }

                self.check_fallocate_seals(false)?;
                let punch_first = offset.div_ceil(RAMFS_PAGE_SIZE as u64);
                let punch_end = end_u64 / RAMFS_PAGE_SIZE as u64;
                let _invalidation = self.invalidate_mmap_pages(punch_first, punch_end)?;
                let mut state = loop {
                    let guard = state_lock.write();
                    self.check_fallocate_seals(false)?;
                    if self.swapped_pages.load(Ordering::Acquire) > 0 {
                        // Only partial head/tail edge pages need swap-in;
                        // full aligned interior pages are freed directly.
                        let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                        if offset % RAMFS_PAGE_SIZE as u64 != 0 && guard.is_page_swapped(start_pg) {
                            drop(guard);
                            self.swap_in_single_page(start_pg)?;
                            continue;
                        }
                        if end_u64 % RAMFS_PAGE_SIZE as u64 != 0 && guard.is_page_swapped(punch_end)
                        {
                            drop(guard);
                            self.swap_in_single_page(punch_end)?;
                            continue;
                        }
                    }
                    break guard;
                };
                self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                let pages_before = state.allocated_pages();
                let (punched, dropped_swapped) =
                    state.punch_hole(offset, end_u64, self.mount_quota.as_deref());
                let pages_after = state.allocated_pages();
                if pages_after < pages_before {
                    self.discard_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs discard race sequence)
                }
                if dropped_swapped > 0 {
                    let dropped = u32::try_from(dropped_swapped).unwrap_or(u32::MAX);
                    self.swapped_pages.fetch_sub(dropped, Ordering::AcqRel);
                }
                self.zero_page_cache_range(offset, end_u64, false);
                if punched {
                    self.update_fallocate_meta(state.len(), Some(pages_after as u64));
                } else {
                    self.allocated_pages
                        .store(pages_after as u64, Ordering::Release);
                }
                drop(state);
                self.release_discarded_mmap_pages(punch_first, punch_end);
                Ok(())
            }
            NodeKind::Dir { .. } => Err(FsError::IsDir),
            NodeKind::Fifo { .. } => Err(FsError::Pipe),
            NodeKind::Symlink { .. } | NodeKind::Socket { .. } | NodeKind::CharDevice { .. } => {
                Err(FsError::NotSupported)
            }
        }
    }

    fn seek_data(&self, offset: u64) -> Result<u64, FsError> {
        match &self.kind {
            NodeKind::File { state } => {
                let guard = state.read();
                let file_len = guard.len();
                if offset >= file_len {
                    return Err(FsError::NoDevice);
                }
                let state_res = guard.seek_data(offset).ok();
                let mut cache_res: Option<u64> = None;
                if self.has_cached_pages.load(Ordering::Acquire) && self.cache_id != 0 {
                    let start_pg = offset / mm::PAGE_SIZE as u64;
                    let last_pg = (file_len - 1) / mm::PAGE_SIZE as u64;
                    cache_res = mm::PAGE_CACHE
                        .inode_pages(self.cache_id, start_pg, last_pg)
                        .find(|page| page.is_dirty())
                        .map(|page| offset.max(page.index.saturating_mul(mm::PAGE_SIZE as u64)));
                }
                match (state_res, cache_res) {
                    (Some(a), Some(b)) => Ok(a.min(b)),
                    (Some(a), None) => Ok(a),
                    (None, Some(b)) => Ok(b),
                    (None, None) => Err(FsError::NoDevice),
                }
            }
            _ => {
                let size = self.stat()?.size;
                if offset >= size {
                    return Err(FsError::NoDevice);
                }
                Ok(offset)
            }
        }
    }

    fn seek_hole(&self, offset: u64) -> Result<u64, FsError> {
        match &self.kind {
            NodeKind::File { state } => {
                let guard = state.read();
                let file_len = guard.len();
                if offset >= file_len {
                    return Err(FsError::NoDevice);
                }
                if !self.has_cached_pages.load(Ordering::Acquire) || self.cache_id == 0 {
                    return guard.seek_hole(offset);
                }
                let start_pg = offset / RAMFS_PAGE_SIZE as u64;
                let end_pg = file_len.div_ceil(RAMFS_PAGE_SIZE as u64);
                let mut cur_pg = start_pg;
                while cur_pg < end_pg {
                    if guard.has_page(cur_pg) {
                        cur_pg = cur_pg.saturating_add(1);
                        continue;
                    }
                    let dirty_in_cache = mm::PAGE_CACHE
                        .find_get_page(self.cache_id, cur_pg)
                        .is_some_and(|p| {
                            let d = p.is_dirty();
                            p.put();
                            d
                        });
                    if dirty_in_cache {
                        cur_pg = cur_pg.saturating_add(1);
                    } else {
                        break;
                    }
                }
                if cur_pg == start_pg {
                    Ok(offset)
                } else {
                    Ok(cur_pg.saturating_mul(RAMFS_PAGE_SIZE as u64).min(file_len))
                }
            }
            _ => {
                let size = self.stat()?.size;
                if offset >= size {
                    return Err(FsError::NoDevice);
                }
                Ok(size)
            }
        }
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        let mut meta = self.meta.write();
        if let Some(mode) = attr.mode {
            // F_SEAL_EXEC prevents changing execute permission bits on a memfd.
            if let Some(ref seal_lock) = self.memfd_seals {
                if (seal_lock.lock().seals & F_SEAL_EXEC) != 0
                    && (mode & 0o111) != (meta.mode.perm & 0o111)
                {
                    return Err(FsError::NotPermitted);
                }
            }
            meta.mode.perm = mode & 0o7777;
        }
        if let Some(uid) = attr.uid {
            meta.uid = uid;
        }
        if let Some(gid) = attr.gid {
            meta.gid = gid;
        }
        if attr.clear_setid && !meta.mode.is_dir() {
            meta.mode.perm &= !0o6000;
        }
        self.dac_perm.store(meta.mode.perm, Ordering::Release);
        self.dac_uid_gid.store(
            ((meta.uid as u64) << 32) | (meta.gid as u64),
            Ordering::Release,
        );
        if let Some(atime) = attr.atime {
            meta.atime = atime;
        }
        if let Some(mtime) = attr.mtime {
            meta.mtime = mtime;
        }
        self.cached_write_ms.store(u64::MAX, Ordering::Release);
        meta.ctime = TimeSpec::now();
        Ok(())
    }

    fn mmap_fault_lock(&self) -> Option<&spin::Mutex<()>> {
        (self.mount_quota.is_some() && matches!(self.kind, NodeKind::File { .. }))
            .then_some(&self.mmap_invalidate)
    }

    fn mmap_prepare_fault(&self, index: u64) -> Result<bool, FsError> {
        let NodeKind::File { state } = &self.kind else {
            return Err(FsError::NotSupported);
        };
        let offset = index
            .checked_mul(RAMFS_PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        let cgroup = kernel_core::process::current_cgroup_id().unwrap_or(0);
        if cgroup != 0 {
            self.ensure_registered_for_cgroup_reparent()?;
        }
        let mut file = state.write();
        if offset >= file.len() {
            return Err(FsError::Invalid);
        }
        // The sparse file page is the single quota record. A second alias,
        // an ordinary write or later writeback must not charge it again.
        if file.has_page(index) {
            return Ok(false);
        }
        file.ensure_pages_allocated(index, index + 1, self.mount_quota.as_deref(), cgroup)?;
        self.allocated_pages
            .store(file.allocated_pages() as u64, Ordering::Release);
        self.provisional_fault_page.store(index, Ordering::Release);
        self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
        drop(file);
        self.ensure_registered_for_swap();
        Ok(true)
    }

    fn mmap_check_fault_range(&self, start_page: u64, page_count: usize) -> Result<(), FsError> {
        if page_count == 0 {
            return Ok(());
        }
        let NodeKind::File { state } = &self.kind else {
            return Err(FsError::NotSupported);
        };
        let end_page = start_page
            .checked_add(page_count as u64)
            .ok_or(FsError::Invalid)?;
        let last_offset = (end_page - 1)
            .checked_mul(RAMFS_PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        let file = state.read();
        if last_offset >= file.len() {
            return Err(FsError::Invalid);
        }
        self.check_allocation_limits(&file, start_page, end_page)
    }

    fn mmap_finish_fault(&self, index: u64, commit: bool) {
        if commit {
            let _ = self.provisional_fault_page.compare_exchange(
                index,
                u64::MAX,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            return;
        }
        let NodeKind::File { state } = &self.kind else {
            return;
        };
        let Some(offset) = index.checked_mul(RAMFS_PAGE_SIZE as u64) else {
            return;
        };
        let Some(end) = offset.checked_add(RAMFS_PAGE_SIZE as u64) else {
            return;
        };
        let mut file = state.write();
        // Preserve the page if a concurrent write_at/fallocate claimed it
        // after `mmap_prepare_fault` allocated this empty slot.
        if self
            .provisional_fault_page
            .compare_exchange(index, u64::MAX, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
        let pages_before = file.allocated_pages();
        let (_, dropped_swapped) = file.punch_hole(offset, end, self.mount_quota.as_deref());
        let pages_after = file.allocated_pages();
        if pages_after < pages_before {
            self.discard_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs discard race sequence)
        }
        self.allocated_pages
            .store(pages_after as u64, Ordering::Release);
        if dropped_swapped > 0 {
            let dropped = u32::try_from(dropped_swapped).unwrap_or(u32::MAX);
            self.swapped_pages.fetch_sub(dropped, Ordering::AcqRel);
        }
    }

    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        let state_lock = match &self.kind {
            NodeKind::File { state } => state,
            NodeKind::Dir { .. } => return Err(FsError::IsDir),
            NodeKind::Symlink { .. }
            | NodeKind::Fifo { .. }
            | NodeKind::Socket { .. }
            | NodeKind::CharDevice { .. } => return Err(FsError::NotSupported),
        };
        if self.cache_id == 0 {
            return Err(FsError::NotSupported);
        }
        self.has_cached_pages.store(true, Ordering::SeqCst);
        loop {
            let needs_swap_in = {
                let state = state_lock.read();
                state.is_page_swapped(page_index)
            };
            if needs_swap_in {
                self.swap_in_single_page(page_index)?;
            } else {
                break;
            }
        }
        let page_cache_owner = kernel_core::process::current_cgroup_id().unwrap_or(0);
        let alloc_pfn = mm::page_cache::alloc_page_cache_pfn;
        let fill = |page_entry: &mm::PageCacheEntry| {
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                let virt = (page_entry.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(virt, 0, mm::PAGE_SIZE);
                }
                let state = state_lock.read();
                if let Some(page_buf) = state.page_slice(page_index) {
                    let copy_len = page_buf.len().min(mm::PAGE_SIZE);
                    unsafe {
                        core::ptr::copy_nonoverlapping(page_buf.as_ptr(), virt, copy_len);
                    }
                }
                // Publish Uptodate while `state_lock.read()` is still held so any
                // concurrent `write_at`/`append_write` acquiring `state_lock.write()`
                // afterwards sees `is_uptodate() == true` and updates this frame in place.
                page_entry.set_state(mm::page_cache::PageState::Uptodate);
            }
            #[cfg(any(test, feature = "host_harness"))]
            {
                let _state = state_lock.read();
                page_entry.set_state(mm::page_cache::PageState::Uptodate);
            }
            Ok(())
        };

        let mut page = mm::page_cache::read_page(
            self.cache_id,
            page_index,
            page_cache_owner,
            |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
            kernel_core::cgroup::uncharge_memory,
            alloc_pfn,
            fill,
        );
        if page.is_none() {
            for _ in 0..4 {
                if mm::PAGE_CACHE.stats().nr_dirty == 0 {
                    break;
                }
                if kernel_core::bdi_flush::flush_dirty_for_reclaim() == 0 {
                    break;
                }
                page = mm::page_cache::read_page(
                    self.cache_id,
                    page_index,
                    page_cache_owner,
                    |cgroup_id, bytes| {
                        kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok()
                    },
                    kernel_core::cgroup::uncharge_memory,
                    alloc_pfn,
                    fill,
                );
                if page.is_some() {
                    break;
                }
            }
        }
        if page.is_none() {
            page = mm::page_cache::read_detached_page(
                self.cache_id,
                page_index,
                page_cache_owner,
                |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
                kernel_core::cgroup::uncharge_memory,
                alloc_pfn,
                fill,
            );
        }
        page.ok_or(FsError::NoMem)
    }

    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        _sync_to_disk: bool,
    ) -> Result<(), FsError> {
        let state_lock = match &self.kind {
            NodeKind::File { state } => state,
            _ => return Ok(()),
        };
        let page_start = page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        let charge_cgroup_id = kernel_core::process::current_cgroup_id().unwrap_or(0);
        if charge_cgroup_id != 0 {
            self.ensure_registered_for_cgroup_reparent()?;
        }
        let mut state = loop {
            let guard = state_lock.write();
            if page_start < guard.len() && guard.is_page_swapped(page_index) {
                drop(guard);
                self.swap_in_single_page(page_index)?;
                continue;
            }
            break guard;
        };
        // Sample dirty generation and snapshot the live frame while holding
        // `state_lock.write()` so concurrent unmaps serialize their `FileState`
        // updates and any later dirty mark survives via `clear_dirty_if_gen`.
        let snap_gen = page.dirty_generation();
        let mut tmp = [0u8; mm::PAGE_SIZE];
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let virt =
                (page.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET) as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(virt, tmp.as_mut_ptr(), mm::PAGE_SIZE);
            }
        }
        let mut grew_pages = false;
        if page_start < state.len() {
            let valid_len = (state.len() - page_start).min(mm::PAGE_SIZE as u64) as usize;
            if valid_len > 0 {
                // Keep sparse holes unallocated when syncing an all-zero page.
                // A tmpfs hole here has already been discarded. A delayed
                // flush from a retained cache pin must not recreate it.
                let needs_write = state.has_page(page_index)
                    || (self.mount_quota.is_none() && tmp[..valid_len].iter().any(|&b| b != 0));
                if needs_write {
                    let pages_before = state.allocated_pages();
                    state.ensure_pages_allocated(
                        page_index,
                        page_index.checked_add(1).ok_or(FsError::Invalid)?,
                        self.mount_quota.as_deref(),
                        charge_cgroup_id,
                    )?;
                    let pages_after = state.allocated_pages();
                    if pages_after != pages_before {
                        self.allocated_pages
                            .store(pages_after as u64, Ordering::Release);
                        grew_pages = true;
                    }
                    self.swap_write_seq.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (tmpfs swap race sequence)
                    state.write_slice(page_start, &tmp[..valid_len]);
                    let mut meta = self.meta.write();
                    let now = TimeSpec::now();
                    meta.mtime = now;
                    meta.ctime = now;
                    self.cached_write_ms.store(u64::MAX, Ordering::Release);
                }
            }
        }
        drop(state);
        if grew_pages {
            self.ensure_registered_for_swap();
        }
        if let Some(gen) = snap_gen {
            let _ = mm::PAGE_CACHE.clear_dirty_if_gen(page, gen);
        }
        Ok(())
    }

    fn get_seals(&self) -> Result<u32, FsError> {
        let seal_lock = self.memfd_seals.as_ref().ok_or(FsError::Invalid)?;
        Ok(seal_lock.lock().seals)
    }

    fn add_seals(&self, seals: u32) -> Result<(), FsError> {
        let seal_lock = self.memfd_seals.as_ref().ok_or(FsError::Invalid)?;
        if seals & !F_SEAL_ALL_KNOWN != 0 {
            return Err(FsError::Invalid);
        }
        // Serialize against concurrent write_at/append_write/truncate/chmod via
        // canonical lock order `FileState -> meta -> memfd_seals`.
        let _file_guard = match &self.kind {
            NodeKind::File { state } => Some(state.write()),
            _ => None,
        };
        let meta_guard = self.meta.read();
        let mut effective_seals = seals;
        // Linux `mm/memfd.c`: applying `F_SEAL_EXEC` on an executable memfd
        // (`mode & 0111 != 0`) automatically seals write/resize (`F_WX_SEALS`).
        if (effective_seals & F_SEAL_EXEC) != 0 && (meta_guard.mode.perm & 0o111) != 0 {
            effective_seals |= F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE;
        }
        let mut guard = seal_lock.lock();
        if guard.seals & F_SEAL_SEAL != 0 {
            return Err(FsError::NotPermitted);
        }
        if (effective_seals & F_SEAL_WRITE) != 0
            && (guard.seals & F_SEAL_WRITE) == 0
            && guard.writable_shared_maps > 0
        {
            return Err(FsError::Busy);
        }
        guard.seals |= effective_seals;
        Ok(())
    }

    fn has_writable_shared_mappings(&self) -> bool {
        self.writable_shared_maps.load(Ordering::SeqCst) > 0
    }

    fn try_get_write_access(&self) -> Result<(), FsError> {
        crate::traits::inode_write_count_try_get(&self.write_count)
    }

    fn put_write_access(&self) {
        crate::traits::inode_write_count_put(&self.write_count);
    }

    fn try_deny_write_access(&self) -> Result<(), FsError> {
        crate::traits::inode_write_count_try_deny(&self.write_count)
    }

    fn allow_write_access(&self) {
        crate::traits::inode_write_count_allow(&self.write_count);
    }

    fn is_write_denied(&self) -> bool {
        self.write_count.load(Ordering::SeqCst) < 0
    }

    fn pin_resident_for_loop(&self) -> Result<bool, FsError> {
        let NodeKind::File { state: state_lock } = &self.kind else {
            return Ok(false);
        };
        self.loop_backing_pins
            .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| c.checked_add(1))
            .map_err(|_| FsError::Busy)?;
        // Synchronize with any concurrent `swap_out_cold_pages` commit section
        // (which checks `loop_backing_pins == 0` under `state_lock.write()`
        // before installing `RamFsPage::Swapped`).
        {
            let _barrier = state_lock.write();
        }
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            if let Err(err) = self.recall_all_swapped_pages() {
                self.unpin_resident_for_loop();
                return Err(err);
            }
        }
        Ok(true)
    }

    fn unpin_resident_for_loop(&self) {
        let _ = self
            .loop_backing_pins
            .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| {
                Some(c.saturating_sub(1))
            });
    }

    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        if writable && self.is_write_denied() {
            return Err(FsError::Busy);
        }
        if let Some(ref seal_lock) = self.memfd_seals {
            let mut guard = seal_lock.lock();
            if writable {
                if guard.seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
                    return Err(FsError::NotPermitted);
                }
                guard.writable_shared_maps = guard
                    .writable_shared_maps
                    .checked_add(1)
                    .ok_or(FsError::NoMem)?;
            }
        }
        if writable {
            if self
                .writable_shared_maps
                .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| c.checked_add(1))
                .is_err()
            {
                if let Some(ref seal_lock) = self.memfd_seals {
                    let mut guard = seal_lock.lock();
                    guard.writable_shared_maps = guard.writable_shared_maps.saturating_sub(1);
                }
                return Err(FsError::NoMem);
            }
        }
        Ok(())
    }

    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        if let Some(ref seal_lock) = self.memfd_seals {
            let mut guard = seal_lock.lock();
            if guard.seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) != 0 {
                return Err(FsError::NotPermitted);
            }
            guard.writable_shared_maps = guard
                .writable_shared_maps
                .checked_add(1)
                .ok_or(FsError::NoMem)?;
        }
        if self
            .writable_shared_maps
            .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| c.checked_add(1))
            .is_err()
        {
            if let Some(ref seal_lock) = self.memfd_seals {
                let mut guard = seal_lock.lock();
                guard.writable_shared_maps = guard.writable_shared_maps.saturating_sub(1);
            }
            return Err(FsError::NoMem);
        }
        Ok(())
    }

    fn mmap_shared_detach_with_mode(&self, writable: bool) {
        if writable {
            let _ =
                self.writable_shared_maps
                    .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| {
                        Some(c.saturating_sub(1))
                    });
            if let Some(ref seal_lock) = self.memfd_seals {
                let mut guard = seal_lock.lock();
                guard.writable_shared_maps = guard.writable_shared_maps.saturating_sub(1);
            }
        }
    }

    fn mmap_shared_rollback_writable(&self) {
        let _ = self
            .writable_shared_maps
            .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| {
                Some(c.saturating_sub(1))
            });
        if let Some(ref seal_lock) = self.memfd_seals {
            let mut guard = seal_lock.lock();
            guard.writable_shared_maps = guard.writable_shared_maps.saturating_sub(1);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// RAM filesystem (backs both `ramfs` and `tmpfs` mounts with their distinct
/// filesystem name and Linux `statfs` magic).
pub struct RamFs {
    fs_id: u64,
    fs_name: &'static str,
    magic: i64,
    root: Arc<RamFsInode>,
    next_ino: AtomicU64,
    retirement: Arc<Retirement<RamFsInode>>,
    /// Per-mount byte and inode quotas (present on `tmpfs`, `None` on `ramfs`).
    mount_quota: Option<Arc<TmpfsQuota>>,
    /// Charge for the RamFs Arc allocation itself. The charged root inode has
    /// its own independent lifetime charge.
    _heap_charge: HeapCharge,
}

impl RamFs {
    const RAMFS_MAGIC: i64 = 0x8584_58f6_i64;
    const TMPFS_MAGIC: i64 = 0x0102_1994_i64;

    /// Create a new RAM filesystem with fully fallible, aggregate-admitted Arc
    /// publication. Boot callers may explicitly fail closed with `expect`.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        Self::try_new_with_root_attrs(0o755, 0, 0)
    }

    /// Create a fresh `ramfs` instance with explicit root directory permission
    /// mode and ownership (applied before the mount is published).
    pub fn try_new_with_root_attrs(mode: u32, uid: u32, gid: u32) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_kind("ramfs", Self::RAMFS_MAGIC, mode, uid, gid, None)
    }

    /// Create a fresh `tmpfs` instance with default per-mount byte/inode quotas,
    /// preserving `"tmpfs"` in `/proc/mounts` and `TMPFS_MAGIC` (`0x01021994`) in `statfs(2)`.
    pub fn try_new_tmpfs_with_root_attrs(
        mode: u32,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_tmpfs_with_options(mode, uid, gid, None, None)
    }

    /// Create a fresh `tmpfs` instance with explicit `size=` and `nr_inodes=` quotas.
    pub fn try_new_tmpfs_with_options(
        mode: u32,
        uid: u32,
        gid: u32,
        max_bytes: Option<usize>,
        max_inodes: Option<u64>,
    ) -> Result<Arc<Self>, FsError> {
        let max_total = runtime_max_total_bytes();
        // Linux `mm/shmem.c`: default tmpfs size is 50% of managed RAM
        // (preserving 32 MiB on 1x where percent base == 64 MiB).
        let default_bytes = (runtime_tmpfs_percent_base_bytes() / 2).min(max_total);
        let eff_bytes = match max_bytes {
            Some(0) => max_total,
            Some(b) => b.min(max_total),
            None => default_bytes,
        };
        let eff_inodes = match max_inodes {
            Some(0) => u64::MAX,
            Some(n) => n,
            None => DEFAULT_TMPFS_MAX_INODES,
        };
        let quota = TmpfsQuota::try_new(eff_bytes, eff_inodes)?;
        Self::try_new_with_kind("tmpfs", Self::TMPFS_MAGIC, mode, uid, gid, Some(quota))
    }

    /// Linux `MQUEUE_MAGIC` (`0x19800202`) for POSIX message-queue mounts (`/dev/mqueue`).
    pub const MQUEUE_MAGIC: i64 = 0x1980_0202;

    /// Construct a bounded POSIX `mqueue` mount instance (`mode=01777`, 1 MiB, 256 inodes).
    pub fn try_new_mqueue() -> Result<Arc<Self>, FsError> {
        let quota = TmpfsQuota::try_new(1024 * 1024, 256)?;
        Self::try_new_with_kind("mqueue", Self::MQUEUE_MAGIC, 0o1777, 0, 0, Some(quota))
    }

    fn try_new_with_kind(
        fs_name: &'static str,
        magic: i64,
        mode: u32,
        uid: u32,
        gid: u32,
        mount_quota: Option<Arc<TmpfsQuota>>,
    ) -> Result<Arc<Self>, FsError> {
        let fs_arc_bytes = heap_no_space(arc_charge_bytes::<Self>())?;
        let reservation = heap_no_space(try_reserve_heap(HeapClass::RamFs, fs_arc_bytes))?;
        let fs_id = crate::identity::allocate_fs_id()?;
        let retirement = Retirement::try_new(HeapClass::RamFs)?;
        let root = RamFsInode::new_dir(
            fs_id,
            1,
            (mode & 0o7777) as u16,
            uid,
            gid,
            &retirement,
            mount_quota.as_ref(),
        )?;
        let charge = heap_no_space(reservation.commit())?;

        Arc::try_new(Self {
            fs_id,
            fs_name,
            magic,
            root,
            next_ino: AtomicU64::new(2),
            retirement,
            mount_quota,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoSpace)
    }

    /// Allocate a new inode number (R112-2: overflow-safe)
    fn alloc_ino(&self) -> Result<u64, FsError> {
        self.next_ino
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| FsError::NoSpace)
    }

    /// Create an anonymous, unlinked `memfd_create(2)` regular-file inode
    /// backed by this RamFs instance's `fs_id` and `ino` space.
    pub fn create_memfd_inode(
        &self,
        allow_sealing: bool,
        noexec_seal: bool,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<RamFsInode>, FsError> {
        let ino = self.alloc_ino()?;
        RamFsInode::new_memfd(self.fs_id, ino, allow_sealing, noexec_seal, uid, gid)
    }

    /// Check a directory move under RAMFS_TOPOLOGY_LOCK, before locking
    /// either parent's entries. Only the destination's ancestry matters.
    /// Return the number of parent links traversed for regression checks.
    fn check_directory_move(
        &self,
        moved: &RamFsInode,
        destination: &RamFsInode,
    ) -> Result<usize, FsError> {
        if moved.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let mut current = destination
            .self_weak
            .get()
            .and_then(Weak::upgrade)
            .ok_or(FsError::NotFound)?;
        let mut checkpoint = current.clone();
        let mut hops = 0usize;
        loop {
            if core::ptr::eq(moved, current.as_ref()) {
                return Err(FsError::Invalid);
            }
            if Arc::ptr_eq(&current, &self.root) {
                return Ok(hops);
            }
            if current.fs_id != self.fs_id {
                return Err(FsError::CrossDev);
            }
            current.ensure_attached_dir()?;
            let next = current
                .parent
                .read()
                .as_ref()
                .and_then(|state| state.parent.upgrade())
                .ok_or(FsError::NotFound)?;
            // A broken parent cycle must fail without imposing a fixed
            // depth limit. Checkpoints at powers of two need constant space.
            if Arc::ptr_eq(&next, &checkpoint) {
                return Err(FsError::Invalid);
            }
            hops = hops.checked_add(1).ok_or(FsError::Invalid)?;
            if hops.is_power_of_two() {
                checkpoint = next.clone();
            }
            current = next;
        }
    }

    /// Downcast an Inode to RamFsInode
    fn downcast_inode<'a>(&self, inode: &'a Arc<dyn Inode>) -> Result<&'a RamFsInode, FsError> {
        inode
            .as_any()
            .downcast_ref::<RamFsInode>()
            .ok_or(FsError::Invalid)
    }
}

impl FileSystem for RamFs {
    /// RAM-backed and volatile; success says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn is_volatile_noop_fsync(&self) -> bool {
        true
    }

    fn supports_in_memory_xattr(&self) -> bool {
        true
    }

    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        true
    }

    fn is_inode_unlinked(&self, inode: &Arc<dyn Inode>) -> bool {
        let Ok(node) = self.downcast_inode(inode) else {
            return false;
        };
        matches!(
            &node.kind,
            NodeKind::Dir { detached, .. } if detached.load(Ordering::Acquire)
        )
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn directory_parent(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::DirectoryParent>, FsError> {
        let directory = self.downcast_inode(inode)?;
        let NodeKind::Dir { detached, .. } = &directory.kind else {
            return Err(FsError::NotDir);
        };
        let state = directory.parent.read();
        let Some(state) = state.as_ref() else {
            return if directory.ino == self.root.ino {
                Ok(None)
            } else {
                Err(FsError::NotFound)
            };
        };
        let parent = state
            .retained
            .as_ref()
            .map(|edge| edge.target().clone())
            .or_else(|| state.parent.upgrade())
            .ok_or(FsError::NotFound)?;
        Ok(Some(crate::traits::DirectoryParent {
            inode: parent,
            name: crate::types::try_dirent_name(state.name.as_str())?,
            attached: !detached.load(Ordering::Acquire),
        }))
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        self.fs_name
    }

    fn vfs_cache_mode(&self) -> crate::traits::VfsCacheMode {
        crate::traits::VfsCacheMode::WeakInode
    }

    fn supports_overlay_upper(&self) -> bool {
        true
    }

    fn supports_acct_target(&self) -> bool {
        true
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let (total_blocks, free_blocks, f_files, f_ffree) = if let Some(ref q) = self.mount_quota {
            let total = (q.max_bytes.div_ceil(4096)) as u64;
            let used = (q.used_bytes.load(Ordering::Acquire).div_ceil(4096)) as u64;
            let free = total.saturating_sub(used);
            let (files, free_files) = if q.max_inodes == u64::MAX {
                // Linux/POSIX convention: unlimited inodes report 0/0 in statfs.
                (0, 0)
            } else {
                let used_files = q.used_inodes.load(Ordering::Acquire);
                (q.max_inodes, q.max_inodes.saturating_sub(used_files))
            };
            (total, free, files, free_files)
        } else {
            let total = (runtime_max_total_bytes() / 4096) as u64;
            let used = (ramfs_bytes_used().div_ceil(4096)) as u64;
            let free = total.saturating_sub(used);
            let files = 65536u64;
            let free_files = files.saturating_sub(self.next_ino.load(Ordering::Relaxed));
            (total, free, files, free_files)
        };
        Ok(FsStat {
            f_type: self.magic,
            f_bsize: 4096,
            f_blocks: total_blocks,
            f_bfree: free_blocks,
            f_bavail: free_blocks,
            f_files,
            f_ffree,
            f_fsid: [self.fs_id as i32, (self.fs_id >> 32) as i32],
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }

    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        context.defer(&self.retirement)?;
        let parent = self.downcast_inode(parent)?;
        let target = self.downcast_inode(target)?;
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }
        if target.is_dir() {
            return Err(FsError::NotPermitted);
        }
        let target_arc = target
            .self_weak
            .get()
            .and_then(Weak::upgrade)
            .ok_or(FsError::Invalid)?;
        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        let was_unlinked = target.meta.read().nlink == 0;
        if was_unlinked && !target.tmpfile_linkable.load(Ordering::Acquire) {
            return Err(FsError::NotFound);
        }
        parent.add_child(name, target_arc)?;
        target.inc_nlink();
        if was_unlinked {
            target.tmpfile_linkable.store(false, Ordering::Release);
        }
        target.meta.write().ctime = TimeSpec::now();
        Ok(())
    }

    fn supports_tmpfile(&self) -> bool {
        true
    }

    fn create_tmpfile(
        &self,
        parent: &Arc<dyn Inode>,
        mode: FileMode,
        linkable: bool,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        context.defer(&self.retirement)?;
        let parent = self.downcast_inode(parent)?;
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }
        parent.ensure_attached_dir()?;

        let uid = context.uid;
        let parent_meta = parent.meta.read();
        let gid = if parent_meta.mode.perm & 0o2000 != 0 {
            parent_meta.gid
        } else {
            context.gid
        };
        drop(parent_meta);

        let ino = self.alloc_ino()?;
        let new_inode = RamFsInode::new_tmpfile_with_quota(
            self.fs_id,
            ino,
            mode.perm,
            uid,
            gid,
            linkable,
            self.mount_quota.as_ref(),
        )?;

        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        Ok(new_inode as Arc<dyn Inode>)
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let parent = self.downcast_inode(parent)?;
        let child = parent.lookup_child(name)?;
        Ok(child as Arc<dyn Inode>)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        context.defer(&self.retirement)?;
        let parent = self.downcast_inode(parent)?;

        // Check if parent is a directory
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }

        // Allocate inode number
        let ino = self.alloc_ino()?;

        // Get current process credentials for file ownership
        // New files are owned by the effective uid of the creating process
        let uid = context.uid;

        // For gid: respect setgid bit on parent directory
        // If parent has setgid (mode 02000), new files inherit parent's gid
        // Otherwise, use creating process's effective gid
        let parent_meta = parent.meta.read();
        let gid = if parent_meta.mode.perm & 0o2000 != 0 {
            // Setgid directory: inherit parent's gid
            parent_meta.gid
        } else {
            // Normal: use creator's egid
            context.gid
        };
        drop(parent_meta);

        // For directories in setgid parents, also set the setgid bit
        let final_perm = if mode.is_dir() {
            let parent_meta = parent.meta.read();
            if parent_meta.mode.perm & 0o2000 != 0 {
                mode.perm | 0o2000 // Propagate setgid bit to subdirectories
            } else {
                mode.perm
            }
        } else {
            mode.perm
        };

        // Create new inode based on type
        let new_inode = if mode.is_dir() {
            RamFsInode::new_dir(
                self.fs_id,
                ino,
                final_perm,
                uid,
                gid,
                &self.retirement,
                self.mount_quota.as_ref(),
            )?
        } else if mode.is_fifo() {
            RamFsInode::new_fifo(
                self.fs_id,
                ino,
                final_perm,
                uid,
                gid,
                self.mount_quota.as_ref(),
            )?
        } else if mode.is_socket() {
            RamFsInode::new_socket(
                self.fs_id,
                ino,
                final_perm,
                uid,
                gid,
                self.mount_quota.as_ref(),
            )?
        } else if mode.is_char_device() {
            RamFsInode::new_char_device(
                self.fs_id,
                ino,
                final_perm,
                uid,
                gid,
                0,
                self.mount_quota.as_ref(),
            )?
        } else {
            RamFsInode::new_file_with_quota(
                self.fs_id,
                ino,
                final_perm,
                uid,
                gid,
                self.mount_quota.as_ref(),
            )?
        };

        // Publication is serialized with detach, and retained
        // handles to an unlinked directory cannot acquire new children.
        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        parent.add_child(name, new_inode.clone())?;

        // If creating a directory, increment parent's nlink
        if mode.is_dir() {
            parent.inc_nlink();
        }

        Ok(new_inode as Arc<dyn Inode>)
    }

    fn mknod_device(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        rdev: u64,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if !mode.is_char_device() {
            return Err(FsError::NotSupported);
        }
        let parent = parent
            .as_any()
            .downcast_ref::<RamFsInode>()
            .ok_or(FsError::Invalid)?;
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }
        let ino = self.alloc_ino()?;
        let uid = context.uid;
        let parent_meta = parent.meta.read();
        let gid = if parent_meta.mode.perm & 0o2000 != 0 {
            parent_meta.gid
        } else {
            context.gid
        };
        drop(parent_meta);

        let new_inode = RamFsInode::new_char_device(
            self.fs_id,
            ino,
            mode.perm,
            uid,
            gid,
            rdev,
            self.mount_quota.as_ref(),
        )?;
        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        parent.add_child(name, new_inode.clone())?;
        Ok(new_inode as Arc<dyn Inode>)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        context.defer(&self.retirement)?;
        let parent = self.downcast_inode(parent)?;

        // Check if parent is a directory
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }
        // remove_child rejected "."/".."; the inlined remove below must keep doing so.
        if name == "." || name == ".." {
            return Err(FsError::Invalid);
        }

        // Serialize emptiness validation and detach without
        // parent/child lock coupling; read locks can participate in ABBA too.
        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        let entries = parent.dir_entries().ok_or(FsError::NotDir)?;
        let current = entries
            .read()
            .entries
            .get(name)
            .map(|entry| entry.child.target().clone())
            .ok_or(FsError::NotFound)?;

        // Bind the manager's authorization and POSIX type decision to this inode.
        if current.ino() != expected_ino {
            return Err(FsError::PermDenied);
        }
        match must_be_dir {
            Some(true) if !current.is_dir() => return Err(FsError::NotDir),
            Some(false) if current.is_dir() => return Err(FsError::IsDir),
            _ => {}
        }

        // No topology mutator can add a child while the mutex is
        // held. Observe the child with a transient lock, release it, then detach
        // from the parent. No parent/child lock nesting is required.
        if let NodeKind::Dir { state, .. } = &current.kind {
            if !state.read().entries.is_empty() {
                return Err(FsError::NotEmpty);
            }
        }

        // Try to compact only when empty or when capacity exceeds 2x target_len
        // (min 16) so oscillating link/unlink loops do not reallocate & copy the
        // entire directory map on every single unlink.
        let (needs_compact, target_len, has_cookie_order, owner) = {
            let state = entries.read();
            let target_len = state
                .entries
                .len()
                .checked_sub(1)
                .ok_or(FsError::NotFound)?;
            let cap = state.entries.capacity().max(state.cookie_order_capacity());
            let needs = target_len == 0 || cap > target_len.saturating_mul(2).max(16);
            let owner = if needs {
                state.heap_charge.owner()
            } else {
                None
            };
            (needs, target_len, state.cookie_order.is_some(), owner)
        };
        let prepared = if needs_compact {
            prepare_directory_compaction(target_len, has_cookie_order, owner)
        } else {
            None
        };
        let mut parent_state = entries.write();
        let removed = commit_directory_remove(&mut parent_state, name, prepared);
        let removed_ino = removed.ino();
        crate::devpts::notify_external_ptmx_unlink(
            self.fs_id,
            parent.ino(),
            name,
            removed_ino,
            false,
        );
        context.mark_leaf_tracker_notified(self.fs_id);
        drop(parent_state);

        // The raw-map remove bypassed remove_child (which updates the parent dir timestamps);
        // mirror it, exactly as the atomic rename path does (ramfs.rs ~:292).
        parent.touch_mtime_ctime();

        // If removing a directory, decrement parent's nlink
        if removed.is_dir() {
            parent.dec_nlink();
        }

        // Decrement the removed inode's nlink
        removed.dec_nlink();

        parent.retain_detached(removed);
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
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        context.defer(&self.retirement)?;
        let old_parent = self.downcast_inode(old_parent)?;
        let new_parent = self.downcast_inode(new_parent)?;
        if old_name == "." || old_name == ".." || new_name == "." || new_name == ".." {
            return Err(FsError::Invalid);
        }
        if new_name.is_empty()
            || new_name.len() > 255
            || new_name.contains('/')
            || new_name.contains('\0')
        {
            return Err(FsError::NameTooLong);
        }
        let _topology = RAMFS_TOPOLOGY_LOCK.lock();
        old_parent.ensure_attached_dir()?;
        new_parent.ensure_attached_dir()?;
        let same_parent = core::ptr::eq(old_parent, new_parent);
        let old_entries = old_parent.dir_entries().ok_or(FsError::NotDir)?;
        let new_entries = new_parent.dir_entries().ok_or(FsError::NotDir)?;
        let inode = old_parent.lookup_child(old_name)?;
        let dest = match new_parent.lookup_child(new_name) {
            Ok(dest) => Some(dest),
            Err(FsError::NotFound) => None,
            Err(error) => return Err(error),
        };
        verify_rename_identity(&inode, &dest, expected_src_ino, expected_dest_ino)?;
        let inode_is_dir = inode.is_dir();
        let dest_empty = dest
            .as_ref()
            .filter(|dest| dest.is_dir())
            .map(|dest| dest.child_count() == 0);
        let decision = rename_decide(
            &inode,
            inode_is_dir,
            dest.clone(),
            dest_empty,
            noreplace,
            old_parent,
            new_parent,
        )?;
        if matches!(decision, RenameDecision::NoOp) {
            return Ok(());
        }
        if inode_is_dir && !same_parent {
            self.check_directory_move(&inode, new_parent)?;
        }
        // All name, parent metadata, and destination capacity allocations precede
        // the first map mutation. Moving the source edge preserves its admitted
        // retirement box; replacement reuses the victim edge for retained `..`.
        let parent_record = if inode_is_dir {
            Some(new_parent.parent_record(new_name)?)
        } else {
            None
        };
        let is_move = matches!(decision, RenameDecision::Move);
        let new_owner = new_entries.read().heap_charge.growth_owner();
        let prepared_key = if is_move {
            Some(PreparedDirectoryKey::try_new(new_name, new_owner.clone())?)
        } else {
            None
        };
        let growth = if is_move {
            if same_parent {
                Some(prepare_directory_growth_for_name(
                    new_parent,
                    Some(new_name),
                    Some(old_name),
                    new_owner.clone(),
                )?)
            } else {
                Some(prepare_directory_growth_for_name(
                    new_parent,
                    Some(new_name),
                    None,
                    new_owner.clone(),
                )?)
            }
        } else {
            None
        };
        let old_compact = if same_parent && is_move {
            None
        } else {
            let (needs_compact, target, has_cookie_order, owner) = {
                let state = old_entries.read();
                let target = state
                    .entries
                    .len()
                    .checked_sub(1)
                    .ok_or(FsError::NotFound)?;
                let cap = state.entries.capacity().max(state.cookie_order_capacity());
                let needs = target == 0 || cap > target.saturating_mul(2).max(16);
                let owner = if needs {
                    state.heap_charge.owner()
                } else {
                    None
                };
                (needs, target, state.cookie_order.is_some(), owner)
            };
            if needs_compact {
                prepare_directory_compaction(target, has_cookie_order, owner)
            } else {
                None
            }
        };
        let victim = if same_parent {
            let dir_next_cookie = old_parent.dir_next_cookie().ok_or(FsError::NotDir)?;
            let mut state = old_entries.write();
            if is_move && dir_next_cookie.load(Ordering::Relaxed) == u32::MAX {
                return Err(FsError::NoSpace);
            }
            let new_backing = growth.and_then(|plan| plan.commit(new_parent, &mut state));
            let source = commit_directory_remove(&mut state, old_name, old_compact);
            let victim = if is_move {
                commit_directory_insert(
                    dir_next_cookie,
                    &mut state,
                    prepared_key.unwrap(),
                    new_backing,
                    source,
                )
                .expect("prepared RAMFS same-parent rename publication failed");
                None
            } else {
                Some(core::mem::replace(
                    &mut state
                        .entries
                        .get_mut(new_name)
                        .expect("validated RAMFS victim disappeared")
                        .child,
                    source,
                ))
            };
            crate::devpts::notify_external_ptmx_rename(
                self.fs_id,
                old_parent.ino(),
                old_name,
                new_parent.ino(),
                new_name,
                inode.ino(),
                dest.as_ref().map(|d| d.ino()),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
            victim
        } else {
            let new_next_cookie = new_parent.dir_next_cookie().ok_or(FsError::NotDir)?;
            let (mut old_state, mut new_state) = if old_parent.ino() < new_parent.ino() {
                let old = old_entries.write();
                let new = new_entries.write();
                (old, new)
            } else {
                let new = new_entries.write();
                let old = old_entries.write();
                (old, new)
            };
            if is_move && new_next_cookie.load(Ordering::Relaxed) == u32::MAX {
                return Err(FsError::NoSpace);
            }
            let new_backing = growth.and_then(|plan| plan.commit(new_parent, &mut new_state));
            let source = commit_directory_remove(&mut old_state, old_name, old_compact);
            let victim = if is_move {
                commit_directory_insert(
                    new_next_cookie,
                    &mut new_state,
                    prepared_key.unwrap(),
                    new_backing,
                    source,
                )
                .expect("prepared RAMFS cross-parent rename publication failed");
                None
            } else {
                Some(core::mem::replace(
                    &mut new_state
                        .entries
                        .get_mut(new_name)
                        .expect("validated RAMFS victim disappeared")
                        .child,
                    source,
                ))
            };
            crate::devpts::notify_external_ptmx_rename(
                self.fs_id,
                old_parent.ino(),
                old_name,
                new_parent.ino(),
                new_name,
                inode.ino(),
                dest.as_ref().map(|d| d.ino()),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
            victim
        };
        if inode_is_dir {
            *inode.parent.write() = parent_record;
        }
        if let Some(victim) = victim {
            new_parent.retain_detached(victim);
        }
        rename_apply_accounting(
            old_parent,
            new_parent,
            &inode,
            inode_is_dir,
            &dest,
            same_parent,
        );
        Ok(())
    }

    fn rename_exchange(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        expected_a_ino: u64,
        expected_b_ino: u64,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        context.defer(&self.retirement)?;
        let old_parent = self.downcast_inode(old_parent)?;
        let new_parent = self.downcast_inode(new_parent)?;
        if old_name == "." || old_name == ".." || new_name == "." || new_name == ".." {
            return Err(FsError::Invalid);
        }
        let _topology = RAMFS_TOPOLOGY_LOCK.lock();
        old_parent.ensure_attached_dir()?;
        new_parent.ensure_attached_dir()?;
        let same_parent = core::ptr::eq(old_parent, new_parent);
        let old_entries = old_parent.dir_entries().ok_or(FsError::NotDir)?;
        let new_entries = new_parent.dir_entries().ok_or(FsError::NotDir)?;
        let inode_a = old_parent.lookup_child(old_name)?;
        let inode_b = new_parent.lookup_child(new_name)?;
        if inode_a.ino() != expected_a_ino || inode_b.ino() != expected_b_ino {
            return Err(FsError::Again);
        }
        if (same_parent && old_name == new_name) || inode_a.ino() == inode_b.ino() {
            return Ok(());
        }
        let a_is_dir = inode_a.is_dir();
        let b_is_dir = inode_b.is_dir();
        if !same_parent {
            if a_is_dir {
                self.check_directory_move(&inode_a, new_parent)?;
            }
            if b_is_dir {
                self.check_directory_move(&inode_b, old_parent)?;
            }
        }
        // Pre-allocate parent records fallibly BEFORE mutating directory entries.
        let parent_record_a = if a_is_dir {
            Some(new_parent.parent_record(new_name)?)
        } else {
            None
        };
        let parent_record_b = if b_is_dir {
            Some(old_parent.parent_record(old_name)?)
        } else {
            None
        };
        // Both keys already exist in their respective directory maps, so swapping
        // values in-place requires zero map allocations or capacity changes.
        if same_parent {
            let mut state = old_entries.write();
            let prev_a = state
                .entries
                .get_mut(old_name)
                .expect("validated RAMFS exchange entry A disappeared")
                .child
                .replace_target(Arc::clone(&inode_b));
            let _prev_b = state
                .entries
                .get_mut(new_name)
                .expect("validated RAMFS exchange entry B disappeared")
                .child
                .replace_target(prev_a);
            crate::devpts::notify_external_ptmx_rename_exchange(
                self.fs_id,
                old_parent.ino(),
                old_name,
                inode_a.ino(),
                new_parent.ino(),
                new_name,
                inode_b.ino(),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
        } else {
            let (mut old_state, mut new_state) = if old_parent.ino() < new_parent.ino() {
                let old = old_entries.write();
                let new = new_entries.write();
                (old, new)
            } else {
                let new = new_entries.write();
                let old = old_entries.write();
                (old, new)
            };
            let slot_a = old_state
                .entries
                .get_mut(old_name)
                .expect("validated RAMFS exchange entry A disappeared");
            let slot_b = new_state
                .entries
                .get_mut(new_name)
                .expect("validated RAMFS exchange entry B disappeared");
            core::mem::swap(&mut slot_a.child, &mut slot_b.child);
            crate::devpts::notify_external_ptmx_rename_exchange(
                self.fs_id,
                old_parent.ino(),
                old_name,
                inode_a.ino(),
                new_parent.ino(),
                new_name,
                inode_b.ino(),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
        }
        if a_is_dir {
            *inode_a.parent.write() = parent_record_a;
        }
        if b_is_dir {
            *inode_b.parent.write() = parent_record_b;
        }
        if !same_parent && a_is_dir != b_is_dir {
            if a_is_dir {
                old_parent.dec_nlink();
                new_parent.inc_nlink();
            } else {
                new_parent.dec_nlink();
                old_parent.inc_nlink();
            }
        }
        inode_a.touch_ctime();
        inode_b.touch_ctime();
        old_parent.touch_mtime_ctime();
        if !same_parent {
            new_parent.touch_mtime_ctime();
        }
        Ok(())
    }

    fn rename_whiteout(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        context: &MutationContext<'_>,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        context.defer(&self.retirement)?;
        let old_parent = self.downcast_inode(old_parent)?;
        let new_parent = self.downcast_inode(new_parent)?;
        if old_name == "." || old_name == ".." || new_name == "." || new_name == ".." {
            return Err(FsError::Invalid);
        }
        if new_name.is_empty()
            || new_name.len() > 255
            || new_name.contains('/')
            || new_name.contains('\0')
        {
            return Err(FsError::NameTooLong);
        }
        let _topology = RAMFS_TOPOLOGY_LOCK.lock();
        old_parent.ensure_attached_dir()?;
        new_parent.ensure_attached_dir()?;
        let same_parent = core::ptr::eq(old_parent, new_parent);
        let old_entries = old_parent.dir_entries().ok_or(FsError::NotDir)?;
        let new_entries = new_parent.dir_entries().ok_or(FsError::NotDir)?;
        let inode = old_parent.lookup_child(old_name)?;
        let dest = match new_parent.lookup_child(new_name) {
            Ok(dest) => Some(dest),
            Err(FsError::NotFound) => None,
            Err(error) => return Err(error),
        };
        verify_rename_identity(&inode, &dest, expected_src_ino, expected_dest_ino)?;
        let inode_is_dir = inode.is_dir();
        let dest_empty = dest
            .as_ref()
            .filter(|dest| dest.is_dir())
            .map(|dest| dest.child_count() == 0);
        let decision = rename_decide(
            &inode,
            inode_is_dir,
            dest.clone(),
            dest_empty,
            noreplace,
            old_parent,
            new_parent,
        )?;
        if matches!(decision, RenameDecision::NoOp) {
            return Ok(None);
        }
        if inode_is_dir && !same_parent {
            self.check_directory_move(&inode, new_parent)?;
        }

        // Pre-allocate all directory metadata, whiteout inode/edge, and destination
        // capacity BEFORE mutating either directory map so any OOM/quota failure
        // leaves the filesystem completely untouched.
        let parent_record = if inode_is_dir {
            Some(new_parent.parent_record(new_name)?)
        } else {
            None
        };
        let wh_uid = context.uid;
        let wh_gid = {
            let parent_meta = old_parent.meta.read();
            if parent_meta.mode.perm & 0o2000 != 0 {
                parent_meta.gid
            } else {
                context.gid
            }
        };
        let wh_ino = self.alloc_ino()?;
        let whiteout = RamFsInode::new_char_device(
            self.fs_id,
            wh_ino,
            0,
            wh_uid,
            wh_gid,
            0,
            self.mount_quota.as_ref(),
        )?;
        let whiteout_edge = Edge::try_new(
            whiteout.clone(),
            old_parent.retirement.as_ref().ok_or(FsError::NotDir)?,
        )?;

        let is_move = matches!(decision, RenameDecision::Move);
        let new_owner = new_entries.read().heap_charge.growth_owner();
        let prepared_key = if is_move {
            Some(PreparedDirectoryKey::try_new(new_name, new_owner.clone())?)
        } else {
            None
        };
        // Unlike plain rename, same-parent move with RENAME_WHITEOUT keeps
        // `old_name` occupied by the whiteout while inserting `new_name`, so
        // directory entry count increases by +1 even when `same_parent == true`.
        let growth = if is_move {
            Some(prepare_directory_growth_for_name(
                new_parent,
                Some(new_name),
                None,
                new_owner,
            )?)
        } else {
            None
        };

        let victim = if same_parent {
            let dir_next_cookie = old_parent.dir_next_cookie().ok_or(FsError::NotDir)?;
            let mut state = old_entries.write();
            if is_move && dir_next_cookie.load(Ordering::Relaxed) == u32::MAX {
                return Err(FsError::NoSpace);
            }
            let new_backing = growth.and_then(|plan| plan.commit(new_parent, &mut state));
            let source = core::mem::replace(
                &mut state
                    .entries
                    .get_mut(old_name)
                    .expect("validated RAMFS source disappeared")
                    .child,
                whiteout_edge,
            );
            let victim = if is_move {
                commit_directory_insert(
                    dir_next_cookie,
                    &mut state,
                    prepared_key.unwrap(),
                    new_backing,
                    source,
                )
                .expect("prepared RAMFS same-parent rename_whiteout publication failed");
                None
            } else {
                Some(core::mem::replace(
                    &mut state
                        .entries
                        .get_mut(new_name)
                        .expect("validated RAMFS victim disappeared")
                        .child,
                    source,
                ))
            };
            crate::devpts::notify_external_ptmx_rename(
                self.fs_id,
                old_parent.ino(),
                old_name,
                new_parent.ino(),
                new_name,
                inode.ino(),
                dest.as_ref().map(|d| d.ino()),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
            victim
        } else {
            let new_next_cookie = new_parent.dir_next_cookie().ok_or(FsError::NotDir)?;
            let (mut old_state, mut new_state) = if old_parent.ino() < new_parent.ino() {
                let old = old_entries.write();
                let new = new_entries.write();
                (old, new)
            } else {
                let new = new_entries.write();
                let old = old_entries.write();
                (old, new)
            };
            if is_move && new_next_cookie.load(Ordering::Relaxed) == u32::MAX {
                return Err(FsError::NoSpace);
            }
            let new_backing = growth.and_then(|plan| plan.commit(new_parent, &mut new_state));
            let source = core::mem::replace(
                &mut old_state
                    .entries
                    .get_mut(old_name)
                    .expect("validated RAMFS source disappeared")
                    .child,
                whiteout_edge,
            );
            let victim = if is_move {
                commit_directory_insert(
                    new_next_cookie,
                    &mut new_state,
                    prepared_key.unwrap(),
                    new_backing,
                    source,
                )
                .expect("prepared RAMFS cross-parent rename_whiteout publication failed");
                None
            } else {
                Some(core::mem::replace(
                    &mut new_state
                        .entries
                        .get_mut(new_name)
                        .expect("validated RAMFS victim disappeared")
                        .child,
                    source,
                ))
            };
            crate::devpts::notify_external_ptmx_rename(
                self.fs_id,
                old_parent.ino(),
                old_name,
                new_parent.ino(),
                new_name,
                inode.ino(),
                dest.as_ref().map(|d| d.ino()),
                false,
            );
            context.mark_leaf_tracker_notified(self.fs_id);
            victim
        };
        if inode_is_dir {
            *inode.parent.write() = parent_record;
        }
        if let Some(victim) = victim {
            new_parent.retain_detached(victim);
        }
        rename_apply_accounting(
            old_parent,
            new_parent,
            &inode,
            inode_is_dir,
            &dest,
            same_parent,
        );
        Ok(Some(whiteout as Arc<dyn Inode>))
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        context.defer(&self.retirement)?;
        let parent = self.downcast_inode(parent)?;

        // Check if parent is a directory
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }

        // Validate target is not empty
        if target.is_empty() {
            return Err(FsError::Invalid);
        }

        // Validate target length. Linux PATH_MAX (4096) INCLUDES the NUL
        // terminator, so a symlink target caps at 4095 bytes; >= 4096 is
        // ENAMETOOLONG (SYM-PATH-MAX-DIVERGENCE fix).
        if target.len() >= 4096 {
            return Err(FsError::NameTooLong);
        }

        // Allocate inode number
        let ino = self.alloc_ino()?;

        // Get current process credentials for symlink ownership
        let uid = context.uid;

        // For gid: respect setgid bit on parent directory
        let parent_meta = parent.meta.read();
        let gid = if parent_meta.mode.perm & 0o2000 != 0 {
            parent_meta.gid
        } else {
            context.gid
        };
        drop(parent_meta);

        // Target bytes, inode Arc, and quota are one private,
        // fallible construction transaction. Parent key/backing admission is
        // handled independently by `add_child`; failure drops this inode and
        // rolls both lifetime charges back exactly once.
        let inode = RamFsInode::new_symlink(
            self.fs_id,
            ino,
            0o777,
            uid,
            gid,
            target,
            self.mount_quota.as_ref(),
        )?;

        // Publication is serialized with directory detach.
        let _topology_guard = RAMFS_TOPOLOGY_LOCK.lock();
        parent.ensure_attached_dir()?;
        parent.add_child(name, inode.clone())?;

        Ok(inode as Arc<dyn Inode>)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    use crate::HEAP_TEST_LOCK;

    fn publish_heap_admission() {
        mm::publish_heap_budgets();
    }

    fn measure_final_drop(drop_owner: impl FnOnce() + Send + 'static) -> usize {
        DROP_STACK_LOW.store(usize::MAX, Ordering::Relaxed);
        DROP_STACK_HIGH.store(0, Ordering::Relaxed);
        RECORD_DROP_STACK.store(true, Ordering::Relaxed);
        // The measured frame spread is authoritative even on hosts that round
        // the requested thread-stack reservation upward (notably Windows).
        std::thread::Builder::new()
            .stack_size(32 * 1024)
            .spawn(move || {
                #[cfg(feature = "host_harness")]
                crate::allocation_probe::begin_counting();
                drop_owner();
                #[cfg(feature = "host_harness")]
                assert_eq!(
                    crate::allocation_probe::end_counting(),
                    0,
                    "retirement made a fresh allocator request"
                );
            })
            .unwrap()
            // lint-fallible: INFALLIBLE-OK(hosted JoinHandle wait; this is not String or Vec joining)
            .join()
            .unwrap();
        RECORD_DROP_STACK.store(false, Ordering::Relaxed);
        let low = DROP_STACK_LOW.load(Ordering::Relaxed);
        let high = DROP_STACK_HIGH.load(Ordering::Relaxed);
        assert!(low != usize::MAX && high >= low);
        high - low
    }

    #[test]
    fn deep_detached_parent_retirement_is_nonallocating_and_stack_bounded() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = mm::heap_class_snapshot(HeapClass::RamFs);
        let fs = RamFs::try_new().unwrap();
        let mut nodes = Vec::new();
        nodes.push(fs.root_inode());
        for _ in 0..768 {
            let child = fs
                .create(
                    nodes.last().unwrap(),
                    "branch",
                    FileMode::directory(0o755),
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
            nodes.push(child);
        }
        let retained = nodes.last().unwrap().clone();
        let live = mm::heap_class_snapshot(HeapClass::RamFs);
        let exhaustion = mm::try_reserve_heap(
            HeapClass::RamFs,
            live.capacity_bytes - live.committed_bytes - live.reserved_bytes,
        )
        .unwrap();
        for index in (1..nodes.len()).rev() {
            fs.unlink(
                &nodes[index - 1],
                "branch",
                nodes[index].ino(),
                Some(true),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        }
        drop(nodes);
        drop(fs);
        let spread = measure_final_drop(move || drop(retained));
        assert!(
            spread < 8192,
            "detached-parent destruction grew the stack by {spread} bytes"
        );
        drop(exhaustion);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), baseline);
        std::println!("VFS-RETIRE depth=768 path_bytes=5376 kind=detached-parent drop_frame_spread={spread} allocation_during_retire=none charge_reclaimed=true");
    }

    #[test]
    fn deep_filesystem_final_owner_retirement_is_stack_bounded() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = mm::heap_class_snapshot(HeapClass::RamFs);
        let fs = RamFs::try_new().unwrap();
        let mut current = fs.root_inode();
        for _ in 0..768 {
            current = fs
                .create(
                    &current,
                    "branch",
                    FileMode::directory(0o755),
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
        }
        drop(current);
        let live = mm::heap_class_snapshot(HeapClass::RamFs);
        let exhaustion = mm::try_reserve_heap(
            HeapClass::RamFs,
            live.capacity_bytes - live.committed_bytes - live.reserved_bytes,
        )
        .unwrap();
        let spread = measure_final_drop(move || drop(fs));
        assert!(
            spread < 8192,
            "filesystem destruction grew the stack by {spread} bytes"
        );
        drop(exhaustion);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), baseline);
        std::println!("VFS-RETIRE depth=768 path_bytes=5376 kind=final-filesystem drop_frame_spread={spread} allocation_during_retire=none charge_reclaimed=true");
    }

    #[test]
    fn create_rename_unlink_and_truncate_release_exact_charges() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let class_before = mm::heap_class_snapshot(HeapClass::RamFs);
        let quota_before = ramfs_bytes_used();

        let fs = RamFs::try_new().expect("ramfs construction");
        let root = fs.root_inode();
        let fs_only = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(fs_only.committed_bytes > class_before.committed_bytes);

        let long_name = "r180-retained-key-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
        let file = fs
            .create(
                &root,
                long_name,
                FileMode::new(FileType::Regular, 0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("create admitted file");
        let ino = file.ino();
        let after_create = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(after_create.committed_bytes > fs_only.committed_bytes);

        let payload = [0xabu8; 16 * 1024];
        file.write_at(0, &payload).expect("grow admitted file");
        let after_write = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(after_write.committed_bytes > after_create.committed_bytes);
        assert_eq!(ramfs_bytes_used(), quota_before + payload.len());

        fs.rename(
            &root,
            long_name,
            &root,
            "x",
            false,
            ino,
            None,
            &crate::topology::write().setup(0, 0),
        )
        .expect("same-parent charged rename");
        let after_rename = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(
            after_rename.committed_bytes < after_write.committed_bytes,
            "old retained key capacity must be released after rename"
        );

        file.truncate(0).expect("truncate releases capacity");
        let after_truncate = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(after_truncate.committed_bytes < after_rename.committed_bytes);
        assert_eq!(ramfs_bytes_used(), quota_before);

        fs.unlink(
            &root,
            "x",
            ino,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .expect("unlink admitted file");
        let root_inode = fs.downcast_inode(&root).expect("ramfs root downcast");
        let root_state = root_inode.dir_entries().expect("root directory").read();
        assert_eq!(root_state.entries.len(), 0);
        assert_eq!(
            root_state.entries.capacity(),
            0,
            "unlink must compact retained map high-water capacity"
        );
        drop(root_state);

        // The open inode Arc deliberately keeps only its own Arc charge alive.
        let after_unlink = mm::heap_class_snapshot(HeapClass::RamFs);
        assert!(after_unlink.committed_bytes > fs_only.committed_bytes);
        drop(file);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), fs_only);

        drop(root);
        drop(fs);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), class_before);
        assert_eq!(ramfs_bytes_used(), quota_before);
    }

    #[test]
    fn directory_move_checks_destination_depth_without_allocating() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        {
            let fs = RamFs::try_new_tmpfs_with_root_attrs(0o755, 0, 0).unwrap();
            let root = fs.root_inode();
            let mkdir = |parent: &Arc<dyn Inode>, name: &str| {
                fs.create(
                    parent,
                    name,
                    FileMode::directory(0o755),
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap()
            };
            let tree = mkdir(&root, "tree");
            let dst = mkdir(&root, "dst");
            let below = mkdir(&dst, "below");
            let moved = fs.downcast_inode(&tree).unwrap();
            let destination = fs.downcast_inode(&below).unwrap();
            let check = || {
                let _topology = RAMFS_TOPOLOGY_LOCK.lock();
                #[cfg(feature = "host_harness")]
                crate::allocation_probe::begin_counting();
                let result = fs.check_directory_move(moved, destination);
                #[cfg(feature = "host_harness")]
                assert_eq!(crate::allocation_probe::end_counting(), 0);
                assert_eq!(result, Ok(2));
            };
            check();
            for i in 0..128 {
                mkdir(&tree, &std::format!("child-{i}"));
            }
            check();
            fs.rename(
                &root,
                "tree",
                &below,
                "moved",
                false,
                tree.ino(),
                None,
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            assert_eq!(fs.lookup(&below, "moved").unwrap().ino(), tree.ino());
            assert_eq!(
                fs.directory_parent(&tree).unwrap().unwrap().inode.ino(),
                below.ino()
            );
            // The next walk must observe the newly published parent chain.
            assert_eq!(
                fs.rename(
                    &root,
                    "dst",
                    &tree,
                    "loop",
                    false,
                    dst.ino(),
                    None,
                    &crate::topology::write().setup(0, 0)
                ),
                Err(FsError::Invalid)
            );
        }
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn directory_move_rejects_cycles_before_rename_exchange_or_whiteout() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let mkdir = |parent: &Arc<dyn Inode>, name: &str| {
            fs.create(
                parent,
                name,
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap()
        };
        let top = mkdir(&root, "top");
        let child = mkdir(&top, "child");
        let leaf = mkdir(&child, "leaf");
        let write = crate::topology::write();
        let ctx = write.setup(0, 0);
        assert_eq!(
            fs.rename(&root, "top", &top, "cycle", false, top.ino(), None, &ctx),
            Err(FsError::Invalid)
        );
        assert_eq!(
            fs.rename_exchange(&root, "top", &child, "leaf", top.ino(), leaf.ino(), &ctx),
            Err(FsError::Invalid)
        );
        assert_eq!(
            fs.rename_exchange(&child, "leaf", &root, "top", leaf.ino(), top.ino(), &ctx),
            Err(FsError::Invalid)
        );
        assert!(matches!(
            fs.rename_whiteout(&root, "top", &leaf, "cycle", false, top.ino(), None, &ctx),
            Err(FsError::Invalid)
        ));
        drop(write);
        assert_eq!(fs.lookup(&root, "top").unwrap().ino(), top.ino());
        assert_eq!(fs.lookup(&top, "child").unwrap().ino(), child.ino());
        assert_eq!(fs.lookup(&child, "leaf").unwrap().ino(), leaf.ino());
        assert!(matches!(fs.lookup(&leaf, "cycle"), Err(FsError::NotFound)));
    }

    #[test]
    fn directory_move_requires_an_intact_chain_to_this_root() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let other = RamFs::try_new().unwrap();
        let mkdir = |name: &str| {
            fs.create(
                &root,
                name,
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap()
        };
        let src = mkdir("src");
        let dst = mkdir("dst");
        let moved = fs.downcast_inode(&src).unwrap();
        let dest = fs.downcast_inode(&dst).unwrap();
        let _topology = RAMFS_TOPOLOGY_LOCK.lock();
        assert_eq!(fs.check_directory_move(moved, &fs.root), Ok(0));
        assert_eq!(
            fs.check_directory_move(moved, &other.root),
            Err(FsError::CrossDev)
        );
        let saved = dest.parent.write().take().unwrap();
        assert_eq!(fs.check_directory_move(moved, dest), Err(FsError::NotFound));
        *dest.parent.write() = Some(dest.parent_record("self").unwrap());
        assert_eq!(fs.check_directory_move(moved, dest), Err(FsError::Invalid));
        *dest.parent.write() = Some(saved);
        assert_eq!(fs.check_directory_move(moved, dest), Ok(1));
    }

    #[test]
    fn admission_failure_rolls_back_inode_and_file_growth_transactions() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let class_before = mm::heap_class_snapshot(HeapClass::RamFs);
        let quota_before = ramfs_bytes_used();

        let fs = RamFs::try_new().expect("ramfs construction");
        let root = fs.root_inode();
        let file = fs
            .create(
                &root,
                "held",
                FileMode::new(FileType::Regular, 0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("fixture file");
        let ino = file.ino();
        let before_exhaustion = mm::heap_class_snapshot(HeapClass::RamFs);
        let remaining = before_exhaustion
            .capacity_bytes
            .checked_sub(before_exhaustion.committed_bytes + before_exhaustion.reserved_bytes)
            .expect("valid class snapshot");
        let exhaustion = mm::try_reserve_heap(HeapClass::RamFs, remaining)
            .expect("reserve remaining RAMFS class capacity");
        let exhausted_snapshot = mm::heap_class_snapshot(HeapClass::RamFs);

        match fs.create(
            &root,
            "must-not-publish",
            FileMode::new(FileType::Regular, 0o600),
            &crate::topology::write().setup(0, 0),
        ) {
            Err(FsError::NoSpace) => {}
            Err(error) => panic!("unexpected inode admission error: {:?}", error),
            Ok(_) => panic!("inode Arc admission unexpectedly published"),
        }
        assert!(fs.lookup(&root, "must-not-publish").is_err());
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::RamFs),
            exhausted_snapshot
        );

        assert_eq!(
            file.write_at(0, &[0x11u8; 4096])
                .expect_err("file growth admission must fail"),
            FsError::NoSpace
        );
        assert_eq!(file.stat().expect("file stat").size, 0);
        assert_eq!(ramfs_bytes_used(), quota_before);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::RamFs),
            exhausted_snapshot
        );

        drop(exhaustion);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before_exhaustion);
        fs.unlink(
            &root,
            "held",
            ino,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .expect("fixture unlink");
        drop(file);
        drop(root);
        drop(fs);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), class_before);
        assert_eq!(ramfs_bytes_used(), quota_before);
    }

    #[test]
    fn unlink_remains_progress_making_when_compaction_cannot_be_admitted() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let class_before = mm::heap_class_snapshot(HeapClass::RamFs);
        let quota_before = ramfs_bytes_used();

        let fs = RamFs::try_new().expect("ramfs construction");
        let root = fs.root_inode();
        let first = fs
            .create(
                &root,
                "first",
                FileMode::new(FileType::Regular, 0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("first fixture");
        let second = fs
            .create(
                &root,
                "second",
                FileMode::new(FileType::Regular, 0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("second fixture");

        let live = mm::heap_class_snapshot(HeapClass::RamFs);
        let remaining = live
            .capacity_bytes
            .checked_sub(live.committed_bytes + live.reserved_bytes)
            .expect("valid RAMFS class snapshot");
        let exhaustion = mm::try_reserve_heap(HeapClass::RamFs, remaining)
            .expect("reserve remaining RAMFS class capacity");

        // target_len=1 needs a detached replacement and cannot reserve it. The
        // unlink must still commit and retain the old backing under its charge.
        fs.unlink(
            &root,
            "first",
            first.ino(),
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .expect("unlink must not depend on compaction allocation");
        assert!(matches!(fs.lookup(&root, "first"), Err(FsError::NotFound)));
        assert!(fs.lookup(&root, "second").is_ok());

        // target_len=0 uses an allocation-free empty backing and releases the
        // retained high-water capacity even while the exhaustion guard is live.
        fs.unlink(
            &root,
            "second",
            second.ino(),
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .expect("last unlink must release retained backing");
        let root_inode = fs.downcast_inode(&root).expect("ramfs root");
        let root_state = root_inode.dir_entries().expect("root directory").read();
        assert_eq!(root_state.entries.capacity(), 0);
        drop(root_state);

        drop(exhaustion);
        drop(first);
        drop(second);
        drop(root);
        drop(fs);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), class_before);
        assert_eq!(ramfs_bytes_used(), quota_before);
    }

    #[test]
    fn ownerless_file_growth_adopts_the_current_owner() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        mm::heap_admission::set_current_owner(None);
        let file = RamFsInode::new_file(0x5151, 1, 0o600, 0, 0).unwrap();
        let owner = mm::heap_admission::HeapOwner::try_new().unwrap();
        mm::heap_admission::set_current_owner(Some(owner.clone()));

        file.fallocate(0, 0, 16 * 1024).unwrap();
        assert!(owner.snapshot().used_bytes >= 16 * 1024);
        let charged = owner.snapshot().used_bytes;

        assert_eq!(
            file.fallocate(0, 0, 480 * 1024).unwrap_err(),
            FsError::NoSpace,
            "boot-created file must not bypass the caller's owner class limit"
        );
        assert_eq!(owner.snapshot().used_bytes, charged);
        assert_eq!(file.stat().unwrap().size, (16 * 1024) as u64);

        mm::heap_admission::set_current_owner(None);
        drop(file);
        assert_eq!(owner.snapshot().used_bytes, 0);
    }

    #[test]
    fn directory_growth_replaces_backing_logarithmically() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let dir = fs.downcast_inode(&root).unwrap().dir_entries().unwrap();
        let mut replacements = 0;
        let mut capacity = 0;
        for i in 0..256 {
            let name = std::format!("file-{i:04}");
            fs.create(
                &root,
                &name,
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            let next = dir.read().entries.capacity();
            if next != capacity {
                replacements += 1;
                capacity = next;
            }
        }
        assert_eq!(dir.read().entries.len(), 256);
        assert_eq!(replacements, 9);
        // The default hosted budget cannot hold 10,000 live inodes. Continue
        // the same capacity policy independently of the fixture's heap cap.
        for required in 257..=10_000 {
            if required > capacity {
                capacity = directory_growth_capacity(capacity, required);
                replacements += 1;
            }
        }
        assert_eq!(replacements, 15);
        assert_eq!(capacity, 16_384);
        drop((root, fs));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn directory_growth_uses_exact_fit_under_pressure() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let dir = fs.downcast_inode(&root).unwrap();
        for i in 0..8 {
            fs.create(
                &root,
                &std::format!("f{i}"),
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        }
        let live = mm::heap_class_snapshot(HeapClass::RamFs);
        let remaining = live.capacity_bytes - live.committed_bytes - live.reserved_bytes;
        let exact = directory_backing_charge(9).unwrap();
        let pressure = mm::try_reserve_heap(HeapClass::RamFs, remaining - exact).unwrap();
        let prepared = prepare_directory_growth(dir, None)
            .unwrap()
            .backing
            .unwrap();
        assert_eq!(prepared.backing.as_ref().unwrap().capacity(), 9);
        assert!(matches!(
            prepare_directory_growth(dir, None),
            Err(FsError::NoSpace)
        ));
        assert_eq!(dir.dir_entries().unwrap().read().entries.capacity(), 8);
        drop((prepared, pressure));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), live);
        drop((root, fs));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn directory_growth_covers_rename_and_whiteout_destinations() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let dir = fs
            .create(
                &root,
                "dir",
                FileMode::directory(0o700),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let entries = fs.downcast_inode(&dir).unwrap().dir_entries().unwrap();
        let source = fs
            .create(
                &root,
                "from",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        for i in 0..15 {
            if i == 8 {
                fs.rename(
                    &root,
                    "from",
                    &dir,
                    "moved",
                    false,
                    source.ino(),
                    None,
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
                assert_eq!(entries.read().entries.capacity(), 16);
            }
            fs.create(
                &dir,
                &std::format!("f{i}"),
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        }
        fs.rename_whiteout(
            &dir,
            "moved",
            &dir,
            "renamed",
            false,
            source.ino(),
            None,
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        assert_eq!(entries.read().entries.len(), 17);
        assert_eq!(entries.read().entries.capacity(), 32);
        assert_eq!(fs.lookup(&dir, "renamed").unwrap().ino(), source.ino());
        assert_ne!(fs.lookup(&dir, "moved").unwrap().ino(), source.ino());
        drop((source, dir, root, fs));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn ownerless_directory_growth_is_charged_to_the_mutating_owner() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        mm::heap_admission::set_current_owner(None);
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let owner = mm::heap_admission::HeapOwner::try_new().unwrap();
        mm::heap_admission::set_current_owner(Some(owner.clone()));

        let mut created = 0;
        for index in 0..2000 {
            let name = std::format!("{:0255}", index);
            match fs.create(
                &root,
                &name,
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            ) {
                Ok(_) => created += 1,
                Err(FsError::NoSpace) => break,
                Err(error) => panic!("unexpected directory admission error: {:?}", error),
            }
        }
        assert!(created > 0);
        assert!(
            owner.snapshot().used_bytes > 0,
            "entry key/backing growth must be charged to the mutating owner"
        );
        assert!(
            owner.snapshot().used_bytes <= mm::HeapClass::RamFs.limit_bytes() / 4 * 3,
            "owner class gate must bound boot-directory growth"
        );

        let victim = mm::heap_admission::HeapOwner::try_new().unwrap();
        let victim_reservation = mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            16 * 1024,
            Some(victim.clone()),
        )
        .unwrap();
        drop(victim_reservation);
        drop(victim);

        mm::heap_admission::set_current_owner(None);
        drop(root);
        drop(fs);
        assert_eq!(owner.snapshot().used_bytes, 0);
    }

    #[test]
    fn ramfs_setattr_chmod_chown_utimens_and_setid_clear() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let file = fs
            .create(&root, "attr.txt", FileMode::regular(0o4755), &ctx)
            .unwrap();
        assert_eq!(file.stat().unwrap().mode.perm, 0o4755);

        file.setattr(
            &SetAttr {
                uid: Some(1000),
                gid: Some(2000),
                clear_setid: true,
                ..Default::default()
            },
            &ctx,
        )
        .unwrap();
        let st = file.stat().unwrap();
        assert_eq!(st.uid, 1000);
        assert_eq!(st.gid, 2000);
        assert_eq!(st.mode.perm, 0o0755);

        file.setattr(
            &SetAttr {
                mode: Some(0o640),
                atime: Some(TimeSpec { sec: 111, nsec: 22 }),
                mtime: Some(TimeSpec { sec: 333, nsec: 44 }),
                ..Default::default()
            },
            &ctx,
        )
        .unwrap();
        let st2 = file.stat().unwrap();
        assert_eq!(st2.mode.perm, 0o640);
        assert_eq!((st2.atime.sec, st2.atime.nsec), (111, 22));
        assert_eq!((st2.mtime.sec, st2.mtime.nsec), (333, 44));
        drop((file, guard, root, fs));
    }

    #[test]
    fn ramfs_hard_links_and_statfs_contracts() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let file = fs
            .create(&root, "orig", FileMode::regular(0o644), &ctx)
            .unwrap();
        file.write_at(0, b"shared").unwrap();

        fs.link(&root, "alias", &file, &ctx).unwrap();
        let alias = fs.lookup(&root, "alias").unwrap();
        assert_eq!(alias.ino(), file.ino());
        assert_eq!(file.stat().unwrap().nlink, 2);

        let sub = fs
            .create(&root, "dir", FileMode::directory(0o755), &ctx)
            .unwrap();
        assert_eq!(
            fs.link(&root, "dir_alias", &sub, &ctx),
            Err(FsError::NotPermitted)
        );

        fs.unlink(&root, "orig", file.ino(), Some(false), &ctx)
            .unwrap();
        assert_eq!(alias.stat().unwrap().nlink, 1);
        let mut buf = [0u8; 6];
        assert_eq!(alias.read_at(0, &mut buf), Ok(6));
        assert_eq!(&buf, b"shared");

        let sfs = fs.statfs().unwrap();
        assert_eq!(sfs.f_type, 0x8584_58f6);
        assert_eq!(sfs.f_bsize, 4096);
        assert_eq!(sfs.f_namelen, 255);
        assert!(sfs.f_blocks > 0);
        drop((sub, alias, file, guard, root, fs));
    }

    #[test]
    fn fifo_open_remembers_a_peer_that_already_closed() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let ch = FifoChannel::try_new().unwrap();
        let read = OpenFlags::new(OpenFlags::O_RDONLY);
        let write = OpenFlags::new(OpenFlags::O_WRONLY);
        let (reader, before) = FifoEnd::register_open(ch.clone(), read).unwrap();
        let epoch = ch.wait.wake_epoch();
        let writer = FifoEnd::open(ch.clone(), write).unwrap();
        assert_eq!(ch.wait.wait_since(epoch, None), WaitOutcome::Woken);
        assert_eq!(writer.write(b"ok", false), Ok(2));
        drop(writer);
        assert_eq!(reader.wait_for_peer(before.unwrap()), Ok(()));
        let mut buf = [0; 2];
        assert_eq!(
            reader.read_with_commit(&mut buf, false, &mut |_| Ok(())),
            Ok(2)
        );
        assert_eq!(&buf, b"ok");
        assert_eq!(
            reader.read_with_commit(&mut buf, false, &mut |_| Ok(())),
            Ok(0)
        );
        drop(reader);

        let (writer, before) = FifoEnd::register_open(ch.clone(), write).unwrap();
        drop(FifoEnd::open(ch.clone(), read).unwrap());
        assert_eq!(writer.wait_for_peer(before.unwrap()), Ok(()));
        assert_eq!(writer.write(b"x", true), Err(FsError::Pipe));
        drop(writer);
        let g = ch.inner.lock();
        assert_eq!((g.readers, g.writers), (0, 0));
    }

    #[test]
    fn fifo_read_reserves_prefix_until_copyout_finishes() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let channel = FifoChannel::try_new().unwrap();
        let reader = FifoEnd::open(channel.clone(), OpenFlags::new(OpenFlags::O_RDWR)).unwrap();
        let other = FifoEnd::open(channel, OpenFlags::new(OpenFlags::O_RDONLY)).unwrap();
        assert_eq!(reader.write(b"abcdefgh", true), Ok(8));
        let mut buf = [0; 4];
        // Interleave a second read and a writer exactly inside the copyout window.
        let mut second = [0; 4];
        let result = reader.read_with_commit(&mut buf, true, &mut |bytes| {
            assert_eq!(bytes, b"abcd");
            assert!(!other.channel.poll_status_read_inner().readable);
            assert_eq!(
                other.read_with_commit(&mut second, true, &mut |_| Ok(())),
                Err(FsError::Again)
            );
            assert_eq!(reader.write(b"ijkl", true), Ok(4));
            Err(FsError::Io)
        });
        assert_eq!(result, Err(FsError::Io));
        assert!(other.channel.poll_status_read_inner().readable);
        for expected in [b"abcd", b"efgh", b"ijkl"] {
            assert_eq!(
                other.read_with_commit(&mut buf, true, &mut |_| Ok(())),
                Ok(4)
            );
            assert_eq!(&buf, expected);
        }
        assert_eq!(
            reader.read_with_commit(&mut buf, true, &mut |_| Ok(())),
            Err(FsError::Again)
        );
    }

    #[test]
    fn fifo_pipe_buf_writes_are_atomic_across_wrap() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let channel = FifoChannel::try_new().unwrap();
        let a = FifoEnd::open(channel.clone(), OpenFlags::new(OpenFlags::O_RDWR)).unwrap();
        let b = FifoEnd::open(channel, OpenFlags::new(OpenFlags::O_WRONLY)).unwrap();
        let cap = runtime_fifo_capacity();
        let filler = alloc::vec![0x11; cap - 100];
        let record = alloc::vec![0x22; 4096];
        assert_eq!(a.write(&filler, true), Ok(filler.len()));
        assert_eq!(b.write(&record, true), Err(FsError::Again));
        let mut buf = alloc::vec![0; cap];
        assert_eq!(
            a.read_with_commit(&mut buf, true, &mut |_| Ok(())),
            Ok(filler.len())
        );
        assert_eq!(&buf[..filler.len()], filler.as_slice());
        assert_eq!(b.write(&record, true), Ok(record.len()));
        assert_eq!(
            a.read_with_commit(&mut buf, true, &mut |_| Ok(())),
            Ok(record.len())
        );
        assert_eq!(&buf[..record.len()], record.as_slice());
        // Larger writes can still make partial progress, including when a
        // large vectored write (e.g. [4096, 1]) is dispatched in chunks.
        assert_eq!(a.write(&filler, true), Ok(filler.len()));
        assert_eq!(b.write(&alloc::vec![1; 4097], true), Ok(100));
        assert_eq!(a.read_with_commit(&mut buf, true, &mut |_| Ok(())), Ok(cap));
        assert_eq!(a.write(&filler, true), Ok(filler.len()));
        assert_eq!(b.write_with_atomicity(&record, true, false), Ok(100));
    }

    #[test]
    fn ramfs_fifo_nonblock_io_eof_epipe_and_poll() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let fifo = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            fs.create(&root, "pipe.fifo", FileMode::fifo(0o666), &ctx)
                .unwrap()
        };
        assert!(fifo.stat().unwrap().mode.is_fifo());

        let prep_w0 = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        assert_eq!(
            fifo.clone()
                .open(
                    OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_NONBLOCK),
                    prep_w0,
                )
                .err(),
            Some(FsError::NoDevice)
        );

        let prep_r = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        let rdesc = fifo
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY | OpenFlags::O_NONBLOCK),
                prep_r,
            )
            .unwrap();
        let prep_w = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        let wdesc = fifo
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_NONBLOCK),
                prep_w,
            )
            .unwrap();

        let rhandle = rdesc
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        let whandle = wdesc
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();

        let mut buf = [0u8; 8];
        assert_eq!(rhandle.read(&mut buf), Err(FsError::Again));
        assert_eq!(whandle.write(b"abc123"), Ok(6));
        assert_eq!(rhandle.read(&mut buf), Ok(6));
        assert_eq!(&buf[..6], b"abc123");

        drop(wdesc);
        assert_eq!(rhandle.read(&mut buf), Ok(0));

        drop(rdesc);
        drop((fifo, root, fs));
    }

    #[test]
    fn inode_registries_reuse_retired_slots_without_moving_survivors() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let quota = TmpfsQuota::try_new(1 << 20, 32).unwrap();
        let make_file = |ino| {
            let file = RamFsInode::new_file_with_quota(1, ino, 0o600, 0, 0, Some(&quota)).unwrap();
            file.ensure_registered_for_cgroup_reparent().unwrap();
            file
        };
        let slots = |file: &RamFsInode| {
            (
                file.swap_slot.load(Ordering::Acquire),
                file.cgroup_slot.load(Ordering::Acquire),
            )
        };
        let first = make_file(1);
        let survivor = make_file(2);
        let freed = slots(&first);
        let pinned = slots(&survivor);
        assert_ne!(freed.0, NO_REGISTRY_SLOT);
        assert_ne!(freed.1, NO_REGISTRY_SLOT);
        assert_ne!(freed.0, pinned.0);
        assert_ne!(freed.1, pinned.1);
        let old = Arc::downgrade(&first);
        drop(first);
        assert!(old.upgrade().is_none());
        let replacement = make_file(3);
        assert_eq!(slots(&replacement), freed);
        assert_eq!(slots(&survivor), pinned);
        for (registry, index) in [
            (&TMPFS_SWAP_REGISTRY, freed.0),
            (&RAMFS_CGROUP_REGISTRY, freed.1),
        ] {
            let (batch, count) = registry.lock().batch(index as usize, 1);
            assert_eq!(count, 1);
            assert!(Arc::ptr_eq(batch[0].as_ref().unwrap(), &replacement));
        }
        drop((replacement, old, survivor, quota));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn inode_registry_retries_failed_admission_and_serializes_first_insert() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let file = RamFsInode::new_file(1, 1, 0o600, 0, 0).unwrap();
        let registry = spin::Mutex::new(InodeRegistry::new());
        let slot = AtomicU32::new(NO_REGISTRY_SLOT);
        let live = mm::heap_class_snapshot(HeapClass::RamFs);
        let pressure = mm::try_reserve_heap(
            HeapClass::RamFs,
            live.capacity_bytes - live.committed_bytes - live.reserved_bytes,
        )
        .unwrap();
        assert_eq!(
            InodeRegistry::register(&registry, &file, &slot),
            Err(FsError::NoMem)
        );
        assert_eq!(slot.load(Ordering::Acquire), NO_REGISTRY_SLOT);
        assert!(registry.lock().slots.is_empty());
        drop(pressure);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| InodeRegistry::register(&registry, &file, &slot).unwrap());
            }
        });
        assert_eq!(registry.lock().live, 1);
        assert_eq!(registry.lock().slots.len(), 1);
        InodeRegistry::retire(&registry, slot.load(Ordering::Acquire), &file);
        assert_eq!(registry.lock().slots.capacity(), 0);
        drop(file);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn inode_registry_trims_vacant_tail_and_reuses_outlying_slot() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let file = RamFsInode::new_file(1, 1, 0o600, 0, 0).unwrap();
        let registry = spin::Mutex::new(InodeRegistry::new());
        // Retire in ascending order so the entire vacant tail appears at once.
        let last = 4 * REGISTRY_BATCH - 1;
        for index in 0..=last {
            let slot = registry.lock().try_insert(Arc::downgrade(&file)).unwrap();
            assert_eq!(slot as usize, index);
        }
        registry.lock().scan_cursor = REGISTRY_BATCH;
        for index in 1..=last {
            InodeRegistry::retire(&registry, index as u32, &file);
        }
        // Starting inside the empty tail must still visit slot zero exactly once.
        let mut scan = registry.lock().reclaim_scan();
        let mut scanned = 0;
        let mut seen = 0;
        loop {
            let (batch, count) = registry.lock().next_batch(&mut scan);
            if count == 0 {
                break;
            }
            seen += batch.iter().flatten().count();
            scanned += count;
            assert!(scanned <= last + 1);
        }
        assert_eq!(seen, 1);
        assert_eq!(registry.lock().scan_end, 1);
        let mut scan = registry.lock().reclaim_scan();
        assert_eq!(registry.lock().next_batch(&mut scan).1, 1);
        let reused = registry.lock().try_insert(Arc::downgrade(&file)).unwrap();
        assert_eq!(reused as usize, last);
        let (batch, count) = registry.lock().batch(last, REGISTRY_BATCH);
        assert_eq!(count, 1);
        assert!(Arc::ptr_eq(batch[0].as_ref().unwrap(), &file));
        drop(batch);
        InodeRegistry::retire(&registry, reused, &file);
        InodeRegistry::retire(&registry, 0, &file);
        drop(file);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn inode_registry_empty_batches_advance_and_last_pin_drops_after_unlock() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);
        let quota = TmpfsQuota::try_new(1 << 20, 32).unwrap();
        let mut files = std::vec::Vec::new();
        for i in 0..=REGISTRY_BATCH {
            files.push(
                RamFsInode::new_file_with_quota(1, i as u64 + 1, 0o600, 0, 0, Some(&quota))
                    .unwrap(),
            );
        }
        let last = files.pop().unwrap();
        let weak = Arc::downgrade(&last);
        drop(files);
        let mut scan = TMPFS_SWAP_REGISTRY.lock().reclaim_scan();
        let (empty, examined) = TMPFS_SWAP_REGISTRY.lock().next_batch(&mut scan);
        assert_eq!(examined, REGISTRY_BATCH);
        assert!(empty.iter().all(Option::is_none));
        let (batch, examined) = TMPFS_SWAP_REGISTRY.lock().next_batch(&mut scan);
        assert_eq!(examined, 1);
        assert_eq!(TMPFS_SWAP_REGISTRY.lock().scan_cursor, 0);
        drop(last);
        assert!(weak.upgrade().is_some());
        drop(batch);
        assert!(weak.upgrade().is_none());
        drop((weak, quota));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }

    #[test]
    fn memfd_seals_shrink_grow_write_exec_and_seal_seal() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();

        // Ordinary RamFs regular file is NOT a memfd -> EINVAL on get/add seals.
        let plain = RamFsInode::new_file(fs.fs_id(), 999, 0o644, 0, 0).unwrap();
        assert_eq!(plain.get_seals(), Err(FsError::Invalid));
        assert_eq!(plain.add_seals(F_SEAL_WRITE), Err(FsError::Invalid));

        // Memfd without MFD_ALLOW_SEALING starts permanently sealed with F_SEAL_SEAL.
        let sealed_ro = fs.create_memfd_inode(false, false, 0, 0).unwrap();
        assert_eq!(sealed_ro.get_seals(), Ok(F_SEAL_SEAL));
        assert_eq!(
            sealed_ro.add_seals(F_SEAL_WRITE),
            Err(FsError::NotPermitted)
        );

        // Memfd with MFD_NOEXEC_SEAL starts non-executable with F_SEAL_EXEC.
        let noexec = fs.create_memfd_inode(true, true, 0, 0).unwrap();
        assert_eq!(noexec.get_seals(), Ok(F_SEAL_EXEC));
        assert_eq!(noexec.stat().unwrap().mode.perm & 0o111, 0);
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let mut attr = SetAttr::default();
            attr.mode = Some(0o755);
            assert_eq!(noexec.setattr(&attr, &ctx), Err(FsError::NotPermitted));
            attr.mode = Some(0o600);
            assert_eq!(noexec.setattr(&attr, &ctx), Ok(()));
        }

        // Memfd with MFD_ALLOW_SEALING enforces shrink/grow/write/seal_seal.
        let mfd = fs.create_memfd_inode(true, false, 0, 0).unwrap();
        assert_eq!(mfd.get_seals(), Ok(0));
        assert_eq!(mfd.write_at(0, b"hello world"), Ok(11));
        assert_eq!(mfd.add_seals(0x8000_0000), Err(FsError::Invalid));

        // F_SEAL_SHRINK blocks shrinking, still allows growing.
        assert_eq!(mfd.add_seals(F_SEAL_SHRINK), Ok(()));
        assert_eq!(mfd.truncate(5), Err(FsError::NotPermitted));
        assert_eq!(mfd.truncate(16), Ok(()));

        // F_SEAL_GROW blocks growing via truncate or write past EOF.
        assert_eq!(mfd.add_seals(F_SEAL_GROW), Ok(()));
        assert_eq!(mfd.truncate(32), Err(FsError::NotPermitted));
        assert_eq!(mfd.write_at(14, b"1234"), Err(FsError::NotPermitted));
        assert_eq!(mfd.append_write(b"!"), Err(FsError::NotPermitted));
        // Overwriting within existing size still succeeds until F_SEAL_WRITE.
        assert_eq!(mfd.write_at(0, b"HELLO"), Ok(5));

        // F_SEAL_WRITE blocks all write/append mutations.
        assert_eq!(mfd.add_seals(F_SEAL_WRITE), Ok(()));
        assert_eq!(mfd.write_at(0, b"X"), Err(FsError::NotPermitted));
        assert_eq!(mfd.append_write(b""), Err(FsError::NotPermitted));

        // F_SEAL_SEAL locks the seal set permanently.
        assert_eq!(mfd.add_seals(F_SEAL_SEAL), Ok(()));
        assert_eq!(
            mfd.get_seals(),
            Ok(F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL)
        );
        assert_eq!(mfd.add_seals(F_SEAL_EXEC), Err(FsError::NotPermitted));
        drop((plain, sealed_ro, noexec, mfd, fs));
    }

    #[test]
    fn memfd_shared_mmap_blocks_seal_write_until_detach() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let mfd = fs.create_memfd_inode(true, false, 0, 0).unwrap();

        // Active writable MAP_SHARED blocks F_SEAL_WRITE with EBUSY,
        // but allows F_SEAL_FUTURE_WRITE.
        assert_eq!(mfd.try_mmap_shared_attach(true), Ok(()));
        assert_eq!(mfd.add_seals(F_SEAL_WRITE), Err(FsError::Busy));
        assert_eq!(mfd.add_seals(F_SEAL_FUTURE_WRITE), Ok(()));

        // New writable MAP_SHARED attach or upgrade is now rejected with EPERM,
        // while read-only MAP_SHARED attach still succeeds.
        assert_eq!(mfd.try_mmap_shared_attach(true), Err(FsError::NotPermitted));
        assert_eq!(
            mfd.try_mmap_shared_upgrade_writable(),
            Err(FsError::NotPermitted)
        );
        assert_eq!(mfd.try_mmap_shared_attach(false), Ok(()));
        mfd.mmap_shared_detach_with_mode(false);

        // Once the existing writable MAP_SHARED detaches, F_SEAL_WRITE succeeds.
        mfd.mmap_shared_detach_with_mode(true);
        assert_eq!(mfd.add_seals(F_SEAL_WRITE), Ok(()));
        drop((mfd, fs));
    }

    #[test]
    fn ramfs_readdir_dirent_legacy_batch_wire_format_and_pagination() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let (f_ino, d_ino, l_ino) = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let f = fs
                .create(&root, "alpha.txt", FileMode::regular(0o644), &ctx)
                .unwrap();
            let d = fs
                .create(&root, "sub", FileMode::directory(0o755), &ctx)
                .unwrap();
            let l = fs.symlink(&root, "lnk", "alpha.txt", &ctx).unwrap();
            (
                f.stat().unwrap().ino,
                d.stat().unwrap().ino,
                l.stat().unwrap().ino,
            )
        };

        // Buffer smaller than first entry (".", reclen=24) must return Invalid.
        let mut tiny = [core::mem::MaybeUninit::<u8>::uninit(); 16];
        assert_eq!(
            root.readdir_dirent_legacy_batch(0, &mut tiny),
            Some(Err(FsError::Invalid))
        );

        // Paginate with a 48-byte buffer (fits two 24-byte records per batch).
        let mut all = alloc::vec::Vec::new();
        let mut offset = 0usize;
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 48];
        loop {
            let (written, next_off) = root
                .readdir_dirent_legacy_batch(offset, &mut buf)
                .unwrap()
                .unwrap();
            if written == 0 {
                break;
            }
            assert!(next_off > offset);
            let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), written) };
            let mut cursor = 0usize;
            while cursor < written {
                let ino = u64::from_ne_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                let d_off = i64::from_ne_bytes(bytes[cursor + 8..cursor + 16].try_into().unwrap());
                let reclen = u16::from_ne_bytes(bytes[cursor + 16..cursor + 18].try_into().unwrap())
                    as usize;
                assert_eq!(reclen % 8, 0);
                assert!(reclen >= 24 && cursor + reclen <= written);
                let name_area = &bytes[cursor + 18..cursor + reclen - 1];
                let nul_pos = name_area.iter().position(|&b| b == 0).unwrap();
                assert!(name_area[nul_pos..].iter().all(|&b| b == 0));
                let name = core::str::from_utf8(&name_area[..nul_pos]).unwrap();
                let d_type = bytes[cursor + reclen - 1];
                all.push((ino, d_off, alloc::string::String::from(name), d_type));
                cursor += reclen;
            }
            offset = next_off;
        }

        assert_eq!(all.len(), 5);
        assert_eq!(all[0].2, ".");
        assert_eq!(all[0].3, 4); // DT_DIR
        assert_eq!(all[1].2, "..");
        assert_eq!(all[1].3, 4); // DT_DIR
        assert!(all
            .iter()
            .any(|(i, _, n, dt)| *i == f_ino && n == "alpha.txt" && *dt == 8));
        assert!(all
            .iter()
            .any(|(i, _, n, dt)| *i == d_ino && n == "sub" && *dt == 4));
        assert!(all
            .iter()
            .any(|(i, _, n, dt)| *i == l_ino && n == "lnk" && *dt == 10));
        drop((root, fs));
    }

    #[test]
    fn tmpfs_shared_fault_charges_sparse_pages_once_and_reuses_released_space() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let fs = RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, Some(65536), Some(4)).unwrap();
        let file = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            fs.create(&fs.root_inode(), "sparse", FileMode::regular(0o600), &setup)
                .unwrap()
        };
        let free = || fs.statfs().unwrap().f_bfree;
        let fault = |index| {
            let _guard = file.mmap_fault_lock().unwrap().lock();
            file.mmap_prepare_fault(index)
        };
        file.truncate(1024 * 1024).unwrap();
        assert_eq!(free(), 16);
        file.write_at(0, b"x").unwrap();
        for i in 0..16 {
            fault(i * 7).unwrap();
            fault(i * 7).unwrap();
        }
        assert_eq!(free(), 0);
        assert_eq!(fault(1), Err(FsError::NoSpace));
        assert_eq!(file.write_at(4096, b"x"), Err(FsError::NoSpace));
        assert_eq!(free(), 0);
        file.fallocate(3, 0, 4096).unwrap();
        assert_eq!(free(), 1);
        fault(1).unwrap();
        assert_eq!(free(), 0);
        file.truncate(0).unwrap();
        assert_eq!(fault(0), Err(FsError::Invalid));
        assert_eq!(free(), 16);
        file.truncate(8192).unwrap();
        assert!(fault(0).unwrap());
        assert_eq!(fault(2), Err(FsError::Invalid));
        assert_eq!(free(), 15);
        // Unrelated writes to another page must not block rolling back page 0.
        file.write_at(4096, b"y").unwrap();
        assert_eq!(free(), 14);
        {
            let _guard = file.mmap_fault_lock().unwrap().lock();
            file.mmap_finish_fault(0, false);
        }
        assert_eq!(free(), 15);
        // If a concurrent fallocate or write claims page 0, rollback preserves it.
        assert!(fault(0).unwrap());
        assert_eq!(free(), 14);
        file.fallocate(0, 0, 4096).unwrap();
        {
            let _guard = file.mmap_fault_lock().unwrap().lock();
            file.mmap_finish_fault(0, false);
        }
        assert_eq!(free(), 14);
        assert!(!fault(0).unwrap());
        file.truncate(0).unwrap();
        assert_eq!(free(), 16);
        // Read-only range precheck rejects a 17-page request on a 16-page mount
        // without allocating or charging any pages, and accepts a 16-page request.
        file.truncate(17 * 4096).unwrap();
        assert_eq!(file.mmap_check_fault_range(0, 17), Err(FsError::NoSpace));
        assert_eq!(free(), 16);
        assert_eq!(file.mmap_check_fault_range(0, 16), Ok(()));
        assert_eq!(free(), 16);
        file.truncate(0).unwrap();
        assert_eq!(free(), 16);
    }

    #[test]
    fn tmpfs_quota_enforces_size_and_inode_limits_and_updates_statfs() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();

        // 16 KiB byte cap (4 pages), 4 total inodes (root + 3 children).
        let fs = RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, Some(16 * 1024), Some(4))
            .expect("create bounded tmpfs");
        let root = fs.root_inode();
        let st0 = fs.statfs().expect("initial statfs");
        assert_eq!(st0.f_type, RamFs::TMPFS_MAGIC);
        assert_eq!(st0.f_blocks, 4);
        assert_eq!(st0.f_bfree, 4);
        assert_eq!(st0.f_files, 4);
        assert_eq!(st0.f_ffree, 3); // root occupies 1 inode

        let (f1, f2, f3) = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            let f1 = fs
                .create(&root, "a", FileMode::regular(0o644), &setup)
                .expect("create a");
            let f2 = fs
                .create(&root, "b", FileMode::regular(0o644), &setup)
                .expect("create b");
            let f3 = fs
                .create(&root, "c", FileMode::regular(0o644), &setup)
                .expect("create c");
            // 5th inode exceeds nr_inodes=4 -> ENOSPC.
            assert_eq!(
                fs.create(&root, "d", FileMode::regular(0o644), &setup)
                    .err(),
                Some(FsError::NoSpace)
            );
            (f1, f2, f3)
        };
        let st_full_inodes = fs.statfs().expect("statfs at inode limit");
        assert_eq!(st_full_inodes.f_ffree, 0);

        // Write 12 KiB succeeds, writing 8 KiB more exceeds 16 KiB -> ENOSPC.
        let twelve_k = alloc::vec![0x5au8; 12 * 1024];
        assert_eq!(f1.write_at(0, &twelve_k), Ok(12 * 1024));
        let eight_k = alloc::vec![0xa5u8; 8 * 1024];
        assert_eq!(f2.write_at(0, &eight_k), Err(FsError::NoSpace));
        let st_mid = fs.statfs().expect("statfs after 12 KiB write");
        assert_eq!(st_mid.f_bfree, 1);

        // Truncate f1 to 0 reclaims bytes immediately.
        f1.truncate(0).expect("truncate f1");
        assert_eq!(fs.statfs().expect("statfs after truncate").f_bfree, 4);
        assert_eq!(f2.write_at(0, &eight_k), Ok(8 * 1024));

        // Unlink + drop f3 (and flush deferred topology retirement) reclaims an inode slot.
        let f3_ino = f3.ino();
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            fs.unlink(&root, "c", f3_ino, Some(false), &setup)
                .expect("unlink c");
        }
        drop(f3);
        assert_eq!(fs.statfs().expect("statfs after drop").f_ffree, 1);
        let f4 = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            fs.create(&root, "d", FileMode::regular(0o644), &setup)
                .expect("create d after reclaim")
        };

        drop((f1, f2, f4, root, fs));
    }

    #[test]
    fn tmpfs_mknod_standard_char_devices_and_devfs_full() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = RamFs::try_new_tmpfs_with_options(0o755, 0, 0, Some(64 * 1024), Some(32))
            .expect("tmpfs");
        let root = fs.root_inode();

        let (null_ino, zero_ino, full_ino, urand_ino, whiteout_ino) = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            let mk = |name: &str, maj: u32, min: u32| {
                fs.mknod_device(
                    &root,
                    name,
                    FileMode::char_device(0o666),
                    crate::devfs::make_dev(maj, min) as u64,
                    &setup,
                )
                .expect("mknod char device")
            };
            (
                mk("null", 1, 3),
                mk("zero", 1, 5),
                mk("full", 1, 7),
                mk("urandom", 1, 9),
                mk("whiteout", 0, 0),
            )
        };

        // /dev/null (1,3): read EOF, write succeeds.
        assert_eq!(null_ino.stat().unwrap().rdev, crate::devfs::make_dev(1, 3));
        let mut buf = [0xAAu8; 16];
        assert_eq!(null_ino.read_at(0, &mut buf), Ok(0));
        assert_eq!(null_ino.write_at(0, b"discard"), Ok(7));
        let null_prep = PreparedFileHandle::try_new()
            .expect("prep null")
            .bind_filesystem(fs.clone());
        assert!(null_ino
            .open(OpenFlags(OpenFlags::O_RDWR), null_prep)
            .is_ok());

        // /dev/zero (1,5): read zeros, write succeeds.
        assert_eq!(zero_ino.read_at(0, &mut buf), Ok(16));
        assert_eq!(buf, [0u8; 16]);
        assert_eq!(zero_ino.write_at(0, b"discard"), Ok(7));

        // /dev/full (1,7): read zeros, write fails with ENOSPC (NoSpace).
        buf.fill(0xFF);
        assert_eq!(full_ino.read_at(0, &mut buf), Ok(16));
        assert_eq!(buf, [0u8; 16]);
        assert_eq!(full_ino.write_at(0, b"nope"), Err(FsError::NoSpace));

        // /dev/urandom (1,9): read fills bytes.
        assert_eq!(urand_ino.read_at(0, &mut buf), Ok(16));
        assert_eq!(urand_ino.write_at(0, b"seed"), Ok(4));

        // OverlayFS whiteout (0,0): fails closed with ENXIO (NoDevice).
        let wo_prep = PreparedFileHandle::try_new()
            .expect("prep wo")
            .bind_filesystem(fs.clone());
        assert!(matches!(
            whiteout_ino.open(OpenFlags(OpenFlags::O_RDONLY), wo_prep),
            Err(FsError::NoDevice)
        ));

        // DevFs also exposes /dev/full (1,7).
        let devfs = crate::DevFs::new();
        let dev_full = devfs
            .lookup(&devfs.root_inode(), "full")
            .expect("lookup /dev/full");
        assert_eq!(dev_full.stat().unwrap().rdev, crate::devfs::make_dev(1, 7));
        assert_eq!(dev_full.write_at(0, b"x"), Err(FsError::NoSpace));
    }

    #[test]
    fn memfd_seal_exec_wx_and_noexec_seal_defaults() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. MFD_NOEXEC_SEAL without explicit MFD_ALLOW_SEALING implies allow_sealing
        //    (Linux 6.6+ mm/memfd.c): initial seals are F_SEAL_EXEC (32), not 33.
        let noexec = RamFsInode::new_memfd(99, 1001, false, true, 0, 0).expect("new_memfd noexec");
        assert_eq!(noexec.get_seals(), Ok(F_SEAL_EXEC));
        assert_eq!(noexec.add_seals(F_SEAL_WRITE), Ok(()));
        assert_eq!(noexec.get_seals(), Ok(F_SEAL_EXEC | F_SEAL_WRITE));

        // 2. Executable memfd (0o777) + F_SEAL_EXEC automatically applies F_WX_SEALS (62).
        let exec_mfd = RamFsInode::new_memfd(99, 1002, true, false, 0, 0).expect("new_memfd exec");
        assert_eq!(exec_mfd.get_seals(), Ok(0));
        assert_eq!(exec_mfd.add_seals(F_SEAL_EXEC), Ok(()));
        assert_eq!(
            exec_mfd.get_seals(),
            Ok(F_SEAL_EXEC | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE)
        );

        // 3. Non-executable memfd (chmod 0o644) + F_SEAL_EXEC sets ONLY F_SEAL_EXEC (32).
        let nonexec_mfd =
            RamFsInode::new_memfd(99, 1003, true, false, 0, 0).expect("new_memfd nonexec");
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            nonexec_mfd
                .setattr(
                    &SetAttr {
                        mode: Some(0o644),
                        ..SetAttr::default()
                    },
                    &setup,
                )
                .expect("chmod 0644");
        }
        assert_eq!(nonexec_mfd.add_seals(F_SEAL_EXEC), Ok(()));
        assert_eq!(nonexec_mfd.get_seals(), Ok(F_SEAL_EXEC));
    }

    #[test]
    fn ramfs_timestamps_use_realtime_across_create_write_and_setattr() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct WallClockRestore(u64);
        impl Drop for WallClockRestore {
            fn drop(&mut self) {
                if self.0 == 0 {
                    kernel_core::time::set_wall_clock_epoch_secs(0);
                } else {
                    let target = self.0.saturating_add(kernel_core::time::monotonic_ns());
                    let _ = kernel_core::time::set_wall_clock_ns(target);
                }
            }
        }
        let _restore = WallClockRestore(kernel_core::time::wall_clock_offset_ns());

        const EPOCH_1: u64 = 1_760_000_000;
        const EPOCH_2: u64 = 1_760_000_050;
        kernel_core::time::set_wall_clock_epoch_secs(EPOCH_1);

        let fs = RamFs::try_new().expect("create ramfs");
        let root = fs.root_inode();
        let file = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            fs.create(&root, "ts.txt", FileMode::regular(0o644), &setup)
                .expect("create file")
        };

        // 1. Creation stamps atime/mtime/ctime with CLOCK_REALTIME.
        let st_create = file.stat().expect("stat after create");
        assert!(st_create.atime.sec >= EPOCH_1 as i64);
        assert_eq!(
            (st_create.mtime.sec, st_create.mtime.nsec),
            (st_create.atime.sec, st_create.atime.nsec)
        );
        assert_eq!(
            (st_create.ctime.sec, st_create.ctime.nsec),
            (st_create.atime.sec, st_create.atime.nsec)
        );

        // 2. Extending write + subsequent in-place overwrite after wall-clock step
        //    must both stamp CLOCK_REALTIME (bypassing cached_write_ms stale ticks).
        assert_eq!(file.write_at(0, b"hello").expect("write extend"), 5);
        let st_w1 = file.stat().expect("stat after write 1");
        assert!(st_w1.mtime.sec >= EPOCH_1 as i64);
        assert_eq!(
            (st_w1.ctime.sec, st_w1.ctime.nsec),
            (st_w1.mtime.sec, st_w1.mtime.nsec)
        );

        kernel_core::time::set_wall_clock_epoch_secs(EPOCH_2);
        assert_eq!(file.write_at(0, b"HELLO").expect("write overwrite"), 5);
        let st_w2 = file.stat().expect("stat after write 2");
        assert!(st_w2.mtime.sec >= EPOCH_2 as i64);
        assert_eq!(
            (st_w2.ctime.sec, st_w2.ctime.nsec),
            (st_w2.mtime.sec, st_w2.mtime.nsec)
        );

        // 3. utimensat(UTIME_NOW) / touch keeps mtime and ctime on the same realtime clock.
        let touch_now = TimeSpec::realtime_now();
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            file.setattr(
                &SetAttr {
                    atime: Some(touch_now),
                    mtime: Some(touch_now),
                    ..SetAttr::default()
                },
                &setup,
            )
            .expect("touch setattr");
        }
        let st_touch = file.stat().expect("stat after touch");
        assert!(st_touch.mtime.sec >= EPOCH_2 as i64);
        assert!(st_touch.ctime.sec >= st_touch.mtime.sec);
        assert!((st_touch.ctime.sec - st_touch.mtime.sec) <= 1);

        // 4. Explicit past mtime updates mtime while ctime stays on CLOCK_REALTIME.
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            file.setattr(
                &SetAttr {
                    mtime: Some(TimeSpec::new(1_600_000_000, 0)),
                    ..SetAttr::default()
                },
                &setup,
            )
            .expect("past mtime setattr");
        }
        let st_past = file.stat().expect("stat after past mtime");
        assert_eq!(st_past.mtime.sec, 1_600_000_000);
        assert!(st_past.ctime.sec >= EPOCH_2 as i64);
    }

    // Hosted pages count against a 512 KiB heap budget. Exercise the same
    // chunk loop with smaller transactions and deterministic unlock hooks.
    const TEST_CHUNK: u64 = 8;
    const TEST_PAGE: u64 = RAMFS_PAGE_SIZE as u64;

    fn test_file_state(file: &RamFsInode) -> &RwLock<FileState> {
        let NodeKind::File { state } = &file.kind else {
            panic!("expected a regular file");
        };
        state
    }

    fn assert_fallocate_usage(file: &RamFsInode, pages: u64, size: u64, baseline: usize) {
        let bytes = pages as usize * RAMFS_PAGE_SIZE;
        let stat = file.stat().unwrap();
        assert_eq!(stat.size, size);
        assert_eq!(stat.blocks, (bytes / 512) as u64);
        let state = test_file_state(file).read();
        assert_eq!(state.len(), size);
        assert_eq!(state.allocated_pages() as u64, pages);
        if let Some(quota) = &file.mount_quota {
            assert_eq!(quota.used_bytes.load(Ordering::Acquire), bytes);
        }
        assert_eq!(ramfs_bytes_used(), baseline + bytes);
    }

    #[test]
    fn fallocate_chunks_cover_unaligned_range_and_charge_only_missing_pages() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let pages = 2 * TEST_CHUNK + 1;
        let end = pages * TEST_PAGE - 3;
        let quota = TmpfsQuota::try_new((pages * TEST_PAGE) as usize, 1).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&quota)).unwrap();
        file.write_at(TEST_CHUNK * TEST_PAGE - 1, b"abc").unwrap();
        let state = test_file_state(&file);
        let mut yields = 0;
        file.preallocate::<TEST_CHUNK>(state, 1..end, false, false, || {
            yields += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(yields, 2);
        assert_fallocate_usage(&file, pages, end, baseline);
        assert_eq!(file.seek_hole(1), Ok(end));
        let mut buf = [0; 3];
        file.read_at(TEST_CHUNK * TEST_PAGE - 1, &mut buf).unwrap();
        assert_eq!(&buf, b"abc");

        file.preallocate::<TEST_CHUNK>(state, 1..end, true, true, || Ok(()))
            .unwrap();
        file.read_at(TEST_CHUNK * TEST_PAGE - 1, &mut buf).unwrap();
        assert_eq!(buf, [0; 3]);
        assert_fallocate_usage(&file, pages, end, baseline);
        drop(file);
        assert_eq!(quota.used_bytes.load(Ordering::Acquire), 0);
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn fallocate_interrupt_keeps_one_charged_chunk_and_retry_does_not_double_charge() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let end = 3 * TEST_CHUNK * TEST_PAGE;
        let quota = TmpfsQuota::try_new(end as usize, 1).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&quota)).unwrap();
        file.truncate(17).unwrap();
        let state = test_file_state(&file);
        let result = file
            .preallocate::<TEST_CHUNK>(state, 0..end, false, false, || Err(FsError::Interrupted));
        assert_eq!(result, Err(FsError::Interrupted));
        assert_fallocate_usage(&file, TEST_CHUNK, 17, baseline);
        file.fallocate(0, 0, end).unwrap();
        assert_fallocate_usage(&file, 3 * TEST_CHUNK, end, baseline);
        file.truncate(0).unwrap();
        assert_fallocate_usage(&file, 0, 0, baseline);
    }

    #[test]
    fn fallocate_rechecks_memfd_seals_between_chunks() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let end = 2 * TEST_CHUNK * TEST_PAGE;
        for seal in [F_SEAL_GROW, F_SEAL_WRITE, F_SEAL_FUTURE_WRITE] {
            let file = RamFsInode::new_memfd(1, 1, true, false, 0, 0).unwrap();
            let state = test_file_state(&file);
            let result = file.preallocate::<TEST_CHUNK>(state, 0..end, false, false, || {
                assert!(state.try_write().is_some());
                file.add_seals(seal)
            });
            assert_eq!(result, Err(FsError::NotPermitted));
            assert_fallocate_usage(&file, TEST_CHUNK, 0, baseline);
        }
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn fallocate_rechecks_quota_and_discarded_pages_between_chunks() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let end = 2 * TEST_CHUNK * TEST_PAGE;
        let quota = TmpfsQuota::try_new(end as usize, 2).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&quota)).unwrap();
        let other = RamFsInode::new_file_with_quota(1, 2, 0o600, 0, 0, Some(&quota)).unwrap();
        let state = test_file_state(&file);
        assert_eq!(
            file.preallocate::<TEST_CHUNK>(state, 0..end + 1, false, false, || Ok(())),
            Err(FsError::NoSpace)
        );
        assert_fallocate_usage(&file, 0, 0, baseline);
        let result = file.preallocate::<TEST_CHUNK>(state, 0..end, false, false, || {
            other.fallocate(0, 0, TEST_PAGE)
        });
        assert_eq!(result, Err(FsError::NoSpace));
        drop(other);
        assert_fallocate_usage(&file, TEST_CHUNK, 0, baseline);
        let result =
            file.preallocate::<TEST_CHUNK>(state, 0..end, false, false, || file.truncate(0));
        assert_eq!(result, Err(FsError::Again));
        assert_fallocate_usage(&file, 0, 0, baseline);
    }

    #[test]
    fn fallocate_zero_range_failure_preserves_existing_data() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let end = 2 * TEST_CHUNK * TEST_PAGE;
        let quota = TmpfsQuota::try_new(end as usize, 2).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&quota)).unwrap();
        let other = RamFsInode::new_file_with_quota(1, 2, 0o600, 0, 0, Some(&quota)).unwrap();
        // Populate chunk 0 with non-zero user data; leave chunk 1 sparse.
        let payload = [0xABu8; 4096];
        for pg in 0..TEST_CHUNK {
            file.write_at(pg * TEST_PAGE, &payload).unwrap();
        }
        let orig_size = TEST_CHUNK * TEST_PAGE;
        let state = test_file_state(&file);

        // Interrupt between Phase-1 chunks: existing chunk-0 bytes must survive.
        let res = file
            .preallocate::<TEST_CHUNK>(state, 0..end, false, true, || Err(FsError::Interrupted));
        assert_eq!(res, Err(FsError::Interrupted));
        let mut buf = [0u8; 4096];
        file.read_at(0, &mut buf).unwrap();
        assert_eq!(buf, payload);
        assert_fallocate_usage(&file, TEST_CHUNK, orig_size, baseline);

        // Concurrent quota exhaustion before Phase-1 chunk 1: data still survives.
        let res = file.preallocate::<TEST_CHUNK>(state, 0..end, false, true, || {
            other.fallocate(0, 0, TEST_PAGE)
        });
        assert_eq!(res, Err(FsError::NoSpace));
        drop(other);
        file.read_at((TEST_CHUNK - 1) * TEST_PAGE, &mut buf)
            .unwrap();
        assert_eq!(buf, payload);
        assert_fallocate_usage(&file, TEST_CHUNK, orig_size, baseline);

        // Once quota is available, ZERO_RANGE allocates chunk 1, zeroes all, and grows EOF.
        file.preallocate::<TEST_CHUNK>(state, 0..end, false, true, || Ok(()))
            .unwrap();
        file.read_at(0, &mut buf).unwrap();
        assert_eq!(buf, [0u8; 4096]);
        assert_fallocate_usage(&file, 2 * TEST_CHUNK, end, baseline);

        // Phase-2 interruption on a fully populated file: chunk 0 is zeroed,
        // chunk 1 keeps its data, EOF/quota remain consistent, and set-ID
        // clearing strips S_ISUID/S_ISGID on the committed partial zero.
        for pg in 0..(2 * TEST_CHUNK) {
            file.write_at(pg * TEST_PAGE, &payload).unwrap();
        }
        let dyn_inode: Arc<dyn Inode> = file.clone();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            dyn_inode
                .setattr(
                    &SetAttr {
                        mode: Some(0o6755),
                        ..Default::default()
                    },
                    &ctx,
                )
                .unwrap();
        }
        assert_eq!(dyn_inode.stat().unwrap().mode.perm, 0o6755);
        let res = file
            .preallocate::<TEST_CHUNK>(state, 0..end, false, true, || Err(FsError::Interrupted));
        assert_eq!(res, Err(FsError::Interrupted));
        let post = crate::manager::finish_fallocate_post_op(
            &dyn_inode,
            dyn_inode.ino(),
            false,
            true,
            false,
            res.map_err(Into::into),
        );
        assert_eq!(post, Err(kernel_core::SyscallError::EINTR));
        assert_eq!(dyn_inode.stat().unwrap().mode.perm, 0o0755);

        // Late Phase-2 NoSpace (e.g. ownership re-adoption failure) must also
        // strip set-ID bits via the manager post-op path.
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            dyn_inode
                .setattr(
                    &SetAttr {
                        mode: Some(0o6755),
                        ..Default::default()
                    },
                    &ctx,
                )
                .unwrap();
        }
        let res =
            file.preallocate::<TEST_CHUNK>(state, 0..end, false, true, || Err(FsError::NoSpace));
        assert_eq!(res, Err(FsError::NoSpace));
        let post = crate::manager::finish_fallocate_post_op(
            &dyn_inode,
            dyn_inode.ino(),
            false,
            true,
            false,
            res.map_err(Into::into),
        );
        assert_eq!(post, Err(kernel_core::SyscallError::ENOSPC));
        assert_eq!(dyn_inode.stat().unwrap().mode.perm, 0o0755);
        file.read_at(0, &mut buf).unwrap();
        assert_eq!(buf, [0u8; 4096]);
        file.read_at(TEST_CHUNK * TEST_PAGE, &mut buf).unwrap();
        assert_eq!(buf, payload);
        assert_fallocate_usage(&file, 2 * TEST_CHUNK, end, baseline);
        drop((dyn_inode, file));
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn fallocate_detects_discard_replace_and_claims_prefix_provisional_faults() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let end = (TEST_CHUNK + 1) * TEST_PAGE;
        let quota = TmpfsQuota::try_new((2 * TEST_CHUNK * TEST_PAGE) as usize, 1).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&quota)).unwrap();
        file.truncate(end).unwrap();
        let state = test_file_state(&file);

        // Case 1: Between chunks, punch page `TEST_CHUNK - 1` and recreate it
        // provisionally via `mmap_prepare_fault`. Even though the prefix page
        // count matches `TEST_CHUNK`, `discard_seq` must reject the race.
        let result = file.preallocate::<TEST_CHUNK>(state, 0..end, true, false, || {
            file.fallocate(0x03, (TEST_CHUNK - 1) * TEST_PAGE, TEST_PAGE)?;
            assert_eq!(file.mmap_prepare_fault(TEST_CHUNK - 1), Ok(true));
            Ok(())
        });
        assert_eq!(result, Err(FsError::Again));
        file.mmap_finish_fault(TEST_CHUNK - 1, false);
        file.truncate(0).unwrap();
        assert_fallocate_usage(&file, 0, 0, baseline);

        // Case 2: A pre-existing provisional fault in chunk 0 must be claimed
        // across `[first, end_pg)` so a later fault rollback cannot punch a hole
        // after `preallocate` returns `Ok(())`.
        file.truncate(end).unwrap();
        assert_eq!(file.mmap_prepare_fault(0), Ok(true));
        file.preallocate::<TEST_CHUNK>(state, 0..end, true, false, || Ok(()))
            .unwrap();
        file.mmap_finish_fault(0, false);
        assert_fallocate_usage(&file, TEST_CHUNK + 1, end, baseline);
        drop(file);
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn fallocate_keep_size_respects_grow_seal_and_unsupported_modes_return_opnotsupp() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        let file = RamFsInode::new_memfd(1, 1, true, false, 0, 0).unwrap();
        // Unsupported flags return OpNotSupp (EOPNOTSUPP), not NotSupported (ENOSYS).
        assert_eq!(file.fallocate(0x08, 0, TEST_PAGE), Err(FsError::OpNotSupp));
        assert_eq!(file.fallocate(0x02, 0, TEST_PAGE), Err(FsError::OpNotSupp));
        assert_eq!(file.fallocate(0x13, 0, TEST_PAGE), Err(FsError::OpNotSupp));

        file.truncate(TEST_PAGE).unwrap();
        file.add_seals(F_SEAL_GROW).unwrap();
        // In-bounds KEEP_SIZE is permitted under F_SEAL_GROW.
        assert_eq!(file.fallocate(0x01, 0, TEST_PAGE), Ok(()));
        // Extending past i_size even with KEEP_SIZE is rejected by F_SEAL_GROW.
        assert_eq!(
            file.fallocate(0x01, 0, 2 * TEST_PAGE),
            Err(FsError::NotPermitted)
        );
        drop(file);
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn fallocate_preflight_checks_global_ramfs_quota_before_first_chunk() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let baseline = ramfs_bytes_used();
        // Reserve almost the entire global ramfs quota so the mount quota has
        // plenty of room, chunk 0 alone would fit, but the full 2-chunk request
        // exceeds the global ramfs byte cap.
        let one_chunk = (TEST_CHUNK * TEST_PAGE) as usize;
        let max_total = runtime_max_total_bytes();
        let reserve = max_total - baseline - one_chunk;
        let global_guard = QuotaGuard::try_new(reserve, None).unwrap();
        let mount_quota = TmpfsQuota::try_new(4 * one_chunk, 1).unwrap();
        let file = RamFsInode::new_file_with_quota(1, 1, 0o600, 0, 0, Some(&mount_quota)).unwrap();
        let state = test_file_state(&file);
        let result =
            file.preallocate::<TEST_CHUNK>(state, 0..(2 * one_chunk as u64), false, false, || {
                Ok(())
            });
        assert_eq!(result, Err(FsError::NoSpace));
        assert_eq!(mount_quota.used_bytes.load(Ordering::Acquire), 0);
        assert_eq!(state.read().allocated_pages(), 0);
        drop((file, global_guard));
        assert_eq!(ramfs_bytes_used(), baseline);
    }

    #[test]
    fn tmpfs_sparse_truncate_1tb_punch_hole_quota_and_seek_data_hole() {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
        const ONE_TIB: u64 = 1u64 << 40;

        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();

        // Tiny 16 KiB tmpfs (4 pages): 1 TiB sparse truncate must succeed with 0 blocks used.
        let fs = RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, Some(16 * 1024), Some(8))
            .expect("create bounded tmpfs");
        let root = fs.root_inode();
        let (sp, f2) = {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            let sp = fs
                .create(&root, "sparse", FileMode::regular(0o644), &setup)
                .expect("create sparse");
            let f2 = fs
                .create(&root, "punch", FileMode::regular(0o644), &setup)
                .expect("create punch");
            (sp, f2)
        };

        sp.truncate(ONE_TIB).expect("1 TiB sparse truncate");
        let st = sp.stat().expect("stat 1 TiB sparse");
        assert_eq!(st.size, ONE_TIB);
        assert_eq!(st.blocks, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, 4);

        // Reading inside sparse holes returns zeros without allocating pages.
        let mut buf = [0xAAu8; 64];
        assert_eq!(sp.read_at(0, &mut buf).unwrap(), 64);
        assert!(buf.iter().all(|&b| b == 0));
        buf.fill(0xBB);
        assert_eq!(sp.read_at(ONE_TIB - 64, &mut buf).unwrap(), 64);
        assert!(buf.iter().all(|&b| b == 0));
        assert_eq!(sp.stat().unwrap().blocks, 0);

        // SEEK_DATA / SEEK_HOLE on an all-hole file.
        assert_eq!(sp.seek_data(0), Err(FsError::NoDevice));
        assert_eq!(sp.seek_hole(0), Ok(0));
        assert_eq!(sp.seek_hole(ONE_TIB), Err(FsError::NoDevice));

        // Write 5 bytes at offset 8192: allocates exactly 1 page (8 sectors).
        assert_eq!(sp.write_at(8192, b"HELLO").unwrap(), 5);
        assert_eq!(sp.stat().unwrap().blocks, 8);
        assert_eq!(fs.statfs().unwrap().f_bfree, 3);
        assert_eq!(sp.seek_data(0), Ok(8192));
        assert_eq!(sp.seek_data(8194), Ok(8194));
        assert_eq!(sp.seek_data(12288), Err(FsError::NoDevice));
        assert_eq!(sp.seek_hole(0), Ok(0));
        assert_eq!(sp.seek_hole(8192), Ok(12288));

        // Write 3 pages (12 KiB) into f2, filling the remaining 3 pages of quota.
        let mut p = [0u8; 4096];
        for i in 0..3u64 {
            p.fill((i as u8) + 0x11);
            assert_eq!(f2.write_at(i * 4096, &p).unwrap(), 4096);
        }
        assert_eq!(f2.stat().unwrap().size, 12288);
        assert_eq!(f2.stat().unwrap().blocks, 24);
        assert_eq!(fs.statfs().unwrap().f_bfree, 0);

        // Punch middle full page [4096, 8192): frees 1 page, restores f_bfree to 1.
        f2.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 4096, 4096)
            .expect("punch middle page");
        assert_eq!(f2.stat().unwrap().size, 12288);
        assert_eq!(f2.stat().unwrap().blocks, 16);
        assert_eq!(fs.statfs().unwrap().f_bfree, 1);
        assert_eq!(f2.seek_hole(0), Ok(4096));
        assert_eq!(f2.seek_data(4096), Ok(8192));

        let mut check = [0u8; 4096];
        assert_eq!(f2.read_at(4096, &mut check).unwrap(), 4096);
        assert!(check.iter().all(|&b| b == 0));

        // Unaligned punch [1000..9000): zeroes partial head & tail without allocating middle.
        f2.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 1000, 8000)
            .expect("unaligned punch");
        assert_eq!(f2.stat().unwrap().blocks, 16);
        assert_eq!(f2.read_at(0, &mut check).unwrap(), 4096);
        assert!(check[..1000].iter().all(|&b| b == 0x11));
        assert!(check[1000..].iter().all(|&b| b == 0));
        assert_eq!(f2.read_at(8192, &mut check).unwrap(), 4096);
        assert!(check[..808].iter().all(|&b| b == 0));
        assert!(check[808..].iter().all(|&b| b == 0x13));

        // Punching the entire file reclaims all remaining blocks while keeping size.
        f2.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 12288)
            .expect("punch whole file");
        assert_eq!(f2.stat().unwrap().size, 12288);
        assert_eq!(f2.stat().unwrap().blocks, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, 3);
        assert_eq!(f2.seek_data(0), Err(FsError::NoDevice));

        // POSIX fallocate(len == 0) must return EINVAL.
        assert_eq!(f2.fallocate(0, 0, 0), Err(FsError::Invalid));
        assert_eq!(
            f2.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 0),
            Err(FsError::Invalid)
        );

        // Preallocated pages beyond i_size (via KEEP_SIZE) must be reclaimable by
        // both PUNCH_HOLE and same-size truncate(old_len).
        f2.fallocate(FALLOC_FL_KEEP_SIZE, 16384, 8192)
            .expect("preallocate 2 pages past i_size");
        assert_eq!(f2.stat().unwrap().size, 12288);
        assert_eq!(f2.stat().unwrap().blocks, 16);
        assert_eq!(fs.statfs().unwrap().f_bfree, 1);

        f2.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 16384, 4096)
            .expect("punch first preallocated page past i_size");
        assert_eq!(f2.stat().unwrap().blocks, 8);
        assert_eq!(fs.statfs().unwrap().f_bfree, 2);

        f2.truncate(12288)
            .expect("same-size truncate reclaims tail preallocated page");
        assert_eq!(f2.stat().unwrap().blocks, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, 3);

        drop((sp, f2, root, fs));
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying stable getdents cookies during unlink)
    fn tmpfs_getdents_delete_while_iterating_1000_files_allows_rmdir() {
        let _serial = HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::RamFs);

        // 1. Non-monotonic creation names ("entry-0", "entry-1", "entry-10", "entry-2", ...)
        //    exercise the general `simple_offset` cookie path across 1,000 entries
        //    with a 4 KiB `getdents64` buffer while unlinking every returned entry.
        //    Hard-linking one backing file creates 1,000 directory entries well
        //    within the default 1x hosted `HeapClass::RamFs` budget.
        const COUNT: usize = 1000;
        let fs = RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, None, Some(2048)).unwrap();
        let root = fs.root_inode();
        let (dir, seed) = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let dir = fs
                .create(&root, "work", FileMode::directory(0o755), &ctx)
                .unwrap();
            let seed = fs
                .create(&root, "seed", FileMode::regular(0o644), &ctx)
                .unwrap();
            for i in 0..COUNT {
                let name = std::format!("entry-{i}");
                fs.link(&dir, &name, &seed, &ctx).unwrap();
            }
            (dir, seed)
        };
        let dir_ino = dir.ino();

        let mut removed = std::collections::BTreeSet::new();
        let mut offset = 0usize;
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
        let mut batches = 0usize;
        loop {
            let (written, next_off) = dir
                .readdir_dirent64_batch(offset, &mut buf)
                .unwrap()
                .unwrap();
            if written == 0 {
                break;
            }
            batches += 1;
            assert!(next_off > offset);
            let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), written) };
            let mut cursor = 0usize;
            let mut to_unlink = Vec::new();
            while cursor < written {
                let ino = u64::from_ne_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                let reclen = u16::from_ne_bytes(bytes[cursor + 16..cursor + 18].try_into().unwrap())
                    as usize;
                let name_area = &bytes[cursor + 19..cursor + reclen];
                let nul_pos = name_area.iter().position(|&b| b == 0).unwrap();
                let name = core::str::from_utf8(&name_area[..nul_pos]).unwrap();
                if name != "." && name != ".." {
                    assert!(
                        removed.insert(String::from(name)),
                        "duplicate entry returned during delete-while-iterating: {}",
                        name
                    );
                    to_unlink.push((String::from(name), ino));
                }
                cursor += reclen;
            }
            {
                let guard = crate::topology::write();
                let ctx = guard.setup(0, 0);
                for (name, ino) in to_unlink {
                    fs.unlink(&dir, &name, ino, Some(false), &ctx).unwrap();
                }
            }
            offset = next_off;
        }
        assert!(
            batches > 1,
            "1,000 entries must span multiple 4 KiB batches"
        );
        assert_eq!(
            removed.len(),
            COUNT,
            "delete-while-iterating skipped entries: removed {} of {}",
            removed.len(),
            COUNT
        );

        // Directory is now completely empty so rmdir MUST succeed.
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            fs.unlink(&root, "work", dir_ino, Some(true), &ctx)
                .expect("rmdir after delete-while-iterating must succeed");
        }
        drop((seed, dir, root, fs));

        // 2. Monotonic creation names ("f-0000".."f-0199") exercise the
        //    `cookies_sorted_with_names` fast path across both `readdir` and
        //    `readdir_dirent_legacy_batch` while unlinking each entry.
        let fs2 = RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, None, Some(512)).unwrap();
        let root2 = fs2.root_inode();
        let dir2 = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let d = fs2
                .create(&root2, "mono", FileMode::directory(0o755), &ctx)
                .unwrap();
            for i in 0..200usize {
                let name = std::format!("f-{i:04}");
                fs2.create(&d, &name, FileMode::regular(0o644), &ctx)
                    .unwrap();
            }
            d
        };
        let dir2_ino = dir2.ino();

        // First half via single-entry `readdir`, second half via `readdir_dirent_legacy_batch`.
        let mut seen2 = 0usize;
        let mut off2 = 0usize;
        while seen2 < 100 {
            let Some((next, ent)) = dir2.readdir(off2).unwrap() else {
                break;
            };
            off2 = next;
            if ent.name != "." && ent.name != ".." {
                let guard = crate::topology::write();
                let ctx = guard.setup(0, 0);
                fs2.unlink(&dir2, &ent.name, ent.ino, Some(false), &ctx)
                    .unwrap();
                seen2 += 1;
            }
        }
        let mut leg_buf = [core::mem::MaybeUninit::<u8>::uninit(); 512];
        loop {
            let (written, next_off) = dir2
                .readdir_dirent_legacy_batch(off2, &mut leg_buf)
                .unwrap()
                .unwrap();
            if written == 0 {
                break;
            }
            let bytes =
                unsafe { core::slice::from_raw_parts(leg_buf.as_ptr().cast::<u8>(), written) };
            let mut cursor = 0usize;
            let mut to_unlink = Vec::new();
            while cursor < written {
                let ino = u64::from_ne_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                let reclen = u16::from_ne_bytes(bytes[cursor + 16..cursor + 18].try_into().unwrap())
                    as usize;
                let name_area = &bytes[cursor + 18..cursor + reclen - 1];
                let nul_pos = name_area.iter().position(|&b| b == 0).unwrap();
                let name = core::str::from_utf8(&name_area[..nul_pos]).unwrap();
                to_unlink.push((String::from(name), ino));
                cursor += reclen;
            }
            {
                let guard = crate::topology::write();
                let ctx = guard.setup(0, 0);
                for (name, ino) in to_unlink {
                    fs2.unlink(&dir2, &name, ino, Some(false), &ctx).unwrap();
                    seen2 += 1;
                }
            }
            off2 = next_off;
        }
        assert_eq!(seen2, 200);
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            fs2.unlink(&root2, "mono", dir2_ino, Some(true), &ctx)
                .expect("rmdir after mixed readdir+legacy delete must succeed");
        }
        drop((dir2, root2, fs2));
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), before);
    }
}

#[cfg(test)]
#[path = "ramfs_owner_tests.rs"]
mod owner_tests;
