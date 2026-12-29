//! Background Memory Compaction Thread (`kcompactd0`) & Physical Page Migration
//!
//! Pure Ring-0 kernel thread built on [`crate::kthread`] that reduces external
//! physical fragmentation so order-9 (2 MiB) huge-page allocations succeed
//! without unnecessary OOM kills or falling back to 4 KiB pages:
//! - Woken lock-free via [`mm::reclaim::request_kcompactd`] whenever a
//!   high-order (`1..=9`) or 2 MiB buddy allocation fails, or explicitly via
//!   [`wakeup_kcompactd`] from `khugepaged` / `scheduler_hook`.
//! - Drains per-CPU page caches first so fragmented PCP magazines coalesce
//!   naturally before any page copies are attempted.
//! - Scans bounded windows of 2 MiB-aligned physical pageblocks via
//!   [`mm::buddy_allocator::scan_compactable_2m_block`], preferring sparse
//!   partially-occupied blocks with zero reserved/higher-order pages, and
//!   pre-screens candidate frames via [`mm::rmap_collect_for_frame_checked`]
//!   so blocks pinned by unmovable kernel/shared/file frames are skipped cleanly.
//! - Migrates each eligible sole-owner private anonymous 4 KiB frame via
//!   [`migrate_anon_page`] into a destination frame allocated strictly outside
//!   the target 2 MiB pageblock (without splitting any existing `>= target_order`
//!   free block):
//!   1. Serializes with `mm.swap_out_in_progress`, `mm.fork_in_progress`,
//!      `mm.swap_out_inhibit`, `clear_child_tid`, `uprobe`, and `uffd`.
//!   2. Quiesces writers using `PTE_SWAP_WP` + [`mm::thp::begin_thp_collapse_wp`]
//!      + mandatory cross-CPU TLB shootdown BEFORE copying 4 KiB bytes.
//!   3. Atomically switches the PTE via `PageTableManager::replace_page`
//!      (updating `mm::rmap` and `GLOBAL_LRU`), performs a second mandatory
//!      cross-CPU TLB shootdown OUTSIDE all locks, and only then releases
//!      `PAGE_REF_COUNT` and frees the source frame back to buddy.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::{Mutex, Once};
use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame, Size4KiB};
use x86_64::{PhysAddr, VirtAddr};

use crate::fork::PAGE_REF_COUNT;
use crate::kthread::{kthread_run, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle};
use crate::owner_lock::OwnerCpuMutex;
use crate::process::{
    find_live_process_by_memory_space, find_live_process_by_memory_space_and_mm,
    mm_has_clear_child_tid_on_page, MmLock, MmState, ProcessArc, ProcessId, ProcessState,
};
use mm::buddy_allocator::HUGE_PAGE_2M_ORDER;
use mm::page_table::with_user_root_manager_sync;
use mm::thp::{begin_thp_collapse_wp, end_thp_collapse_wp};

/// Maximum 2 MiB-aligned pageblocks inspected per scan step.
const KCOMPACTD_MAX_BLOCKS_PER_SCAN: usize = 16;
/// Stack-buffered candidate capacity per 2 MiB pageblock (zero heap allocation).
const KCOMPACTD_MAX_CANDS_PER_BLOCK: usize = 64;
/// Maximum candidate 2 MiB pageblocks attempted in a single `kcompactd0` pass.
const KCOMPACTD_MAX_BLOCK_ROUNDS: usize = 4;
/// Maximum 4 KiB pages migrated in a single `kcompactd0` pass.
const KCOMPACTD_MAX_MIGRATIONS_PER_PASS: usize = 64;
/// Idle park duration on the waitqueue when no compaction request is pending.
const KCOMPACTD_IDLE_SLEEP_NS: u64 = 10_000_000_000; // 10 s
/// Backoff duration after a compaction pass makes no order-coalescing progress.
const KCOMPACTD_NO_PROGRESS_BACKOFF_NS: u64 = 200_000_000; // 200 ms
/// Minimum interval (ms) between periodic `poll_wake_kcompactd` wakeups.
const KCOMPACTD_POLL_WAKE_MIN_MS: u64 = 50;

static KCOMPACTD_WAITQ: Once<net::WaitQueue> = Once::new();
static KCOMPACTD_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static KCOMPACTD_RUNNING: AtomicBool = AtomicBool::new(false);
static KCOMPACTD_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static KCOMPACTD_GEN: AtomicUsize = AtomicUsize::new(0);
static KCOMPACTD_CURSOR: AtomicUsize = AtomicUsize::new(0);
static KCOMPACTD_LAST_POLL_WAKE_MS: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_PASSES: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_PAGES_MIGRATED: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_FILE_PAGES_MIGRATED: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_BLOCKS_COALESCED: AtomicU64 = AtomicU64::new(0);
static KCOMPACTD_MIGRATION_FAILED: AtomicU64 = AtomicU64::new(0);

/// Result of attempting to migrate one 4 KiB physical frame via [`migrate_anon_page`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrateOutcome {
    /// Page contents were copied, PTE + rmap switched atomically, TLB shot down,
    /// and the source frame freed back to buddy.
    Migrated,
    /// Frame is not a movable sole-owner private anonymous 4 KiB user page
    /// (e.g., kernel page, shared/file/CoW/Huge2M/uprobe/uffd/clear_child_tid).
    NotEligible,
    /// Transient contention (`fork_in_progress`, `swap_out_in_progress`,
    /// `swap_out_inhibit`, or concurrent mutation during quiesce).
    Contended,
}

/// Summary of one bounded `kcompactd0` compaction pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionPassOutcome {
    pub coalesced: bool,
    pub pages_migrated: usize,
    pub migrate_scanned: usize,
    pub free_scanned: usize,
}

/// Snapshot of `kcompactd0` runtime statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KcompactdStats {
    pub running: bool,
    pub wakeups: u64,
    pub passes: u64,
    pub pages_migrated: u64,
    pub file_pages_migrated: u64,
    pub blocks_coalesced: u64,
    pub migration_failed: u64,
}

#[inline]
fn kcompactd_waitq() -> &'static net::WaitQueue {
    KCOMPACTD_WAITQ.call_once(|| net::WaitQueue::new(mm::HeapClass::Scheduler))
}

#[inline]
fn is_current_address_space(kernel_root_phys: usize, user_root_phys: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let (cr3, _) = x86_64::registers::control::Cr3::read();
        let active = cr3.start_address().as_u64() as usize;
        active == kernel_root_phys || (user_root_phys != 0 && active == user_root_phys)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (kernel_root_phys, user_root_phys);
        false
    }
}

/// Return `true` when the dedicated `kcompactd0` background compaction thread is active.
#[inline]
pub fn is_kcompactd_running() -> bool {
    KCOMPACTD_RUNNING.load(Ordering::Acquire)
}

/// Snapshot `kcompactd0` runtime statistics.
pub fn kcompactd_stats() -> KcompactdStats {
    KcompactdStats {
        running: is_kcompactd_running(),
        wakeups: KCOMPACTD_WAKEUPS.load(Ordering::Relaxed),
        passes: KCOMPACTD_PASSES.load(Ordering::Relaxed),
        pages_migrated: KCOMPACTD_PAGES_MIGRATED.load(Ordering::Relaxed),
        file_pages_migrated: KCOMPACTD_FILE_PAGES_MIGRATED.load(Ordering::Relaxed),
        blocks_coalesced: KCOMPACTD_BLOCKS_COALESCED.load(Ordering::Relaxed),
        migration_failed: KCOMPACTD_MIGRATION_FAILED.load(Ordering::Relaxed),
    }
}

/// Request background compaction for `target_order` (`1..=9`) and wake `kcompactd0`
/// asynchronously. Safe only from process context with no waitqueue locks held.
pub fn wakeup_kcompactd(target_order: u32) {
    mm::reclaim::request_kcompactd(target_order);
    if let Some(wq) = KCOMPACTD_WAITQ.get() {
        KCOMPACTD_WAKEUPS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        wq.wake_all();
    }
}

/// Periodic housekeeping delivery called from `scheduler_hook` in safe top-level
/// process context (`IF=1`, zero locks held) so lock-free compaction requests
/// raised inside `buddy_allocator` wake `kcompactd0` promptly without storms.
pub fn poll_wake_kcompactd(now_ms: u64) {
    if !is_kcompactd_running() {
        return;
    }
    if !mm::reclaim::has_kcompactd_request() {
        return;
    }
    let last = KCOMPACTD_LAST_POLL_WAKE_MS.load(Ordering::Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < KCOMPACTD_POLL_WAKE_MIN_MS {
        return;
    }
    if KCOMPACTD_LAST_POLL_WAKE_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    if let Some(wq) = KCOMPACTD_WAITQ.get() {
        KCOMPACTD_WAKEUPS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        wq.wake_all();
    }
}

/// Return `Some((as_id, va))` iff `phys` has exactly one `rmap` entry and that
/// entry is a private 4 KiB anonymous user mapping (`RMAP_FLAG_ANON`, neither
/// `SHARED` nor `HUGE_2M`).
#[inline]
fn rmap_sole_private_anon_4k(phys: u64) -> Option<(u64, usize)> {
    let mut entries = [mm::RmapEntry {
        phys_addr: 0,
        as_id: 0,
        va: 0,
        flags: 0,
    }; 2];
    let res = mm::rmap_collect_for_frame_checked(phys, &mut entries);
    if res.incomplete || res.total_matching != 1 || res.entries != 1 {
        return None;
    }
    let entry = entries[0];
    if (entry.flags & mm::RMAP_FLAG_ANON) == 0
        || (entry.flags & (mm::RMAP_FLAG_SHARED | mm::RMAP_FLAG_HUGE_2M)) != 0
    {
        return None;
    }
    if entry.as_id == 0 || (entry.va & 0xfff) != 0 || entry.va >= crate::usercopy::USER_SPACE_TOP {
        return None;
    }
    Some((entry.as_id, entry.va))
}

/// Return `true` iff `phys` has zero user page-table reverse mappings and is
/// currently backed by a clean, `Uptodate`, unpinned `PAGE_CACHE` file page.
#[inline]
fn is_clean_migratable_file_page(phys: u64) -> bool {
    if phys == 0 || (phys & 0xfff) != 0 {
        return false;
    }
    let mut entries = [mm::RmapEntry {
        phys_addr: 0,
        as_id: 0,
        va: 0,
        flags: 0,
    }; 1];
    let res = mm::rmap_collect_for_frame_checked(phys, &mut entries);
    if res.incomplete || res.total_matching != 0 {
        return false;
    }
    mm::PAGE_CACHE.is_clean_migratable_pfn(phys / mm::PAGE_SIZE as u64)
}

/// Migrate a clean, unmapped, unpinned `PAGE_CACHE` file frame at `src_phys`
/// into `dst_frame`, releasing `src_phys` back to buddy on commit (or freeing
/// `dst_frame` on abort/ineligibility).
pub fn migrate_file_page(src_phys: u64, dst_frame: PhysFrame<Size4KiB>) -> MigrateOutcome {
    let dst_phys = dst_frame.start_address().as_u64();
    if src_phys == 0 || (src_phys & 0xfff) != 0 || src_phys == dst_phys {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        return MigrateOutcome::NotEligible;
    }
    let mut entries = [mm::RmapEntry {
        phys_addr: 0,
        as_id: 0,
        va: 0,
        flags: 0,
    }; 1];
    let res = mm::rmap_collect_for_frame_checked(src_phys, &mut entries);
    if res.incomplete || res.total_matching != 0 {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        return MigrateOutcome::NotEligible;
    }
    let src_pfn = src_phys / mm::PAGE_SIZE as u64;
    let dst_pfn = dst_phys / mm::PAGE_SIZE as u64;
    if mm::PAGE_CACHE.migrate_clean_page_frame(src_pfn, dst_pfn) {
        let src_frame = PhysFrame::containing_address(PhysAddr::new(src_phys));
        mm::buddy_allocator::free_physical_pages_batch(&[src_frame]);
        KCOMPACTD_FILE_PAGES_MIGRATED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        mm::reclaim::record_compact_file_migrated(1);
        MigrateOutcome::Migrated
    } else {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        MigrateOutcome::NotEligible
    }
}

/// Check whether `va` inside `mm` belongs to an eligible private anonymous VMA
/// that permits physical page migration (excluding `vvar`, `vdso`, sealed VMAs,
/// userfaultfd-registered ranges, shared/file/PROT_NONE/transient/unfaulted VMAs).
fn vma_allows_anon_migration(mm: &MmState, va: usize) -> Option<crate::syscall::MmapEntry> {
    if (va & 0xfff) != 0 {
        return None;
    }
    let end = va.checked_add(4096)?;
    if end > crate::usercopy::USER_SPACE_TOP {
        return None;
    }
    if (mm.vvar_va != 0 && mm.vvar_va >= va && mm.vvar_va < end)
        || (mm.vdso_va != 0 && mm.vdso_va >= va && mm.vdso_va < end)
        || mm.is_range_sealed(va, end)
        || mm.range_has_uffd(va, end)
    {
        return None;
    }
    let (&base, &entry) = mm.mmap_regions.range(..=va).next_back()?;
    let vma_end = base.checked_add(entry.len())?;
    if vma_end < end {
        return None;
    }
    if entry.is_shared()
        || entry.is_file()
        || entry.is_prot_none()
        || entry.has_transient()
        || entry.is_unfaulted()
    {
        return None;
    }
    Some(entry)
}

/// Validate a single 4 KiB leaf's PTE flags against its live VMA.
/// Returns `Some((was_writable, was_no_exec, was_dirty))` when eligible.
fn validate_4k_migration_flags(
    flags: PageTableFlags,
    entry: crate::syscall::MmapEntry,
) -> Option<(bool, bool, bool)> {
    let cow_bit = crate::fork::cow_flag();
    let cow_ro_bit = crate::fork::cow_readonly_flag();
    let required = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    let forbidden = cow_bit
        | cow_ro_bit
        | mm::page_table::PTE_UFFD_WP
        | mm::page_table::PTE_SWAP_WP
        | PageTableFlags::GLOBAL;

    if !flags.contains(required) || flags.intersects(forbidden) {
        return None;
    }
    let was_writable = flags.contains(PageTableFlags::WRITABLE);
    let was_no_exec = flags.contains(PageTableFlags::NO_EXECUTE);
    let was_dirty = flags.contains(PageTableFlags::DIRTY);
    if was_writable && !entry.prot_write() {
        return None;
    }
    if !was_no_exec && !entry.prot_exec() {
        return None;
    }
    Some((was_writable, was_no_exec, was_dirty))
}

/// Restore a transiently `PTE_SWAP_WP`-marked leaf at `va` if migration aborts
/// before committing `replace_page`. Targets the original `(orig_root_phys, pinned_mm)`
/// address space, falling back to a surviving `CLONE_VM` sibling / `vfork` parent
/// if `process` exited or exec'd in the meantime.
fn rollback_migrate_wp(
    process: &ProcessArc,
    pinned_mm: &Arc<MmLock>,
    orig_root_phys: u64,
    va: usize,
    expected_phys: u64,
    was_writable: bool,
) {
    let try_rollback_with_owner = |owner: &ProcessArc| -> Option<Option<bool>> {
        let proc = owner.lock();
        if proc.state == ProcessState::Terminated
            || proc.memory_space as u64 != orig_root_phys
            || !Arc::ptr_eq(&proc.mm, pinned_mm)
        {
            return None;
        }
        let user_root_phys = proc.user_memory_space as u64;
        let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
        let mm_guard = proc.mm.lock();
        let cow_bit = crate::fork::cow_flag();
        let updated = unsafe {
            with_user_root_manager_sync(orig_root_phys, user_root_phys, |mgr| -> (bool, bool) {
                let virt = VirtAddr::new(va as u64);
                let page = Page::<Size4KiB>::containing_address(virt);
                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                    mgr.inspect_user_leaf(virt)
                else {
                    return (false, false);
                };
                if frame.start_address().as_u64() != expected_phys
                    || !flags.contains(mm::page_table::PTE_SWAP_WP)
                {
                    return (false, false);
                }
                let page_vma_writable = mm_guard.mmap_regions.range(..=va).next_back().is_some_and(
                    |(&base, &entry)| va < base.saturating_add(entry.len()) && entry.prot_write(),
                );
                let mut restored = flags & !mm::page_table::PTE_SWAP_WP;
                if was_writable
                    && page_vma_writable
                    && !restored.contains(cow_bit)
                    && !restored.contains(mm::page_table::PTE_UFFD_WP)
                {
                    restored |= PageTableFlags::WRITABLE;
                }
                (mgr.update_flags(page, restored).is_ok(), false)
            })
        }
        .unwrap_or(false);
        Some(if updated { Some(is_current_as) } else { None })
    };

    let mut flushed_current_as: Option<bool> = None;
    if let Some(res) = try_rollback_with_owner(process) {
        flushed_current_as = res;
    } else {
        for _ in 0..4 {
            let Some(surviving) =
                find_live_process_by_memory_space_and_mm(orig_root_phys as usize, pinned_mm)
            else {
                break;
            };
            if let Some(res) = try_rollback_with_owner(&surviving) {
                flushed_current_as = res;
                break;
            }
        }
    }

    if let Some(is_current_as) = flushed_current_as {
        if is_current_as {
            mm::tlb_shootdown::flush_current_as_range(VirtAddr::new(va as u64), 4096);
        } else {
            mm::tlb_shootdown::flush_address_space_page(
                PhysAddr::new(orig_root_phys),
                VirtAddr::new(va as u64),
            );
        }
    }
}

/// Outcome of migrating a user virtual page to a target NUMA node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumaMigrateError {
    /// Virtual address is not mapped or not present in user page tables (`-ENOENT`).
    NotResident,
    /// Page is shared / multi-mapped and cannot be moved privately (`-EACCES`).
    SharedNotAllowed,
    /// Destination NUMA node has no free frames (`-ENOMEM`).
    NoMem,
    /// Page is pinned, huge, file-backed, or contended (`-EBUSY`).
    Busy,
}

/// Migrate a single sole-owner private anonymous 4 KiB frame at `src_phys` into
/// the freshly allocated zeroed destination frame `dst_frame`.
///
/// Consumes ownership of `dst_frame`: on any abort/contention/ineligibility,
/// `dst_frame` is scrubbed and returned to the buddy allocator automatically.
/// On [`MigrateOutcome::Migrated`], `dst_frame` is live in the owning process's
/// page table + `rmap`, cross-CPU TLB shootdown has completed, and `src_phys`
/// has been released and returned to buddy.
pub fn migrate_anon_page(src_phys: u64, dst_frame: PhysFrame<Size4KiB>) -> MigrateOutcome {
    let dst_phys = dst_frame.start_address().as_u64();
    if src_phys == 0 || (src_phys & 0xfff) != 0 || src_phys == dst_phys {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        return MigrateOutcome::NotEligible;
    }

    let Some((orig_root_phys, va)) = rmap_sole_private_anon_4k(src_phys) else {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        return MigrateOutcome::NotEligible;
    };
    let Some(process) = find_live_process_by_memory_space(orig_root_phys as usize) else {
        mm::buddy_allocator::free_physical_pages_batch(&[dst_frame]);
        return MigrateOutcome::Contended;
    };

    migrate_anon_page_inner(process, orig_root_phys, va, src_phys, dst_frame)
}

/// Migrate a single user virtual page `va` in `target` onto `target_node`.
///
/// Returns `Ok(target_node)` immediately when the resident page is already on
/// `target_node`, or after migrating a sole-owner private anonymous 4 KiB frame
/// via the `PTE_SWAP_WP` quiesce + cross-CPU TLB shootdown path.
pub fn migrate_user_va_to_numa_node(
    target: &ProcessArc,
    va: usize,
    target_node: u16,
) -> Result<u16, NumaMigrateError> {
    const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;
    if va >= USER_SPACE_TOP {
        return Err(NumaMigrateError::NotResident);
    }
    let va_page = va & !0xfff;
    let virt = VirtAddr::new(va_page as u64);

    for attempt in 0..3 {
        // Step 0: Inspect current residency, NUMA node, and private-anon eligibility.
        let inspected: Result<(u64, u64, u16), Result<u16, NumaMigrateError>> = {
            let proc = target.lock();
            if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
                Err(Err(NumaMigrateError::NotResident))
            } else {
                let root_phys = proc.memory_space as u64;
                if root_phys == 0 {
                    Err(Err(NumaMigrateError::NotResident))
                } else {
                    let mm_guard = proc.mm.lock();
                    let leaf_info = unsafe {
                        mm::page_table::with_user_root_manager(root_phys, |mgr| {
                            mgr.inspect_user_leaf(virt)
                        })
                    }
                    .flatten();
                    match leaf_info {
                        None => Err(Err(NumaMigrateError::NotResident)),
                        Some(mm::page_table::UserLeafEntry::Huge2M { frame, flags }) => {
                            if !flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                            {
                                Err(Err(NumaMigrateError::NotResident))
                            } else {
                                let cur_node =
                                    mm::numa::node_for_phys_addr(frame.start_address().as_u64());
                                if cur_node == target_node {
                                    Err(Ok(target_node))
                                } else {
                                    Err(Err(NumaMigrateError::Busy))
                                }
                            }
                        }
                        Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) => {
                            if !flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                            {
                                Err(Err(NumaMigrateError::NotResident))
                            } else {
                                let src_phys = frame.start_address().as_u64();
                                let cur_node = mm::numa::node_for_phys_addr(src_phys);
                                if cur_node == target_node {
                                    Err(Ok(target_node))
                                } else if crate::vdso::is_shared_frame(frame)
                                    || !PAGE_REF_COUNT.is_sole_owner(src_phys as usize)
                                {
                                    Err(Err(NumaMigrateError::SharedNotAllowed))
                                } else if vma_allows_anon_migration(&mm_guard, va_page).is_none()
                                    || rmap_sole_private_anon_4k(src_phys)
                                        != Some((root_phys, va_page))
                                {
                                    Err(Err(NumaMigrateError::Busy))
                                } else {
                                    Ok((root_phys, src_phys, cur_node))
                                }
                            }
                        }
                    }
                }
            }
        };

        let (orig_root_phys, src_phys, cur_node) = match inspected {
            Ok(v) => v,
            Err(done) => return done,
        };

        // Allocate a fresh zeroed frame strictly on `target_node` outside all MM locks.
        let dst_frame = match mm::buddy_allocator::alloc_zeroed_order0_on_node_blocking(target_node)
        {
            Ok(f) => f,
            Err(mm::buddy_allocator::AllocError::Exhausted) => {
                return Err(NumaMigrateError::NoMem);
            }
            Err(_) => return Err(NumaMigrateError::Busy),
        };

        match migrate_anon_page_inner(
            Arc::clone(target),
            orig_root_phys,
            va_page,
            src_phys,
            dst_frame,
        ) {
            MigrateOutcome::Migrated => {
                mm::numa::record_numa_migration(cur_node, target_node);
                return Ok(target_node);
            }
            MigrateOutcome::NotEligible => return Err(NumaMigrateError::Busy),
            MigrateOutcome::Contended => {
                if attempt < 2 {
                    crate::scheduler_hook::cond_resched();
                }
            }
        }
    }

    Err(NumaMigrateError::Busy)
}

fn migrate_anon_page_inner(
    process: ProcessArc,
    orig_root_phys: u64,
    va: usize,
    src_phys: u64,
    dst_frame: PhysFrame<Size4KiB>,
) -> MigrateOutcome {
    struct DstFrameGuard {
        frame: Option<PhysFrame<Size4KiB>>,
    }
    impl Drop for DstFrameGuard {
        fn drop(&mut self) {
            if let Some(frame) = self.frame.take() {
                // Always scrub and return via the standard batch free path so
                // any partially copied user bytes can never leak into a zeroed pool.
                mm::buddy_allocator::free_physical_pages_batch(&[frame]);
            }
        }
    }
    let mut dst_guard = DstFrameGuard {
        frame: Some(dst_frame),
    };
    let dst_phys = dst_frame.start_address().as_u64();
    if src_phys == 0 || (src_phys & 0xfff) != 0 || src_phys == dst_phys {
        return MigrateOutcome::NotEligible;
    }
    if rmap_sole_private_anon_4k(src_phys) != Some((orig_root_phys, va)) {
        return MigrateOutcome::NotEligible;
    }
    let src_frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(src_phys));
    if crate::vdso::is_shared_frame(src_frame) || !PAGE_REF_COUNT.is_sole_owner(src_phys as usize) {
        return MigrateOutcome::NotEligible;
    }

    // Step 1a: Claim `mm.swap_out_in_progress` and activate global `PTE_SWAP_WP`
    // slow-path tracking so fork, mremap, mprotect, ptrace, process_vm_writev,
    // userfaultfd, exit teardown, kswapd, khugepaged, and guarded usercopy all
    // serialize cleanly against this migration.
    let pinned_mm = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space as u64 != orig_root_phys
        {
            return MigrateOutcome::Contended;
        }
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm_guard = mm_arc.lock();
        if mm_guard.swap_out_in_progress
            || mm_guard.fork_in_progress
            || mm_guard.swap_out_inhibit > 0
        {
            return MigrateOutcome::Contended;
        }
        mm_guard.swap_out_in_progress = true;
        drop(mm_guard);
        mm_arc
    };
    begin_thp_collapse_wp();
    struct MigrateMmGuard(Arc<MmLock>);
    impl Drop for MigrateMmGuard {
        fn drop(&mut self) {
            self.0.lock().swap_out_in_progress = false;
            end_thp_collapse_wp();
        }
    }
    let _mm_guard_token = MigrateMmGuard(Arc::clone(&pinned_mm));

    if mm_has_clear_child_tid_on_page(&pinned_mm, va) {
        return MigrateOutcome::NotEligible;
    }

    let virt = VirtAddr::new(va as u64);
    let page = Page::<Size4KiB>::containing_address(virt);

    // Step 1b: Re-verify eligibility under `Process -> MmState -> AS_PT_LOCK`
    // and install `PTE_SWAP_WP` (clearing WRITABLE and DIRTY) to quiesce writers.
    let step1b: Option<(bool, bool, bool, bool)> = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space as u64 != orig_root_phys
            || !Arc::ptr_eq(&proc.mm, &pinned_mm)
        {
            None
        } else {
            let user_root_phys = proc.user_memory_space as u64;
            let tgid = proc.tgid;
            let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
            let mm_guard = proc.mm.lock();
            if mm_guard.fork_in_progress
                || crate::probes::has_uprobe_in_range(tgid, orig_root_phys, va, va + 4096)
            {
                None
            } else if let Some(entry) = vma_allows_anon_migration(&mm_guard, va) {
                unsafe {
                    with_user_root_manager_sync(
                        orig_root_phys,
                        user_root_phys,
                        |mgr| -> (Option<(bool, bool, bool)>, bool) {
                            let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                mgr.inspect_user_leaf(virt)
                            else {
                                return (None, false);
                            };
                            if frame.start_address().as_u64() != src_phys
                                || crate::vdso::is_shared_frame(frame)
                                || !PAGE_REF_COUNT.is_sole_owner(src_phys as usize)
                            {
                                return (None, false);
                            }
                            let Some((was_w, was_nx, was_dirty)) =
                                validate_4k_migration_flags(flags, entry)
                            else {
                                return (None, false);
                            };
                            let mut quiesced = flags & !PageTableFlags::DIRTY;
                            quiesced.remove(PageTableFlags::WRITABLE);
                            quiesced.insert(mm::page_table::PTE_SWAP_WP);
                            if mgr.update_flags(page, quiesced).is_err() {
                                return (None, false);
                            }
                            (Some((was_w, was_nx, was_dirty)), false)
                        },
                    )
                }
                .flatten()
                .map(|(w, nx, dirty)| (w, nx, dirty, is_current_as))
            } else {
                None
            }
        }
    };

    let Some((was_writable, was_no_exec, was_dirty, is_current_as_1b)) = step1b else {
        return MigrateOutcome::NotEligible;
    };

    // Declared AFTER `_mm_guard_token` so `Drop` ALWAYS rolls back `PTE_SWAP_WP`
    // BEFORE `swap_out_in_progress` is cleared and `end_thp_collapse_wp()` runs.
    struct MigrateWpRollbackGuard<'a> {
        process: &'a ProcessArc,
        pinned_mm: &'a Arc<MmLock>,
        orig_root_phys: u64,
        va: usize,
        expected_phys: u64,
        was_writable: bool,
        active: bool,
    }
    impl Drop for MigrateWpRollbackGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                rollback_migrate_wp(
                    self.process,
                    self.pinned_mm,
                    self.orig_root_phys,
                    self.va,
                    self.expected_phys,
                    self.was_writable,
                );
            }
        }
    }
    let mut wp_guard = MigrateWpRollbackGuard {
        process: &process,
        pinned_mm: &pinned_mm,
        orig_root_phys,
        va,
        expected_phys: src_phys,
        was_writable,
        active: true,
    };

    // Mandatory cross-CPU TLB shootdown BEFORE copying ANY byte so no CPU
    // retains a writable TLB translation pointing at `src_phys`.
    if is_current_as_1b {
        mm::tlb_shootdown::flush_current_as_range(virt, 4096);
    } else {
        mm::tlb_shootdown::flush_address_space_page(PhysAddr::new(orig_root_phys), virt);
    }

    // Re-check `clear_child_tid` outside locks right before copy + commit.
    if mm_has_clear_child_tid_on_page(&pinned_mm, va) {
        return MigrateOutcome::NotEligible;
    }

    // Step 2: Re-verify quiesced leaf, copy 4 KiB into `dst_frame`, and commit
    // the PTE + `rmap` switch atomically under `Process -> MmState -> AS_PT_LOCK`.
    let committed: Option<bool> = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space as u64 != orig_root_phys
            || !Arc::ptr_eq(&proc.mm, &pinned_mm)
        {
            None
        } else {
            let user_root_phys = proc.user_memory_space as u64;
            let tgid = proc.tgid;
            let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
            let mm_guard = proc.mm.lock();
            if mm_guard.fork_in_progress
                || crate::probes::has_uprobe_in_range(tgid, orig_root_phys, va, va + 4096)
            {
                None
            } else if let Some(entry) = vma_allows_anon_migration(&mm_guard, va) {
                let mut final_flags = PageTableFlags::PRESENT
                    | PageTableFlags::USER_ACCESSIBLE
                    | PageTableFlags::ACCESSED;
                if was_writable && entry.prot_write() {
                    final_flags |= PageTableFlags::WRITABLE;
                }
                if was_no_exec || !entry.prot_exec() {
                    final_flags |= PageTableFlags::NO_EXECUTE;
                }
                if was_dirty {
                    final_flags |= PageTableFlags::DIRTY;
                }
                let ok = unsafe {
                    with_user_root_manager_sync(
                        orig_root_phys,
                        user_root_phys,
                        |mgr| -> (bool, bool) {
                            let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                mgr.inspect_user_leaf(virt)
                            else {
                                return (false, false);
                            };
                            if frame.start_address().as_u64() != src_phys
                                || !flags.contains(mm::page_table::PTE_SWAP_WP)
                                || flags.contains(PageTableFlags::WRITABLE)
                                || flags.contains(PageTableFlags::DIRTY)
                                || flags.contains(mm::page_table::PTE_UFFD_WP)
                                || !PAGE_REF_COUNT.is_sole_owner(src_phys as usize)
                            {
                                return (false, false);
                            }
                            let Some(src_virt) = mm::try_phys_to_virt(frame.start_address(), 4096)
                            else {
                                return (false, false);
                            };
                            let Some(dst_virt) =
                                mm::try_phys_to_virt(dst_frame.start_address(), 4096)
                            else {
                                return (false, false);
                            };
                            core::ptr::copy_nonoverlapping(
                                src_virt.as_ptr::<u8>(),
                                dst_virt.as_mut_ptr::<u8>(),
                                4096,
                            );
                            (
                                mgr.replace_page(page, src_frame, dst_frame, final_flags)
                                    .is_ok(),
                                false,
                            )
                        },
                    )
                }
                .unwrap_or(false);
                if ok {
                    Some(is_current_as)
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let Some(is_current_as_commit) = committed else {
        return MigrateOutcome::Contended;
    };

    // Commit succeeded: disarm both rollback guards before post-commit shootdown.
    wp_guard.active = false;
    dst_guard.frame = None;
    drop(wp_guard);

    // Step 3 (OUTSIDE ALL LOCKS): Mandatory cross-CPU TLB shootdown BEFORE
    // releasing `src_phys`'s refcount and freeing `src_frame` back to buddy.
    if is_current_as_commit {
        mm::tlb_shootdown::flush_current_as_range(virt, 4096);
    } else {
        mm::tlb_shootdown::flush_address_space_page(PhysAddr::new(orig_root_phys), virt);
    }

    if PAGE_REF_COUNT
        .release(src_phys as usize)
        .should_free_unmapped()
    {
        mm::buddy_allocator::free_physical_pages_batch(&[src_frame]);
    }

    MigrateOutcome::Migrated
}

/// Execute one bounded compaction pass aiming to coalesce a free buddy block of
/// at least `target_order` (`1..=9`), updating `/proc/vmstat` compaction telemetry.
pub fn run_kcompactd_pass(target_order: usize) -> CompactionPassOutcome {
    let target_order = target_order.clamp(1, HUGE_PAGE_2M_ORDER);
    KCOMPACTD_PASSES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)

    // First drain all CPUs' PCP magazines: fragmented cached frames frequently
    // coalesce into a free high-order block without migrating a single page.
    let _ = mm::buddy_allocator::drain_all_pcp_caches();
    if mm::buddy_allocator::has_free_order_block(target_order) {
        KCOMPACTD_BLOCKS_COALESCED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        mm::reclaim::record_compaction_pass(0, 0, true);
        return CompactionPassOutcome {
            coalesced: true,
            pages_migrated: 0,
            migrate_scanned: 0,
            free_scanned: 0,
        };
    }

    let mut total_migrated = 0usize;
    let mut total_migrate_scanned = 0usize;
    let mut total_free_scanned = 0usize;
    let mut coalesced = false;
    let mut cands = [0u64; KCOMPACTD_MAX_CANDS_PER_BLOCK];
    // After a sparse candidate block is rejected as kernel-pinned, switch to
    // single-block sequential probing (`scan_window = 1`) for subsequent rounds
    // so repeating sparse pinned blocks cannot starve denser movable neighbors.
    let mut scan_window = KCOMPACTD_MAX_BLOCKS_PER_SCAN;

    for round in 0..KCOMPACTD_MAX_BLOCK_ROUNDS {
        if kthread_should_stop()
            || KCOMPACTD_STOP_REQUESTED.load(Ordering::Acquire)
            || total_migrated >= KCOMPACTD_MAX_MIGRATIONS_PER_PASS
        {
            break;
        }

        let cursor = KCOMPACTD_CURSOR.load(Ordering::Relaxed);
        let scan = mm::buddy_allocator::scan_compactable_2m_block(cursor, scan_window, &mut cands);
        KCOMPACTD_CURSOR.store(scan.next_cursor, Ordering::Relaxed);
        total_migrate_scanned = total_migrate_scanned.saturating_add(scan.scanned_pages);
        total_free_scanned = total_free_scanned.saturating_add(scan.free_pages_seen);

        if scan.block_phys == 0 || scan.block_bytes == 0 || scan.candidate_count == 0 {
            if scan_window == 1 {
                continue;
            }
            break;
        }

        // Pre-screen: when the entire block's allocated order-0 set fits in `cands`,
        // verify every frame is a movable sole-owner private anon 4 KiB page OR a
        // clean unpinned PAGE_CACHE file page before migrating any of them.
        if scan.total_order0_in_block <= scan.candidate_count {
            let all_movable = cands[..scan.candidate_count].iter().all(|&phys| {
                rmap_sole_private_anon_4k(phys).is_some() || is_clean_migratable_file_page(phys)
            });
            if !all_movable {
                scan_window = 1;
                continue;
            }
        }

        let exclude_end = scan.block_phys.saturating_add(scan.block_bytes);
        let mut block_migrated = 0usize;
        for &src_phys in &cands[..scan.candidate_count] {
            if kthread_should_stop()
                || KCOMPACTD_STOP_REQUESTED.load(Ordering::Acquire)
                || total_migrated >= KCOMPACTD_MAX_MIGRATIONS_PER_PASS
            {
                break;
            }
            let is_anon = rmap_sole_private_anon_4k(src_phys).is_some();
            let is_file = !is_anon && is_clean_migratable_file_page(src_phys);
            if !is_anon && !is_file {
                scan_window = 1;
                break;
            }
            let src_node = mm::numa::node_for_phys_addr(src_phys);
            let Ok(dst_frame) = mm::buddy_allocator::alloc_order0_frame_excluding_range_on_node(
                scan.block_phys,
                exclude_end,
                target_order,
                src_node,
            ) else {
                break;
            };
            let outcome = if is_anon {
                migrate_anon_page(src_phys, dst_frame)
            } else {
                migrate_file_page(src_phys, dst_frame)
            };
            match outcome {
                MigrateOutcome::Migrated => {
                    total_migrated += 1;
                    block_migrated += 1;
                    KCOMPACTD_PAGES_MIGRATED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    if block_migrated % 8 == 0 {
                        crate::scheduler_hook::force_reschedule();
                    }
                }
                MigrateOutcome::NotEligible => {
                    KCOMPACTD_MIGRATION_FAILED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    scan_window = 1;
                    break;
                }
                MigrateOutcome::Contended => {
                    KCOMPACTD_MIGRATION_FAILED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    break;
                }
            }
        }

        if block_migrated > 0 {
            let _ = mm::buddy_allocator::drain_all_pcp_caches();
            if mm::buddy_allocator::has_free_order_block(target_order) {
                coalesced = true;
                KCOMPACTD_BLOCKS_COALESCED.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                break;
            }
        }

        if round + 1 < KCOMPACTD_MAX_BLOCK_ROUNDS {
            crate::scheduler_hook::force_reschedule();
        }
    }

    mm::reclaim::record_compaction_pass(
        total_migrate_scanned as u64,
        total_free_scanned as u64,
        coalesced,
    );
    CompactionPassOutcome {
        coalesced,
        pages_migrated: total_migrated,
        migrate_scanned: total_migrate_scanned,
        free_scanned: total_free_scanned,
    }
}

fn kcompactd_thread_fn(gen: usize) -> i32 {
    let waitq = kcompactd_waitq();
    struct RunningGuard;
    impl Drop for RunningGuard {
        fn drop(&mut self) {
            KCOMPACTD_RUNNING.store(false, Ordering::Release);
        }
    }
    KCOMPACTD_RUNNING.store(true, Ordering::Release);
    let _running = RunningGuard;

    let mut no_progress_backoff = false;
    while KCOMPACTD_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !KCOMPACTD_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let req_order = if no_progress_backoff {
            None
        } else {
            mm::reclaim::take_kcompactd_request()
        };

        let target_order = match req_order {
            Some(order) => order as usize,
            None => {
                let sleep_ns = if no_progress_backoff {
                    KCOMPACTD_NO_PROGRESS_BACKOFF_NS
                } else {
                    KCOMPACTD_IDLE_SLEEP_NS
                };
                if KCOMPACTD_GEN.load(Ordering::Acquire) != gen
                    || kthread_should_stop()
                    || KCOMPACTD_STOP_REQUESTED.load(Ordering::Acquire)
                {
                    break;
                }
                match crate::syscall::wait_queue_uninterruptible_since(waitq, epoch, Some(sleep_ns))
                {
                    net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                    _ => crate::force_reschedule(),
                }
                if KCOMPACTD_GEN.load(Ordering::Acquire) != gen
                    || kthread_should_stop()
                    || KCOMPACTD_STOP_REQUESTED.load(Ordering::Acquire)
                {
                    break;
                }
                no_progress_backoff = false;
                match mm::reclaim::take_kcompactd_request() {
                    Some(order) => order as usize,
                    None => continue,
                }
            }
        };

        let outcome = run_kcompactd_pass(target_order);
        no_progress_backoff = !outcome.coalesced;
    }

    0
}

/// Start the dedicated `kcompactd0` background memory compaction kernel thread (idempotent).
pub fn init_kcompactd() -> Result<ProcessId, KthreadError> {
    let _ = kcompactd_waitq();
    let mut slot = KCOMPACTD_HANDLE.lock();
    if let Some(ref handle) = *slot {
        return Ok(handle.pid());
    }
    KCOMPACTD_STOP_REQUESTED.store(false, Ordering::Release);
    let gen = KCOMPACTD_GEN
        .fetch_add(1, Ordering::AcqRel) // lint-fetch-add: allow
        .wrapping_add(1);
    let handle = kthread_run("kcompactd0", kcompactd_thread_fn, gen)?;
    let pid = handle.pid();
    *slot = Some(handle);
    Ok(pid)
}

/// Request cooperative shutdown of `kcompactd0` and wait for its exit.
pub fn stop_kcompactd() {
    KCOMPACTD_STOP_REQUESTED.store(true, Ordering::Release);
    KCOMPACTD_GEN.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow
    if let Some(wq) = KCOMPACTD_WAITQ.get() {
        wq.wake_all();
    }
    let handle = KCOMPACTD_HANDLE.lock().take();
    if let Some(handle) = handle {
        let _ = kthread_stop(handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kcompactd_flag_and_vma_eligibility_filters() {
        // Test lock-free request coalescing: highest requested order wins and is consumed once.
        let _ = mm::reclaim::take_kcompactd_request();
        assert!(!mm::reclaim::has_kcompactd_request());
        mm::reclaim::request_kcompactd(3);
        mm::reclaim::request_kcompactd(HUGE_PAGE_2M_ORDER as u32);
        mm::reclaim::request_kcompactd(2);
        assert!(mm::reclaim::has_kcompactd_request());
        assert_eq!(
            mm::reclaim::take_kcompactd_request(),
            Some(HUGE_PAGE_2M_ORDER as u32)
        );
        assert_eq!(mm::reclaim::take_kcompactd_request(), None);

        // Validate 4 KiB migration flag rules against a private RW VMA.
        let rw_vma = crate::syscall::MmapEntry::from_len_flags(
            4096,
            crate::syscall::MMAP_REGION_FLAG_PROT_READ
                | crate::syscall::MMAP_REGION_FLAG_PROT_WRITE,
        );
        let ro_vma = crate::syscall::MmapEntry::from_len_flags(
            4096,
            crate::syscall::MMAP_REGION_FLAG_PROT_READ,
        );
        let base_rw = PageTableFlags::PRESENT
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::WRITABLE
            | PageTableFlags::NO_EXECUTE
            | PageTableFlags::DIRTY;
        assert_eq!(
            validate_4k_migration_flags(base_rw, rw_vma),
            Some((true, true, true))
        );
        // Writable PTE in a read-only VMA must be rejected.
        assert_eq!(validate_4k_migration_flags(base_rw, ro_vma), None);
        // CoW, UFFD-WP, SWAP-WP, and GLOBAL PTEs must all be rejected.
        assert_eq!(
            validate_4k_migration_flags(base_rw | crate::fork::cow_flag(), rw_vma),
            None
        );
        assert_eq!(
            validate_4k_migration_flags(base_rw | mm::page_table::PTE_UFFD_WP, rw_vma),
            None
        );
        assert_eq!(
            validate_4k_migration_flags(base_rw | mm::page_table::PTE_SWAP_WP, rw_vma),
            None
        );
        assert_eq!(
            validate_4k_migration_flags(base_rw | PageTableFlags::GLOBAL, rw_vma),
            None
        );
    }
}
