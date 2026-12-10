//! Background Transparent Huge Page Collapse Kernel Thread (`khugepaged`)
//!
//! Pure Ring-0 kernel thread built on [`crate::kthread`] that asynchronously
//! scans eligible private anonymous 2 MiB-aligned virtual address spans and
//! collapses 512 resident sole-owner 4 KiB pages into a single 2 MiB
//! `HUGE_PAGE` PDE:
//! - Honors `/sys/kernel/mm/transparent_hugepage/enabled` (`always`, `madvise`, `never`)
//!   and `khugepaged/{scan_sleep_millisecs,alloc_sleep_millisecs,pages_to_scan}`.
//! - Allocates 2 MiB physical spans via [`mm::buddy_allocator::alloc_2m_huge_frame_as_order0`]
//!   strictly outside all locks so any future split can free order-0 subpages cleanly.
//! - Quiesces concurrent writers across all 512 PTEs using `PTE_SWAP_WP` +
//!   `mm.swap_out_in_progress` + cross-CPU TLB shootdown BEFORE copying bytes,
//!   preventing lost writes and serializing with `fork`, `mremap`, `ptrace`,
//!   `process_vm_writev`, `UFFDIO_WRITEPROTECT`, `swap_out`, and self-exit teardown.
//! - Atomically replaces the 512-entry PT with the 2 MiB `HUGE_PAGE` PDE in one
//!   aligned 64-bit store (zero unmapped window), updates `mm::rmap` + `GLOBAL_LRU`,
//!   reclaims the detached PT frame's cgroup charge, performs a cross-CPU TLB
//!   shootdown, and frees the 512 old 4 KiB frames + detached PT frame strictly
//!   after the shootdown completes.

use alloc::boxed::Box;
use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use spin::{Mutex, Once};
use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame, Size4KiB};
use x86_64::{PhysAddr, VirtAddr};

use crate::fork::PAGE_REF_COUNT;
use crate::kthread::{kthread_run, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle};
use crate::owner_lock::OwnerCpuMutex;
use crate::process::{
    find_live_process_by_memory_space_and_mm, find_next_live_user_process,
    mm_has_clear_child_tid_on_range, MmState, ProcessArc, ProcessId, ProcessState, HUGE_POLICY_THP,
};
use mm::page_table::with_user_root_manager_sync;
use mm::thp::{
    begin_thp_collapse_wp, end_thp_collapse_wp, khugepaged_alloc_sleep_ms,
    khugepaged_pages_to_scan, khugepaged_scan_sleep_ms, record_khugepaged_alloc_failed,
    record_khugepaged_collapsed, record_khugepaged_full_scan, record_khugepaged_scan_run,
    thp_defrag_mode, thp_enabled_mode, ThpEnabledMode,
};
use mm::{HUGE_PAGE_2M_PAGES, HUGE_PAGE_2M_SIZE};

/// Number of 4 KiB pages copied per lock hold during Step 1b so `AS_PT_LOCK`
/// (`IF=0`) never blocks timers or shootdowns for long intervals.
const COLLAPSE_COPY_CHUNK_PAGES: usize = 32;

/// Minimum sleep duration when `scan_sleep_millisecs == 0` so `khugepaged`
/// never spins in a tight loop when no eligible spans exist (10 ms).
const KHUGEPAGED_MIN_IDLE_SLEEP_NS: u64 = 10_000_000;

/// Heap-allocated scratch buffer (8 KiB) kept off the 16 KiB kthread stack.
pub struct CollapseScratch {
    pub phys: [u64; HUGE_PAGE_2M_PAGES],
    pub flags: [PageTableFlags; HUGE_PAGE_2M_PAGES],
}

impl CollapseScratch {
    pub fn try_new_boxed() -> Result<Box<Self>, ()> {
        let mut b = Box::try_new_uninit().map_err(|_| ())?;
        // SAFETY: zeroing initializes all `u64` and `PageTableFlags` bits validly.
        unsafe {
            core::ptr::write_bytes(b.as_mut_ptr(), 0, 1);
            Ok(b.assume_init())
        }
    }
}

/// Outcome of attempting to collapse one 2 MiB-aligned virtual address span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollapseOutcome {
    /// Collapsed 512 × 4 KiB pages into one 2 MiB huge page.
    Collapsed,
    /// Span was not eligible (not fully resident, shared, CoW, policy opt-out, etc.).
    NotEligible,
    /// Transient contention (`fork_in_progress`, `swap_out_in_progress`, or concurrent mutation).
    Contended,
    /// Order-9 (2 MiB) buddy allocation failed; caller should back off `alloc_sleep_millisecs`.
    AllocFailed,
}

/// Resumable `(pid, va)` scanner cursor carried across `khugepaged` wakeups,
/// including sweep-wide weak references to visited `MmState` instances so
/// multi-pass scans deduplicate shared `CLONE_VM` threads across sleep
/// boundaries without raw-pointer aliasing hazards.
#[derive(Debug, Clone)]
pub struct ScanCursor {
    pub pid: Option<ProcessId>,
    pub next_va: usize,
    visited_mms: [Option<Weak<OwnerCpuMutex<MmState>>>; 64],
    visited_mm_len: usize,
}

impl ScanCursor {
    pub const fn new() -> Self {
        Self {
            pid: None,
            next_va: 0,
            visited_mms: [const { None }; 64],
            visited_mm_len: 0,
        }
    }

    fn reset_sweep(&mut self) {
        self.pid = None;
        self.next_va = 0;
        for slot in &mut self.visited_mms[..self.visited_mm_len] {
            *slot = None;
        }
        self.visited_mm_len = 0;
    }

    fn has_visited_mm(&self, mm: &Arc<OwnerCpuMutex<MmState>>) -> bool {
        self.visited_mms[..self.visited_mm_len]
            .iter()
            .flatten()
            .any(|w| w.upgrade().is_some_and(|live| Arc::ptr_eq(&live, mm)))
    }

    /// Record `mm` as visited for the current sweep. Returns `true` if stored in
    /// the bounded cache, or `false` if all 64 slots are occupied by live mms.
    fn record_visited_mm(&mut self, mm: &Arc<OwnerCpuMutex<MmState>>) -> bool {
        if self.has_visited_mm(mm) {
            return true;
        }
        if self.visited_mm_len < self.visited_mms.len() {
            self.visited_mms[self.visited_mm_len] = Some(Arc::downgrade(mm));
            self.visited_mm_len += 1;
            return true;
        }
        // Reuse any dead slot from an exited address space if full.
        for slot in &mut self.visited_mms {
            if slot.as_ref().is_none_or(|w| w.strong_count() == 0) {
                *slot = Some(Arc::downgrade(mm));
                return true;
            }
        }
        false
    }
}

static KHUGEPAGED_WAITQ: Once<net::WaitQueue> = Once::new();
static KHUGEPAGED_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static KHUGEPAGED_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static KHUGEPAGED_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static KHUGEPAGED_GEN: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn khugepaged_waitq() -> &'static net::WaitQueue {
    KHUGEPAGED_WAITQ.call_once(|| net::WaitQueue::new(mm::HeapClass::Scheduler))
}

#[inline]
fn is_current_address_space(memory_space: usize, user_memory_space: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let active = mm::tlb_shootdown::current_cpu_cr3() as usize;
        active == memory_space || (user_memory_space != 0 && active == user_memory_space)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (memory_space, user_memory_space);
        false
    }
}

/// Check whether a single private anonymous VMA entry covering `[va_2m, va_2m + 2MiB)`
/// is eligible for THP collapse under `mode` and the live `MmState`.
pub(crate) fn vma_allows_thp_collapse(
    mm: &MmState,
    va_2m: usize,
    mode: ThpEnabledMode,
) -> Option<crate::syscall::MmapEntry> {
    if mode == ThpEnabledMode::Never {
        return None;
    }
    let align_mask = HUGE_PAGE_2M_SIZE - 1;
    if (va_2m & align_mask) != 0 {
        return None;
    }
    let end_2m = va_2m.checked_add(HUGE_PAGE_2M_SIZE)?;
    if end_2m > crate::usercopy::USER_SPACE_TOP {
        return None;
    }
    if (mm.vvar_va != 0 && mm.vvar_va >= va_2m && mm.vvar_va < end_2m)
        || (mm.vdso_va != 0 && mm.vdso_va >= va_2m && mm.vdso_va < end_2m)
        || mm.is_range_sealed(va_2m, end_2m)
        || mm.range_has_uffd(va_2m, end_2m)
    {
        return None;
    }
    let (&base, &entry) = mm.mmap_regions.range(..=va_2m).next_back()?;
    let vma_end = base.checked_add(entry.len())?;
    if vma_end < end_2m {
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
    let policy = mm.huge_policy_for_2m_span(va_2m);
    let policy_ok = match mode {
        ThpEnabledMode::Always => !mm.range_has_nohuge_or_hugetlb(va_2m, end_2m),
        ThpEnabledMode::Madvise => policy == HUGE_POLICY_THP,
        ThpEnabledMode::Never => false,
    };
    if !policy_ok {
        return None;
    }
    Some(entry)
}

/// Validate that all 512 4 KiB PTE flags in `scratch` have uniform
/// `WRITABLE`/`NO_EXECUTE` permissions matching `entry` and no forbidden
/// CoW / UFFD-WP / SWAP-WP / GLOBAL markers.
fn validate_512_collapse_flags(
    scratch: &CollapseScratch,
    entry: crate::syscall::MmapEntry,
) -> Option<(bool, bool)> {
    let cow_bit = crate::fork::cow_flag();
    let cow_ro_bit = crate::fork::cow_readonly_flag();
    let required = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    let forbidden = cow_bit
        | cow_ro_bit
        | mm::page_table::PTE_UFFD_WP
        | mm::page_table::PTE_SWAP_WP
        | PageTableFlags::GLOBAL;

    let first_flags = scratch.flags[0];
    let was_writable = first_flags.contains(PageTableFlags::WRITABLE);
    let was_no_exec = first_flags.contains(PageTableFlags::NO_EXECUTE);

    // Require uniform permission bits consistent with the live VMA.
    if was_writable && !entry.prot_write() {
        return None;
    }
    if !was_no_exec && !entry.prot_exec() {
        return None;
    }

    for i in 0..HUGE_PAGE_2M_PAGES {
        let f = scratch.flags[i];
        if !f.contains(required) || f.intersects(forbidden) {
            return None;
        }
        if f.contains(PageTableFlags::WRITABLE) != was_writable
            || f.contains(PageTableFlags::NO_EXECUTE) != was_no_exec
        {
            return None;
        }
    }
    Some((was_writable, was_no_exec))
}

/// Validate that all 512 4 KiB PTEs in `scratch` are eligible sole-owner private
/// anonymous leaves with uniform `WRITABLE`/`NO_EXECUTE` permissions matching `entry`.
/// Returns `Some((was_writable, was_no_exec))` on success.
fn validate_512_collapse_candidates(
    scratch: &CollapseScratch,
    entry: crate::syscall::MmapEntry,
) -> Option<(bool, bool)> {
    let perms = validate_512_collapse_flags(scratch, entry)?;
    for i in 0..HUGE_PAGE_2M_PAGES {
        let p = scratch.phys[i];
        let frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(p));
        if crate::vdso::is_shared_frame(frame) || !PAGE_REF_COUNT.is_sole_owner(p as usize) {
            return None;
        }
    }
    Some(perms)
}

/// Restore any transiently `PTE_SWAP_WP`-marked leaves in `[va_2m, va_2m + 2MiB)`
/// if collapse aborts before committing the 2 MiB PDE. Always targets the
/// original `(orig_root_phys, pinned_mm)` address space, falling back to a
/// surviving `CLONE_VM` sibling / `vfork` parent if `process` exited or exec'd.
fn rollback_collapse_wp_512(
    process: &ProcessArc,
    pinned_mm: &Arc<OwnerCpuMutex<MmState>>,
    orig_root_phys: u64,
    va_2m: usize,
    expected_phys: &[u64; HUGE_PAGE_2M_PAGES],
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
        let updated_any = unsafe {
            with_user_root_manager_sync(orig_root_phys, user_root_phys, |mgr| -> (bool, bool) {
                let mut any = false;
                for (i, &exp_p) in expected_phys.iter().enumerate() {
                    let page_va = va_2m + i * 4096;
                    let virt = VirtAddr::new(page_va as u64);
                    let page = Page::<Size4KiB>::containing_address(virt);
                    let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                        mgr.inspect_user_leaf(virt)
                    else {
                        continue;
                    };
                    if frame.start_address().as_u64() != exp_p
                        || !flags.contains(mm::page_table::PTE_SWAP_WP)
                    {
                        continue;
                    }
                    // Look up the surviving VMA per page so a concurrent
                    // partial `mprotect` split cannot strip WRITABLE from
                    // unaffected pages in writable neighbor VMAs.
                    let page_vma_writable = mm_guard
                        .mmap_regions
                        .range(..=page_va)
                        .next_back()
                        .is_some_and(|(&base, &entry)| {
                            page_va < base.saturating_add(entry.len()) && entry.prot_write()
                        });
                    let mut restored = flags & !mm::page_table::PTE_SWAP_WP;
                    if was_writable
                        && page_vma_writable
                        && !restored.contains(cow_bit)
                        && !restored.contains(mm::page_table::PTE_UFFD_WP)
                    {
                        restored |= PageTableFlags::WRITABLE;
                    }
                    if mgr.update_flags(page, restored).is_ok() {
                        any = true;
                    }
                }
                (any, false)
            })
        }
        .unwrap_or(false);
        Some(if updated_any {
            Some(is_current_as)
        } else {
            None
        })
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
            mm::tlb_shootdown::flush_current_as_range(
                VirtAddr::new(va_2m as u64),
                HUGE_PAGE_2M_SIZE,
            );
        } else {
            mm::tlb_shootdown::flush_all_address_spaces();
        }
    }
}

/// Attempt to collapse 512 resident sole-owner 4 KiB private anonymous pages
/// covering the 2 MiB-aligned virtual address `va_2m` in `process` into a
/// single 2 MiB `HUGE_PAGE` PDE.
pub fn collapse_huge_2m_page(
    process: &ProcessArc,
    va_2m: usize,
    scratch: &mut CollapseScratch,
) -> CollapseOutcome {
    let mode = thp_enabled_mode();
    if mode == ThpEnabledMode::Never {
        return CollapseOutcome::NotEligible;
    }
    let align_mask = HUGE_PAGE_2M_SIZE - 1;
    if (va_2m & align_mask) != 0 {
        return CollapseOutcome::NotEligible;
    }
    let Some(end_2m) = va_2m.checked_add(HUGE_PAGE_2M_SIZE) else {
        return CollapseOutcome::NotEligible;
    };
    if end_2m > crate::usercopy::USER_SPACE_TOP {
        return CollapseOutcome::NotEligible;
    }
    let virt_2m = VirtAddr::new(va_2m as u64);

    // Step 0: Fast read-only eligibility pre-check BEFORE allocating a 2 MiB frame.
    let precheck_mm: Option<(Arc<OwnerCpuMutex<MmState>>, bool)> = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space == 0
        {
            return CollapseOutcome::NotEligible;
        }
        let root_phys = proc.memory_space as u64;
        let user_root_phys = proc.user_memory_space as u64;
        let tgid = proc.tgid;
        let mm_arc = Arc::clone(&proc.mm);
        let mm_guard = mm_arc.lock();
        if mm_guard.fork_in_progress
            || mm_guard.swap_out_in_progress
            || mm_guard.swap_out_inhibit > 0
        {
            return CollapseOutcome::Contended;
        }
        let Some(entry) = vma_allows_thp_collapse(&mm_guard, va_2m, mode) else {
            return CollapseOutcome::NotEligible;
        };
        if crate::probes::has_uprobe_in_range(tgid, root_phys, va_2m, end_2m) {
            return CollapseOutcome::NotEligible;
        }
        let eligible = unsafe {
            with_user_root_manager_sync(root_phys, user_root_phys, |mgr| -> (bool, bool) {
                if mgr
                    .inspect_user_pt_512(virt_2m, &mut scratch.phys, &mut scratch.flags)
                    .is_none()
                {
                    return (false, false);
                }
                (
                    validate_512_collapse_candidates(scratch, entry).is_some(),
                    false,
                )
            })
        }
        .unwrap_or(false);
        let is_madvise_vma = mm_guard.huge_policy_for_2m_span(va_2m) == HUGE_POLICY_THP;
        drop(mm_guard);
        if eligible {
            Some((mm_arc, is_madvise_vma))
        } else {
            None
        }
    };
    let Some((precheck_mm, is_madvise_vma)) = precheck_mm else {
        return CollapseOutcome::NotEligible;
    };
    if mm_has_clear_child_tid_on_range(&precheck_mm, va_2m, end_2m) {
        return CollapseOutcome::NotEligible;
    }

    // Allocate the 2 MiB destination frame as 512 order-0 pages OUTSIDE ALL LOCKS.
    // Honor `/sys/kernel/mm/transparent_hugepage/defrag` on allocation failure.
    let huge_frame = match mm::buddy_allocator::alloc_2m_huge_frame_as_order0() {
        Ok(frame) => frame,
        Err(_) => {
            if thp_defrag_mode().should_reclaim_on_collapse(is_madvise_vma) {
                crate::kswapd::wakeup_kswapd();
                let _ = mm::reclaim::direct_reclaim(HUGE_PAGE_2M_PAGES);
                match mm::buddy_allocator::alloc_2m_huge_frame_as_order0() {
                    Ok(frame) => frame,
                    Err(_) => {
                        record_khugepaged_alloc_failed();
                        return CollapseOutcome::AllocFailed;
                    }
                }
            } else {
                record_khugepaged_alloc_failed();
                return CollapseOutcome::AllocFailed;
            }
        }
    };
    struct HugeFrameRollbackGuard {
        frame: Option<PhysFrame<Size4KiB>>,
        dirty: bool,
    }
    impl Drop for HugeFrameRollbackGuard {
        fn drop(&mut self) {
            if let Some(frame) = self.frame.take() {
                // SAFETY: `frame` is an exclusively owned 2 MiB order-0 span
                // that was never published into any page table. If any user
                // bytes were copied into it before rollback, return via the
                // ordinary scrubbing path rather than the pre-zeroed pool.
                unsafe {
                    if self.dirty {
                        mm::hugetlb::free_2m_used_span(frame.start_address().as_u64());
                    } else {
                        crate::fork::free_prezeroed_2m_huge_span(frame);
                    }
                }
            }
        }
    }
    let mut huge_guard = HugeFrameRollbackGuard {
        frame: Some(huge_frame),
        dirty: false,
    };
    let huge_phys = huge_frame.start_address().as_u64();

    // Step 1a: Serialize via `mm.swap_out_in_progress` and quiesce all 512 PTEs
    // with `PTE_SWAP_WP` (clearing WRITABLE and DIRTY).
    let (pinned_mm, orig_root_phys) = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space == 0
        {
            return CollapseOutcome::NotEligible;
        }
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm_guard = mm_arc.lock();
        if mm_guard.swap_out_in_progress
            || mm_guard.fork_in_progress
            || mm_guard.swap_out_inhibit > 0
        {
            return CollapseOutcome::Contended;
        }
        mm_guard.swap_out_in_progress = true;
        drop(mm_guard);
        (mm_arc, proc.memory_space as u64)
    };
    begin_thp_collapse_wp();
    struct CollapseMmGuard(Arc<OwnerCpuMutex<MmState>>);
    impl Drop for CollapseMmGuard {
        fn drop(&mut self) {
            self.0.lock().swap_out_in_progress = false;
            end_thp_collapse_wp();
        }
    }
    let _mm_guard_token = CollapseMmGuard(Arc::clone(&pinned_mm));

    if mm_has_clear_child_tid_on_range(&pinned_mm, va_2m, end_2m) {
        return CollapseOutcome::NotEligible;
    }

    let step1a: Option<(PhysFrame<Size4KiB>, bool, bool, bool)> = {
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
                || crate::probes::has_uprobe_in_range(tgid, orig_root_phys, va_2m, end_2m)
            {
                None
            } else if let Some(entry) =
                vma_allows_thp_collapse(&mm_guard, va_2m, thp_enabled_mode())
            {
                unsafe {
                    with_user_root_manager_sync(
                        orig_root_phys,
                        user_root_phys,
                        |mgr| -> (Option<(PhysFrame<Size4KiB>, bool, bool)>, bool) {
                            let Some(pt_frame) = mgr.inspect_user_pt_512(
                                virt_2m,
                                &mut scratch.phys,
                                &mut scratch.flags,
                            ) else {
                                return (None, false);
                            };
                            let Some((was_writable, was_no_exec)) =
                                validate_512_collapse_candidates(scratch, entry)
                            else {
                                return (None, false);
                            };
                            for i in 0..HUGE_PAGE_2M_PAGES {
                                let virt = VirtAddr::new((va_2m + i * 4096) as u64);
                                let page = Page::<Size4KiB>::containing_address(virt);
                                let mut quiesced = scratch.flags[i] & !PageTableFlags::DIRTY;
                                quiesced.remove(PageTableFlags::WRITABLE);
                                quiesced.insert(mm::page_table::PTE_SWAP_WP);
                                if mgr.update_flags(page, quiesced).is_err() {
                                    // Roll back any already-marked prefix in-place before returning.
                                    for j in 0..i {
                                        let pv = VirtAddr::new((va_2m + j * 4096) as u64);
                                        let pp = Page::<Size4KiB>::containing_address(pv);
                                        let _ = mgr.update_flags(pp, scratch.flags[j]);
                                    }
                                    return (None, false);
                                }
                            }
                            (Some((pt_frame, was_writable, was_no_exec)), false)
                        },
                    )
                }
                .flatten()
                .map(|(pt_frame, was_w, was_nx)| (pt_frame, was_w, was_nx, is_current_as))
            } else {
                None
            }
        }
    };

    let Some((orig_pt_frame, was_writable, was_no_exec, is_current_as_1a)) = step1a else {
        return CollapseOutcome::NotEligible;
    };

    // Declared AFTER `_mm_guard_token` so `Drop` ALWAYS rolls back `PTE_SWAP_WP`
    // BEFORE `swap_out_in_progress` is cleared.
    struct CollapseWpRollbackGuard<'a> {
        process: &'a ProcessArc,
        pinned_mm: &'a Arc<OwnerCpuMutex<MmState>>,
        orig_root_phys: u64,
        va_2m: usize,
        expected_phys: &'a [u64; HUGE_PAGE_2M_PAGES],
        was_writable: bool,
        active: bool,
    }
    impl Drop for CollapseWpRollbackGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                rollback_collapse_wp_512(
                    self.process,
                    self.pinned_mm,
                    self.orig_root_phys,
                    self.va_2m,
                    self.expected_phys,
                    self.was_writable,
                );
            }
        }
    }
    let mut wp_guard = CollapseWpRollbackGuard {
        process,
        pinned_mm: &pinned_mm,
        orig_root_phys,
        va_2m,
        expected_phys: &scratch.phys,
        was_writable,
        active: true,
    };

    // Complete cross-CPU TLB shootdown BEFORE copying ANY byte so no CPU retains
    // a writable TLB entry to any of the 512 old 4 KiB frames.
    if is_current_as_1a {
        mm::tlb_shootdown::flush_current_as_range(virt_2m, HUGE_PAGE_2M_SIZE);
    } else {
        mm::tlb_shootdown::flush_all_address_spaces();
    }

    // Step 1b: Copy all 512 × 4 KiB frames into `huge_frame` in bounded 32-page
    // chunks under `Process -> MmState -> AS_PT_LOCK`, verifying quiesce state
    // for every page before copying. Mark destination dirty before writing any
    // bytes so any rollback frees via the scrubbing path.
    huge_guard.dirty = true;
    let mut page_idx = 0usize;
    while page_idx < HUGE_PAGE_2M_PAGES {
        if kthread_should_stop() || KHUGEPAGED_STOP_REQUESTED.load(Ordering::Acquire) {
            return CollapseOutcome::Contended;
        }
        let chunk_end = (page_idx + COLLAPSE_COPY_CHUNK_PAGES).min(HUGE_PAGE_2M_PAGES);
        let chunk_ok = {
            let proc = process.lock();
            if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc.memory_space as u64 != orig_root_phys
                || !Arc::ptr_eq(&proc.mm, &pinned_mm)
            {
                false
            } else {
                let user_root_phys = proc.user_memory_space as u64;
                let mm_guard = proc.mm.lock();
                if mm_guard.fork_in_progress {
                    false
                } else {
                    unsafe {
                        with_user_root_manager_sync(
                            orig_root_phys,
                            user_root_phys,
                            |mgr| -> (bool, bool) {
                                for i in page_idx..chunk_end {
                                    let virt = VirtAddr::new((va_2m + i * 4096) as u64);
                                    let Some(mm::page_table::UserLeafEntry::Leaf4K {
                                        frame,
                                        flags,
                                    }) = mgr.inspect_user_leaf(virt)
                                    else {
                                        return (false, false);
                                    };
                                    let p = frame.start_address().as_u64();
                                    if p != scratch.phys[i]
                                        || !flags.contains(mm::page_table::PTE_SWAP_WP)
                                        || flags.contains(PageTableFlags::WRITABLE)
                                        || flags.contains(PageTableFlags::DIRTY)
                                        || !PAGE_REF_COUNT.is_sole_owner(p as usize)
                                    {
                                        return (false, false);
                                    }
                                    let Some(src_virt) =
                                        mm::try_phys_to_virt(frame.start_address(), 4096)
                                    else {
                                        return (false, false);
                                    };
                                    let Some(dst_virt) = mm::try_phys_to_virt(
                                        PhysAddr::new(huge_phys + (i as u64) * 4096),
                                        4096,
                                    ) else {
                                        return (false, false);
                                    };
                                    core::ptr::copy_nonoverlapping(
                                        src_virt.as_ptr::<u8>(),
                                        dst_virt.as_mut_ptr::<u8>(),
                                        4096,
                                    );
                                }
                                (true, false)
                            },
                        )
                    }
                    .unwrap_or(false)
                }
            }
        };
        if !chunk_ok {
            return CollapseOutcome::Contended;
        }
        page_idx = chunk_end;
        if page_idx < HUGE_PAGE_2M_PAGES {
            crate::scheduler_hook::force_reschedule();
        }
    }

    // Re-check `clear_child_tid` outside locks right before atomic commit.
    if mm_has_clear_child_tid_on_range(&pinned_mm, va_2m, end_2m) {
        return CollapseOutcome::NotEligible;
    }

    // Step 2: Final re-verification + atomic PDE replacement under
    // `Process -> MmState -> AS_PT_LOCK`.
    let committed: Option<(PhysFrame<Size4KiB>, bool)> = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space as u64 != orig_root_phys
            || !Arc::ptr_eq(&proc.mm, &pinned_mm)
        {
            None
        } else {
            let user_root_phys = proc.user_memory_space as u64;
            let tgid = proc.tgid;
            let cgroup_id = proc.cgroup_id;
            let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
            let mut mm_guard = proc.mm.lock();
            if mm_guard.fork_in_progress
                || crate::probes::has_uprobe_in_range(tgid, orig_root_phys, va_2m, end_2m)
            {
                None
            } else if let Some(entry) =
                vma_allows_thp_collapse(&mm_guard, va_2m, thp_enabled_mode())
            {
                let mut huge_flags = PageTableFlags::PRESENT
                    | PageTableFlags::USER_ACCESSIBLE
                    | PageTableFlags::ACCESSED;
                if was_writable && entry.prot_write() {
                    huge_flags |= PageTableFlags::WRITABLE;
                }
                if was_no_exec || !entry.prot_exec() {
                    huge_flags |= PageTableFlags::NO_EXECUTE;
                }
                let detached_pt = unsafe {
                    with_user_root_manager_sync(
                        orig_root_phys,
                        user_root_phys,
                        |mgr| -> (Option<PhysFrame<Size4KiB>>, bool) {
                            for (i, &exp_p) in wp_guard.expected_phys.iter().enumerate() {
                                let virt = VirtAddr::new((va_2m + i * 4096) as u64);
                                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                    mgr.inspect_user_leaf(virt)
                                else {
                                    return (None, false);
                                };
                                if frame.start_address().as_u64() != exp_p
                                    || !flags.contains(mm::page_table::PTE_SWAP_WP)
                                    || flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(PageTableFlags::DIRTY)
                                    || flags.contains(mm::page_table::PTE_UFFD_WP)
                                    || !PAGE_REF_COUNT.is_sole_owner(exp_p as usize)
                                {
                                    return (None, false);
                                }
                            }
                            match mgr.collapse_user_4k_to_2m_no_flush(
                                virt_2m,
                                huge_frame,
                                huge_flags,
                                orig_pt_frame,
                                wp_guard.expected_phys,
                            ) {
                                Ok(pt_frame) => (Some(pt_frame), false),
                                Err(_) => (None, false),
                            }
                        },
                    )
                }
                .flatten();

                if let Some(detached_pt) = detached_pt {
                    mm_guard.record_thp_2m_span(va_2m);
                    if mm_guard.pt_ledger_authoritative {
                        let pt_freed = mm_guard.reclaim_pt_charges(core::iter::once(
                            detached_pt.start_address().as_u64(),
                        ));
                        if pt_freed > 0 {
                            mm_guard.pt_charged_bytes =
                                mm_guard.pt_charged_bytes.saturating_sub(pt_freed);
                            crate::cgroup::uncharge_memory(cgroup_id, pt_freed);
                        }
                    }
                    Some((detached_pt, is_current_as))
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let Some((detached_pt, is_current_as_commit)) = committed else {
        return CollapseOutcome::Contended;
    };

    // Commit succeeded: disarm rollback guards (both 2 MiB frame ownership and
    // PTE_SWAP_WP are now replaced by the live 2 MiB PDE).
    wp_guard.active = false;
    huge_guard.frame = None;
    drop(wp_guard);

    // Step 3 (OUTSIDE ALL LOCKS): Mandatory cross-CPU TLB shootdown BEFORE
    // releasing refcounts or freeing any old 4 KiB frame or the detached PT!
    if is_current_as_commit {
        mm::tlb_shootdown::flush_current_as_range(virt_2m, HUGE_PAGE_2M_SIZE);
    } else {
        mm::tlb_shootdown::flush_all_address_spaces();
    }

    // Free all 512 old 4 KiB data frames in 64-frame batches after releasing
    // their CoW refcount slots, then free the detached 4 KiB page-table frame.
    let mut free_batch = [PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0)); 64];
    let mut batch_len = 0usize;
    for &old_p in &scratch.phys {
        if PAGE_REF_COUNT
            .release(old_p as usize)
            .should_free_unmapped()
        {
            free_batch[batch_len] = PhysFrame::containing_address(PhysAddr::new(old_p));
            batch_len += 1;
            if batch_len == free_batch.len() {
                mm::buddy_allocator::free_physical_pages_batch(&free_batch[..batch_len]);
                batch_len = 0;
            }
        }
    }
    if batch_len > 0 {
        mm::buddy_allocator::free_physical_pages_batch(&free_batch[..batch_len]);
    }
    mm::buddy_allocator::free_physical_pages_batch(&[detached_pt]);

    record_khugepaged_collapsed(1);
    CollapseOutcome::Collapsed
}

/// Find the next 2 MiB-aligned candidate virtual address `>= min_va` inside
/// `process` that is eligible under `mode`. Returns `Some((va_2m, mm_ptr))` or
/// `None` if no further candidate exists in `process`.
enum CandidateSearch {
    Found {
        va_2m: usize,
        skipped_spans: usize,
    },
    BudgetExhausted {
        next_va: usize,
        checked_spans: usize,
    },
    EndOfMm {
        checked_spans: usize,
    },
}

fn next_candidate_2m_span(
    process: &ProcessArc,
    min_va: usize,
    mode: ThpEnabledMode,
    max_checks: usize,
) -> CandidateSearch {
    if mode == ThpEnabledMode::Never || max_checks == 0 {
        return CandidateSearch::EndOfMm { checked_spans: 0 };
    }
    let Some(proc) = process.try_lock() else {
        return CandidateSearch::EndOfMm { checked_spans: 0 };
    };
    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        || proc.memory_space == 0
    {
        return CandidateSearch::EndOfMm { checked_spans: 0 };
    }
    let Some(mm_guard) = proc.mm.try_lock() else {
        return CandidateSearch::EndOfMm { checked_spans: 0 };
    };
    let align_mask = HUGE_PAGE_2M_SIZE - 1;
    let mut checked_spans = 0usize;
    let mut entries_visited = 0usize;
    let max_entries = max_checks.saturating_mul(8).max(64);

    if mode == ThpEnabledMode::Madvise {
        if mm_guard.huge_ranges.is_empty() {
            return CandidateSearch::EndOfMm { checked_spans: 0 };
        }
        let mut prev_iter = mm_guard
            .huge_ranges
            .range(..min_va)
            .next_back()
            .into_iter()
            .chain(mm_guard.huge_ranges.range(min_va..));
        for (&r_start, &(r_end, policy)) in &mut prev_iter {
            if r_end <= min_va {
                continue;
            }
            entries_visited += 1;
            if entries_visited > max_entries {
                return CandidateSearch::BudgetExhausted {
                    next_va: r_start.max(min_va),
                    checked_spans: checked_spans.max(1),
                };
            }
            if policy != HUGE_POLICY_THP {
                continue;
            }
            let start_search = r_start.max(min_va);
            let Some(mut va_2m) = start_search
                .checked_add(align_mask)
                .map(|v| v & !align_mask)
            else {
                continue;
            };
            while let Some(end_2m) = va_2m.checked_add(HUGE_PAGE_2M_SIZE) {
                if end_2m > r_end {
                    break;
                }
                if checked_spans >= max_checks {
                    return CandidateSearch::BudgetExhausted {
                        next_va: va_2m,
                        checked_spans,
                    };
                }
                if vma_allows_thp_collapse(&mm_guard, va_2m, mode).is_some() {
                    return CandidateSearch::Found {
                        va_2m,
                        skipped_spans: checked_spans,
                    };
                }
                checked_spans += 1;
                va_2m = end_2m;
            }
        }
        return CandidateSearch::EndOfMm { checked_spans };
    }

    // `Always` mode: iterate VMAs starting at the one covering `min_va` and
    // charge skipped spans against `max_checks` so lock-hold time is bounded.
    let vma_iter = mm_guard
        .mmap_regions
        .range(..min_va)
        .next_back()
        .into_iter()
        .chain(mm_guard.mmap_regions.range(min_va..));
    for (&base, &entry) in vma_iter {
        let Some(vma_end) = base.checked_add(entry.len()) else {
            continue;
        };
        if vma_end <= min_va {
            continue;
        }
        entries_visited += 1;
        if entries_visited > max_entries {
            return CandidateSearch::BudgetExhausted {
                next_va: base.max(min_va),
                checked_spans: checked_spans.max(1),
            };
        }
        if entry.is_shared()
            || entry.is_file()
            || entry.is_prot_none()
            || entry.has_transient()
            || entry.is_unfaulted()
        {
            continue;
        }
        let start_search = base.max(min_va);
        let Some(first_2m) = start_search
            .checked_add(align_mask)
            .map(|v| v & !align_mask)
        else {
            continue;
        };
        let mut va_2m = first_2m;
        while let Some(end_2m) = va_2m.checked_add(HUGE_PAGE_2M_SIZE) {
            if end_2m > vma_end {
                break;
            }
            if checked_spans >= max_checks {
                return CandidateSearch::BudgetExhausted {
                    next_va: va_2m,
                    checked_spans,
                };
            }
            if vma_allows_thp_collapse(&mm_guard, va_2m, mode).is_some() {
                return CandidateSearch::Found {
                    va_2m,
                    skipped_spans: checked_spans,
                };
            }
            checked_spans += 1;
            va_2m = end_2m;
        }
    }
    CandidateSearch::EndOfMm { checked_spans }
}

/// Outcome of one bounded `khugepaged` scan pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KhugepagedPassOutcome {
    pub pmds_scanned: usize,
    pub pages_collapsed: usize,
    pub alloc_failed: bool,
    pub completed_full_scan: bool,
}

/// Execute one bounded `khugepaged` scan pass advancing `cursor`, scanning at
/// most `(pages_to_scan / 512).max(1)` candidate 2 MiB PMDs.
pub fn run_khugepaged_scan_pass(
    cursor: &mut ScanCursor,
    scratch: &mut CollapseScratch,
) -> KhugepagedPassOutcome {
    let mode = thp_enabled_mode();
    if mode == ThpEnabledMode::Never {
        return KhugepagedPassOutcome {
            pmds_scanned: 0,
            pages_collapsed: 0,
            alloc_failed: false,
            completed_full_scan: false,
        };
    }

    let max_pmds = (khugepaged_pages_to_scan() / HUGE_PAGE_2M_PAGES).max(1);
    let mut pmds_scanned = 0usize;
    let mut pages_collapsed = 0usize;
    let mut alloc_failed = false;
    let mut completed_full_scan = false;
    let mut procs_checked = 0usize;

    record_khugepaged_scan_run();

    while pmds_scanned < max_pmds && procs_checked < 64 {
        if kthread_should_stop() || KHUGEPAGED_STOP_REQUESTED.load(Ordering::Acquire) {
            break;
        }
        let target_proc = match cursor.pid {
            Some(pid) => match crate::process::get_process(pid) {
                Some(p) => Some((pid, p)),
                None => {
                    cursor.next_va = 0;
                    find_next_live_user_process(Some(pid))
                }
            },
            None => find_next_live_user_process(None),
        };
        let Some((pid, process)) = target_proc else {
            // Reached the end of PROCESS_TABLE: reset cursor and count one full sweep.
            cursor.reset_sweep();
            completed_full_scan = true;
            record_khugepaged_full_scan();
            break;
        };
        cursor.pid = Some(pid);
        procs_checked += 1;

        // Deduplicate shared `CLONE_VM` threads across the entire sweep before
        // scanning a new process's VMAs. When the 64-entry weak cache is full,
        // fall back to scanning only the live thread-group leader for each mm.
        if cursor.next_va == 0 {
            let mm_info = process.try_lock().and_then(|p| {
                if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated)
                    || p.memory_space == 0
                {
                    None
                } else {
                    Some((Arc::clone(&p.mm), p.tgid))
                }
            });
            if let Some((mm_arc, tgid)) = mm_info {
                let mut skip_sibling = cursor.has_visited_mm(&mm_arc);
                if !skip_sibling && !cursor.record_visited_mm(&mm_arc) && pid != tgid {
                    // Cache full: skip non-leader thread when its leader is live on the same mm.
                    if let Some(leader) = crate::process::get_process(tgid) {
                        skip_sibling = leader.try_lock().is_some_and(|lp| {
                            !matches!(lp.state, ProcessState::Zombie | ProcessState::Terminated)
                                && lp.memory_space != 0
                                && Arc::ptr_eq(&lp.mm, &mm_arc)
                        });
                    }
                }
                if skip_sibling {
                    match find_next_live_user_process(Some(pid)) {
                        Some((next_pid, _)) => cursor.pid = Some(next_pid),
                        None => {
                            cursor.reset_sweep();
                            completed_full_scan = true;
                            record_khugepaged_full_scan();
                            break;
                        }
                    }
                    continue;
                }
            }
        }

        let remaining_budget = max_pmds.saturating_sub(pmds_scanned).max(1);
        let (va_2m, skipped_spans) =
            match next_candidate_2m_span(&process, cursor.next_va, mode, remaining_budget) {
                CandidateSearch::Found {
                    va_2m,
                    skipped_spans,
                } => (va_2m, skipped_spans),
                CandidateSearch::BudgetExhausted {
                    next_va,
                    checked_spans,
                } => {
                    cursor.next_va = next_va;
                    pmds_scanned = pmds_scanned.saturating_add(checked_spans.max(1));
                    break;
                }
                CandidateSearch::EndOfMm { checked_spans } => {
                    cursor.next_va = 0;
                    pmds_scanned = pmds_scanned.saturating_add(checked_spans);
                    match find_next_live_user_process(Some(pid)) {
                        Some((next_pid, _)) => cursor.pid = Some(next_pid),
                        None => {
                            cursor.reset_sweep();
                            completed_full_scan = true;
                            record_khugepaged_full_scan();
                            break;
                        }
                    }
                    continue;
                }
            };

        cursor.next_va = va_2m.saturating_add(HUGE_PAGE_2M_SIZE);
        pmds_scanned = pmds_scanned.saturating_add(skipped_spans.saturating_add(1));

        match collapse_huge_2m_page(&process, va_2m, scratch) {
            CollapseOutcome::Collapsed => {
                pages_collapsed += 1;
            }
            CollapseOutcome::AllocFailed => {
                alloc_failed = true;
                break;
            }
            CollapseOutcome::NotEligible | CollapseOutcome::Contended => {}
        }

        if pmds_scanned < max_pmds {
            crate::scheduler_hook::force_reschedule();
        }
    }

    KhugepagedPassOutcome {
        pmds_scanned,
        pages_collapsed,
        alloc_failed,
        completed_full_scan,
    }
}

fn khugepaged_thread_fn(gen: usize) -> i32 {
    let waitq = khugepaged_waitq();
    let Ok(mut scratch) = CollapseScratch::try_new_boxed() else {
        klog!(
            Warn,
            "khugepaged: failed to allocate 8 KiB scan scratch buffer"
        );
        return -1;
    };
    let mut cursor = ScanCursor::new();
    let mut alloc_backoff = false;

    while KHUGEPAGED_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !KHUGEPAGED_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let wake_requested = KHUGEPAGED_WAKE_PENDING.swap(false, Ordering::AcqRel);
        let mode = thp_enabled_mode();

        let sleep_ns = if mode == ThpEnabledMode::Never {
            khugepaged_scan_sleep_ms()
                .max(1000)
                .saturating_mul(1_000_000)
        } else if alloc_backoff {
            khugepaged_alloc_sleep_ms()
                .max(100)
                .saturating_mul(1_000_000)
        } else if wake_requested {
            0
        } else {
            khugepaged_scan_sleep_ms()
                .saturating_mul(1_000_000)
                .max(KHUGEPAGED_MIN_IDLE_SLEEP_NS)
        };

        if sleep_ns > 0 {
            if KHUGEPAGED_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || KHUGEPAGED_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            match crate::syscall::wait_queue_uninterruptible_since(waitq, epoch, Some(sleep_ns)) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
            alloc_backoff = false;
            if KHUGEPAGED_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || KHUGEPAGED_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            if thp_enabled_mode() == ThpEnabledMode::Never {
                continue;
            }
            // Clear any redundant wake coalesced during sleep and fall through
            // to execute a scan pass on both timer expiry and explicit wake.
            KHUGEPAGED_WAKE_PENDING.store(false, Ordering::Release);
        }

        let outcome = run_khugepaged_scan_pass(&mut cursor, &mut scratch);
        if outcome.alloc_failed {
            alloc_backoff = true;
        } else if outcome.pmds_scanned > 0 && !outcome.completed_full_scan {
            // Yield between bounded chunks before the next periodic sleep/scan.
            crate::force_reschedule();
        }
    }

    0
}

/// Start the background `khugepaged` kernel thread (idempotent).
pub fn init_khugepaged() -> Result<ProcessId, KthreadError> {
    let _ = khugepaged_waitq();
    let mut slot = KHUGEPAGED_HANDLE.lock();
    if let Some(ref handle) = *slot {
        return Ok(handle.pid());
    }
    KHUGEPAGED_STOP_REQUESTED.store(false, Ordering::Release);
    let gen = KHUGEPAGED_GEN
        .fetch_add(1, Ordering::AcqRel) // lint-fetch-add: allow
        .wrapping_add(1);
    let handle = kthread_run("khugepaged", khugepaged_thread_fn, gen)?;
    let pid = handle.pid();
    *slot = Some(handle);
    Ok(pid)
}

/// Lock-free hint used from `#PF` (`IF=0`) when a demand THP 2 MiB allocation
/// falls back to 4 KiB under a `defrag` mode that delegates assembly to
/// `khugepaged`.
#[inline]
pub fn mark_khugepaged_wake_pending() {
    KHUGEPAGED_WAKE_PENDING.store(true, Ordering::Release);
}

/// Deliver any deferred fault-path wakeup hint (`mark_khugepaged_wake_pending`)
/// to a sleeping `khugepaged` thread from schedulable housekeeping context.
#[inline]
pub fn poll_wake_khugepaged() {
    if KHUGEPAGED_WAKE_PENDING.load(Ordering::Acquire) {
        if let Some(wq) = KHUGEPAGED_WAITQ.get() {
            wq.wake_all();
        }
    }
}

/// Wake `khugepaged` asynchronously (e.g. after `madvise(MADV_HUGEPAGE)` or a
/// sysfs `/sys/kernel/mm/transparent_hugepage/enabled` update). Safe from any
/// process context with no locks held.
pub fn wake_khugepaged() {
    KHUGEPAGED_WAKE_PENDING.store(true, Ordering::Release);
    if let Some(wq) = KHUGEPAGED_WAITQ.get() {
        wq.wake_all();
    }
}

/// Gracefully stop the background `khugepaged` kernel thread.
pub fn stop_khugepaged() -> Result<i32, KthreadError> {
    let handle = KHUGEPAGED_HANDLE.lock().take();
    let Some(handle) = handle else {
        return Err(KthreadError::NotFound);
    };
    KHUGEPAGED_STOP_REQUESTED.store(true, Ordering::Release);
    wake_khugepaged();
    kthread_stop(handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::{MmState, HUGE_POLICY_HUGETLB, HUGE_POLICY_NOHUGE};
    use crate::syscall::{
        MmapEntry, MMAP_REGION_FLAG_FILE, MMAP_REGION_FLAG_LAZY_ANON, MMAP_REGION_FLAG_PROT_EXEC,
        MMAP_REGION_FLAG_PROT_NONE, MMAP_REGION_FLAG_PROT_READ, MMAP_REGION_FLAG_PROT_WRITE,
        MMAP_REGION_FLAG_SHARED, MMAP_REGION_FLAG_UNFAULTED,
    };

    #[test]
    fn khugepaged_vma_eligibility_honors_policy_and_exclusions() {
        mm::publish_heap_budgets();
        let mut mm_state = MmState::new(0x0000_2000_0000);
        let va_2m = 0x2000_0000usize;
        let rw_flags =
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_LAZY_ANON;
        mm_state
            .mmap_regions
            .try_insert(
                va_2m,
                MmapEntry::from_len_flags(HUGE_PAGE_2M_SIZE, rw_flags),
            )
            .expect("insert VMA");

        // In Madvise mode, plain private anon VMA without HUGE_POLICY_THP is ineligible.
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Madvise).is_none());
        // In Always mode, the same 2 MiB private anon VMA IS eligible.
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Always).is_some());
        // In Never mode, nothing is eligible.
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Never).is_none());

        // Setting HUGE_POLICY_THP enables collapse under Madvise mode.
        mm_state
            .set_huge_policy(va_2m, va_2m + HUGE_PAGE_2M_SIZE, HUGE_POLICY_THP)
            .expect("set THP");
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Madvise).is_some());

        // Partial MADV_NOHUGEPAGE opt-out blocks collapse even in Always mode.
        mm_state
            .set_huge_policy(va_2m + 0x1000, va_2m + 0x2000, HUGE_POLICY_NOHUGE)
            .expect("set NOHUGE");
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Always).is_none());
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Madvise).is_none());

        // HUGETLB policy is excluded from THP collapse.
        mm_state
            .set_huge_policy(va_2m, va_2m + HUGE_PAGE_2M_SIZE, HUGE_POLICY_HUGETLB)
            .expect("set HUGETLB");
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Always).is_none());

        // Restore THP policy and test exclusion of shared, file, prot_none, unfaulted, sealed VMAs.
        mm_state
            .set_huge_policy(va_2m, va_2m + HUGE_PAGE_2M_SIZE, HUGE_POLICY_THP)
            .expect("restore THP");
        for bad_flag in [
            MMAP_REGION_FLAG_SHARED,
            MMAP_REGION_FLAG_FILE,
            MMAP_REGION_FLAG_PROT_NONE,
            MMAP_REGION_FLAG_UNFAULTED,
        ] {
            mm_state
                .mmap_regions
                .try_insert(
                    va_2m,
                    MmapEntry::from_len_flags(HUGE_PAGE_2M_SIZE, rw_flags | bad_flag),
                )
                .expect("update bad VMA");
            assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Always).is_none());
        }

        // Restore valid VMA and verify mseal excludes collapse.
        mm_state
            .mmap_regions
            .try_insert(
                va_2m,
                MmapEntry::from_len_flags(HUGE_PAGE_2M_SIZE, rw_flags),
            )
            .expect("restore VMA");
        mm_state
            .sealed_ranges
            .try_insert(va_2m + 0x4000, va_2m + 0x5000)
            .expect("seal page");
        assert!(vma_allows_thp_collapse(&mm_state, va_2m, ThpEnabledMode::Always).is_none());
    }

    #[test]
    fn khugepaged_validate_512_rejects_mixed_flags_and_cow_markers() {
        let mut scratch = CollapseScratch::try_new_boxed().expect("alloc scratch");
        let base_flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;
        for i in 0..HUGE_PAGE_2M_PAGES {
            scratch.phys[i] = 0x4000_0000u64 + (i as u64) * 4096;
            scratch.flags[i] = base_flags;
        }
        let rw_entry = MmapEntry::from_len_flags(
            HUGE_PAGE_2M_SIZE,
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE,
        );
        assert_eq!(
            validate_512_collapse_flags(&scratch, rw_entry),
            Some((true, true))
        );
        // Without registered CoW tracking zones, full ownership validation fails closed.
        assert!(validate_512_collapse_candidates(&scratch, rw_entry).is_none());

        // Mixed WRITABLE on one leaf must be rejected.
        scratch.flags[128] = base_flags & !PageTableFlags::WRITABLE;
        assert!(validate_512_collapse_flags(&scratch, rw_entry).is_none());
        scratch.flags[128] = base_flags;

        // CoW / UFFD-WP / SWAP-WP / GLOBAL markers must be rejected.
        for marker in [
            crate::fork::cow_flag(),
            crate::fork::cow_readonly_flag(),
            mm::page_table::PTE_UFFD_WP,
            mm::page_table::PTE_SWAP_WP,
            PageTableFlags::GLOBAL,
        ] {
            scratch.flags[7] = base_flags | marker;
            assert!(validate_512_collapse_flags(&scratch, rw_entry).is_none());
        }
        scratch.flags[7] = base_flags;

        // Executable leaf under non-exec VMA must be rejected; exec leaf under RWX VMA passes.
        let rwx_flags = base_flags & !PageTableFlags::NO_EXECUTE;
        for i in 0..HUGE_PAGE_2M_PAGES {
            scratch.flags[i] = rwx_flags;
        }
        assert!(validate_512_collapse_flags(&scratch, rw_entry).is_none());
        let rwx_entry = MmapEntry::from_len_flags(
            HUGE_PAGE_2M_SIZE,
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_PROT_EXEC,
        );
        assert_eq!(
            validate_512_collapse_flags(&scratch, rwx_entry),
            Some((true, false))
        );
    }
}
