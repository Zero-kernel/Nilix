//! Explicit Huge-Page Pool Manager (`hugetlb`: buddy-backed 2 MiB & 1 GiB)
//!
//! Manages explicit hugepage reservations, overcommit/surplus limits, and
//! `/proc/meminfo` + `/proc/sys/vm/nr_hugepages` / `nr_overcommit_hugepages`
//! telemetry for both 2 MiB (`HUGE_PAGE_2M`) and 1 GiB (`HUGE_PAGE_1G`) pools.
//!
//! # Physical Backing & Lock Ordering (`Size2M`)
//!
//! - On bare-metal, `POOL_2M` holds real physically 2 MiB-aligned, pre-zeroed
//!   512-page buddy spans allocated via `buddy_allocator::alloc_2m_huge_frame_as_order0`
//!   (each subpage independently freeable as order-0 so partial `munmap` and
//!   `fork()` CoW splits never corrupt buddy state).
//! - Buddy allocation and free ALWAYS execute strictly OUTSIDE `POOL_2M.lock()`
//!   so pool locks and buddy/PCP locks never nest.
//! - `alloc_2m_hugepage()` / `try_alloc_2m_hugepage_nonblocking()` pop pre-allocated
//!   unreserved frames from `POOL_2M` in O(1) (immune to 4 KiB buddy fragmentation)
//!   and fail closed with `AllocError::Exhausted` (`ENOMEM`) when the pool is empty.

use alloc::vec::Vec;
use spin::Mutex;
use x86_64::structures::paging::{PhysFrame, Size4KiB};
use x86_64::PhysAddr;

use crate::buddy_allocator::{self, AllocError, HUGE_PAGE_2M_PAGES};

/// Supported x86-64 explicit huge page sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HugePageSize {
    Size2M,
    Size1G,
}

impl HugePageSize {
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Size2M => 2 * 1024 * 1024,
            Self::Size1G => 1024 * 1024 * 1024,
        }
    }

    #[inline]
    pub const fn kib(self) -> usize {
        self.bytes() / 1024
    }
}

/// Point-in-time snapshot of a hugepage pool (mirrors Linux `/proc/meminfo` HugePages_*).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HugeTlbPoolStats {
    pub total: usize,
    pub free: usize,
    pub reserved: usize,
    pub surplus: usize,
    pub max_overcommit: usize,
}

impl HugeTlbPoolStats {
    /// Persistent (non-surplus) hugepage count exposed by `/proc/sys/vm/nr_hugepages`.
    #[inline]
    pub const fn persistent(&self) -> usize {
        self.total.saturating_sub(self.surplus)
    }
}

/// Physical 2 MiB backing allocator abstraction (real buddy on bare metal,
/// mock/synthetic backend in hosted unit tests).
pub trait HugePage2MBackend: Sync {
    /// Allocate one physically 2 MiB-aligned, zeroed 512-page span.
    fn alloc_2m(&self) -> Result<u64, AllocError>;
    /// Free one untouched pre-zeroed 2 MiB span previously allocated by [`Self::alloc_2m`].
    unsafe fn free_2m(&self, phys_base: u64);
    /// Free one potentially-written (dirty) 2 MiB span back to buddy (each subpage
    /// scrubbed by buddy on return). Defaults to [`Self::free_2m`] for mock backends.
    unsafe fn free_used_2m(&self, phys_base: u64) {
        self.free_2m(phys_base);
    }
    /// Scrub all 2 MiB bytes of `phys_base` to zero strictly outside any pool lock.
    unsafe fn zero_2m(&self, phys_base: u64) {
        let _ = phys_base;
    }
}

/// Free all 512 order-0 subpages of an untouched pre-zeroed 2 MiB huge-page
/// span in bounded stack chunks (strictly outside any pool or buddy lock).
pub unsafe fn free_2m_prezeroed_span(base_phys: u64) {
    let mut chunk = [PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0)); 64];
    let mut offset = 0usize;
    while offset < HUGE_PAGE_2M_PAGES {
        let count = (HUGE_PAGE_2M_PAGES - offset).min(chunk.len());
        for (i, slot) in chunk.iter_mut().take(count).enumerate() {
            *slot = PhysFrame::containing_address(PhysAddr::new(
                base_phys + ((offset + i) as u64) * 4096,
            ));
        }
        buddy_allocator::free_prezeroed_pages_batch(&chunk[..count]);
        offset += count;
    }
}

/// Free all 512 order-0 subpages of a potentially-written 2 MiB huge-page span
/// in bounded stack chunks (strictly outside any pool or buddy lock).
pub unsafe fn free_2m_used_span(base_phys: u64) {
    let mut chunk = [PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0)); 64];
    let mut offset = 0usize;
    while offset < HUGE_PAGE_2M_PAGES {
        let count = (HUGE_PAGE_2M_PAGES - offset).min(chunk.len());
        for (i, slot) in chunk.iter_mut().take(count).enumerate() {
            *slot = PhysFrame::containing_address(PhysAddr::new(
                base_phys + ((offset + i) as u64) * 4096,
            ));
        }
        buddy_allocator::free_physical_pages_batch(&chunk[..count]);
        offset += count;
    }
}

/// Zero all 2 MiB of a physical huge-page span via the direct physical map.
#[inline]
unsafe fn zero_2m_phys_span(base_phys: u64) {
    #[cfg(not(feature = "host_harness"))]
    {
        let virt = crate::phys_to_virt(PhysAddr::new(base_phys));
        core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, HugePageSize::Size2M.bytes());
    }
    #[cfg(feature = "host_harness")]
    {
        let _ = base_phys;
    }
}

/// Production 2 MiB hugepage backend wired to the multi-zone buddy allocator.
pub struct BuddyHuge2MBackend;

impl HugePage2MBackend for BuddyHuge2MBackend {
    fn alloc_2m(&self) -> Result<u64, AllocError> {
        #[cfg(not(feature = "host_harness"))]
        {
            buddy_allocator::alloc_2m_huge_frame_as_order0().map(|f| f.start_address().as_u64())
        }
        #[cfg(feature = "host_harness")]
        {
            // Under hosted tests without a published bare-metal buddy zone,
            // synthesize unique 2 MiB-aligned physical addresses so `vfs::hugetlbfs`
            // pool reservation tests work deterministically.
            use core::sync::atomic::{AtomicU64, Ordering};
            static HOST_NEXT_2M_PHYS: AtomicU64 = AtomicU64::new(0x1000_0000);
            let phys = HOST_NEXT_2M_PHYS.fetch_add(2 * 1024 * 1024, Ordering::Relaxed);
            Ok(phys)
        }
    }

    unsafe fn free_2m(&self, phys_base: u64) {
        #[cfg(not(feature = "host_harness"))]
        {
            free_2m_prezeroed_span(phys_base);
        }
        #[cfg(feature = "host_harness")]
        {
            let _ = phys_base;
        }
    }

    unsafe fn free_used_2m(&self, phys_base: u64) {
        #[cfg(not(feature = "host_harness"))]
        {
            free_2m_used_span(phys_base);
        }
        #[cfg(feature = "host_harness")]
        {
            let _ = phys_base;
        }
    }

    unsafe fn zero_2m(&self, phys_base: u64) {
        // Reconcile any sticky per-frame rmap overflow bits or residual anon
        // metadata across all 512 subpages while this 2 MiB span is exclusively
        // owned and before it is re-exposed to the HugeTLB free pool.
        crate::rmap::rmap_reconcile_frame_on_free(phys_base, 512);
        zero_2m_phys_span(phys_base);
    }
}

/// Physical 2 MiB hugepage pool backed by a [`HugePage2MBackend`].
pub struct PhysicalHugeTlbPool<B: HugePage2MBackend> {
    backend: B,
    cap: usize,
    state: Mutex<HugeTlb2MState>,
}

struct HugeTlb2MState {
    target_nr: usize,
    /// Total live 2 MiB hugepages in this pool (`free_frames + checked_out + hugetlbfs_frames`).
    total: usize,
    /// Total reserved 2 MiB hugepages (`unclaimed_reserved + hugetlbfs_frames.len()`).
    reserved: usize,
    /// Physical base addresses of reserved 2 MiB spans currently owned by live
    /// `hugetlbfs` files (verifies ownership on release and prevents double-return).
    hugetlbfs_frames: Vec<u64>,
    #[cfg(test)]
    hugetlbfs_release_probes: usize,
    /// Dynamically allocated surplus frames above the static pool (capped by `max_overcommit`).
    surplus: usize,
    /// Subset of `surplus` currently residing in `free_frames` to back unclaimed
    /// reservations (tracked independently of `hugetlbfs_frames` which may hold
    /// static pool pages).
    free_surplus: usize,
    max_overcommit: usize,
    /// Pre-allocated, pre-zeroed 2 MiB physical base addresses ready for O(1) pop.
    free_frames: Vec<u64>,
    /// Physical base addresses of 2 MiB frames currently checked out to `MAP_HUGETLB`
    /// mappings so full `munmap`/exit scrubs and returns them to `free_frames`.
    checked_out: Vec<u64>,
}

impl HugeTlb2MState {
    const fn new(default_overcommit: usize) -> Self {
        Self {
            target_nr: 0,
            total: 0,
            reserved: 0,
            hugetlbfs_frames: Vec::new(),
            #[cfg(test)]
            hugetlbfs_release_probes: 0,
            surplus: 0,
            free_surplus: 0,
            max_overcommit: default_overcommit,
            free_frames: Vec::new(),
            checked_out: Vec::new(),
        }
    }

    #[inline]
    fn unclaimed_reserved(&self) -> usize {
        self.reserved.saturating_sub(self.hugetlbfs_frames.len())
    }

    #[inline]
    fn hugetlbfs_surplus(&self) -> usize {
        self.surplus.saturating_sub(self.free_surplus)
    }

    #[inline]
    fn pinned_in_free(&self) -> usize {
        self.unclaimed_reserved().max(self.free_surplus)
    }

    #[inline]
    fn in_use(&self) -> usize {
        self.checked_out
            .len()
            .saturating_add(self.hugetlbfs_frames.len())
    }

    #[inline]
    fn persistent_in_use(&self) -> usize {
        self.in_use().saturating_sub(self.hugetlbfs_surplus())
    }

    /// Number of persistent (non-surplus) 2 MiB hugepages currently owned by the
    /// static pool (`total - surplus`). Used when deciding static-pool growth,
    /// shrinkage, retention, and readmission so active surplus allocations never
    /// cause configured static hugepages to be discarded.
    #[inline]
    fn persistent_total(&self) -> usize {
        self.total.saturating_sub(self.surplus)
    }

    #[inline]
    fn stats(&self) -> HugeTlbPoolStats {
        HugeTlbPoolStats {
            total: self.total,
            free: self.free_frames.len(),
            reserved: self.unclaimed_reserved(),
            surplus: self.surplus,
            max_overcommit: self.max_overcommit,
        }
    }
}

impl<B: HugePage2MBackend> PhysicalHugeTlbPool<B> {
    pub const fn new(backend: B, default_overcommit: usize, cap: usize) -> Self {
        Self {
            backend,
            cap,
            state: Mutex::new(HugeTlb2MState::new(default_overcommit)),
        }
    }

    #[inline]
    fn with_state<R>(&self, f: impl FnOnce(&mut HugeTlb2MState) -> R) -> R {
        #[cfg(feature = "host_harness")]
        {
            let mut guard = self.state.lock();
            f(&mut guard)
        }
        #[cfg(not(feature = "host_harness"))]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let mut guard = self.state.lock();
                f(&mut guard)
            })
        }
    }

    #[inline]
    fn try_with_state<R>(&self, f: impl FnOnce(&mut HugeTlb2MState) -> R) -> Option<R> {
        #[cfg(feature = "host_harness")]
        {
            let mut guard = self.state.try_lock()?;
            Some(f(&mut guard))
        }
        #[cfg(not(feature = "host_harness"))]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let mut guard = self.state.try_lock()?;
                Some(f(&mut guard))
            })
        }
    }

    /// Ensure `free_frames`, `checked_out`, and `hugetlbfs_frames` have enough
    /// spare capacity for the requested additions by allocating larger backing
    /// `Vec<u64>`s strictly OUTSIDE `with_state()` (with `IF == 1`) and swapping
    /// them in under the lock, dropping old buffers strictly OUTSIDE the lock.
    fn ensure_vec_headroom_outside_lock(
        &self,
        free_extra: usize,
        checked_total_extra: usize,
        hugetlbfs_extra: usize,
    ) -> bool {
        let (need_free, need_checked, need_hl) = self.with_state(|st| {
            let want_free = st.free_frames.len().saturating_add(free_extra);
            let want_checked = if checked_total_extra > 0 {
                st.free_frames
                    .len()
                    .saturating_add(st.checked_out.len())
                    .saturating_add(checked_total_extra)
            } else {
                0
            };
            let want_hl = st.hugetlbfs_frames.len().saturating_add(hugetlbfs_extra);
            (
                if want_free > st.free_frames.capacity() {
                    want_free
                        .max(st.free_frames.capacity().saturating_mul(2))
                        .max(16)
                } else {
                    0
                },
                if want_checked > st.checked_out.capacity() {
                    want_checked
                        .max(st.checked_out.capacity().saturating_mul(2))
                        .max(16)
                } else {
                    0
                },
                if want_hl > st.hugetlbfs_frames.capacity() {
                    want_hl
                        .max(st.hugetlbfs_frames.capacity().saturating_mul(2))
                        .max(16)
                } else {
                    0
                },
            )
        });

        if need_free == 0 && need_checked == 0 && need_hl == 0 {
            return true;
        }

        let alloc_buf = |cap: usize| -> Result<Option<Vec<u64>>, ()> {
            if cap == 0 {
                return Ok(None);
            }
            let mut v = Vec::new();
            v.try_reserve_exact(cap).map_err(|_| ())?;
            Ok(Some(v))
        };

        let Ok(mut new_free) = alloc_buf(need_free) else {
            return false;
        };
        let Ok(mut new_checked) = alloc_buf(need_checked) else {
            return false;
        };
        let Ok(mut new_hl) = alloc_buf(need_hl) else {
            return false;
        };

        let (old_free, old_checked, old_hl) = self.with_state(|st| {
            let mut old_f = None;
            if let Some(mut buf) = new_free.take() {
                if buf.capacity() > st.free_frames.capacity()
                    && buf.capacity() >= st.free_frames.len()
                {
                    buf.extend_from_slice(&st.free_frames);
                    old_f = Some(core::mem::replace(&mut st.free_frames, buf));
                } else {
                    old_f = Some(buf);
                }
            }
            let mut old_c = None;
            if let Some(mut buf) = new_checked.take() {
                if buf.capacity() > st.checked_out.capacity()
                    && buf.capacity() >= st.checked_out.len()
                {
                    buf.extend_from_slice(&st.checked_out);
                    old_c = Some(core::mem::replace(&mut st.checked_out, buf));
                } else {
                    old_c = Some(buf);
                }
            }
            let mut old_h = None;
            if let Some(mut buf) = new_hl.take() {
                if buf.capacity() > st.hugetlbfs_frames.capacity()
                    && buf.capacity() >= st.hugetlbfs_frames.len()
                {
                    buf.extend_from_slice(&st.hugetlbfs_frames);
                    old_h = Some(core::mem::replace(&mut st.hugetlbfs_frames, buf));
                } else {
                    old_h = Some(buf);
                }
            }
            (old_f, old_c, old_h)
        });
        drop(old_free);
        drop(old_checked);
        drop(old_hl);
        true
    }

    pub fn stats(&self) -> HugeTlbPoolStats {
        self.with_state(|st| st.stats())
    }

    pub fn set_overcommit(&self, limit: usize) -> Result<(), ()> {
        if limit > self.cap {
            return Err(());
        }
        self.with_state(|st| {
            st.max_overcommit = limit;
        });
        Ok(())
    }

    /// Adjust the static 2 MiB hugepage pool size by physically allocating or
    /// freeing 2 MiB buddy spans strictly OUTSIDE `self.state.lock()`.
    pub fn set_nr_hugepages(&self, target: usize) -> Result<usize, ()> {
        if target > self.cap {
            return Err(());
        }

        // Record desired target and decide whether we need to grow or shrink
        // based on persistent (non-surplus) pages.
        let need_grow = self.with_state(|st| {
            st.target_nr = target;
            target > st.persistent_total()
        });

        if need_grow {
            loop {
                if let Some(done) = self.with_state(|st| {
                    let cur_target = st.target_nr.min(self.cap);
                    if st.persistent_total() >= cur_target || st.persistent_total() >= self.cap {
                        Some(st.total)
                    } else {
                        None
                    }
                }) {
                    return Ok(done);
                }
                let Ok(phys) = self.backend.alloc_2m() else {
                    return Ok(self.with_state(|st| st.total));
                };
                // Pre-grow `free_frames` and `checked_out` strictly OUTSIDE `with_state()`
                // so neither heap allocation nor deallocation runs with `IF == 0`.
                // Retry on concurrent capacity races; stop on genuine heap OOM.
                enum GrowStep {
                    RetryHeadroom,
                    NextPage,
                    Done(usize),
                    ExcessDone(usize),
                }
                let step = loop {
                    let grew = self.ensure_vec_headroom_outside_lock(1, 1, 0);
                    let outcome = self.with_state(|st| {
                        let cur_target = st.target_nr.min(self.cap);
                        let need_checked_cap = st
                            .free_frames
                            .len()
                            .saturating_add(st.checked_out.len())
                            .saturating_add(1);
                        let checked_ok = st.checked_out.capacity() >= need_checked_cap;
                        if st.persistent_total() < cur_target && st.persistent_total() < self.cap {
                            if !checked_ok || st.free_frames.len() >= st.free_frames.capacity() {
                                return if grew {
                                    GrowStep::RetryHeadroom
                                } else {
                                    GrowStep::ExcessDone(st.total)
                                };
                            }
                            st.free_frames.push(phys);
                            st.total += 1;
                            if st.persistent_total() >= cur_target
                                || st.persistent_total() >= self.cap
                            {
                                GrowStep::Done(st.total)
                            } else {
                                GrowStep::NextPage
                            }
                        } else {
                            GrowStep::ExcessDone(st.total)
                        }
                    });
                    if matches!(outcome, GrowStep::RetryHeadroom) {
                        continue;
                    }
                    break outcome;
                };
                match step {
                    GrowStep::RetryHeadroom => unreachable!(),
                    GrowStep::NextPage => {}
                    GrowStep::Done(total) => return Ok(total),
                    GrowStep::ExcessDone(total) => {
                        unsafe {
                            self.backend.free_2m(phys);
                        }
                        return Ok(total);
                    }
                }
            }
        } else {
            loop {
                let mut to_free = [0u64; 32];
                let mut free_count = 0usize;
                let final_total = self.with_state(|st| {
                    let persistent = st.persistent_total();
                    let persistent_in_use = st.persistent_in_use();
                    let effective_target = st.target_nr.max(persistent_in_use);
                    let pinned = st.pinned_in_free();
                    if persistent <= effective_target {
                        Some(st.total)
                    } else {
                        let removable = (persistent - effective_target)
                            .min(st.free_frames.len().saturating_sub(pinned))
                            .min(to_free.len());
                        if removable == 0 {
                            Some(st.total)
                        } else {
                            for slot in to_free.iter_mut().take(removable) {
                                if let Some(phys) = st.free_frames.pop() {
                                    *slot = phys;
                                    st.total -= 1;
                                    free_count += 1;
                                }
                            }
                            None
                        }
                    }
                });
                for &phys in to_free.iter().take(free_count) {
                    unsafe {
                        self.backend.free_2m(phys);
                    }
                }
                if let Some(total) = final_total {
                    return Ok(total);
                }
            }
        }
    }

    /// Reserve `count` 2 MiB hugepages (drawing from existing free pool first,
    /// then physically allocating surplus frames up to `max_overcommit`).
    pub fn reserve(&self, count: usize) -> Result<(), ()> {
        if count == 0 {
            return Ok(());
        }

        // Fast path: static pool already has enough unreserved free frames.
        let needed_surplus = match self.with_state(|st| {
            let avail_pool = st.free_frames.len().saturating_sub(st.unclaimed_reserved());
            let avail_overcommit = st.max_overcommit.saturating_sub(st.surplus);
            if count > avail_pool.saturating_add(avail_overcommit) {
                return Err(());
            }
            if count <= avail_pool {
                st.reserved += count;
                return Ok(0usize);
            }
            Ok(count - avail_pool)
        }) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(()) => return Err(()),
        };

        // Allocate `needed_surplus` real 2 MiB frames strictly OUTSIDE `self.state.lock()`.
        let mut acquired: Vec<u64> = Vec::new();
        if acquired.try_reserve_exact(needed_surplus).is_err() {
            return Err(());
        }
        for _ in 0..needed_surplus {
            match self.backend.alloc_2m() {
                Ok(phys) => acquired.push(phys),
                Err(_) => {
                    for phys in acquired {
                        unsafe {
                            self.backend.free_2m(phys);
                        }
                    }
                    return Err(());
                }
            }
        }

        // Pre-grow `free_frames` strictly OUTSIDE `with_state()` before committing,
        // retrying on concurrent capacity races until committed or genuine heap OOM.
        let mut excess: Vec<u64> = Vec::new();
        let res = loop {
            let grew = self.ensure_vec_headroom_outside_lock(acquired.len(), 0, 0);
            let outcome = self.with_state(|st| {
                let avail_pool = st.free_frames.len().saturating_sub(st.unclaimed_reserved());
                let avail_overcommit = st.max_overcommit.saturating_sub(st.surplus);
                let from_pool = count.min(avail_pool);
                let from_surplus = count - from_pool;
                if from_surplus > avail_overcommit || from_surplus > acquired.len() {
                    excess = core::mem::take(&mut acquired);
                    Some(Err(()))
                } else if st.free_frames.len().saturating_add(from_surplus)
                    > st.free_frames.capacity()
                {
                    if grew {
                        None
                    } else {
                        excess = core::mem::take(&mut acquired);
                        Some(Err(()))
                    }
                } else {
                    for phys in acquired.drain(..from_surplus) {
                        st.free_frames.push(phys);
                    }
                    excess = core::mem::take(&mut acquired);
                    st.surplus += from_surplus;
                    st.free_surplus += from_surplus;
                    st.total += from_surplus;
                    st.reserved += count;
                    Some(Ok(()))
                }
            });
            if let Some(done) = outcome {
                break done;
            }
        };

        for phys in excess {
            unsafe {
                self.backend.free_2m(phys);
            }
        }
        res
    }

    /// Release `count` previously reserved (unclaimed) 2 MiB hugepages and physically
    /// free both surplus frames and any newly unpinned static frames sitting above
    /// `target_nr` back to buddy strictly OUTSIDE `self.state.lock()`.
    pub fn release(&self, mut remaining: usize) {
        while remaining > 0 {
            let mut to_free = [0u64; 32];
            let mut free_count = 0usize;
            let released = self.with_state(|st| {
                let unclaimed = st.unclaimed_reserved();
                let rem = remaining.min(unclaimed);
                if rem == 0 {
                    return 0;
                }
                // Atomically release surplus reservations together with popping
                // their backing frames so concurrent `pop_pooled()` can never
                // steal surplus frames between lock acquisitions.
                let surplus_batch = rem
                    .min(st.free_surplus)
                    .min(st.free_frames.len())
                    .min(to_free.len());
                for slot in to_free.iter_mut().take(surplus_batch) {
                    if let Some(phys) = st.free_frames.pop() {
                        *slot = phys;
                        st.surplus -= 1;
                        st.free_surplus -= 1;
                        st.total = st.total.saturating_sub(1);
                        free_count += 1;
                    }
                }
                let released_now = if st.free_surplus > 0 && free_count < rem {
                    st.reserved -= free_count;
                    free_count
                } else {
                    st.reserved -= rem;
                    rem
                };

                // Also trim newly unpinned static frames sitting above `target_nr`
                // atomically in this lock hold so a deferred shrink completes
                // immediately on reservation release without waiting for another resize.
                let persistent = st.persistent_total();
                let persistent_in_use = st.persistent_in_use();
                let effective_target = st.target_nr.max(persistent_in_use);
                let pinned = st.pinned_in_free();
                let excess_static = persistent
                    .saturating_sub(effective_target)
                    .min(st.free_frames.len().saturating_sub(pinned))
                    .min(to_free.len().saturating_sub(free_count));
                for slot in to_free.iter_mut().skip(free_count).take(excess_static) {
                    if let Some(phys) = st.free_frames.pop() {
                        *slot = phys;
                        st.total = st.total.saturating_sub(1);
                        free_count += 1;
                    }
                }
                released_now
            });
            for &phys in to_free.iter().take(free_count) {
                unsafe {
                    self.backend.free_2m(phys);
                }
            }
            if released == 0 {
                break;
            }
            remaining -= released;
        }
        // Drain any remaining newly unpinned static frames above `target_nr` in
        // bounded batches outside `self.state.lock()`.
        loop {
            let mut to_free = [0u64; 32];
            let mut free_count = 0usize;
            self.with_state(|st| {
                let persistent = st.persistent_total();
                let persistent_in_use = st.persistent_in_use();
                let effective_target = st.target_nr.max(persistent_in_use);
                let pinned = st.pinned_in_free();
                let excess_static = persistent
                    .saturating_sub(effective_target)
                    .min(st.free_frames.len().saturating_sub(pinned))
                    .min(to_free.len());
                for slot in to_free.iter_mut().take(excess_static) {
                    if let Some(phys) = st.free_frames.pop() {
                        *slot = phys;
                        st.total = st.total.saturating_sub(1);
                        free_count += 1;
                    }
                }
            });
            if free_count == 0 {
                break;
            }
            for &phys in to_free.iter().take(free_count) {
                unsafe {
                    self.backend.free_2m(phys);
                }
            }
        }
    }

    /// Reserve AND physically acquire one pre-zeroed 2 MiB frame for `hugetlbfs`
    /// file storage (using static pool first, then surplus overcommit up to
    /// `max_overcommit`). One `hugetlbfs` huge page therefore consumes exactly
    /// one physical 2 MiB allocation.
    pub fn acquire_hugetlbfs_frame(&self) -> Result<u64, ()> {
        // Fast path: take an unreserved pre-allocated frame straight from static pool,
        // retrying outside-lock headroom growth on concurrent capacity races.
        enum FastStep {
            RetryHeadroom,
            NeedSurplus,
            Done(Result<u64, ()>),
        }
        loop {
            let grew = self.ensure_vec_headroom_outside_lock(0, 0, 1);
            match self.with_state(|st| {
                let avail_pool = st.free_frames.len().saturating_sub(st.unclaimed_reserved());
                if avail_pool > 0 {
                    if st.hugetlbfs_frames.len() >= st.hugetlbfs_frames.capacity() {
                        return if grew {
                            FastStep::RetryHeadroom
                        } else {
                            FastStep::Done(Err(()))
                        };
                    }
                    let Some(phys) = st.free_frames.pop() else {
                        return FastStep::NeedSurplus;
                    };
                    st.hugetlbfs_frames.push(phys);
                    st.reserved += 1;
                    return FastStep::Done(Ok(phys));
                }
                if st.surplus >= st.max_overcommit {
                    return FastStep::Done(Err(()));
                }
                FastStep::NeedSurplus
            }) {
                FastStep::RetryHeadroom => continue,
                FastStep::Done(res) => return res,
                FastStep::NeedSurplus => break,
            }
        }

        // Slow path: allocate 1 physical surplus 2 MiB frame strictly OUTSIDE lock.
        let phys = self.backend.alloc_2m().map_err(|_| ())?;
        let mut excess = None;
        let res = loop {
            let grew = self.ensure_vec_headroom_outside_lock(0, 0, 1);
            let outcome = self.with_state(|st| {
                let avail_pool = st.free_frames.len().saturating_sub(st.unclaimed_reserved());
                let hl_ok = st.hugetlbfs_frames.len() < st.hugetlbfs_frames.capacity();
                if (avail_pool > 0 || st.surplus < st.max_overcommit) && !hl_ok {
                    if grew {
                        return None;
                    }
                    excess = Some(phys);
                    return Some(Err(()));
                }
                if avail_pool > 0 && hl_ok {
                    if let Some(pooled) = st.free_frames.pop() {
                        st.hugetlbfs_frames.push(pooled);
                        st.reserved += 1;
                        excess = Some(phys);
                        return Some(Ok(pooled));
                    }
                }
                if st.surplus < st.max_overcommit && hl_ok {
                    st.hugetlbfs_frames.push(phys);
                    st.surplus += 1;
                    st.total += 1;
                    st.reserved += 1;
                    Some(Ok(phys))
                } else {
                    excess = Some(phys);
                    Some(Err(()))
                }
            });
            if let Some(done) = outcome {
                break done;
            }
        };
        if let Some(p) = excess {
            unsafe {
                self.backend.free_2m(p);
            }
        }
        res
    }

    /// Release one 2 MiB physical frame previously acquired by `hugetlbfs`:
    /// verifies live ownership in `hugetlbfs_frames`, then frees surplus frames
    /// back to buddy outside the lock or scrubs and returns static pool frames
    /// back into `free_frames` when `persistent_total <= target_nr`.
    ///
    /// # Safety
    ///
    /// Caller must transfer exclusive ownership of `phys_base`, which MUST have
    /// been returned by [`Self::acquire_hugetlbfs_frame`] and must never be
    /// accessed or released again after this call.
    pub unsafe fn release_hugetlbfs_frame(&self, phys_base: u64) {
        enum Action {
            NotOwned,
            FreeUsed,
            ScrubAndReturn,
        }
        let action = self.with_state(|st| {
            let frames = st.hugetlbfs_frames.iter();
            #[cfg(test)]
            let frames = frames.inspect(|_| {
                st.hugetlbfs_release_probes = st.hugetlbfs_release_probes.checked_add(1).unwrap();
            });
            // Truncation and inode drop pop pages in reverse acquisition order.
            // For interleaved files, search only the prefix after a tail miss.
            let mut candidates = frames.copied();
            if candidates.next_back() == Some(phys_base) {
                st.hugetlbfs_frames.pop();
            } else if let Some(pos) = candidates.position(|p| p == phys_base) {
                st.hugetlbfs_frames.swap_remove(pos);
            } else {
                return Action::NotOwned;
            }
            st.reserved = st.reserved.saturating_sub(1);
            if st.hugetlbfs_surplus() > 0 {
                st.surplus -= 1;
                st.total = st.total.saturating_sub(1);
                Action::FreeUsed
            } else if st.persistent_total() <= st.target_nr && st.persistent_total() <= self.cap {
                st.total = st.total.saturating_sub(1);
                Action::ScrubAndReturn
            } else {
                st.total = st.total.saturating_sub(1);
                Action::FreeUsed
            }
        });

        match action {
            Action::NotOwned => {}
            Action::FreeUsed => {
                self.backend.free_used_2m(phys_base);
            }
            Action::ScrubAndReturn => {
                self.backend.zero_2m(phys_base);
                let kept = loop {
                    let grew = self.ensure_vec_headroom_outside_lock(1, 1, 0);
                    let outcome = self.with_state(|st| {
                        let need_checked_cap = st
                            .free_frames
                            .len()
                            .saturating_add(st.checked_out.len())
                            .saturating_add(1);
                        let checked_ok = st.checked_out.capacity() >= need_checked_cap;
                        if st.persistent_total() < st.target_nr && st.persistent_total() < self.cap
                        {
                            if !checked_ok || st.free_frames.len() >= st.free_frames.capacity() {
                                return if grew { None } else { Some(false) };
                            }
                            st.free_frames.push(phys_base);
                            st.total += 1;
                            Some(true)
                        } else {
                            Some(false)
                        }
                    });
                    if let Some(done) = outcome {
                        break done;
                    }
                };
                if !kept {
                    self.backend.free_2m(phys_base);
                }
            }
        }
    }

    /// Pop one unreserved pre-allocated, pre-zeroed 2 MiB frame from the pool
    /// in O(1) for a `MAP_HUGETLB` mapping, recording it in `checked_out` so
    /// `HugePages_Total` stays constant and full `munmap`/exit returns it scrubbed.
    pub fn pop_pooled(&self) -> Option<u64> {
        loop {
            let grew = self.ensure_vec_headroom_outside_lock(0, 1, 0);
            let outcome = self.with_state(|st| {
                let pinned = st.pinned_in_free();
                if st.free_frames.len() > pinned {
                    if st.checked_out.len() >= st.checked_out.capacity() {
                        return if grew { None } else { Some(None) };
                    }
                    let phys = st.free_frames.pop();
                    if let Some(phys) = phys {
                        st.checked_out.push(phys);
                    }
                    Some(phys)
                } else {
                    Some(None)
                }
            });
            if let Some(done) = outcome {
                return done;
            }
        }
    }

    /// Nonblocking variant of [`Self::pop_pooled`] safe inside `#PF`.
    ///
    /// Preserves pool-lock contention as `Err(AllocError::Busy)` so `#PF` retries
    /// rather than falling through to a potentially fragmented buddy allocator.
    pub fn try_pop_pooled_nonblocking(&self) -> Result<Option<u64>, AllocError> {
        self.try_with_state(|st| {
            let pinned = st.pinned_in_free();
            if st.free_frames.len() > pinned && st.checked_out.len() < st.checked_out.capacity() {
                let phys = st.free_frames.pop()?;
                st.checked_out.push(phys);
                Some(phys)
            } else {
                None
            }
        })
        .ok_or(AllocError::Busy)
    }

    /// Fast check whether `phys_base` is currently tracked as a checked-out 2 MiB
    /// pool span (or whether the pool is below its `target_nr` and wants returns).
    pub fn should_attempt_return(&self, phys_base: u64) -> bool {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return false;
        }
        self.with_state(|st| {
            st.checked_out.contains(&phys_base)
                || (st.persistent_total() < st.target_nr && st.persistent_total() < self.cap)
        })
    }

    /// Notify the pool that a checked-out 2 MiB huge page was split into 512
    /// independent 4 KiB PTEs (e.g., partial `munmap` / `mprotect` / CoW split),
    /// so its subpages will now be freed piecemeal to buddy instead of returned whole.
    pub fn notify_split(&self, phys_base: u64) -> bool {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return false;
        }
        self.with_state(|st| {
            if let Some(pos) = st.checked_out.iter().position(|&p| p == phys_base) {
                st.checked_out.swap_remove(pos);
                st.total = st.total.saturating_sub(1);
                true
            } else {
                false
            }
        })
    }

    /// Nonblocking counterpart to [`Self::notify_split`] safe inside `#PF`:
    /// returns `Err(AllocError::Busy)` when the pool mutex is contended so the
    /// caller can abort the split with the 2 MiB PDE intact and retry cleanly.
    pub fn try_notify_split_nonblocking(&self, phys_base: u64) -> Result<bool, AllocError> {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return Ok(false);
        }
        self.try_with_state(|st| {
            if let Some(pos) = st.checked_out.iter().position(|&p| p == phys_base) {
                st.checked_out.swap_remove(pos);
                st.total = st.total.saturating_sub(1);
                true
            } else {
                false
            }
        })
        .ok_or(AllocError::Busy)
    }

    /// Return an untouched pre-zeroed 2 MiB frame back into the static pool
    /// (e.g. rollback on mapping failure). Returns `true` if absorbed by the
    /// pool, or `false` if the caller must free it back to buddy.
    ///
    /// # Safety
    ///
    /// Caller must hold exclusive ownership of `phys_base`, which MUST be a
    /// valid 2 MiB-aligned, completely zeroed 512-page buddy span with zero
    /// remaining mappings or references.
    pub unsafe fn try_return_prezeroed(&self, phys_base: u64) -> bool {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return false;
        }
        loop {
            let grew = self.ensure_vec_headroom_outside_lock(1, 1, 0);
            let outcome = self.with_state(|st| {
                if let Some(pos) = st.checked_out.iter().position(|&p| p == phys_base) {
                    if st.persistent_total() <= st.target_nr && st.persistent_total() <= self.cap {
                        if st.free_frames.len() >= st.free_frames.capacity() {
                            if grew {
                                return None;
                            }
                            st.checked_out.swap_remove(pos);
                            st.total = st.total.saturating_sub(1);
                            return Some(false);
                        }
                        st.checked_out.swap_remove(pos);
                        st.free_frames.push(phys_base);
                        return Some(true);
                    }
                    st.checked_out.swap_remove(pos);
                    st.total = st.total.saturating_sub(1);
                    return Some(false);
                }
                let need_checked_cap = st
                    .free_frames
                    .len()
                    .saturating_add(st.checked_out.len())
                    .saturating_add(1);
                let checked_ok = st.checked_out.capacity() >= need_checked_cap;
                if st.persistent_total() < st.target_nr && st.persistent_total() < self.cap {
                    if !checked_ok || st.free_frames.len() >= st.free_frames.capacity() {
                        return if grew { None } else { Some(false) };
                    }
                    st.free_frames.push(phys_base);
                    st.total += 1;
                    Some(true)
                } else {
                    Some(false)
                }
            });
            if let Some(done) = outcome {
                return done;
            }
        }
    }

    /// Nonblocking, zero-allocation counterpart to [`Self::try_return_prezeroed`]
    /// safe inside `#PF`: returns `Err(AllocError::Busy)` on lock contention,
    /// `Ok(true)` if returned to `free_frames`, or `Ok(false)` if untracked/excess
    /// (caller frees to buddy).
    ///
    /// # Safety
    ///
    /// Same exclusive-ownership and zeroed preconditions as [`Self::try_return_prezeroed`].
    pub unsafe fn try_return_prezeroed_nonblocking(
        &self,
        phys_base: u64,
    ) -> Result<bool, AllocError> {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return Ok(false);
        }
        self.try_with_state(|st| {
            if let Some(pos) = st.checked_out.iter().position(|&p| p == phys_base) {
                st.checked_out.swap_remove(pos);
                if st.persistent_total() <= st.target_nr
                    && st.persistent_total() <= self.cap
                    && st.free_frames.len() < st.free_frames.capacity()
                {
                    st.free_frames.push(phys_base);
                    return true;
                }
                st.total = st.total.saturating_sub(1);
                return false;
            }
            if st.persistent_total() < st.target_nr
                && st.persistent_total() < self.cap
                && st.free_frames.len() < st.free_frames.capacity()
                && st.checked_out.len() < st.checked_out.capacity()
            {
                st.free_frames.push(phys_base);
                st.total += 1;
                true
            } else {
                false
            }
        })
        .ok_or(AllocError::Busy)
    }

    /// Return a mapped/written 2 MiB frame back into the static pool after its
    /// final mapping has been unmapped and TLB-flushed: scrubs all 2 MiB strictly
    /// OUTSIDE `self.state.lock()` before placing it back into `free_frames`.
    /// Returns `true` if absorbed by the pool (caller must NOT free to buddy),
    /// or `false` if the caller must free its 512 subpages to buddy.
    ///
    /// # Safety
    ///
    /// Caller must transfer exclusive ownership of `phys_base` strictly after
    /// all page-table mappings and cross-CPU TLB entries for it have been flushed.
    pub unsafe fn try_return_used(&self, phys_base: u64) -> bool {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return false;
        }
        let want_scrub_and_keep = self.with_state(|st| {
            if let Some(pos) = st.checked_out.iter().position(|&p| p == phys_base) {
                st.checked_out.swap_remove(pos);
                let keep =
                    st.persistent_total() <= st.target_nr && st.persistent_total() <= self.cap;
                st.total = st.total.saturating_sub(1);
                keep
            } else {
                st.persistent_total() < st.target_nr && st.persistent_total() < self.cap
            }
        });
        if !want_scrub_and_keep {
            return false;
        }
        // Scrub all 2 MiB strictly outside `self.state.lock()`.
        self.backend.zero_2m(phys_base);
        loop {
            let grew = self.ensure_vec_headroom_outside_lock(1, 1, 0);
            let outcome = self.with_state(|st| {
                let need_checked_cap = st
                    .free_frames
                    .len()
                    .saturating_add(st.checked_out.len())
                    .saturating_add(1);
                let checked_ok = st.checked_out.capacity() >= need_checked_cap;
                if st.persistent_total() < st.target_nr && st.persistent_total() < self.cap {
                    if !checked_ok || st.free_frames.len() >= st.free_frames.capacity() {
                        return if grew { None } else { Some(false) };
                    }
                    st.free_frames.push(phys_base);
                    st.total += 1;
                    Some(true)
                } else {
                    Some(false)
                }
            });
            if let Some(done) = outcome {
                return done;
            }
        }
    }
}

/// Counter-backed pool for 1 GiB hugepages (above buddy `MAX_ORDER`).
#[derive(Debug, Default)]
struct HugeTlb1GPool {
    total: usize,
    free: usize,
    reserved: usize,
    surplus: usize,
    max_overcommit: usize,
}

impl HugeTlb1GPool {
    const fn new(default_overcommit: usize) -> Self {
        Self {
            total: 0,
            free: 0,
            reserved: 0,
            surplus: 0,
            max_overcommit: default_overcommit,
        }
    }

    fn stats(&self) -> HugeTlbPoolStats {
        HugeTlbPoolStats {
            total: self.total,
            free: self.free,
            reserved: self.reserved,
            surplus: self.surplus,
            max_overcommit: self.max_overcommit,
        }
    }

    fn set_nr_hugepages(&mut self, target: usize, cap: usize) -> Result<usize, ()> {
        if target > cap {
            return Err(());
        }
        let in_use = self.total.saturating_sub(self.free);
        let effective_target = target.max(in_use);
        if effective_target >= self.total {
            let add = effective_target - self.total;
            self.total += add;
            self.free += add;
        } else {
            let remove = self.total - effective_target;
            let removable = remove.min(self.free.saturating_sub(self.reserved));
            self.total -= removable;
            self.free -= removable;
        }
        Ok(self.total)
    }

    fn set_overcommit(&mut self, limit: usize, cap: usize) -> Result<(), ()> {
        if limit > cap {
            return Err(());
        }
        self.max_overcommit = limit;
        Ok(())
    }

    fn reserve(&mut self, count: usize) -> Result<(), ()> {
        if count == 0 {
            return Ok(());
        }
        let avail_pool = self.free.saturating_sub(self.reserved);
        let avail_overcommit = self.max_overcommit.saturating_sub(self.surplus);
        if count > avail_pool.saturating_add(avail_overcommit) {
            return Err(());
        }
        let from_pool = count.min(avail_pool);
        let from_surplus = count - from_pool;
        self.reserved += from_pool;
        self.surplus += from_surplus;
        self.total += from_surplus;
        self.free += from_surplus;
        self.reserved += from_surplus;
        Ok(())
    }

    fn release(&mut self, count: usize) {
        let rem = count.min(self.reserved);
        self.reserved -= rem;
        let shrink_surplus = rem.min(self.surplus);
        if shrink_surplus > 0 {
            self.surplus -= shrink_surplus;
            self.total = self.total.saturating_sub(shrink_surplus);
            self.free = self.free.saturating_sub(shrink_surplus);
        }
    }
}

const MAX_HUGEPAGES_2M: usize = 4096;
const MAX_HUGEPAGES_1G: usize = 64;

static POOL_2M: PhysicalHugeTlbPool<BuddyHuge2MBackend> =
    PhysicalHugeTlbPool::new(BuddyHuge2MBackend, 64, MAX_HUGEPAGES_2M);
static POOL_1G: Mutex<HugeTlb1GPool> = Mutex::new(HugeTlb1GPool::new(4));

pub fn pool_stats(size: HugePageSize) -> HugeTlbPoolStats {
    match size {
        HugePageSize::Size2M => POOL_2M.stats(),
        HugePageSize::Size1G => POOL_1G.lock().stats(),
    }
}

pub fn set_nr_hugepages(size: HugePageSize, count: usize) -> Result<usize, ()> {
    match size {
        HugePageSize::Size2M => POOL_2M.set_nr_hugepages(count),
        HugePageSize::Size1G => POOL_1G.lock().set_nr_hugepages(count, MAX_HUGEPAGES_1G),
    }
}

pub fn set_overcommit_hugepages(size: HugePageSize, count: usize) -> Result<(), ()> {
    match size {
        HugePageSize::Size2M => POOL_2M.set_overcommit(count),
        HugePageSize::Size1G => POOL_1G.lock().set_overcommit(count, MAX_HUGEPAGES_1G),
    }
}

pub fn reserve_hugepages(size: HugePageSize, count: usize) -> Result<(), ()> {
    match size {
        HugePageSize::Size2M => POOL_2M.reserve(count),
        HugePageSize::Size1G => POOL_1G.lock().reserve(count),
    }
}

pub fn release_hugepages(size: HugePageSize, count: usize) {
    match size {
        HugePageSize::Size2M => POOL_2M.release(count),
        HugePageSize::Size1G => POOL_1G.lock().release(count),
    }
}

/// Allocate one physically 2 MiB-aligned, zeroed 512-page frame for `MAP_HUGETLB`:
/// pops a pre-allocated frame from `POOL_2M` in O(1) when available, and fails
/// closed with `AllocError::Exhausted` (`ENOMEM`) when the static hugepage
/// pool has no free frames (matching Linux `MAP_HUGETLB` when `nr_hugepages == 0`).
pub fn alloc_2m_hugepage() -> Result<PhysFrame<Size4KiB>, AllocError> {
    POOL_2M
        .pop_pooled()
        .map(|phys| PhysFrame::containing_address(PhysAddr::new(phys)))
        .ok_or(AllocError::Exhausted)
}

/// Nonblocking variant of [`alloc_2m_hugepage`] safe inside `#PF`.
///
/// Propagates `Err(AllocError::Busy)` when `POOL_2M` is transiently contended so
/// `#PF` retries, and `Err(AllocError::Exhausted)` when the static hugepage
/// pool is empty.
pub fn try_alloc_2m_hugepage_nonblocking() -> Result<PhysFrame<Size4KiB>, AllocError> {
    POOL_2M
        .try_pop_pooled_nonblocking()?
        .map(|phys| PhysFrame::containing_address(PhysAddr::new(phys)))
        .ok_or(AllocError::Exhausted)
}

/// Return `true` if `phys_base` is a checked-out 2 MiB pool span or if `POOL_2M`
/// is below `nr_hugepages` and can absorb a returned 2 MiB frame.
pub fn should_return_2m_hugepage(phys_base: u64) -> bool {
    POOL_2M.should_attempt_return(phys_base)
}

/// Notify `POOL_2M` that a checked-out 2 MiB huge page was split into 512
/// 4 KiB PTEs so its subpages will now be freed piecemeal to buddy.
pub fn notify_2m_hugepage_split(phys_base: u64) -> bool {
    POOL_2M.notify_split(phys_base)
}

/// Nonblocking counterpart to [`notify_2m_hugepage_split`] safe inside `#PF`.
pub fn try_notify_2m_hugepage_split_nonblocking(phys_base: u64) -> Result<bool, AllocError> {
    POOL_2M.try_notify_split_nonblocking(phys_base)
}

/// Return an untouched pre-zeroed 2 MiB frame back to `POOL_2M` if tracked or
/// below `nr_hugepages`; otherwise return `false`.
///
/// # Safety
///
/// Caller must transfer exclusive ownership of an untouched, completely zeroed
/// 2 MiB-aligned 512-page buddy span.
pub unsafe fn try_return_prezeroed_2m_hugepage(frame: PhysFrame<Size4KiB>) -> bool {
    POOL_2M.try_return_prezeroed(frame.start_address().as_u64())
}

/// Nonblocking, zero-allocation variant of [`try_return_prezeroed_2m_hugepage`]
/// safe inside `#PF`.
///
/// # Safety
///
/// Same exclusive-ownership and zeroed preconditions as [`try_return_prezeroed_2m_hugepage`].
pub unsafe fn try_return_prezeroed_2m_hugepage_nonblocking(
    frame: PhysFrame<Size4KiB>,
) -> Result<bool, AllocError> {
    POOL_2M.try_return_prezeroed_nonblocking(frame.start_address().as_u64())
}

/// Scrub and return a mapped/used 2 MiB frame back to `POOL_2M` after its final
/// mapping has been unmapped and TLB-flushed. Returns `true` if absorbed by
/// `POOL_2M` (caller must NOT free to buddy), or `false` if caller must free.
///
/// # Safety
///
/// Caller must transfer exclusive ownership of `frame` strictly after all page-table
/// mappings and cross-CPU TLB entries for its 512 subpages have been flushed.
pub unsafe fn try_return_used_2m_hugepage(frame: PhysFrame<Size4KiB>) -> bool {
    POOL_2M.try_return_used(frame.start_address().as_u64())
}

/// Owned 2 MiB physical huge-page backing used directly as `hugetlbfs` file
/// storage (zero duplicate heap copy on bare metal; RAII returns/frees the span
/// on truncate, unlink, or drop).
pub struct HugePage2MBacking {
    phys_base: u64,
    #[cfg(feature = "host_harness")]
    host_buf: Vec<u8>,
}

impl HugePage2MBacking {
    /// Reserve and acquire one pre-zeroed 2 MiB physical span from `POOL_2M`.
    pub fn try_alloc() -> Result<Self, ()> {
        let phys_base = POOL_2M.acquire_hugetlbfs_frame()?;
        Ok(Self {
            phys_base,
            #[cfg(feature = "host_harness")]
            host_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn phys_base(&self) -> u64 {
        self.phys_base
    }

    /// Read bytes from `[offset..offset + dst.len()]` inside this 2 MiB page.
    /// Validates the full range with overflow-safe arithmetic in all builds.
    pub fn read_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ()> {
        const SPAN: usize = HugePageSize::Size2M.bytes();
        let len = dst.len();
        let end = offset.checked_add(len).ok_or(())?;
        if end > SPAN {
            return Err(());
        }
        if len == 0 {
            return Ok(());
        }
        #[cfg(not(feature = "host_harness"))]
        {
            let virt = crate::phys_to_virt(PhysAddr::new(self.phys_base + offset as u64));
            // SAFETY: `self.phys_base` is an exclusively owned 2 MiB physical span
            // accessible through the direct physical map, and `offset + len <= 2 MiB`
            // was validated above in all builds.
            let src = unsafe { core::slice::from_raw_parts(virt.as_ptr::<u8>(), len) };
            dst.copy_from_slice(src);
            Ok(())
        }
        #[cfg(feature = "host_harness")]
        {
            let avail = self.host_buf.len().saturating_sub(offset).min(len);
            if avail > 0 {
                dst[..avail].copy_from_slice(&self.host_buf[offset..offset + avail]);
            }
            if avail < len {
                dst[avail..].fill(0);
            }
            Ok(())
        }
    }

    /// Write `src` into `[offset..offset + src.len()]` inside this 2 MiB page.
    /// Validates the full range with overflow-safe arithmetic in all builds.
    pub fn write_at(&mut self, offset: usize, src: &[u8]) -> Result<(), ()> {
        const SPAN: usize = HugePageSize::Size2M.bytes();
        let len = src.len();
        let end = offset.checked_add(len).ok_or(())?;
        if end > SPAN {
            return Err(());
        }
        if len == 0 {
            return Ok(());
        }
        #[cfg(not(feature = "host_harness"))]
        {
            let virt = crate::phys_to_virt(PhysAddr::new(self.phys_base + offset as u64));
            // SAFETY: `self.phys_base` is an exclusively owned 2 MiB physical span
            // accessible through the direct physical map, and `offset + len <= 2 MiB`
            // was validated above in all builds.
            let dst = unsafe { core::slice::from_raw_parts_mut(virt.as_mut_ptr::<u8>(), len) };
            dst.copy_from_slice(src);
            Ok(())
        }
        #[cfg(feature = "host_harness")]
        {
            if end > self.host_buf.len() {
                self.host_buf
                    .try_reserve(end - self.host_buf.len())
                    .map_err(|_| ())?;
                self.host_buf.resize(end, 0);
            }
            self.host_buf[offset..end].copy_from_slice(src);
            Ok(())
        }
    }

    /// Zero `[start..end]` clamped safely to the 2 MiB span in all builds.
    pub fn zero_range(&mut self, start: usize, end: usize) {
        const SPAN: usize = HugePageSize::Size2M.bytes();
        let start = start.min(SPAN);
        let end = end.min(SPAN);
        if start >= end {
            return;
        }
        #[cfg(not(feature = "host_harness"))]
        {
            let virt = crate::phys_to_virt(PhysAddr::new(self.phys_base + start as u64));
            // SAFETY: exclusively owned 2 MiB physical span; `start < end <= 2 MiB`.
            unsafe {
                core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, end - start);
            }
        }
        #[cfg(feature = "host_harness")]
        {
            let clear_end = end.min(self.host_buf.len());
            if start < clear_end {
                self.host_buf[start..clear_end].fill(0);
            }
        }
    }
}

impl Drop for HugePage2MBacking {
    fn drop(&mut self) {
        // SAFETY: `HugePage2MBacking` holds sole ownership of `self.phys_base`
        // obtained from `POOL_2M.acquire_hugetlbfs_frame()` and is dropped once.
        unsafe {
            POOL_2M.release_hugetlbfs_frame(self.phys_base);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    struct MockHuge2MBackend {
        next_phys: AtomicU64,
        live_frames: AtomicUsize,
        max_frames: AtomicUsize,
        zero_calls: AtomicUsize,
    }

    impl MockHuge2MBackend {
        fn new(max_frames: usize) -> Self {
            Self {
                next_phys: AtomicU64::new(0x0040_0000),
                live_frames: AtomicUsize::new(0),
                max_frames: AtomicUsize::new(max_frames),
                zero_calls: AtomicUsize::new(0),
            }
        }
    }

    impl HugePage2MBackend for MockHuge2MBackend {
        fn alloc_2m(&self) -> Result<u64, AllocError> {
            let max = self.max_frames.load(Ordering::Acquire);
            let mut cur = self.live_frames.load(Ordering::Acquire);
            loop {
                if cur >= max {
                    return Err(AllocError::Exhausted);
                }
                match self.live_frames.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(obs) => cur = obs,
                }
            }
            let phys = self.next_phys.fetch_add(2 * 1024 * 1024, Ordering::Relaxed);
            Ok(phys)
        }

        unsafe fn free_2m(&self, _phys_base: u64) {
            let prev = self.live_frames.fetch_sub(1, Ordering::AcqRel);
            assert!(prev > 0, "mock hugepage backend underflow");
        }

        unsafe fn zero_2m(&self, _phys_base: u64) {
            self.zero_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn hugetlb_2m_and_1g_pool_reserve_overcommit_and_release() {
        let mut p = HugeTlb1GPool::new(2);
        assert_eq!(p.set_nr_hugepages(4, 64), Ok(4));
        assert_eq!(p.stats().total, 4);
        assert_eq!(p.stats().free, 4);

        // Reserve 5 pages: 4 from static pool + 1 surplus overcommit.
        assert_eq!(p.reserve(5), Ok(()));
        assert_eq!(p.stats().total, 5);
        assert_eq!(p.stats().reserved, 5);
        assert_eq!(p.stats().surplus, 1);

        // Reserving 2 more exceeds max_overcommit=2 (only 1 surplus left).
        assert_eq!(p.reserve(2), Err(()));

        // Releasing 3 pages shrinks surplus back to 0 and keeps static pool at 4.
        p.release(3);
        assert_eq!(p.stats().surplus, 0);
        assert_eq!(p.stats().total, 4);
        assert_eq!(p.stats().reserved, 2);

        assert_eq!(HugePageSize::Size2M.bytes(), 2 * 1024 * 1024);
        assert_eq!(HugePageSize::Size1G.bytes(), 1024 * 1024 * 1024);
    }

    #[test]
    fn hugetlb_physical_2m_pool_alloc_pop_return_surplus_and_shrink() {
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(6), 2, 64);

        // Grow static pool to 4 real 2 MiB frames.
        assert_eq!(pool.set_nr_hugepages(4), Ok(4));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 4);
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 4);

        // Pop 1 pooled frame for MAP_HUGETLB: HugePages_Total stays 4 while Free drops to 3.
        let popped = pool.pop_pooled().expect("pop pre-allocated 2M frame");
        assert_eq!(popped & ((2 * 1024 * 1024) - 1), 0);
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 3);
        assert!(unsafe { pool.try_return_prezeroed(popped) });
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 4);

        // Pop 1 frame, simulate full munmap return -> scrubs outside lock and stays in pool.
        let used = pool.pop_pooled().expect("pop 2M frame for mapping");
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 3);
        assert!(unsafe { pool.try_return_used(used) });
        assert_eq!(pool.backend.zero_calls.load(Ordering::Relaxed), 1);
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 4);

        // Contended nonblocking pop must preserve AllocError::Busy rather than returning Ok(None).
        let _held = pool.state.lock();
        assert_eq!(pool.try_pop_pooled_nonblocking(), Err(AllocError::Busy));
        drop(_held);

        // Reserve 5: 4 static + 1 surplus physically allocated (live_frames == 5).
        assert_eq!(pool.reserve(5), Ok(()));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 5);
        assert_eq!(pool.stats().surplus, 1);
        assert_eq!(pool.stats().reserved, 5);
        // No unreserved free frames left to pop while all 5 are reserved.
        assert!(pool.pop_pooled().is_none());

        // Release 3 -> frees the 1 surplus frame back to backend (live_frames == 4).
        pool.release(3);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 4);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.stats().reserved, 2);

        // Shrink target to 0 -> frees only the 2 unreserved frames, keeping 2 reserved.
        assert_eq!(pool.set_nr_hugepages(0), Ok(2));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 2);
        // Release remaining 2 -> immediately trims the newly unpinned excess
        // static pages above target_nr=0 back to buddy without another resize.
        pool.release(2);
        assert_eq!(pool.stats().total, 0);
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);
    }

    #[test]
    fn hugetlb_physical_2m_pool_caps_growth_and_rolls_back_on_oom() {
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(3), 4, 64);

        // Requesting 5 when backend has only 3 stops cleanly at 3 (Linux nr_hugepages semantics).
        assert_eq!(pool.set_nr_hugepages(5), Ok(3));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 3);

        // Reserve 5 (needs 2 surplus, backend has 0 left) -> fails cleanly without leaking.
        assert_eq!(pool.reserve(5), Err(()));
        assert_eq!(pool.stats().reserved, 0);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 3);

        assert_eq!(pool.set_nr_hugepages(0), Ok(0));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);
    }

    #[test]
    fn hugetlb_physical_2m_pool_split_and_hugetlbfs_backing_lifecycle() {
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(2), 2, 64);

        // 1. Static pool of 1 survives map/unmap without needing buddy again.
        assert_eq!(pool.set_nr_hugepages(1), Ok(1));
        let p1 = pool
            .try_pop_pooled_nonblocking()
            .expect("uncontended")
            .expect("pooled frame");
        assert_eq!(pool.stats().total, 1);
        assert_eq!(pool.stats().free, 0);
        // Simulate partial munmap splitting the 2M huge page into 512 4K pages;
        // verify nonblocking split notification reports Busy under contention.
        {
            let _held = pool.state.lock();
            assert_eq!(pool.try_notify_split_nonblocking(p1), Err(AllocError::Busy));
        }
        assert_eq!(pool.try_notify_split_nonblocking(p1), Ok(true));
        assert_eq!(pool.stats().total, 0);
        assert_eq!(pool.stats().free, 0);
        unsafe {
            pool.backend.free_2m(p1);
        }

        // 2. Configure 1 static page, acquire it for hugetlbfs, then reserve and
        // release 1 surplus page: `release(1)` must free the free surplus frame
        // independently of the live static hugetlbfs file, and `stats().reserved`
        // (HugePages_Rsvd) must report only outstanding unfulfilled reservations.
        assert_eq!(pool.set_nr_hugepages(1), Ok(1));
        let static_hf = pool.acquire_hugetlbfs_frame().expect("acquire static 2M");
        assert_eq!(pool.stats().total, 1);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.stats().reserved, 0);
        assert_eq!(pool.reserve(1), Ok(()));
        assert_eq!(pool.stats().total, 2);
        assert_eq!(pool.stats().surplus, 1);
        assert_eq!(pool.stats().free, 1);
        assert_eq!(pool.stats().reserved, 1);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 2);
        pool.release(1);
        assert_eq!(pool.stats().total, 1);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.stats().reserved, 0);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 1);
        assert!(pool.pop_pooled().is_none());
        unsafe {
            pool.release_hugetlbfs_frame(static_hf);
        }
        assert_eq!(pool.set_nr_hugepages(0), Ok(0));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);

        // 3. hugetlbfs acquires a surplus physical 2M span directly (1 alloc, no duplicate copy).
        let hf = pool.acquire_hugetlbfs_frame().expect("acquire surplus 2M");
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 1);
        assert_eq!(pool.stats().total, 1);
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.stats().reserved, 0);
        assert_eq!(pool.stats().surplus, 1);

        // Release returns surplus frame directly to buddy with zero leaks.
        unsafe {
            pool.release_hugetlbfs_frame(hf);
            // Defensive double-release of an unowned address is a safe no-op.
            pool.release_hugetlbfs_frame(hf);
        }
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);
        assert_eq!(pool.stats().total, 0);
        assert_eq!(pool.stats().reserved, 0);
        assert_eq!(pool.stats().surplus, 0);
    }

    #[test]
    fn hugetlbfs_reverse_release_probes_once_per_frame() {
        const COUNT: usize = 64;
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(COUNT), COUNT, COUNT);
        let frames: [u64; COUNT] =
            core::array::from_fn(|_| pool.acquire_hugetlbfs_frame().unwrap());
        assert_eq!(pool.stats().surplus, COUNT);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), COUNT);

        for phys in frames.into_iter().rev() {
            // SAFETY: each acquired span is exclusively owned and returned once.
            unsafe { pool.release_hugetlbfs_frame(phys) };
        }
        assert_eq!(pool.with_state(|st| st.hugetlbfs_release_probes), COUNT);
        assert_eq!(pool.stats().total, 0);
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);
    }

    #[test]
    fn hugetlbfs_shuffled_release_preserves_reservations_and_surplus() {
        // Keep one unclaimed reservation alongside three static and three surplus spans.
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(8), 3, 4);
        assert_eq!(pool.set_nr_hugepages(4), Ok(4));
        assert_eq!(pool.reserve(1), Ok(()));
        let frames: [u64; 6] = core::array::from_fn(|_| pool.acquire_hugetlbfs_frame().unwrap());
        assert_eq!(pool.acquire_hugetlbfs_frame(), Err(()));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 7);

        // Removing index 1 swaps the last frame into its slot. Alternate prefix and tail hits.
        for (released, index) in [1, 4, 0, 2, 5, 3].into_iter().enumerate() {
            // SAFETY: the indices form a permutation of the exclusively owned spans.
            unsafe { pool.release_hugetlbfs_frame(frames[index]) };
            let remaining = frames.len() - released - 1;
            let surplus = remaining.saturating_sub(3);
            let stats = pool.stats();
            assert_eq!(stats.reserved, 1);
            assert_eq!(stats.surplus, surplus);
            assert_eq!(stats.total, 4 + surplus);
            assert_eq!(stats.free, stats.total - remaining);
            assert_eq!(
                pool.backend.live_frames.load(Ordering::Acquire),
                stats.total
            );
        }
        // The two prefix hits take three and two probes, the four tail hits take one each.
        assert_eq!(pool.with_state(|st| st.hugetlbfs_release_probes), 9);
        assert_eq!(pool.backend.zero_calls.load(Ordering::Relaxed), 3);
        pool.release(1);
        assert_eq!(pool.set_nr_hugepages(0), Ok(0));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);
    }

    #[test]
    fn hugetlb_static_return_ignores_active_surplus_and_backing_enforces_bounds() {
        // Set persistent cap = 1 so 1 persistent + 1 surplus pushes aggregate
        // `st.total == 2 > self.cap == 1`, verifying all growth and return
        // paths enforce `self.cap` against `persistent_total()` rather than
        // aggregate `total`.
        let pool = PhysicalHugeTlbPool::new(MockHuge2MBackend::new(4), 1, 64);

        // Configure 1 persistent static huge page, check it out to a mapping,
        // and also allocate 1 surplus page for hugetlbfs -> total=2, target_nr=1, surplus=1.
        assert_eq!(pool.set_nr_hugepages(1), Ok(1));
        let static_span = pool.pop_pooled().expect("pop configured static 2M span");
        let surplus_span = pool
            .acquire_hugetlbfs_frame()
            .expect("acquire 1 surplus hugetlbfs span");
        assert_eq!(pool.stats().total, 2);
        assert_eq!(pool.stats().persistent(), 1);
        assert_eq!(pool.stats().surplus, 1);
        assert_eq!(pool.stats().free, 0);

        // Prezeroed nonblocking return while total (2) > cap (1) must retain the static span.
        assert_eq!(
            unsafe { pool.try_return_prezeroed_nonblocking(static_span) },
            Ok(true)
        );
        assert_eq!(pool.stats().free, 1);
        let static_span = pool.pop_pooled().expect("re-pop static span");
        // Prezeroed blocking return while total (2) > cap (1) must retain the static span.
        assert!(unsafe { pool.try_return_prezeroed(static_span) });
        assert_eq!(pool.stats().free, 1);
        let static_span = pool
            .pop_pooled()
            .expect("re-pop static span for used return");

        // Exiting the mapping MUST retain its static span (persistent_total=1 <= cap=1),
        // even though total=2 > cap=1 due to the active surplus page.
        assert!(unsafe { pool.try_return_used(static_span) });
        assert_eq!(pool.stats().total, 2);
        assert_eq!(pool.stats().persistent(), 1);
        assert_eq!(pool.stats().free, 1);
        assert_eq!(pool.stats().surplus, 1);

        // Releasing the surplus hugetlbfs span leaves the 1 configured static page intact!
        unsafe {
            pool.release_hugetlbfs_frame(surplus_span);
        }
        assert_eq!(pool.stats().total, 1);
        assert_eq!(pool.stats().free, 1);
        assert_eq!(pool.stats().surplus, 0);
        assert_eq!(pool.set_nr_hugepages(0), Ok(0));
        assert_eq!(pool.backend.live_frames.load(Ordering::Acquire), 0);

        // Safe backing API bounds checks (overflow & out-of-range in all builds).
        let mut backing = HugePage2MBacking::try_alloc().expect("alloc host backing");
        let mut small = [0u8; 16];
        assert!(backing
            .read_at(HugePageSize::Size2M.bytes(), &mut small)
            .is_err());
        assert!(backing.read_at(usize::MAX - 4, &mut small).is_err());
        assert!(backing
            .write_at(HugePageSize::Size2M.bytes() - 8, &small)
            .is_err());
        assert!(backing.write_at(usize::MAX - 4, &small).is_err());
        // Out-of-bounds zero_range must clamp safely without underflow.
        backing.zero_range(
            HugePageSize::Size2M.bytes() + 1024,
            HugePageSize::Size2M.bytes() + 4096,
        );
        assert!(backing.write_at(0, b"ok").is_ok());
        let mut out = [0u8; 2];
        assert!(backing.read_at(0, &mut out).is_ok());
        assert_eq!(&out, b"ok");
    }

    #[test]
    fn alloc_2m_hugepage_fails_closed_when_pool_is_empty() {
        // Default static 2 MiB pool starts with nr_hugepages == 0; MAP_HUGETLB
        // must fail with OutOfMemory instead of bypassing the pool via buddy.
        assert_eq!(pool_stats(HugePageSize::Size2M).free, 0);
        assert_eq!(alloc_2m_hugepage(), Err(AllocError::Exhausted));
        assert_eq!(
            try_alloc_2m_hugepage_nonblocking(),
            Err(AllocError::Exhausted)
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn hugetlb_buddy_backend_clears_rmap_overflow_and_stale_meta_on_recycle() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const OVERFLOW_BITS: u64 =
            (1u64 << 58) | (1u64 << 59) | (1u64 << 60) | (1u64 << 61) | (1u64 << 62);
        let pool = PhysicalHugeTlbPool::new(BuddyHuge2MBackend, 0, 4);
        assert_eq!(pool.set_nr_hugepages(2), Ok(2));

        let used_span = pool.pop_pooled().expect("pop 2M span for MAP_HUGETLB");
        let fs_span = pool
            .acquire_hugetlbfs_frame()
            .expect("acquire retained 2M span for hugetlbfs");
        assert_ne!(used_span, fs_span);

        let min_span = used_span.min(fs_span);
        let max_span = used_span.max(fs_span);
        // Cover `[min_span - 4096, max_span + 2MiB + 4096)` so we have guard
        // pages directly adjacent to both 2 MiB spans.
        let zone_base = min_span - 4096;
        let zone_pages =
            ((max_span + HugePageSize::Size2M.bytes() as u64 + 4096 - zone_base) / 4096) as usize;
        let low_guard = zone_base;
        let high_guard = max_span + HugePageSize::Size2M.bytes() as u64;

        crate::memory::with_test_anon_mapcount_zone(zone_base, zone_pages, |_| {
            let slot_for = |phys: u64| {
                crate::memory::anon_mapcount_slot_for_phys(phys).expect("managed hugetlb slot")
            };

            // Seed adjacent guard frames and all 512 subpages of both 2 MiB spans
            // (including a stale non-zero anon count on subpage 0 of `used_span`).
            slot_for(low_guard).store(OVERFLOW_BITS | 3, Ordering::Release);
            slot_for(high_guard).store(OVERFLOW_BITS | 7, Ordering::Release);
            for i in 0..512u64 {
                let extra = if i == 0 { 2 } else { 0 };
                slot_for(used_span + i * 4096).store(OVERFLOW_BITS | extra, Ordering::Release);
                slot_for(fs_span + i * 4096).store(OVERFLOW_BITS, Ordering::Release);
            }

            // 1. MAP_HUGETLB `try_return_used` path calls `BuddyHuge2MBackend::zero_2m`,
            //    clearing overflow bits and stale metadata on all 512 subpages of
            //    `used_span` without touching `fs_span` or either guard page.
            assert!(unsafe { pool.try_return_used(used_span) });
            for i in 0..512u64 {
                assert_eq!(
                    slot_for(used_span + i * 4096).load(Ordering::Acquire),
                    0,
                    "subpage {i} of recycled MAP_HUGETLB span must be cleared"
                );
                assert_eq!(
                    slot_for(fs_span + i * 4096).load(Ordering::Acquire),
                    OVERFLOW_BITS,
                    "unreturned hugetlbfs span subpage {i} must remain untouched"
                );
            }
            assert_eq!(
                slot_for(low_guard).load(Ordering::Acquire),
                OVERFLOW_BITS | 3
            );
            assert_eq!(
                slot_for(high_guard).load(Ordering::Acquire),
                OVERFLOW_BITS | 7
            );

            // 2. Retained `release_hugetlbfs_frame` path also calls `zero_2m`
            //    before re-exposing `fs_span` to the free pool.
            unsafe {
                pool.release_hugetlbfs_frame(fs_span);
            }
            for i in 0..512u64 {
                assert_eq!(
                    slot_for(fs_span + i * 4096).load(Ordering::Acquire),
                    0,
                    "subpage {i} of retained hugetlbfs span must be cleared"
                );
            }
            assert_eq!(
                slot_for(low_guard).load(Ordering::Acquire),
                OVERFLOW_BITS | 3
            );
            assert_eq!(
                slot_for(high_guard).load(Ordering::Acquire),
                OVERFLOW_BITS | 7
            );
        });
    }
}
