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
//!   before falling back to direct buddy allocation.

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

/// Physical 2 MiB backing allocator abstraction (real buddy on bare metal,
/// mock/synthetic backend in hosted unit tests).
pub trait HugePage2MBackend: Sync {
    /// Allocate one physically 2 MiB-aligned, zeroed 512-page span.
    fn alloc_2m(&self) -> Result<u64, AllocError>;
    /// Free one untouched pre-zeroed 2 MiB span previously allocated by [`Self::alloc_2m`].
    unsafe fn free_2m(&self, phys_base: u64);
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
}

/// Physical 2 MiB hugepage pool backed by a [`HugePage2MBackend`].
pub struct PhysicalHugeTlbPool<B: HugePage2MBackend> {
    backend: B,
    cap: usize,
    state: Mutex<HugeTlb2MState>,
}

struct HugeTlb2MState {
    target_nr: usize,
    total: usize,
    reserved: usize,
    surplus: usize,
    max_overcommit: usize,
    /// Pre-allocated, pre-zeroed 2 MiB physical base addresses ready for O(1) pop.
    free_frames: Vec<u64>,
}

impl HugeTlb2MState {
    const fn new(default_overcommit: usize) -> Self {
        Self {
            target_nr: 0,
            total: 0,
            reserved: 0,
            surplus: 0,
            max_overcommit: default_overcommit,
            free_frames: Vec::new(),
        }
    }

    #[inline]
    fn stats(&self) -> HugeTlbPoolStats {
        HugeTlbPoolStats {
            total: self.total,
            free: self.free_frames.len(),
            reserved: self.reserved,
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

    pub fn stats(&self) -> HugeTlbPoolStats {
        self.state.lock().stats()
    }

    pub fn set_overcommit(&self, limit: usize) -> Result<(), ()> {
        if limit > self.cap {
            return Err(());
        }
        self.state.lock().max_overcommit = limit;
        Ok(())
    }

    /// Adjust the static 2 MiB hugepage pool size by physically allocating or
    /// freeing 2 MiB buddy spans strictly OUTSIDE `self.state.lock()`.
    pub fn set_nr_hugepages(&self, target: usize) -> Result<usize, ()> {
        if target > self.cap {
            return Err(());
        }

        // Record desired target and decide whether we need to grow or shrink.
        let need_grow = {
            let mut st = self.state.lock();
            st.target_nr = target;
            target > st.total
        };

        if need_grow {
            loop {
                {
                    let st = self.state.lock();
                    let cur_target = st.target_nr.min(self.cap);
                    if st.total >= cur_target {
                        return Ok(st.total);
                    }
                }
                let Ok(phys) = self.backend.alloc_2m() else {
                    return Ok(self.state.lock().total);
                };
                let mut excess = None;
                let done_total = {
                    let mut st = self.state.lock();
                    let cur_target = st.target_nr.min(self.cap);
                    if st.total < cur_target && st.free_frames.try_reserve(1).is_ok() {
                        st.free_frames.push(phys);
                        st.total += 1;
                        if st.total >= cur_target {
                            Some(st.total)
                        } else {
                            None
                        }
                    } else {
                        excess = Some(phys);
                        Some(st.total)
                    }
                };
                if let Some(p) = excess {
                    unsafe {
                        self.backend.free_2m(p);
                    }
                }
                if let Some(total) = done_total {
                    return Ok(total);
                }
            }
        } else {
            loop {
                let mut to_free = [0u64; 32];
                let mut free_count = 0usize;
                let final_total = {
                    let mut st = self.state.lock();
                    let in_use = st.total.saturating_sub(st.free_frames.len());
                    let effective_target = st.target_nr.max(in_use);
                    let pinned = st.reserved.max(st.surplus);
                    if st.total <= effective_target {
                        Some(st.total)
                    } else {
                        let removable = (st.total - effective_target)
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
                };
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
        let needed_surplus = {
            let mut st = self.state.lock();
            let avail_pool = st.free_frames.len().saturating_sub(st.reserved);
            let avail_overcommit = st.max_overcommit.saturating_sub(st.surplus);
            if count > avail_pool.saturating_add(avail_overcommit) {
                return Err(());
            }
            if count <= avail_pool {
                st.reserved += count;
                return Ok(());
            }
            count - avail_pool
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

        // Commit reservation under lock; return any unused surplus frames outside lock.
        let excess: Vec<u64>;
        let res = {
            let mut st = self.state.lock();
            let avail_pool = st.free_frames.len().saturating_sub(st.reserved);
            let avail_overcommit = st.max_overcommit.saturating_sub(st.surplus);
            let from_pool = count.min(avail_pool);
            let from_surplus = count - from_pool;
            if from_surplus > avail_overcommit || from_surplus > acquired.len() {
                excess = acquired;
                Err(())
            } else if st.free_frames.try_reserve(from_surplus).is_err() {
                excess = acquired;
                Err(())
            } else {
                for phys in acquired.drain(..from_surplus) {
                    st.free_frames.push(phys);
                }
                excess = acquired;
                st.surplus += from_surplus;
                st.total += from_surplus;
                st.reserved += count;
                Ok(())
            }
        };

        for phys in excess {
            unsafe {
                self.backend.free_2m(phys);
            }
        }
        res
    }

    /// Release `count` previously reserved 2 MiB hugepages and physically free
    /// any surplus frames back to buddy strictly OUTSIDE `self.state.lock()`.
    pub fn release(&self, mut remaining: usize) {
        while remaining > 0 {
            let mut to_free = [0u64; 32];
            let mut free_count = 0usize;
            let released = {
                let mut st = self.state.lock();
                let rem = remaining.min(st.reserved);
                if rem == 0 {
                    break;
                }
                // Atomically release surplus reservations together with popping
                // their backing frames so concurrent `pop_pooled()` can never
                // steal surplus frames between lock acquisitions.
                let surplus_batch = rem
                    .min(st.surplus)
                    .min(st.free_frames.len())
                    .min(to_free.len());
                for slot in to_free.iter_mut().take(surplus_batch) {
                    if let Some(phys) = st.free_frames.pop() {
                        *slot = phys;
                        st.surplus -= 1;
                        st.total = st.total.saturating_sub(1);
                        free_count += 1;
                    }
                }
                let non_surplus = rem.saturating_sub(free_count).min(st.reserved - free_count);
                let step = free_count + non_surplus;
                st.reserved -= step;
                // Only subtract `non_surplus` when no more surplus remains for this `rem`.
                if st.surplus > 0 && free_count < rem {
                    // Undo non_surplus so the next iteration frees the remaining surplus batch.
                    st.reserved += non_surplus;
                    free_count
                } else {
                    step
                }
            };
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
    }

    /// Pop one unreserved pre-allocated, pre-zeroed 2 MiB frame from the pool
    /// in O(1), transferring ownership of its 512 order-0 pages to the caller.
    pub fn pop_pooled(&self) -> Option<u64> {
        let mut st = self.state.lock();
        let pinned = st.reserved.max(st.surplus);
        if st.free_frames.len() > pinned {
            let phys = st.free_frames.pop()?;
            st.total = st.total.saturating_sub(1);
            Some(phys)
        } else {
            None
        }
    }

    /// Nonblocking variant of [`Self::pop_pooled`] safe inside `#PF`.
    pub fn try_pop_pooled_nonblocking(&self) -> Option<u64> {
        let mut st = self.state.try_lock()?;
        let pinned = st.reserved.max(st.surplus);
        if st.free_frames.len() > pinned {
            let phys = st.free_frames.pop()?;
            st.total = st.total.saturating_sub(1);
            Some(phys)
        } else {
            None
        }
    }

    /// Return an untouched pre-zeroed 2 MiB frame back into the static pool if
    /// `total < target_nr`. Returns `true` if absorbed by the pool, or `false`
    /// if the caller must free it back to buddy.
    pub fn try_return_prezeroed(&self, phys_base: u64) -> bool {
        if phys_base & ((HugePageSize::Size2M.bytes() as u64) - 1) != 0 {
            return false;
        }
        let mut st = self.state.lock();
        if st.total < st.target_nr && st.total < self.cap && st.free_frames.try_reserve(1).is_ok() {
            st.free_frames.push(phys_base);
            st.total += 1;
            true
        } else {
            false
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
/// pops a pre-allocated frame from `POOL_2M` in O(1) when available, otherwise
/// falls back directly to `buddy_allocator::alloc_2m_huge_frame_as_order0()`.
pub fn alloc_2m_hugepage() -> Result<PhysFrame<Size4KiB>, AllocError> {
    if let Some(phys) = POOL_2M.pop_pooled() {
        return Ok(PhysFrame::containing_address(PhysAddr::new(phys)));
    }
    buddy_allocator::alloc_2m_huge_frame_as_order0()
}

/// Nonblocking variant of [`alloc_2m_hugepage`] safe inside `#PF`.
pub fn try_alloc_2m_hugepage_nonblocking() -> Result<PhysFrame<Size4KiB>, AllocError> {
    if let Some(phys) = POOL_2M.try_pop_pooled_nonblocking() {
        return Ok(PhysFrame::containing_address(PhysAddr::new(phys)));
    }
    buddy_allocator::try_alloc_2m_huge_frame_as_order0_nonblocking()
}

/// Return an untouched pre-zeroed 2 MiB frame back to `POOL_2M` if the pool is
/// below its configured `nr_hugepages` target; otherwise return `false`.
pub fn try_return_prezeroed_2m_hugepage(frame: PhysFrame<Size4KiB>) -> bool {
    POOL_2M.try_return_prezeroed(frame.start_address().as_u64())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    struct MockHuge2MBackend {
        next_phys: AtomicU64,
        live_frames: AtomicUsize,
        max_frames: AtomicUsize,
    }

    impl MockHuge2MBackend {
        fn new(max_frames: usize) -> Self {
            Self {
                next_phys: AtomicU64::new(0x0040_0000),
                live_frames: AtomicUsize::new(0),
                max_frames: AtomicUsize::new(max_frames),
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

        // Pop 1 pooled frame for MAP_HUGETLB; return it untouched -> replenishes target_nr=4.
        let popped = pool.pop_pooled().expect("pop pre-allocated 2M frame");
        assert_eq!(popped & ((2 * 1024 * 1024) - 1), 0);
        assert_eq!(pool.stats().total, 3);
        assert_eq!(pool.stats().free, 3);
        assert!(pool.try_return_prezeroed(popped));
        assert_eq!(pool.stats().total, 4);
        assert_eq!(pool.stats().free, 4);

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
        // Release remaining 2 and shrink to 0 -> zero frames leaked.
        pool.release(2);
        assert_eq!(pool.set_nr_hugepages(0), Ok(0));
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
}
