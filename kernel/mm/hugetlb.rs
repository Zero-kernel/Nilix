//! Explicit Huge-Page Pool Manager (`hugetlb`: 2 MiB & 1 GiB)
//!
//! Manages explicit hugepage reservations, overcommit/surplus limits, and
//! `/proc/meminfo` + `/proc/sys/vm/nr_hugepages` / `nr_overcommit_hugepages`
//! telemetry for both 2 MiB (`HUGE_PAGE_2M`) and 1 GiB (`HUGE_PAGE_1G`) pools.

use spin::Mutex;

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

#[derive(Debug, Default)]
struct HugeTlbPool {
    total: usize,
    free: usize,
    reserved: usize,
    surplus: usize,
    max_overcommit: usize,
}

impl HugeTlbPool {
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
        let mut rem = count.min(self.reserved);
        self.reserved -= rem;
        let shrink_surplus = rem.min(self.surplus);
        if shrink_surplus > 0 {
            self.surplus -= shrink_surplus;
            self.total = self.total.saturating_sub(shrink_surplus);
            self.free = self.free.saturating_sub(shrink_surplus);
            rem -= shrink_surplus;
        }
        let _ = rem;
    }
}

const MAX_HUGEPAGES_2M: usize = 4096;
const MAX_HUGEPAGES_1G: usize = 64;

static POOL_2M: Mutex<HugeTlbPool> = Mutex::new(HugeTlbPool::new(64));
static POOL_1G: Mutex<HugeTlbPool> = Mutex::new(HugeTlbPool::new(4));

fn pool_for(size: HugePageSize) -> (&'static Mutex<HugeTlbPool>, usize) {
    match size {
        HugePageSize::Size2M => (&POOL_2M, MAX_HUGEPAGES_2M),
        HugePageSize::Size1G => (&POOL_1G, MAX_HUGEPAGES_1G),
    }
}

pub fn pool_stats(size: HugePageSize) -> HugeTlbPoolStats {
    pool_for(size).0.lock().stats()
}

pub fn set_nr_hugepages(size: HugePageSize, count: usize) -> Result<usize, ()> {
    let (pool, cap) = pool_for(size);
    pool.lock().set_nr_hugepages(count, cap)
}

pub fn set_overcommit_hugepages(size: HugePageSize, count: usize) -> Result<(), ()> {
    let (pool, cap) = pool_for(size);
    pool.lock().set_overcommit(count, cap)
}

pub fn reserve_hugepages(size: HugePageSize, count: usize) -> Result<(), ()> {
    pool_for(size).0.lock().reserve(count)
}

pub fn release_hugepages(size: HugePageSize, count: usize) {
    pool_for(size).0.lock().release(count);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hugetlb_2m_and_1g_pool_reserve_overcommit_and_release() {
        let mut p = HugeTlbPool::new(2);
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
}
