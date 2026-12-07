//! Background Page Reclaim (`kswapd`), Active/Inactive 2-List LRU, & Memory Compaction
//!
//! Implements Linux memory-pressure reclaim and defragmentation primitives:
//! - [`ZoneWatermarks`]: `min` / `low` / `high` free-page watermarks per zone
//! - [`ActiveInactiveLru`]: Linux-style 2-list Active/Inactive page LRU with
//!   second-chance reference promotion, active aging demotion, and cold-tail eviction
//! - [`kswapd_poll_reclaim`] & [`direct_reclaim`]: Background and synchronous
//!   reclaim passes reclaiming cold page-cache pages via [`crate::page_cache::reclaim_pages`]
//! - [`MemoryCompactor`]: Two-pointer compaction scanner (upward movable-page
//!   migration scanner + downward free-page scanner) to coalesce high-order blocks
//!   for 2 MiB THP / `MAP_HUGETLB`
//! - [`VmStatSnapshot`]: `/proc/vmstat` telemetry counters

use alloc::collections::VecDeque;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::Mutex;

/// Zone free-page watermarks (`min < low < high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneWatermarks {
    pub min_pages: usize,
    pub low_pages: usize,
    pub high_pages: usize,
}

impl ZoneWatermarks {
    /// Compute watermarks for a zone of `total_pages` (matching Linux `min_free_kbytes`
    /// proportions: `min ~ 1.5%`, `low ~ 3%`, `high ~ 5%`, clamped safely).
    #[inline]
    pub const fn from_total_pages(total_pages: usize) -> Self {
        let min_pages = if total_pages < 256 {
            16
        } else {
            let m = total_pages / 64;
            if m < 32 {
                32
            } else if m > 4096 {
                4096
            } else {
                m
            }
        };
        let low_pages = min_pages.saturating_mul(5) / 4;
        let high_pages = min_pages.saturating_mul(3) / 2;
        Self {
            min_pages,
            low_pages,
            high_pages,
        }
    }

    #[inline]
    pub const fn needs_kswapd(&self, free_pages: usize) -> bool {
        free_pages < self.low_pages
    }

    #[inline]
    pub const fn needs_direct_reclaim(&self, free_pages: usize) -> bool {
        free_pages < self.min_pages
    }

    #[inline]
    pub const fn kswapd_target(&self, free_pages: usize) -> usize {
        self.high_pages.saturating_sub(free_pages)
    }
}

/// Page residency class inside [`ActiveInactiveLru`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LruPageKind {
    Anon,
    File,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LruPage {
    pub phys_addr: u64,
    pub kind: LruPageKind,
    pub referenced: bool,
}

/// Two-list Active/Inactive LRU with second-chance promotion and cold-tail eviction.
pub struct ActiveInactiveLru {
    inactive: VecDeque<LruPage>,
    active: VecDeque<LruPage>,
    max_entries: usize,
}

impl ActiveInactiveLru {
    pub fn new(max_entries: usize) -> Self {
        Self {
            inactive: VecDeque::new(),
            active: VecDeque::new(),
            max_entries: max_entries.max(8),
        }
    }

    #[inline]
    pub fn inactive_len(&self) -> usize {
        self.inactive.len()
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// Insert a newly faulted page at the head (MRU) of the Inactive list.
    pub fn add_new_page(&mut self, phys_addr: u64, kind: LruPageKind) {
        if self.inactive.len() + self.active.len() >= self.max_entries {
            let _ = self.evict_cold(1);
        }
        self.inactive.push_front(LruPage {
            phys_addr,
            kind,
            referenced: false,
        });
    }

    /// Record a hardware/software access on `phys_addr` (second-chance promotion):
    /// - Inactive + unreferenced -> mark referenced
    /// - Inactive + referenced -> promote to Active head
    /// - Active -> mark referenced & move to Active head
    pub fn mark_accessed(&mut self, phys_addr: u64) -> bool {
        if let Some(pos) = self.inactive.iter().position(|p| p.phys_addr == phys_addr) {
            if let Some(mut page) = self.inactive.remove(pos) {
                if page.referenced {
                    page.referenced = false;
                    self.active.push_front(page);
                } else {
                    page.referenced = true;
                    self.inactive.push_front(page);
                }
                return true;
            }
        }
        if let Some(pos) = self.active.iter().position(|p| p.phys_addr == phys_addr) {
            if let Some(mut page) = self.active.remove(pos) {
                page.referenced = true;
                self.active.push_front(page);
                return true;
            }
        }
        false
    }

    /// Age the Active list: move unreferenced cold tail pages from Active -> Inactive,
    /// giving referenced pages one more rotation on Active.
    pub fn shrink_active_list(&mut self, nr_to_scan: usize) -> usize {
        let mut demoted = 0usize;
        let scan = nr_to_scan.min(self.active.len());
        for _ in 0..scan {
            let Some(mut page) = self.active.pop_back() else {
                break;
            };
            if page.referenced {
                page.referenced = false;
                self.active.push_front(page);
            } else {
                self.inactive.push_front(page);
                demoted += 1;
            }
        }
        demoted
    }

    /// Reclaim up to `nr_to_reclaim` cold pages from the tail of the Inactive list
    /// (giving referenced inactive pages a second chance by promoting them to Active).
    pub fn evict_cold(&mut self, nr_to_reclaim: usize) -> usize {
        let mut evicted = 0usize;
        let max_scan = self.inactive.len().saturating_mul(2).max(nr_to_reclaim);
        let mut scanned = 0usize;
        while evicted < nr_to_reclaim && scanned < max_scan {
            let Some(mut page) = self.inactive.pop_back() else {
                // Refill inactive list from active list if active has pages.
                if self.active.is_empty() || self.shrink_active_list(nr_to_reclaim.max(4)) == 0 {
                    break;
                }
                continue;
            };
            scanned += 1;
            if page.referenced {
                page.referenced = false;
                self.active.push_front(page);
            } else {
                evicted += 1;
            }
        }
        evicted
    }

    pub fn counts_by_kind(&self) -> (usize, usize, usize, usize) {
        let active_anon = self
            .active
            .iter()
            .filter(|p| p.kind == LruPageKind::Anon)
            .count();
        let active_file = self.active.len() - active_anon;
        let inactive_anon = self
            .inactive
            .iter()
            .filter(|p| p.kind == LruPageKind::Anon)
            .count();
        let inactive_file = self.inactive.len() - inactive_anon;
        (active_anon, inactive_anon, active_file, inactive_file)
    }
}

/// Page compaction state for a single frame in a contiguous zone bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionFrameState {
    Free,
    Movable,
    Pinned,
}

/// Outcome of a two-pointer memory compaction pass (`MemoryCompactor::compact_zone`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompactionResult {
    pub migrate_scanned: usize,
    pub free_scanned: usize,
    pub pages_migrated: usize,
    pub coalesced_target_order: bool,
}

/// Linux-style two-pointer zone compactor:
/// - `migrate_pfn` scans upward from `0` for `Movable` pages inside partially-occupied
///   blocks to free an entire `1 << target_order`-aligned block.
/// - `free_pfn` scans downward from `zone.len() - 1` for `Free` destination frames.
pub struct MemoryCompactor;

impl MemoryCompactor {
    pub fn compact_zone(zone: &mut [CompactionFrameState], target_order: u32) -> CompactionResult {
        let block_pages = 1usize.checked_shl(target_order).unwrap_or(usize::MAX);
        if block_pages == 0 || zone.len() < block_pages {
            return CompactionResult::default();
        }
        // Fast check: already has a contiguous aligned free block of `target_order`.
        if Self::has_free_aligned_block(zone, block_pages) {
            COMPACT_SUCCESS.fetch_add(1, Ordering::Relaxed);
            return CompactionResult {
                coalesced_target_order: true,
                ..Default::default()
            };
        }

        let mut res = CompactionResult::default();
        let mut migrate_pfn = 0usize;
        let mut free_pfn = zone.len() - 1;

        while migrate_pfn < free_pfn {
            // Skip aligned blocks that contain any Pinned frame (cannot coalesce them).
            let blk_start = (migrate_pfn / block_pages) * block_pages;
            let blk_end = (blk_start + block_pages).min(zone.len());
            if zone[blk_start..blk_end]
                .iter()
                .any(|&s| s == CompactionFrameState::Pinned)
            {
                migrate_pfn = blk_end;
                continue;
            }
            if zone[migrate_pfn] != CompactionFrameState::Movable {
                res.migrate_scanned += 1;
                migrate_pfn += 1;
                continue;
            }
            res.migrate_scanned += 1;

            // Find a free destination frame from the high end outside `[blk_start, blk_end)`.
            while free_pfn >= blk_end && zone[free_pfn] != CompactionFrameState::Free {
                res.free_scanned += 1;
                if free_pfn == 0 {
                    break;
                }
                free_pfn -= 1;
            }
            if free_pfn < blk_end || zone[free_pfn] != CompactionFrameState::Free {
                break;
            }
            res.free_scanned += 1;
            zone[free_pfn] = CompactionFrameState::Movable;
            zone[migrate_pfn] = CompactionFrameState::Free;
            res.pages_migrated += 1;
            migrate_pfn += 1;
            free_pfn = free_pfn.saturating_sub(1);

            if Self::has_free_aligned_block(zone, block_pages) {
                res.coalesced_target_order = true;
                break;
            }
        }

        COMPACT_MIGRATE_SCANNED.fetch_add(res.migrate_scanned as u64, Ordering::Relaxed);
        COMPACT_FREE_SCANNED.fetch_add(res.free_scanned as u64, Ordering::Relaxed);
        if res.coalesced_target_order {
            COMPACT_SUCCESS.fetch_add(1, Ordering::Relaxed);
        } else {
            COMPACT_FAIL.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn has_free_aligned_block(zone: &[CompactionFrameState], block_pages: usize) -> bool {
        let mut base = 0usize;
        while base + block_pages <= zone.len() {
            if zone[base..base + block_pages]
                .iter()
                .all(|&s| s == CompactionFrameState::Free)
            {
                return true;
            }
            base += block_pages;
        }
        false
    }
}

static PGSCAN_KSWAPD: AtomicU64 = AtomicU64::new(0);
static PGSTEAL_KSWAPD: AtomicU64 = AtomicU64::new(0);
static PGSCAN_DIRECT: AtomicU64 = AtomicU64::new(0);
static PGSTEAL_DIRECT: AtomicU64 = AtomicU64::new(0);
static COMPACT_SUCCESS: AtomicU64 = AtomicU64::new(0);
static COMPACT_FAIL: AtomicU64 = AtomicU64::new(0);
static COMPACT_MIGRATE_SCANNED: AtomicU64 = AtomicU64::new(0);
static COMPACT_FREE_SCANNED: AtomicU64 = AtomicU64::new(0);
static LAST_KSWAPD_MS: AtomicU64 = AtomicU64::new(0);

static GLOBAL_LRU: Mutex<Option<ActiveInactiveLru>> = Mutex::new(None);

/// Snapshot of `/proc/vmstat` reclaim & compaction counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct VmStatSnapshot {
    pub nr_active_anon: usize,
    pub nr_inactive_anon: usize,
    pub nr_active_file: usize,
    pub nr_inactive_file: usize,
    pub pgscan_kswapd: u64,
    pub pgsteal_kswapd: u64,
    pub pgscan_direct: u64,
    pub pgsteal_direct: u64,
    pub compact_success: u64,
    pub compact_fail: u64,
    pub compact_migrate_scanned: u64,
    pub compact_free_scanned: u64,
}

/// Return a point-in-time snapshot of VM reclaim and compaction telemetry for `/proc/vmstat`.
pub fn vmstat_snapshot() -> VmStatSnapshot {
    let (aa, ia, af, inf) = GLOBAL_LRU
        .try_lock()
        .and_then(|g| g.as_ref().map(ActiveInactiveLru::counts_by_kind))
        .unwrap_or((0, 0, 0, 0));
    VmStatSnapshot {
        nr_active_anon: aa,
        nr_inactive_anon: ia,
        nr_active_file: af,
        nr_inactive_file: inf,
        pgscan_kswapd: PGSCAN_KSWAPD.load(Ordering::Relaxed),
        pgsteal_kswapd: PGSTEAL_KSWAPD.load(Ordering::Relaxed),
        pgscan_direct: PGSCAN_DIRECT.load(Ordering::Relaxed),
        pgsteal_direct: PGSTEAL_DIRECT.load(Ordering::Relaxed),
        compact_success: COMPACT_SUCCESS.load(Ordering::Relaxed),
        compact_fail: COMPACT_FAIL.load(Ordering::Relaxed),
        compact_migrate_scanned: COMPACT_MIGRATE_SCANNED.load(Ordering::Relaxed),
        compact_free_scanned: COMPACT_FREE_SCANNED.load(Ordering::Relaxed),
    }
}

/// Non-blocking `kswapd` background reclaim pass invoked periodically from
/// process-context housekeeping (throttled to at most once every 250 ms).
pub fn maybe_run_kswapd(now_ms: u64, free_pages: usize, total_pages: usize) -> usize {
    let wm = ZoneWatermarks::from_total_pages(total_pages);
    if !wm.needs_kswapd(free_pages) {
        return 0;
    }
    let last = LAST_KSWAPD_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 250 {
        return 0;
    }
    if LAST_KSWAPD_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return 0;
    }
    let target = wm.kswapd_target(free_pages).clamp(1, 64);
    PGSCAN_KSWAPD.fetch_add(target as u64, Ordering::Relaxed);
    let reclaimed = crate::page_cache::reclaim_pages(target);
    PGSTEAL_KSWAPD.fetch_add(reclaimed as u64, Ordering::Relaxed);
    reclaimed
}

/// Synchronous direct reclaim under acute memory pressure (`free_pages < min`).
pub fn direct_reclaim(target_pages: usize) -> usize {
    let target = target_pages.clamp(1, 128);
    PGSCAN_DIRECT.fetch_add(target as u64, Ordering::Relaxed);
    let mut reclaimed = crate::page_cache::reclaim_pages(target);
    if reclaimed < target {
        let _ = crate::memory::reclaim_slab_caches();
        reclaimed = reclaimed.saturating_add(crate::page_cache::reclaim_pages(
            target.saturating_sub(reclaimed),
        ));
    }
    PGSTEAL_DIRECT.fetch_add(reclaimed as u64, Ordering::Relaxed);
    reclaimed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_inactive_lru_second_chance_and_eviction() {
        let mut lru = ActiveInactiveLru::new(16);
        lru.add_new_page(0x1000, LruPageKind::File);
        lru.add_new_page(0x2000, LruPageKind::Anon);
        assert_eq!(lru.inactive_len(), 2);
        assert_eq!(lru.active_len(), 0);

        // First access marks referenced; second access promotes to Active!
        assert!(lru.mark_accessed(0x1000));
        assert_eq!(lru.active_len(), 0);
        assert!(lru.mark_accessed(0x1000));
        assert_eq!(lru.active_len(), 1);
        assert_eq!(lru.inactive_len(), 1);

        // Cold eviction reclaims unreferenced 0x2000 first while sparing active 0x1000.
        assert_eq!(lru.evict_cold(1), 1);
        assert_eq!(lru.inactive_len(), 0);
        assert_eq!(lru.active_len(), 1);

        // Aging demotes 0x1000 back to Inactive, after which it can be evicted.
        assert_eq!(lru.shrink_active_list(4), 1);
        assert_eq!(lru.active_len(), 0);
        assert_eq!(lru.inactive_len(), 1);
        assert_eq!(lru.evict_cold(1), 1);
        assert_eq!(lru.inactive_len(), 0);
    }

    #[test]
    fn memory_compactor_coalesces_order2_block_around_pinned_pages() {
        use CompactionFrameState::*;
        // Block 0 (frames 0..4) has a Pinned frame -> cannot coalesce.
        // Block 1 (frames 4..8) has 2 Movable + 2 Free -> can coalesce using Free frames in Block 2 (8..12)!
        let mut zone = [
            Pinned, Free, Free, Free, // Block 0: uncompactable
            Movable, Free, Movable, Free, // Block 1: target for compaction
            Movable, Free, Free, Movable, // Block 2: provides 2 free destination slots
        ];
        let res = MemoryCompactor::compact_zone(&mut zone, 2); // order 2 = 4 contiguous frames
        assert!(res.coalesced_target_order);
        assert_eq!(res.pages_migrated, 2);
        assert!(zone[4..8].iter().all(|&s| s == Free));
    }
}
