//! Page Cache Implementation for Zero-OS
//!
//! Provides a global page cache for file-backed pages with:
//! - One globally bounded allocation-fallible ordered index
//! - LRU list for page reclamation
//! - Dirty page tracking for writeback
//!
//! # Architecture
//!
//! ```text
//! GlobalPageCache
//!   - index: RwLock<FallibleOrderedMap<(InodeId, PageIndex), Arc<PageCacheEntry>>>
//!   - lru: Mutex<LruList>
//! ```

use alloc::collections::TryReserveError;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::ops::{Index, IndexMut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use spin::{Mutex, RwLock};
use x86_64::{structures::paging::PhysFrame, PhysAddr};

use crate::buddy_allocator;
use crate::fallible_map::FallibleOrderedMap;
use crate::heap_budget::{hard_floor_bytes, HeapBudgetId};

/// Page size constant (4KB)
pub const PAGE_SIZE: usize = 4096;

/// page-cache metadata hard floor is the arbiter slot
/// [`HeapBudgetId::PageCacheMeta`] (HEAP/16 = 64 KiB), not an independent
/// HEAP/8 fraction. `256` bytes per resident covers Arc + index + LRU + slack.
/// The physical 4 KiB data frame is not heap-backed.
const PAGE_CACHE_METADATA_BUDGET_BYTES: usize = hard_floor_bytes(HeapBudgetId::PageCacheMeta);
const PAGE_CACHE_METADATA_BYTES_PER_PAGE: usize = 256;

/// Heap-arbiter-derived 1x baseline hard ceiling (256 pages at the 64 KiB floor).
/// The historical 16,384-page policy (and the intermediate 512-page HEAP/8 cap)
/// could over-commit the 1 MiB heap when stacked with other hard floors.
pub const PAGE_CACHE_MAX_PAGES: u64 =
    (PAGE_CACHE_METADATA_BUDGET_BYTES / PAGE_CACHE_METADATA_BYTES_PER_PAGE) as u64;

/// Runtime page-cache page ceiling, scaled from managed physical RAM
/// and bounded by both 25% of managed RAM and `runtime_page_cache_meta_bytes() / 256`.
static RUNTIME_PAGE_CACHE_MAX_PAGES: AtomicU64 = AtomicU64::new(PAGE_CACHE_MAX_PAGES);

/// Pure RAM -> page-cache capacity formula (`>= PAGE_CACHE_MAX_PAGES`).
///
/// Bounded by the minimum of:
/// 1. `25%` of managed physical RAM (leaving >= 75% for userspace/slab/kstacks), and
/// 2. `page_cache_meta_bytes_for_scale(heap_scale) / 256` (so page-cache metadata
///    never exceeds its registered runtime heap floor).
#[inline]
pub const fn compute_page_cache_max_pages_for_ram(managed_bytes: u64, heap_scale: usize) -> u64 {
    let scale = if heap_scale < 1 { 1 } else { heap_scale };
    let meta_cap = (crate::heap_budget::page_cache_meta_bytes_for_scale(scale)
        / PAGE_CACHE_METADATA_BYTES_PER_PAGE) as u64;
    let ram_cap = (managed_bytes / 4) / PAGE_SIZE as u64;
    let bounded = if meta_cap <= ram_cap {
        meta_cap
    } else {
        ram_cap
    };
    if bounded < PAGE_CACHE_MAX_PAGES {
        PAGE_CACHE_MAX_PAGES
    } else {
        bounded
    }
}

/// Active runtime page-cache maximum page count (equals `PAGE_CACHE_MAX_PAGES`
/// on `<= 256 MiB` systems and scales up to 390,400 pages / 1.52 GiB on `>= 16 GiB`).
#[inline]
pub fn runtime_page_cache_max_pages() -> u64 {
    RUNTIME_PAGE_CACHE_MAX_PAGES.load(Ordering::Acquire)
}

/// Configure the global page cache ceiling for `managed_bytes` and `heap_scale`.
/// Called once during early MM bring-up right after buddy publication.
pub fn configure_for_ram(managed_bytes: u64, heap_scale: usize) -> u64 {
    let cap = compute_page_cache_max_pages_for_ram(managed_bytes, heap_scale);
    RUNTIME_PAGE_CACHE_MAX_PAGES.store(cap, Ordering::Release);
    PAGE_CACHE.set_max_pages(cap);
    cap
}

/// The origin cgroup owns the physical page plus its conservative metadata
/// allowance until the final `PageCacheEntry` reference is dropped.
pub const PAGE_CACHE_CGROUP_CHARGE_BYTES: u64 =
    PAGE_SIZE as u64 + PAGE_CACHE_METADATA_BYTES_PER_PAGE as u64;

/// Allocation-free callback retained by each entry for exact lifetime uncharge.
pub type PageCacheUnchargeFn = fn(u64, u64);

/// Inode identifier type
pub type InodeId = u64;

/// Page index within an inode (file offset / PAGE_SIZE)
pub type PageIndex = u64;

// ============================================================================
// Page Cache Entry
// ============================================================================

/// Flags for page state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PageState {
    /// Page is invalid/not yet loaded
    Invalid = 0,
    /// Page data is valid and up-to-date
    Uptodate = 1,
    /// Page is currently being read from disk
    Reading = 2,
    /// Page is currently being written to disk
    Writeback = 3,
    /// Page has an I/O error
    Error = 4,
}

/// Cgroup v2 memory reclaim protection state reported to page-cache reclaim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemcgProtection {
    /// Unprotected: eligible for normal global reclaim.
    None = 0,
    /// Protected by `memory.low`: skipped on pass 1, reclaimable on fallback pass with breach event.
    Low = 1,
    /// Protected by `memory.min`: strictly spared from global reclaim.
    Min = 2,
}

/// Callback returning the current cgroup v2 reclaim protection level for `owner_cgroup_id`.
pub type MemcgProtectionFn = fn(u64) -> MemcgProtection;

/// Callback recording a `memory.low` protection breach for `owner_cgroup_id`.
pub type MemcgLowBreachFn = fn(u64);

/// Lock-free mirror of a `PageCacheEntry`'s 2-list LRU residency & reference
/// state so `PageCache::find_get_page` can service Active-list hits without
/// acquiring the global `self.lru` spinlock.
const LRU_STATE_NONE: u8 = 0;
const LRU_STATE_INACTIVE_UNREF: u8 = 1;
const LRU_STATE_INACTIVE_REF: u8 = 2;
const LRU_STATE_ACTIVE_UNREF: u8 = 3;
const LRU_STATE_ACTIVE_REF: u8 = 4;
const LRU_STATE_UNEVICTABLE: u8 = 5;

/// Minimum `max_pages` ceiling before proactive async `kswapd` page-cache
/// trimming activates (keeps small unit-test caches deterministic).
const PROACTIVE_TRIM_MIN_MAX_PAGES: u64 = 2048;

/// Tracking storage bucket recorded alongside `PageCacheEntry::owner_cgroup_id`
/// in `owner_track_kind: AtomicU8` (preserving the full 64-bit cgroup ID without
/// truncation while fitting inside existing struct padding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum OwnerTrackKind {
    InlineOrNone = 0,
    OverflowVec = 1,
    UntrackedExact = 2,
    UntrackedBloom = 3,
}

impl OwnerTrackKind {
    #[inline]
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::OverflowVec,
            2 => Self::UntrackedExact,
            3 => Self::UntrackedBloom,
            _ => Self::InlineOrNone,
        }
    }
}

/// A cached page entry
///
/// Contains a physical page frame along with metadata for cache management.
pub struct PageCacheEntry {
    /// Physical frame number (PFN) of the page (atomic so `kcompactd0` can
    /// migrate clean unpinned frames in place under exclusive index+io locks).
    pfn: AtomicU64,

    /// Inode this page belongs to
    pub inode_id: InodeId,

    /// Page index within the inode
    pub index: PageIndex,

    /// Packed dirty flag (bit 0) and monotonic dirty generation (bits 1..64).
    /// Each `mark_dirty` / `set_dirty` advances the generation while setting bit 0,
    /// enabling writeback paths to clear only the exact dirty snapshot they flushed
    /// without wiping concurrent post-snapshot `MAP_SHARED` writes.
    dirty_state: AtomicU64,

    /// Linux `PG_readahead` marker: hitting this page on sequential read triggers
    /// the next asynchronous readahead window.
    readahead: AtomicBool,

    /// Monotonic timestamp (ms) when this page transitioned clean -> dirty (0 when clean).
    dirty_since_ms: AtomicU64,

    /// Reference count (number of active users)
    refcount: AtomicU32,

    /// Page state
    state: AtomicU32,

    /// Lock for I/O serialization (only one I/O operation at a time)
    io_lock: Mutex<()>,

    /// LRU list node index (for O(1) removal)
    lru_index: AtomicU64,

    /// Lock-free mirror of 2-list LRU membership/reference bit (`LRU_STATE_*`).
    lru_state: AtomicU8,

    /// Storage bucket ([`OwnerTrackKind`]) tracking this entry in `OwnerLruTracker`.
    /// Mutated only under `bucket.map.write()` (initial insert) or
    /// `reparent_lock` + `bucket.map.read()` (`reparent_cgroup`).
    owner_track_kind: AtomicU8,

    /// Full 64-bit cgroup ID that currently owns this cache page's memory charge.
    /// Starts as the allocating cgroup and may be reparented to an ancestor when
    /// a dying empty child cgroup is deleted.
    owner_cgroup_id: AtomicU64,

    /// Exact amount paired with `uncharge_cgroup` in `Drop`.
    cgroup_charge_bytes: u64,

    /// Stored callback avoids an `mm -> kernel_core` dependency cycle.
    uncharge_cgroup: PageCacheUnchargeFn,

    /// True when this entry backs a `MAP_SHARED` overflow page outside
    /// `PAGE_CACHE.index`/LRU (owned directly by `SharedFilePages`).
    detached: bool,

    /// Set by `GlobalPageCache::retire_page_from_cache` on `PAGE_CACHE` when
    /// an entry is forcibly unindexed while external `Arc`s (e.g. `reparent_cgroup`
    /// or a concurrent shrinker candidate) may still hold it. `Drop` then
    /// releases the reserved `allocated_slots` count once the last `Arc` dies,
    /// preserving the hard metadata capacity bound with zero bytes of struct
    /// growth (fits in existing field padding) and zero heap allocation.
    deferred_slot_release: AtomicBool,
}

impl PageCacheEntry {
    /// Create a new page cache entry
    ///
    /// Refcount now starts at 0 (no active pins).
    /// The Arc wrapper provides the actual reference counting for the cache.
    /// Callers who need to pin a page should use get()/put() explicitly.
    fn new_charged(
        pfn: u64,
        inode_id: InodeId,
        index: PageIndex,
        owner_cgroup_id: u64,
        cgroup_charge_bytes: u64,
        uncharge_cgroup: PageCacheUnchargeFn,
    ) -> Self {
        Self {
            pfn: AtomicU64::new(pfn),
            inode_id,
            index,
            dirty_state: AtomicU64::new(0),
            readahead: AtomicBool::new(false),
            dirty_since_ms: AtomicU64::new(0),
            refcount: AtomicU32::new(0), // Start with 0 (no active pins)
            state: AtomicU32::new(PageState::Invalid as u32),
            io_lock: Mutex::new(()),
            lru_index: AtomicU64::new(u64::MAX),
            lru_state: AtomicU8::new(LRU_STATE_NONE),
            owner_track_kind: AtomicU8::new(OwnerTrackKind::InlineOrNone as u8),
            owner_cgroup_id: AtomicU64::new(owner_cgroup_id),
            cgroup_charge_bytes,
            uncharge_cgroup,
            detached: false,
            deferred_slot_release: AtomicBool::new(false),
        }
    }

    fn new_detached(
        pfn: u64,
        inode_id: InodeId,
        index: PageIndex,
        owner_cgroup_id: u64,
        cgroup_charge_bytes: u64,
        uncharge_cgroup: PageCacheUnchargeFn,
    ) -> Self {
        Self {
            pfn: AtomicU64::new(pfn),
            inode_id,
            index,
            dirty_state: AtomicU64::new(0),
            readahead: AtomicBool::new(false),
            dirty_since_ms: AtomicU64::new(0),
            refcount: AtomicU32::new(0),
            state: AtomicU32::new(PageState::Invalid as u32),
            io_lock: Mutex::new(()),
            lru_index: AtomicU64::new(u64::MAX),
            lru_state: AtomicU8::new(LRU_STATE_NONE),
            owner_track_kind: AtomicU8::new(OwnerTrackKind::InlineOrNone as u8),
            owner_cgroup_id: AtomicU64::new(owner_cgroup_id),
            cgroup_charge_bytes,
            uncharge_cgroup,
            detached: true,
            deferred_slot_release: AtomicBool::new(false),
        }
    }

    /// Return whether this entry is detached from the global `PAGE_CACHE` index.
    #[inline]
    pub fn is_detached(&self) -> bool {
        self.detached
    }

    /// Return the cgroup that currently owns this entry's memory charge.
    #[inline]
    pub fn owner_cgroup_id(&self) -> u64 {
        self.owner_cgroup_id.load(Ordering::Acquire)
    }

    #[inline]
    fn owner_and_track(&self) -> (u64, OwnerTrackKind) {
        let owner = self.owner_cgroup_id.load(Ordering::Acquire);
        let kind = OwnerTrackKind::from_u8(self.owner_track_kind.load(Ordering::Acquire));
        (owner, kind)
    }

    #[inline]
    fn set_owner_track_kind(&self, owner_id: u64, kind: OwnerTrackKind) {
        self.owner_track_kind.store(kind as u8, Ordering::Release);
        self.owner_cgroup_id.store(owner_id, Ordering::Release);
    }

    /// Get the physical frame number
    #[inline]
    pub fn pfn(&self) -> u64 {
        self.pfn.load(Ordering::Acquire)
    }

    /// Get the physical address of this page
    #[inline]
    pub fn physical_address(&self) -> u64 {
        self.pfn() * PAGE_SIZE as u64
    }

    /// Check if the page is dirty
    #[inline]
    pub fn is_dirty(&self) -> bool {
        (self.dirty_state.load(Ordering::Acquire) & 1) != 0
    }

    /// Return the current dirty generation if this page is currently dirty.
    #[inline]
    pub fn dirty_generation(&self) -> Option<u64> {
        let state = self.dirty_state.load(Ordering::Acquire);
        ((state & 1) != 0).then_some(state >> 1)
    }

    /// Mark the page as dirty and advance its dirty generation.
    #[inline]
    pub fn set_dirty(&self) {
        let _ = self
            .dirty_state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next_gen = (cur >> 1).wrapping_add(1);
                Some((next_gen << 1) | 1)
            });
    }

    /// Clear the dirty flag
    #[inline]
    pub fn clear_dirty(&self) {
        let _ = self.dirty_state.fetch_and(!1u64, Ordering::AcqRel);
        self.dirty_since_ms.store(0, Ordering::Release);
    }

    /// Check whether this page carries the `PG_readahead` async trigger marker.
    #[inline]
    pub fn is_readahead(&self) -> bool {
        self.readahead.load(Ordering::Acquire)
    }

    /// Mark this page with `PG_readahead` so a sequential reader hitting it
    /// launches the next asynchronous readahead window.
    #[inline]
    pub fn set_readahead(&self) {
        self.readahead.store(true, Ordering::Release);
    }

    /// Atomically clear and return the previous `PG_readahead` marker state.
    #[inline]
    pub fn take_readahead(&self) -> bool {
        self.readahead.swap(false, Ordering::AcqRel)
    }

    /// Timestamp (ms) when this page was marked dirty, or 0 if clean/unknown.
    #[inline]
    pub fn dirty_since_ms(&self) -> u64 {
        self.dirty_since_ms.load(Ordering::Acquire)
    }

    /// Get the current reference count
    #[inline]
    pub fn refcount(&self) -> u32 {
        self.refcount.load(Ordering::Acquire)
    }

    /// Increment reference count
    #[inline]
    pub fn get(&self) -> u32 {
        self.refcount.fetch_add(1, Ordering::AcqRel) // lint-fetch-add: allow (page refcount)
    }

    /// Decrement reference count, returns true if this was the last reference
    ///
    /// Prevent underflow when refcount is already 0. Since R42-4 made
    /// the internal refcount field "only used for explicit pinning", it can fall
    /// out of sync with Arc's strong count. Use fetch_update to atomically
    /// check-and-decrement, returning false if already 0 instead of underflowing.
    #[inline]
    pub fn put(&self) -> bool {
        match self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |val| {
                if val > 0 {
                    Some(val - 1)
                } else {
                    None // Already 0, don't decrement
                }
            }) {
            Ok(prev) => prev == 1, // True if we decremented from 1 to 0 (last ref)
            Err(_) => false,       // Was already 0, not last ref
        }
    }

    /// Get the page state
    #[inline]
    pub fn state(&self) -> PageState {
        match self.state.load(Ordering::Acquire) {
            0 => PageState::Invalid,
            1 => PageState::Uptodate,
            2 => PageState::Reading,
            3 => PageState::Writeback,
            _ => PageState::Error,
        }
    }

    /// Set the page state
    #[inline]
    pub fn set_state(&self, state: PageState) {
        self.state.store(state as u32, Ordering::Release);
    }

    /// Check if page data is valid
    #[inline]
    pub fn is_uptodate(&self) -> bool {
        self.state() == PageState::Uptodate
    }

    /// Lock the page for I/O operations
    #[inline]
    pub fn lock_io(&self) -> spin::MutexGuard<'_, ()> {
        self.io_lock.lock()
    }

    /// Check if the page can be reclaimed
    ///
    /// Use Arc::strong_count instead of internal refcount to determine
    /// reclaimability. A page can be reclaimed when:
    /// 1. Only the cache index and caller hold references (strong_count == 2)
    ///    - After detach_tail: one ref in the index and one in the local variable
    /// 2. The page is not dirty (no pending writeback needed)
    /// 3. The page is not locked for I/O
    ///
    /// This fixes the issue where the internal refcount was only incremented
    /// but never decremented, preventing any page from ever being reclaimed.
    ///
    /// Note: Called from shrink() after the page has been removed from LRU.
    /// At that point, only the index and the local variable hold Arc references.
    pub fn can_reclaim(page: &alloc::sync::Arc<PageCacheEntry>) -> bool {
        // After LRU pop: index(1) + local var(1) = 2
        // Any external user would add more refs
        alloc::sync::Arc::strong_count(page) == 2
            && page.refcount() == 0
            && !page.is_dirty()
            && !matches!(page.state(), PageState::Reading | PageState::Writeback)
            && page.io_lock.try_lock().is_some()
    }

    /// Lock-free pre-check for entries with an external reference pin
    /// (`Arc::strong_count > 2` such as a live `MAP_SHARED` VMA, or explicit
    /// `refcount() != 0`), eligible for `Unevictable` quarantine so reclaimers
    /// and `kswapd` do not rescan thousands of mapped/pinned frames.
    #[inline]
    fn is_pinned_in_lru(page: &alloc::sync::Arc<PageCacheEntry>) -> bool {
        alloc::sync::Arc::strong_count(page) > 2 || page.refcount() != 0
    }

    /// Lock-free pre-check while `page` is still linked in `LruList`
    /// (`index(1) + lru(1) == 2`). Returns `true` only when `can_reclaim()` is
    /// guaranteed to return `false`, allowing LRU candidate selection to skip
    /// pinned, dirty, or in-flight entries in place without dropping
    /// `lru.lock()`, acquiring `bucket.write()`, and re-acquiring `lru.lock()`.
    ///
    /// Note: intentionally checks `strong_count > 2` (not `!= 2`) so a racing
    /// unindexed entry with `strong_count == 1` is still detached and recycled.
    #[inline]
    fn is_definitely_unreclaimable_in_lru(page: &alloc::sync::Arc<PageCacheEntry>) -> bool {
        Self::is_pinned_in_lru(page)
            || page.is_dirty()
            || matches!(page.state(), PageState::Reading | PageState::Writeback)
    }
}

// Implement Drop to free physical frame when page cache entry is dropped.
// This prevents memory leaks when pages are evicted from the cache during shrink().
impl Drop for PageCacheEntry {
    fn drop(&mut self) {
        // Free the physical frame back to the buddy allocator
        let phys_addr = self.pfn.load(Ordering::Acquire) * PAGE_SIZE as u64;
        let frame = PhysFrame::containing_address(PhysAddr::new(phys_addr));
        buddy_allocator::free_physical_pages(frame, 1);

        // Charge lifetime follows the object, not just map
        // residency. A reader may retain an Arc after eviction; uncharging at
        // map removal would let that detached physical page bypass memory.max.
        (self.uncharge_cgroup)(self.owner_cgroup_id(), self.cgroup_charge_bytes);

        // If forcibly unindexed via `retire_page_from_cache`, release the
        // reserved metadata slot only now that the allocation and frame are
        // actually being destroyed.
        if *self.deferred_slot_release.get_mut() {
            PAGE_CACHE.release_slot();
        }
    }
}

// ============================================================================
// Two-List Active/Inactive LRU for Page Reclamation
// ============================================================================

/// Outcome of a bounded page-cache reclaim pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShrinkOutcome {
    /// Clean unpinned pages actually evicted from the cache.
    pub reclaimed: usize,
    /// Resident LRU entries actually examined (including promotions, dirty/pinned skips, and evictions).
    pub scanned: usize,
    /// Subset of `scanned` spent examining quarantined `Unevictable` entries
    /// (used by `kswapd` to cap quarantine probe credit toward full-sweep
    /// completion at one pass over `Unevictable`).
    pub unevictable_scanned: usize,
    /// Referenced Inactive pages promoted to Active during this pass (ready for aging in the next round).
    pub promoted: usize,
    /// True if a nonblocking pass bailed early due to `index` or `lru` lock contention.
    pub contended: bool,
    /// True if the pass ran out of reclaim candidates before hitting its scan budget.
    pub exhausted: bool,
    /// Number of clean candidates skipped solely because their owning cgroup was
    /// protected by `memory.low` during the unprotected first pass.
    pub low_protected_skipped: usize,
    /// Number of `GlobalPageCache::isolated_epoch` increments performed by this
    /// call itself (used by `reserve_admission` to ignore its own isolation
    /// cycles when detecting competing in-flight batches).
    pub(crate) isolated_epoch_bumps: u64,
}

/// Number of 2-way associative sets in the inline workingset shadow table
/// (`32 * 2 = 64` shadow entries, 2 KiB fixed inline storage, zero heap).
const WORKINGSET_SHADOW_SETS: usize = 32;

#[derive(Clone, Copy)]
struct WorkingsetShadow {
    inode_id: InodeId,
    page_index: PageIndex,
    owner_cgroup_id: u64,
    /// Monotonic `nonresident_age` when evicted (`0` = empty slot).
    eviction_seq: u64,
}

impl WorkingsetShadow {
    const fn empty() -> Self {
        Self {
            inode_id: 0,
            page_index: 0,
            owner_cgroup_id: 0,
            eviction_seq: 0,
        }
    }
}

/// Linux `mm/workingset.c`-style bounded shadow entry tracker for detecting
/// file-cache thrashing (short refault distance) without heap allocation.
struct WorkingsetShadows {
    /// Monotonic non-zero eviction/demotion age clock.
    nonresident_age: u64,
    /// 2-way set-associative shadow slots.
    slots: [[WorkingsetShadow; 2]; WORKINGSET_SHADOW_SETS],
}

impl WorkingsetShadows {
    const fn new() -> Self {
        Self {
            nonresident_age: 1,
            slots: [[WorkingsetShadow::empty(); 2]; WORKINGSET_SHADOW_SETS],
        }
    }

    #[inline]
    fn set_index(inode_id: InodeId, page_index: PageIndex) -> usize {
        let mixed = inode_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ page_index.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((mixed ^ (mixed >> 32)) as usize) & (WORKINGSET_SHADOW_SETS - 1)
    }

    #[inline]
    fn bump_age(&mut self) -> u64 {
        let cur = self.nonresident_age;
        let next = cur.wrapping_add(1);
        self.nonresident_age = if next == 0 { 1 } else { next };
        cur
    }

    #[inline]
    fn bump_age_by(&mut self, delta: u64) {
        if delta == 0 {
            return;
        }
        let next = self.nonresident_age.wrapping_add(delta);
        self.nonresident_age = if next == 0 { 1 } else { next };
    }

    /// Record a shadow entry for a pressure-evicted clean page and advance age.
    fn record_eviction(&mut self, inode_id: InodeId, page_index: PageIndex, owner_cgroup_id: u64) {
        let seq = self.bump_age();
        let set = &mut self.slots[Self::set_index(inode_id, page_index)];
        let entry = WorkingsetShadow {
            inode_id,
            page_index,
            owner_cgroup_id,
            eviction_seq: seq,
        };
        for slot in set.iter_mut() {
            if slot.eviction_seq != 0
                && slot.inode_id == inode_id
                && slot.page_index == page_index
                && slot.owner_cgroup_id == owner_cgroup_id
            {
                *slot = entry;
                return;
            }
        }
        if set[0].eviction_seq == 0 {
            set[0] = entry;
        } else if set[1].eviction_seq == 0 {
            set[1] = entry;
        } else if set[0].eviction_seq <= set[1].eviction_seq {
            set[0] = entry;
        } else {
            set[1] = entry;
        }
    }

    /// Probe and consume a shadow entry on cache admission. Returns the
    /// refault distance (`current_age - eviction_seq`) if a matching shadow existed.
    fn take_refault_distance(
        &mut self,
        inode_id: InodeId,
        page_index: PageIndex,
        owner_cgroup_id: u64,
    ) -> Option<u64> {
        let set = &mut self.slots[Self::set_index(inode_id, page_index)];
        for slot in set.iter_mut() {
            if slot.eviction_seq != 0
                && slot.inode_id == inode_id
                && slot.page_index == page_index
                && slot.owner_cgroup_id == owner_cgroup_id
            {
                let dist = self.nonresident_age.wrapping_sub(slot.eviction_seq);
                *slot = WorkingsetShadow::empty();
                return Some(dist);
            }
        }
        None
    }

    /// Erase any shadow for `(inode_id, page_index)` on explicit invalidation.
    fn erase_page(&mut self, inode_id: InodeId, page_index: PageIndex) {
        let set = &mut self.slots[Self::set_index(inode_id, page_index)];
        for slot in set.iter_mut() {
            if slot.eviction_seq != 0 && slot.inode_id == inode_id && slot.page_index == page_index
            {
                *slot = WorkingsetShadow::empty();
            }
        }
    }

    /// Erase all shadows for `inode_id` when an inode is retired/unlinked.
    fn erase_inode(&mut self, inode_id: InodeId) {
        for set in &mut self.slots {
            for slot in set.iter_mut() {
                if slot.eviction_seq != 0 && slot.inode_id == inode_id {
                    *slot = WorkingsetShadow::empty();
                }
            }
        }
    }
}

/// Which doubly-linked LRU list an occupied `LruEntry` currently resides on.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum LruListKind {
    Inactive = 0,
    Active = 1,
    Unevictable = 2,
}

/// LRU list entry belonging to the Inactive, Active, or Unevictable doubly-linked list.
struct LruEntry {
    /// Reference to the page cache entry
    entry: Option<Arc<PageCacheEntry>>,
    /// Previous entry index (toward MRU head)
    prev: u64,
    /// Next entry index (toward LRU tail)
    next: u64,
    /// Current list residency (`Inactive`, `Active`, or `Unevictable`).
    list: LruListKind,
    /// Second-chance hardware/software reference bit.
    referenced: bool,
    /// Original list (`true` = Active, `false` = Inactive) when quarantined on
    /// `Unevictable`, preserving exact `/proc/vmstat` file residency totals.
    unevictable_from_active: bool,
    /// Per-slot generation bumped on every list relink and slot recycle (fits
    /// inside existing struct padding so `size_of::<LruEntry>()` stays 32 B)
    /// so saved owner LRU cursors detect slot reuse and head rotation.
    slot_gen: u32,
}

const _: () = assert!(core::mem::size_of::<LruEntry>() == 32);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SweepPhase {
    Idle,
    Inactive,
    Active,
    Unevictable,
}

/// Maximum LRU nodes examined within a single `self.lru.lock()` hold before
/// dropping the spinlock so concurrent readers and admissions on other CPUs are
/// never starved when many pinned or dirty pages sit at the LRU tail.
const LRU_LOCK_SCAN_BATCH: usize = 64;

/// Maximum candidates detached in a single `self.lru.lock()` hold during
/// blocking multi-page reclaim (Linux `isolate_lru_folios` analog).
const ISOLATE_BATCH_CAP: usize = 32;

/// Bounded lazy rescue probe from `unevictable_tail` per reclaim call so pages
/// unpinned by `munmap()` gradually return to `Inactive` with O(1) overhead.
const UNEVICTABLE_RESCUE_PROBE: usize = 4;

/// Result of scanning the Active LRU tail for a reclaim candidate.
struct ActiveDetachResult {
    candidate: Option<(u64, Arc<PageCacheEntry>, bool)>,
    scanned: usize,
    cleared_ref: bool,
    skipped_unreclaimable: usize,
}

/// Outcome of a single bounded `LruList` selection micro-batch.
enum CandidateSelection {
    /// Detached a candidate ready for index-bucket validation and eviction.
    Candidate {
        idx: u64,
        page: Arc<PageCacheEntry>,
        was_active: bool,
    },
    /// Hit the per-lock micro-batch scan cap (`LRU_LOCK_SCAN_BATCH`); drop
    /// `lru.lock()` and continue scanning if overall `scanned < max_scan`.
    Yield,
    /// Overall scan budget exhausted or no more eligible entries exist.
    Stop { exhausted: bool },
}

/// Chunk geometry for [`ChunkedLruEntries`]: `1024` entries × `32 B = 32 KiB`
/// per chunk (always `<< 4 MiB` buddy `MAX_ORDER` ceiling), eliminating the flat
/// `Vec<LruEntry>` 4 MiB reallocation cliff at 131,072 pages (512 MiB cached).
const LRU_CHUNK_SHIFT: usize = 10;
const LRU_CHUNK_SIZE: usize = 1 << LRU_CHUNK_SHIFT;
const LRU_CHUNK_MASK: usize = LRU_CHUNK_SIZE - 1;

/// Two-level chunked LRU entry arena backed by bounded <=32 KiB chunks.
struct ChunkedLruEntries {
    chunks: Vec<Vec<LruEntry>>,
    len: usize,
}

impl ChunkedLruEntries {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.chunks.iter().map(Vec::capacity).sum()
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<&LruEntry> {
        if idx >= self.len {
            return None;
        }
        self.chunks
            .get(idx >> LRU_CHUNK_SHIFT)
            .and_then(|chunk| chunk.get(idx & LRU_CHUNK_MASK))
    }

    fn try_push(&mut self, entry: LruEntry, max_entries: usize) -> Result<u64, TryReserveError> {
        let idx = self.len;
        let chunk_idx = idx >> LRU_CHUNK_SHIFT;
        let chunk_base = chunk_idx << LRU_CHUNK_SHIFT;
        let chunk_limit = LRU_CHUNK_SIZE
            .min(max_entries.saturating_sub(chunk_base))
            .max(1);

        if chunk_idx == self.chunks.len() {
            if self.chunks.len() == self.chunks.capacity() {
                let max_chunks = max_entries.div_ceil(LRU_CHUNK_SIZE).max(1);
                let rem_chunks = max_chunks.saturating_sub(self.chunks.len());
                let grow_chunks = self.chunks.len().max(8).min(rem_chunks).max(1);
                if let Err(err) = self.chunks.try_reserve_exact(grow_chunks) {
                    if grow_chunks == 1 {
                        return Err(err);
                    }
                    self.chunks.try_reserve_exact(1)?;
                }
            }
            let initial = if chunk_idx == 0 {
                64usize.min(chunk_limit).max(1)
            } else {
                chunk_limit
            };
            let mut chunk = Vec::new();
            if let Err(err) = chunk.try_reserve_exact(initial) {
                if initial == 1 {
                    return Err(err);
                }
                chunk.try_reserve_exact(1)?;
            }
            chunk.push(entry);
            self.chunks.push(chunk);
        } else {
            let chunk = &mut self.chunks[chunk_idx];
            if chunk.len() == chunk.capacity() {
                let remaining = chunk_limit.saturating_sub(chunk.len());
                let grow = chunk.len().max(64).min(remaining).max(1);
                if let Err(err) = chunk.try_reserve_exact(grow) {
                    if grow == 1 {
                        return Err(err);
                    }
                    chunk.try_reserve_exact(1)?;
                }
            }
            chunk.push(entry);
        }

        self.len += 1;
        Ok(idx as u64)
    }
}

impl Index<usize> for ChunkedLruEntries {
    type Output = LruEntry;

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.chunks[idx >> LRU_CHUNK_SHIFT][idx & LRU_CHUNK_MASK]
    }
}

impl IndexMut<usize> for ChunkedLruEntries {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.chunks[idx >> LRU_CHUNK_SHIFT][idx & LRU_CHUNK_MASK]
    }
}

/// O(1) Three-List Active/Inactive/Unevictable LRU for tracking page access order and residency.
struct LruList {
    /// Chunked array of LRU entries (max 32 KiB per chunk)
    entries: ChunkedLruEntries,
    /// Inactive list MRU head / LRU tail / count
    inactive_head: u64,
    inactive_tail: u64,
    inactive_count: usize,
    /// Active list MRU head / LRU tail / count
    active_head: u64,
    active_tail: u64,
    active_count: usize,
    /// Quarantined pinned (`strong_count > 2 || refcount > 0`) list MRU head / LRU tail / count.
    unevictable_head: u64,
    unevictable_tail: u64,
    unevictable_count: usize,
    /// Subset of `unevictable_count` quarantined from `Active` (for `/proc/vmstat` parity).
    unevictable_active_count: usize,
    /// Free list head
    free_head: u64,
    /// Hard bound inherited from the heap-derived cache limit.
    max_entries: usize,
    /// Persistent multi-phase sweep state across bounded nonblocking reclaim calls.
    sweep_phase: SweepPhase,
    /// Remaining entries to examine in the current phase before transitioning.
    sweep_remaining: usize,
    /// `GlobalPageCache::sweep_epoch` observed when the current sweep started.
    sweep_start_epoch: u64,
    /// Latched `true` once a complete sweep confirms 0 reclaimable pages with no
    /// intervening admission or dirty-clear (`sweep_exhausted_epoch`).
    sweep_exhausted: bool,
    /// `GlobalPageCache::sweep_epoch` at which `sweep_exhausted` was latched.
    sweep_exhausted_epoch: u64,
    /// Number of consecutive epoch-triggered restarts in the current zero-progress
    /// allocator sweep (capped at 1 so sustained activity hands off to the live
    /// OOM scan instead of looping indefinitely in `shrink_nonblocking`).
    sweep_restarts: u8,
}

impl LruList {
    /// Create an empty 3-list LRU. RF178-11 deliberately does not preallocate the
    /// policy maximum; each later growth is guarded by `try_reserve`.
    fn new(max_entries: usize) -> Self {
        Self {
            entries: ChunkedLruEntries::new(),
            inactive_head: u64::MAX,
            inactive_tail: u64::MAX,
            inactive_count: 0,
            active_head: u64::MAX,
            active_tail: u64::MAX,
            active_count: 0,
            unevictable_head: u64::MAX,
            unevictable_tail: u64::MAX,
            unevictable_count: 0,
            unevictable_active_count: 0,
            free_head: u64::MAX,
            max_entries,
            sweep_phase: SweepPhase::Idle,
            sweep_remaining: 0,
            sweep_start_epoch: 0,
            sweep_exhausted: false,
            sweep_exhausted_epoch: 0,
            sweep_restarts: 0,
        }
    }

    #[inline]
    fn reset_sweep(&mut self) {
        self.sweep_phase = SweepPhase::Idle;
        self.sweep_remaining = 0;
        self.sweep_start_epoch = 0;
        self.sweep_exhausted = false;
        self.sweep_exhausted_epoch = 0;
        self.sweep_restarts = 0;
    }

    #[inline]
    fn clear_exhausted(&mut self) {
        self.sweep_exhausted = false;
    }

    fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries;
    }

    #[inline]
    fn unlink_node(&mut self, idx: u64) {
        let idx_usize = idx as usize;
        let prev = self.entries[idx_usize].prev;
        let next = self.entries[idx_usize].next;
        let list = self.entries[idx_usize].list;
        let from_active = self.entries[idx_usize].unevictable_from_active;
        let (head, tail, count) = match list {
            LruListKind::Active => (
                &mut self.active_head,
                &mut self.active_tail,
                &mut self.active_count,
            ),
            LruListKind::Inactive => (
                &mut self.inactive_head,
                &mut self.inactive_tail,
                &mut self.inactive_count,
            ),
            LruListKind::Unevictable => (
                &mut self.unevictable_head,
                &mut self.unevictable_tail,
                &mut self.unevictable_count,
            ),
        };
        if prev != u64::MAX {
            self.entries[prev as usize].next = next;
        } else {
            *head = next;
        }
        if next != u64::MAX {
            self.entries[next as usize].prev = prev;
        } else {
            *tail = prev;
        }
        self.entries[idx_usize].prev = u64::MAX;
        self.entries[idx_usize].next = u64::MAX;
        *count -= 1;
        if list == LruListKind::Unevictable && from_active {
            self.unevictable_active_count -= 1;
        }
        self.entries[idx_usize].unevictable_from_active = false;
    }

    #[inline]
    fn bump_slot_gen(&mut self, idx_usize: usize) {
        let next = self.entries[idx_usize].slot_gen.wrapping_add(1);
        self.entries[idx_usize].slot_gen = if next == u32::MAX { 0 } else { next };
    }

    #[inline]
    fn link_front(&mut self, idx: u64, to_active: bool) {
        let idx_usize = idx as usize;
        self.bump_slot_gen(idx_usize);
        let (head, tail, count, kind) = if to_active {
            (
                &mut self.active_head,
                &mut self.active_tail,
                &mut self.active_count,
                LruListKind::Active,
            )
        } else {
            (
                &mut self.inactive_head,
                &mut self.inactive_tail,
                &mut self.inactive_count,
                LruListKind::Inactive,
            )
        };
        let old_head = *head;
        self.entries[idx_usize].prev = u64::MAX;
        self.entries[idx_usize].next = old_head;
        self.entries[idx_usize].list = kind;
        self.entries[idx_usize].unevictable_from_active = false;
        if old_head != u64::MAX {
            self.entries[old_head as usize].prev = idx;
        } else {
            *tail = idx;
        }
        *head = idx;
        *count += 1;
    }

    #[inline]
    fn link_back(&mut self, idx: u64, to_active: bool) {
        let idx_usize = idx as usize;
        self.bump_slot_gen(idx_usize);
        let (head, tail, count, kind) = if to_active {
            (
                &mut self.active_head,
                &mut self.active_tail,
                &mut self.active_count,
                LruListKind::Active,
            )
        } else {
            (
                &mut self.inactive_head,
                &mut self.inactive_tail,
                &mut self.inactive_count,
                LruListKind::Inactive,
            )
        };
        let old_tail = *tail;
        self.entries[idx_usize].prev = old_tail;
        self.entries[idx_usize].next = u64::MAX;
        self.entries[idx_usize].list = kind;
        self.entries[idx_usize].unevictable_from_active = false;
        if old_tail != u64::MAX {
            self.entries[old_tail as usize].next = idx;
        } else {
            *head = idx;
        }
        *tail = idx;
        *count += 1;
    }

    #[inline]
    fn link_unevictable_front(&mut self, idx: u64, from_active: bool) {
        let idx_usize = idx as usize;
        self.bump_slot_gen(idx_usize);
        let old_head = self.unevictable_head;
        self.entries[idx_usize].prev = u64::MAX;
        self.entries[idx_usize].next = old_head;
        self.entries[idx_usize].list = LruListKind::Unevictable;
        self.entries[idx_usize].referenced = false;
        self.entries[idx_usize].unevictable_from_active = from_active;
        if old_head != u64::MAX {
            self.entries[old_head as usize].prev = idx;
        } else {
            self.unevictable_tail = idx;
        }
        self.unevictable_head = idx;
        self.unevictable_count += 1;
        if from_active {
            self.unevictable_active_count += 1;
        }
        self.sync_entry_lru_state(idx_usize);
    }

    #[inline]
    fn link_unevictable_back(&mut self, idx: u64, from_active: bool) {
        let idx_usize = idx as usize;
        self.bump_slot_gen(idx_usize);
        let old_tail = self.unevictable_tail;
        self.entries[idx_usize].prev = old_tail;
        self.entries[idx_usize].next = u64::MAX;
        self.entries[idx_usize].list = LruListKind::Unevictable;
        self.entries[idx_usize].referenced = false;
        self.entries[idx_usize].unevictable_from_active = from_active;
        if old_tail != u64::MAX {
            self.entries[old_tail as usize].next = idx;
        } else {
            self.unevictable_head = idx;
        }
        self.unevictable_tail = idx;
        self.unevictable_count += 1;
        if from_active {
            self.unevictable_active_count += 1;
        }
        self.sync_entry_lru_state(idx_usize);
    }

    /// Scan up to `scan_budget` entries from `unevictable_tail`:
    /// - Still-pinned entries and entries outside `owner_cgroup_ids` rotate
    ///   within `Unevictable` (preserving their original `Active`/`Inactive`
    ///   classification so an unsuccessful tenant `memory.reclaim` never alters
    ///   unrelated tenants' eviction order).
    /// - Newly unpinned, owner-matching dirty/in-flight entries are rescued to
    ///   the MRU head of their original list without resetting the caller's
    ///   `Inactive` scan cursor.
    /// - The first newly unpinned, clean, owner-matching entry is detached
    ///   directly as an `Inactive` reclaim candidate (`was_active = false`),
    ///   keeping quarantine rescue O(N) even behind large dirty `Inactive` lists.
    ///
    /// Returns `(candidate, extra_scanned)` where `extra_scanned` excludes the
    /// returned candidate (accounted when validated under its bucket lock).
    fn detach_unevictable_reclaim_candidate(
        &mut self,
        scan_budget: usize,
        owner_cgroup_ids: Option<&[u64]>,
    ) -> (Option<(u64, Arc<PageCacheEntry>, bool)>, usize) {
        let mut scanned = 0usize;
        while scanned < scan_budget {
            let idx = self.unevictable_tail;
            if idx == u64::MAX {
                break;
            }
            let idx_usize = idx as usize;
            let still_pinned = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_pinned_in_lru);
            let from_active = self.entries[idx_usize].unevictable_from_active;
            if still_pinned {
                scanned += 1;
                self.unlink_node(idx);
                self.link_unevictable_front(idx, from_active);
                continue;
            }
            let owner_matches = owner_cgroup_ids
                .map(|owners| {
                    self.entries[idx_usize]
                        .entry
                        .as_ref()
                        .is_some_and(|p| owners.contains(&p.owner_cgroup_id()))
                })
                .unwrap_or(true);
            if !owner_matches {
                scanned += 1;
                self.unlink_node(idx);
                self.link_unevictable_front(idx, from_active);
                continue;
            }
            let unreclaimable = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru);
            if unreclaimable {
                scanned += 1;
                self.unlink_node(idx);
                self.entries[idx_usize].referenced = false;
                self.link_front(idx, from_active);
                self.sync_entry_lru_state(idx_usize);
                continue;
            }
            return (
                self.detach_with_origin(idx)
                    .map(|(page, _)| (idx, page, false)),
                scanned,
            );
        }
        (None, scanned)
    }

    /// Bounded quarantine probe: examines up to `max_probe` entries from
    /// `unevictable_tail`, rotating still-pinned entries to `unevictable_head`
    /// and returning newly unpinned pages back into normal LRU circulation
    /// (clean unpinned pages to `Inactive` tail, dirty/in-flight unpinned pages
    /// to their original list's head).
    ///
    /// Returns `(probed, rescued)` where `probed` counts every examined entry
    /// (including still-pinned entries that rotated) so budgeted callers can
    /// charge exact scan work.
    fn rescue_unpinned_to_circulation(&mut self, max_probe: usize) -> (usize, usize) {
        let limit = max_probe.min(self.unevictable_count);
        let mut probed = 0usize;
        let mut rescued = 0usize;
        for _ in 0..limit {
            let idx = self.unevictable_tail;
            if idx == u64::MAX {
                break;
            }
            probed += 1;
            let idx_usize = idx as usize;
            let still_pinned = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_pinned_in_lru);
            let from_active = self.entries[idx_usize].unevictable_from_active;
            if still_pinned {
                self.unlink_node(idx);
                self.link_unevictable_front(idx, from_active);
                continue;
            }
            let unreclaimable = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru);
            self.unlink_node(idx);
            self.entries[idx_usize].referenced = false;
            if unreclaimable {
                self.link_front(idx, from_active);
            } else {
                self.link_back(idx, false);
            }
            self.sync_entry_lru_state(idx_usize);
            rescued += 1;
        }
        (probed, rescued)
    }

    /// Add a newly cached page to the Inactive LRU head (used by tests and
    /// callers without workingset refault activation).
    #[cfg_attr(not(test), allow(dead_code))]
    fn try_push_front(
        &mut self,
        page: Arc<PageCacheEntry>,
    ) -> Result<Option<u64>, TryReserveError> {
        self.try_push_front_with_workingset(page, None)
    }

    /// Add a newly cached page to the LRU head, probing `workingset` (if
    /// provided) ONLY after slot allocation succeeds so an OOM retry never
    /// consumes a refault shadow prematurely.
    fn try_push_front_with_workingset(
        &mut self,
        page: Arc<PageCacheEntry>,
        workingset: Option<&Mutex<WorkingsetShadows>>,
    ) -> Result<Option<u64>, TryReserveError> {
        let idx = if self.free_head != u64::MAX {
            let idx = self.free_head;
            self.free_head = self.entries[idx as usize].next;
            idx
        } else {
            if self.entries.len() >= self.max_entries {
                return Ok(None);
            }
            self.entries.try_push(
                LruEntry {
                    entry: None,
                    prev: u64::MAX,
                    next: u64::MAX,
                    list: LruListKind::Inactive,
                    referenced: false,
                    unevictable_from_active: false,
                    slot_gen: 0,
                },
                self.max_entries,
            )?
        };

        let mut activate = false;
        if let Some(ws) = workingset {
            if let Some(dist) =
                ws.lock()
                    .take_refault_distance(page.inode_id, page.index, page.owner_cgroup_id())
            {
                crate::reclaim::record_workingset_refault_file();
                let ws_limit = self.active_count.saturating_add(self.inactive_count).max(1) as u64;
                if dist <= ws_limit {
                    activate = true;
                    crate::reclaim::record_workingset_activate_file();
                }
            }
        }

        self.entries[idx as usize].referenced = false;
        self.link_front(idx, activate);
        page.lru_state.store(
            if activate {
                LRU_STATE_ACTIVE_UNREF
            } else {
                LRU_STATE_INACTIVE_UNREF
            },
            Ordering::Release,
        );
        page.lru_index.store(idx, Ordering::Release);
        self.entries[idx as usize].entry = Some(page);
        self.clear_exhausted();

        Ok(Some(idx))
    }

    #[inline]
    fn encode_lru_state(list: LruListKind, referenced: bool) -> u8 {
        match (list, referenced) {
            (LruListKind::Inactive, false) => LRU_STATE_INACTIVE_UNREF,
            (LruListKind::Inactive, true) => LRU_STATE_INACTIVE_REF,
            (LruListKind::Active, false) => LRU_STATE_ACTIVE_UNREF,
            (LruListKind::Active, true) => LRU_STATE_ACTIVE_REF,
            (LruListKind::Unevictable, _) => LRU_STATE_UNEVICTABLE,
        }
    }

    #[inline]
    fn sync_entry_lru_state(&self, idx_usize: usize) {
        if let Some(page) = self.entries[idx_usize].entry.as_ref() {
            let state = Self::encode_lru_state(
                self.entries[idx_usize].list,
                self.entries[idx_usize].referenced,
            );
            page.lru_state.store(state, Ordering::Release);
        }
    }

    #[inline]
    fn is_entry_referenced(&self, idx_usize: usize) -> bool {
        if self.entries[idx_usize].referenced {
            return true;
        }
        self.entries[idx_usize].entry.as_ref().is_some_and(|p| {
            matches!(
                p.lru_state.load(Ordering::Acquire),
                LRU_STATE_ACTIVE_REF | LRU_STATE_INACTIVE_REF
            )
        })
    }

    /// Record a cache hit on `idx` with Linux second-chance promotion:
    /// - Inactive + `!referenced` -> mark `referenced = true` and move to Inactive head
    /// - Inactive + `referenced`  -> clear `referenced` and promote to Active head
    /// - Active                   -> mark `referenced = true` and move to Active head
    /// - Unevictable              -> leave quarantined (no-op)
    fn touch(&mut self, idx: u64) {
        if idx == u64::MAX
            || idx as usize >= self.entries.len()
            || self.entries[idx as usize].entry.is_none()
        {
            return;
        }

        let idx_usize = idx as usize;
        let list = self.entries[idx_usize].list;
        if list == LruListKind::Unevictable {
            return;
        }
        let was_active = list == LruListKind::Active;
        let was_ref = self.is_entry_referenced(idx_usize);
        self.unlink_node(idx);
        if was_active {
            self.entries[idx_usize].referenced = true;
            self.link_front(idx, true);
        } else if was_ref {
            self.entries[idx_usize].referenced = false;
            self.link_front(idx, true);
        } else {
            self.entries[idx_usize].referenced = true;
            self.link_front(idx, false);
        }
        self.sync_entry_lru_state(idx_usize);
    }

    /// Age up to `nr_to_scan` pages from the tail of the Active list:
    /// - `referenced == true`  -> clear `referenced` and rotate to Active head (second chance)
    /// - `referenced == false` -> demote to Inactive head so reclaim can consider it
    ///
    /// Returns `(scanned, demoted)`.
    fn age_active(&mut self, nr_to_scan: usize) -> (usize, usize) {
        let scan = nr_to_scan.min(self.active_count);
        let mut demoted = 0usize;
        for _ in 0..scan {
            let idx = self.active_tail;
            if idx == u64::MAX {
                break;
            }
            let was_ref = self.is_entry_referenced(idx as usize);
            self.unlink_node(idx);
            if was_ref {
                self.entries[idx as usize].referenced = false;
                self.link_front(idx, true);
            } else {
                self.entries[idx as usize].referenced = false;
                self.link_front(idx, false);
                demoted += 1;
            }
            self.sync_entry_lru_state(idx as usize);
        }
        (scan, demoted)
    }

    /// Detach an entry from whichever list it occupies while reserving its exact
    /// backing node. The node is deliberately NOT put on `free_head`: a shrinker
    /// drops the LRU lock before taking the index lock, and concurrent admission
    /// must not consume the node needed for an allocation-free requeue.
    fn detach(&mut self, idx: u64) -> Option<Arc<PageCacheEntry>> {
        self.detach_with_origin(idx).map(|(entry, _)| entry)
    }

    /// Detach an entry and also report whether it originated from the Active list.
    fn detach_with_origin(&mut self, idx: u64) -> Option<(Arc<PageCacheEntry>, bool)> {
        if idx == u64::MAX || idx as usize >= self.entries.len() {
            return None;
        }

        let idx_usize = idx as usize;
        let was_active = match self.entries[idx_usize].list {
            LruListKind::Active => true,
            LruListKind::Inactive => false,
            LruListKind::Unevictable => self.entries[idx_usize].unevictable_from_active,
        };
        let entry = self.entries[idx_usize].entry.take()?;
        self.unlink_node(idx);
        self.entries[idx_usize].list = LruListKind::Inactive;
        self.entries[idx_usize].referenced = false;
        self.entries[idx_usize].unevictable_from_active = false;

        // Clear state and index in page entry
        entry.lru_state.store(LRU_STATE_NONE, Ordering::Release);
        entry.lru_index.store(u64::MAX, Ordering::Release);

        Some((entry, was_active))
    }

    /// Restore a node reserved by `detach` to the Inactive MRU head, infallibly.
    #[allow(dead_code)]
    fn restore_detached(&mut self, idx: u64, page: Arc<PageCacheEntry>) {
        self.restore_detached_to(idx, page, false);
    }

    /// Restore a node reserved by `detach` to `to_active` MRU head, infallibly.
    fn restore_detached_to(&mut self, idx: u64, page: Arc<PageCacheEntry>, to_active: bool) {
        let idx_usize = idx as usize;
        assert!(idx_usize < self.entries.len());
        assert!(self.entries[idx_usize].entry.is_none());

        self.entries[idx_usize].referenced = false;
        self.link_front(idx, to_active);
        page.lru_state.store(
            if to_active {
                LRU_STATE_ACTIVE_UNREF
            } else {
                LRU_STATE_INACTIVE_UNREF
            },
            Ordering::Release,
        );
        page.lru_index.store(idx, Ordering::Release);
        self.entries[idx_usize].entry = Some(page);
    }

    /// Restore a node detached from the LRU tail back to the tail without
    /// disturbing relative LRU order (used when nonblocking bucket `try_write`
    /// contends before eviction).
    fn restore_detached_tail_to(&mut self, idx: u64, page: Arc<PageCacheEntry>, to_active: bool) {
        let idx_usize = idx as usize;
        assert!(idx_usize < self.entries.len());
        assert!(self.entries[idx_usize].entry.is_none());

        self.entries[idx_usize].referenced = false;
        self.link_back(idx, to_active);
        page.lru_state.store(
            if to_active {
                LRU_STATE_ACTIVE_UNREF
            } else {
                LRU_STATE_INACTIVE_UNREF
            },
            Ordering::Release,
        );
        page.lru_index.store(idx, Ordering::Release);
        self.entries[idx_usize].entry = Some(page);
    }

    /// Restore a node detached from `unevictable_tail` back to the tail without
    /// disturbing relative order (used when nonblocking bucket `try_write`
    /// contends during `SweepPhase::Unevictable`).
    fn restore_detached_tail_to_unevictable(&mut self, idx: u64, page: Arc<PageCacheEntry>) {
        let idx_usize = idx as usize;
        assert!(idx_usize < self.entries.len());
        assert!(self.entries[idx_usize].entry.is_none());

        self.link_unevictable_back(idx, false);
        page.lru_state
            .store(LRU_STATE_UNEVICTABLE, Ordering::Release);
        page.lru_index.store(idx, Ordering::Release);
        self.entries[idx_usize].entry = Some(page);
    }

    /// Publish a detached node to the allocation-free free list after reclaim.
    fn recycle_detached(&mut self, idx: u64) {
        let idx_usize = idx as usize;
        assert!(idx_usize < self.entries.len());
        assert!(self.entries[idx_usize].entry.is_none());
        self.bump_slot_gen(idx_usize);
        self.entries[idx_usize].prev = u64::MAX;
        self.entries[idx_usize].next = self.free_head;
        self.entries[idx_usize].list = LruListKind::Inactive;
        self.entries[idx_usize].referenced = false;
        self.entries[idx_usize].unevictable_from_active = false;
        self.free_head = idx;
    }

    /// Remove an entry and make its node immediately reusable.
    fn remove(&mut self, idx: u64) -> Option<Arc<PageCacheEntry>> {
        let page = self.detach(idx)?;
        self.recycle_detached(idx);
        Some(page)
    }

    /// Select and detach the next reclaim candidate within `scan_budget`:
    /// - Scans strictly from `inactive_tail` first; referenced Inactive entries
    ///   are promoted to Active (consuming 1 scan unit) instead of being evicted.
    /// - When `allow_active_demote` is `true` and the Inactive list is empty
    ///   (e.g., hard-cap admission or OOM direct reclaim), ages from `active_tail`
    ///   within the remaining `scan_budget`.
    /// - Returns `(detached_candidate, extra_scanned, promoted)` where
    ///   `extra_scanned` accounts for promotions/rotations performed before
    ///   returning and `promoted` counts Inactive->Active promotions.
    fn detach_reclaim_candidate(
        &mut self,
        scan_budget: usize,
        allow_active_demote: bool,
        quarantine_pinned: bool,
    ) -> (Option<(u64, Arc<PageCacheEntry>, bool)>, usize, usize) {
        let mut scanned = 0usize;
        let mut promoted = 0usize;
        while scanned < scan_budget {
            let idx = self.inactive_tail;
            if idx != u64::MAX {
                if self.is_entry_referenced(idx as usize) {
                    scanned += 1;
                    promoted += 1;
                    self.unlink_node(idx);
                    self.entries[idx as usize].referenced = false;
                    self.link_front(idx, true);
                    self.sync_entry_lru_state(idx as usize);
                    continue;
                }
                if quarantine_pinned
                    && self.entries[idx as usize]
                        .entry
                        .as_ref()
                        .is_some_and(PageCacheEntry::is_pinned_in_lru)
                {
                    scanned += 1;
                    self.unlink_node(idx);
                    self.link_unevictable_front(idx, false);
                    continue;
                }
                if self.entries[idx as usize]
                    .entry
                    .as_ref()
                    .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru)
                {
                    scanned += 1;
                    self.unlink_node(idx);
                    self.entries[idx as usize].referenced = false;
                    self.link_front(idx, false);
                    self.sync_entry_lru_state(idx as usize);
                    continue;
                }
                return (
                    self.detach_with_origin(idx)
                        .map(|(page, was_active)| (idx, page, was_active)),
                    scanned,
                    promoted,
                );
            }
            if !allow_active_demote || self.active_tail == u64::MAX {
                return (None, scanned, promoted);
            }
            // Inactive is empty and active demotion is permitted: age one Active tail node.
            let act_idx = self.active_tail;
            let was_ref = self.is_entry_referenced(act_idx as usize);
            self.unlink_node(act_idx);
            if was_ref {
                scanned += 1;
                self.entries[act_idx as usize].referenced = false;
                self.link_front(act_idx, true);
            } else {
                self.entries[act_idx as usize].referenced = false;
                self.link_front(act_idx, false);
            }
            self.sync_entry_lru_state(act_idx as usize);
        }
        (None, scanned, promoted)
    }

    /// Select and detach the next reclaim candidate from the Active list tail
    /// (used when an Inactive pass yielded no reclaimable victim and active
    /// aging/demotion is permitted). Referenced Active entries receive one
    /// rotation before becoming eligible; pinned entries are quarantined onto
    /// `Unevictable` when `quarantine_pinned` is true, and dirty/in-flight
    /// entries are rotated in place without dropping the LRU lock.
    fn detach_active_reclaim_candidate(
        &mut self,
        scan_budget: usize,
        max_unreclaimable: usize,
        quarantine_pinned: bool,
    ) -> ActiveDetachResult {
        let mut scanned = 0usize;
        let mut cleared_ref = false;
        let mut skipped_unreclaimable = 0usize;
        while scanned < scan_budget && skipped_unreclaimable < max_unreclaimable {
            let act_idx = self.active_tail;
            if act_idx == u64::MAX {
                return ActiveDetachResult {
                    candidate: None,
                    scanned,
                    cleared_ref,
                    skipped_unreclaimable,
                };
            }
            if self.is_entry_referenced(act_idx as usize) {
                scanned += 1;
                cleared_ref = true;
                self.unlink_node(act_idx);
                self.entries[act_idx as usize].referenced = false;
                self.link_front(act_idx, true);
                self.sync_entry_lru_state(act_idx as usize);
                continue;
            }
            if quarantine_pinned
                && self.entries[act_idx as usize]
                    .entry
                    .as_ref()
                    .is_some_and(PageCacheEntry::is_pinned_in_lru)
            {
                scanned += 1;
                skipped_unreclaimable += 1;
                self.unlink_node(act_idx);
                self.link_unevictable_front(act_idx, true);
                continue;
            }
            if self.entries[act_idx as usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru)
            {
                scanned += 1;
                skipped_unreclaimable += 1;
                self.unlink_node(act_idx);
                self.entries[act_idx as usize].referenced = false;
                self.link_front(act_idx, true);
                self.sync_entry_lru_state(act_idx as usize);
                continue;
            }
            return ActiveDetachResult {
                candidate: self
                    .detach_with_origin(act_idx)
                    .map(|(page, was_active)| (act_idx, page, was_active)),
                scanned,
                cleared_ref,
                skipped_unreclaimable,
            };
        }
        ActiveDetachResult {
            candidate: None,
            scanned,
            cleared_ref,
            skipped_unreclaimable,
        }
    }

    /// Owner-filtered candidate selector for quarantined `Unevictable` entries:
    /// walks from `cursor` (or `unevictable_tail` when `None`) toward
    /// `unevictable_head` via `prev` WITHOUT rotating foreign or still-pinned
    /// entries, so concurrent owner scans never interfere with each other's
    /// progress or skip newly unpinned pages.
    ///
    /// Unpinned owner pages that are still dirty/writeback are rescued back to
    /// normal LRU circulation; the first clean unpinned owner page is detached.
    /// Returns `(detached_candidate, extra_scanned, reached_end)`.
    fn detach_owner_unevictable_reclaim_candidate(
        &mut self,
        owner_cgroup_ids: &[u64],
        scan_budget: usize,
        cursor: &mut Option<u64>,
    ) -> (Option<(u64, Arc<PageCacheEntry>, bool)>, usize, bool) {
        let mut scanned = 0usize;
        let mut cur = match *cursor {
            Some(u64::MAX) => return (None, 0, true),
            Some(c) => self
                .decode_owner_cursor(c, LruListKind::Unevictable)
                .unwrap_or(self.unevictable_tail),
            None => self.unevictable_tail,
        };
        while cur != u64::MAX && scanned < scan_budget {
            let idx_usize = cur as usize;
            let prev_idx = self.entries[idx_usize].prev;
            let still_pinned = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_pinned_in_lru);
            if still_pinned {
                scanned += 1;
                cur = prev_idx;
                continue;
            }
            let owner_matches = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(|p| owner_cgroup_ids.contains(&p.owner_cgroup_id()));
            if !owner_matches {
                scanned += 1;
                cur = prev_idx;
                continue;
            }
            let from_active = self.entries[idx_usize].unevictable_from_active;
            let unreclaimable = self.entries[idx_usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru);
            if unreclaimable {
                scanned += 1;
                self.unlink_node(cur);
                self.entries[idx_usize].referenced = false;
                self.link_front(cur, from_active);
                self.sync_entry_lru_state(idx_usize);
                cur = prev_idx;
                continue;
            }
            *cursor = Some(self.pack_owner_cursor(prev_idx));
            return (
                self.detach_with_origin(cur)
                    .map(|(page, _)| (cur, page, false)),
                scanned,
                false,
            );
        }
        *cursor = Some(self.pack_owner_cursor(cur));
        (None, scanned, cur == u64::MAX)
    }

    #[inline]
    fn pack_owner_cursor(&self, idx: u64) -> u64 {
        if idx == u64::MAX {
            return u64::MAX;
        }
        let gen = self.entries[idx as usize].slot_gen as u64;
        (gen << 32) | (idx & 0xFFFF_FFFF)
    }

    #[inline]
    fn decode_owner_cursor(&self, packed: u64, expected_list: LruListKind) -> Option<u64> {
        if packed == u64::MAX {
            return None;
        }
        let idx = packed & 0xFFFF_FFFF;
        let expected_gen = (packed >> 32) as u32;
        if (idx as usize) < self.entries.len()
            && self.entries[idx as usize].entry.is_some()
            && self.entries[idx as usize].list == expected_list
            && self.entries[idx as usize].slot_gen == expected_gen
        {
            Some(idx)
        } else {
            None
        }
    }

    #[inline]
    fn is_cursor_valid(&self, packed: u64, expected_list: LruListKind) -> bool {
        self.decode_owner_cursor(packed, expected_list).is_some()
    }

    /// Owner-filtered candidate selector for cgroup-scoped reclaim (`shrink_owner*` /
    /// `shrink_subtree`): walks `Inactive` or `Active` from `cursor` (or tail when `None`)
    /// toward head without unlinking, demoting, or clearing `referenced` on entries
    /// owned by other cgroups. Updates `cursor` to the next unexamined node so a
    /// rejected pinned candidate does not force rescanning the same foreign prefix.
    ///
    /// Returns `(detached_candidate, extra_scanned, reached_end, cleared_ref)`.
    fn detach_owner_reclaim_candidate(
        &mut self,
        from_active: bool,
        owner_cgroup_ids: &[u64],
        scan_budget: usize,
        cursor: &mut Option<u64>,
    ) -> (Option<(u64, Arc<PageCacheEntry>, bool)>, usize, bool, bool) {
        let mut scanned = 0usize;
        let mut cleared_ref = false;
        let expected_list = if from_active {
            LruListKind::Active
        } else {
            LruListKind::Inactive
        };
        let fallback_tail = if from_active {
            self.active_tail
        } else {
            self.inactive_tail
        };
        let mut cur = match *cursor {
            Some(u64::MAX) => return (None, 0, true, false),
            Some(c) => self
                .decode_owner_cursor(c, expected_list)
                .unwrap_or(fallback_tail),
            None => fallback_tail,
        };
        while cur != u64::MAX && scanned < scan_budget {
            let prev_idx = self.entries[cur as usize].prev;
            let owner_matches = self.entries[cur as usize]
                .entry
                .as_ref()
                .map(|p| owner_cgroup_ids.contains(&p.owner_cgroup_id()))
                .unwrap_or(false);
            if !owner_matches {
                scanned += 1;
                cur = prev_idx;
                continue;
            }
            if self.is_entry_referenced(cur as usize) {
                scanned += 1;
                cleared_ref = true;
                self.unlink_node(cur);
                self.entries[cur as usize].referenced = false;
                self.link_front(cur, true);
                self.sync_entry_lru_state(cur as usize);
                cur = prev_idx;
                continue;
            }
            if self.entries[cur as usize]
                .entry
                .as_ref()
                .is_some_and(PageCacheEntry::is_definitely_unreclaimable_in_lru)
            {
                scanned += 1;
                self.unlink_node(cur);
                self.entries[cur as usize].referenced = false;
                self.link_front(cur, from_active);
                self.sync_entry_lru_state(cur as usize);
                cur = prev_idx;
                continue;
            }
            *cursor = Some(self.pack_owner_cursor(prev_idx));
            return (
                self.detach_with_origin(cur)
                    .map(|(page, was_active)| (cur, page, was_active)),
                scanned,
                false,
                cleared_ref,
            );
        }
        *cursor = Some(self.pack_owner_cursor(cur));
        (None, scanned, cur == u64::MAX, cleared_ref)
    }

    /// Detach the coldest tail entry (Inactive -> Active -> Unevictable) for self-tests.
    fn detach_tail(&mut self) -> Option<(u64, Arc<PageCacheEntry>)> {
        let idx = if self.inactive_tail != u64::MAX {
            self.inactive_tail
        } else if self.active_tail != u64::MAX {
            self.active_tail
        } else if self.unevictable_tail != u64::MAX {
            self.unevictable_tail
        } else {
            return None;
        };
        self.detach(idx).map(|page| (idx, page))
    }

    /// Get the total number of tracked LRU entries (Active + Inactive + Unevictable).
    fn len(&self) -> usize {
        self.inactive_count + self.active_count + self.unevictable_count
    }
}

// ============================================================================
// Bounded Sharded Page Cache Index
// ============================================================================

const PAGE_CACHE_INDEX_BUCKETS: usize = 128;
const PAGE_CACHE_INDEX_BUCKET_SHIFT: u32 = 8; // 256 contiguous pages (1 MiB) per stripe
const PAGE_CACHE_INDEX_STRIPE_MASK: u64 = (1u64 << PAGE_CACHE_INDEX_BUCKET_SHIFT) - 1;

/// Sharded, allocation-fallible ordered page-cache index with a hard aggregate
/// retained-capacity cap across all buckets.
///
/// Keys are partitioned by `(inode_id, page_index >> 8)` across 128 sorted
/// buckets so both multi-file workloads and large single-file reads (such as
/// 141 MiB shared libraries) spread uniformly with O(1) tail appends and tiny
/// per-bucket binary searches, while `try_reserve_for_insert` trims idle bucket
/// slack whenever aggregate capacity would exceed the metadata budget.
/// Cache-line-isolated page-cache index bucket (`RwLock` per stripe shard so
/// readers and writers on disjoint stripes never contend on a global lock).
#[repr(align(64))]
struct ShardedIndexBucket {
    map: RwLock<FallibleOrderedMap<(InodeId, PageIndex), Arc<PageCacheEntry>>>,
}

impl ShardedIndexBucket {
    const fn new() -> Self {
        Self {
            map: RwLock::new(FallibleOrderedMap::new()),
        }
    }
}

/// Cache-line-isolated PFN-to-`(InodeId, PageIndex)` reverse lookup bucket for
/// O(1) `kcompactd` page-cache migration screening (leaf lock, never acquires
/// any index bucket or LRU lock).
#[repr(align(64))]
struct ShardedPfnBucket {
    map: RwLock<FallibleOrderedMap<u64, (InodeId, PageIndex)>>,
}

impl ShardedPfnBucket {
    const fn new() -> Self {
        Self {
            map: RwLock::new(FallibleOrderedMap::new()),
        }
    }
}

/// Sharded, allocation-fallible ordered page-cache index with per-bucket
/// `RwLock` concurrency, aggregate retained-capacity enforcement, and an O(1)
/// sharded PFN reverse lookup table.
///
/// Lock hierarchy:
/// 1. `grow_lock` (optional, cold capacity trim/grow path only)
/// 2. `buckets[b].map` (at most one index bucket at a time during normal ops;
///    trim scans use nonblocking `try_write` on other buckets)
/// 3. `GlobalPageCache::lru` (never acquires a blocking bucket lock)
/// 4. `pfn_buckets[p].map` (strictly leaf lock)
struct PageCacheIndex {
    buckets: [ShardedIndexBucket; PAGE_CACHE_INDEX_BUCKETS],
    pfn_buckets: [ShardedPfnBucket; PAGE_CACHE_INDEX_BUCKETS],
    grow_lock: Mutex<()>,
    total_len: AtomicUsize,
    total_capacity: AtomicUsize,
    #[cfg(test)]
    walk_visits: AtomicUsize,
    pfn_index_incomplete: AtomicBool,
}

impl PageCacheIndex {
    const fn new() -> Self {
        Self {
            buckets: [const { ShardedIndexBucket::new() }; PAGE_CACHE_INDEX_BUCKETS],
            pfn_buckets: [const { ShardedPfnBucket::new() }; PAGE_CACHE_INDEX_BUCKETS],
            grow_lock: Mutex::new(()),
            total_len: AtomicUsize::new(0),
            total_capacity: AtomicUsize::new(0),
            #[cfg(test)]
            walk_visits: AtomicUsize::new(0),
            pfn_index_incomplete: AtomicBool::new(false),
        }
    }

    #[inline]
    fn bucket_index_for_stripe(inode_id: InodeId, stripe: u64) -> usize {
        let inode_mix = inode_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let base = ((inode_mix ^ (inode_mix >> 32)) as usize) & (PAGE_CACHE_INDEX_BUCKETS - 1);
        base.wrapping_add(stripe as usize) & (PAGE_CACHE_INDEX_BUCKETS - 1)
    }

    #[inline]
    fn bucket_index(key: (InodeId, PageIndex)) -> usize {
        Self::bucket_index_for_stripe(key.0, key.1 >> PAGE_CACHE_INDEX_BUCKET_SHIFT)
    }

    #[inline]
    fn pfn_bucket_index(pfn: u64) -> usize {
        let mixed = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((mixed ^ (mixed >> 32)) as usize) & (PAGE_CACHE_INDEX_BUCKETS - 1)
    }

    #[inline]
    fn bucket(
        &self,
        bucket_idx: usize,
    ) -> &RwLock<FallibleOrderedMap<(InodeId, PageIndex), Arc<PageCacheEntry>>> {
        &self.buckets[bucket_idx].map
    }

    #[inline]
    fn bucket_for(
        &self,
        key: (InodeId, PageIndex),
    ) -> &RwLock<FallibleOrderedMap<(InodeId, PageIndex), Arc<PageCacheEntry>>> {
        &self.buckets[Self::bucket_index(key)].map
    }

    #[inline]
    fn len(&self) -> usize {
        self.total_len.load(Ordering::Acquire)
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.total_capacity.load(Ordering::Acquire)
    }

    #[inline]
    fn pfn_insert_best_effort(&self, pfn: u64, key: (InodeId, PageIndex)) {
        if pfn == 0 {
            return;
        }
        let b = Self::pfn_bucket_index(pfn);
        let mut guard = self.pfn_buckets[b].map.write();
        if guard.len() == guard.capacity() {
            let grow = guard.capacity().max(8).min(256);
            if guard.try_reserve_exact(grow).is_err() && guard.try_reserve_exact(1).is_err() {
                self.pfn_index_incomplete.store(true, Ordering::Release);
                return;
            }
        }
        if guard.try_insert(pfn, key).is_err() {
            self.pfn_index_incomplete.store(true, Ordering::Release);
        }
    }

    #[inline]
    fn pfn_remove(&self, pfn: u64, expected_key: (InodeId, PageIndex)) {
        if pfn == 0 {
            return;
        }
        let b = Self::pfn_bucket_index(pfn);
        let mut guard = self.pfn_buckets[b].map.write();
        if guard.get(&pfn).copied() == Some(expected_key) {
            let _ = guard.remove(&pfn);
            guard.release_empty_capacity();
        }
    }

    #[inline]
    fn pfn_migrate(&self, src_pfn: u64, dst_pfn: u64, key: (InodeId, PageIndex)) {
        self.pfn_remove(src_pfn, key);
        self.pfn_insert_best_effort(dst_pfn, key);
    }

    #[inline]
    fn try_lookup_pfn(&self, pfn: u64) -> Option<Option<(InodeId, PageIndex)>> {
        if pfn == 0 {
            return Some(None);
        }
        let b = Self::pfn_bucket_index(pfn);
        let guard = self.pfn_buckets[b].map.try_read()?;
        Some(guard.get(&pfn).copied())
    }

    #[inline]
    fn lookup_pfn(&self, pfn: u64) -> Option<(InodeId, PageIndex)> {
        if pfn == 0 {
            return None;
        }
        let b = Self::pfn_bucket_index(pfn);
        self.pfn_buckets[b].map.read().get(&pfn).copied()
    }

    #[inline]
    fn adjust_total_capacity(&self, old_cap: usize, new_cap: usize) {
        if new_cap > old_cap {
            self.total_capacity
                .fetch_add(new_cap - old_cap, Ordering::AcqRel);
        } else if old_cap > new_cap {
            self.total_capacity
                .fetch_sub(old_cap - new_cap, Ordering::AcqRel);
        }
    }

    /// Reserve capacity for inserting into bucket `b` while keeping aggregate
    /// retained capacity across all 128 buckets within `cap_limit` and performing
    /// heap allocation/deallocation strictly OUTSIDE bucket write locks.
    ///
    /// Caller MUST NOT hold any bucket lock or `lru` lock when calling.
    fn reserve_bucket_capacity_unlocked(&self, b: usize, max_pages: usize) -> bool {
        let _grow_guard = self.grow_lock.lock();
        let (bucket_len, bucket_cap) = {
            let guard = self.buckets[b].map.read();
            (guard.len(), guard.capacity())
        };
        if bucket_len < bucket_cap {
            return true;
        }
        if max_pages == 0 || self.len() >= max_pages {
            return false;
        }

        let cap_limit = if max_pages <= PAGE_CACHE_INDEX_BUCKETS {
            max_pages
        } else {
            max_pages.saturating_mul(2)
        };
        let desired = if max_pages <= PAGE_CACHE_INDEX_BUCKETS {
            1
        } else {
            bucket_cap
                .max(16)
                .min(256)
                .min(max_pages.saturating_sub(bucket_cap))
                .max(1)
        };

        let mut total_cap = self.capacity();
        if total_cap.saturating_add(desired) > cap_limit {
            for idx in 0..PAGE_CACHE_INDEX_BUCKETS {
                if idx == b {
                    continue;
                }
                if let Some(mut other) = self.buckets[idx].map.try_write() {
                    let old_cap = other.capacity();
                    if old_cap > 0 && other.is_empty() {
                        other.release_empty_capacity();
                        let new_cap = other.capacity();
                        self.adjust_total_capacity(old_cap, new_cap);
                    }
                }
            }
            total_cap = self.capacity();
        }

        if total_cap >= cap_limit {
            for idx in 0..PAGE_CACHE_INDEX_BUCKETS {
                if idx == b {
                    continue;
                }
                let Some((target_len, old_cap)) = self.buckets[idx]
                    .map
                    .try_read()
                    .map(|g| (g.len(), g.capacity()))
                else {
                    continue;
                };
                if old_cap <= target_len {
                    continue;
                }
                // Prepare exact trimmed backing strictly OUTSIDE the bucket lock.
                if let Ok(prepared) = FallibleOrderedMap::try_prepare_backing_exact(target_len) {
                    let retired = {
                        if let Some(mut other) = self.buckets[idx].map.try_write() {
                            let cur_cap = other.capacity();
                            if other.len() <= target_len && cur_cap > target_len {
                                match other.replace_backing_deferred(prepared) {
                                    Ok(old_backing) => {
                                        let new_cap = other.capacity();
                                        self.adjust_total_capacity(cur_cap, new_cap);
                                        Some(old_backing)
                                    }
                                    Err(unused) => Some(unused),
                                }
                            } else {
                                Some(prepared)
                            }
                        } else {
                            Some(prepared)
                        }
                    };
                    drop(retired);
                    total_cap = self.capacity();
                    if total_cap.saturating_add(desired) <= cap_limit {
                        break;
                    }
                }
            }
            total_cap = self.capacity();
        }

        let headroom = cap_limit.saturating_sub(total_cap);
        if headroom == 0 {
            return false;
        }
        let grow = desired.min(headroom).max(1);
        let target_cap = bucket_cap.saturating_add(grow);
        let prepared = FallibleOrderedMap::try_prepare_backing_exact(target_cap)
            .ok()
            .or_else(|| {
                if grow > 1 {
                    FallibleOrderedMap::try_prepare_backing_exact(bucket_cap.saturating_add(1)).ok()
                } else {
                    None
                }
            });
        let Some(prepared) = prepared else {
            return false;
        };
        let (ok, retired) = {
            let mut target = self.buckets[b].map.write();
            if target.len() < target.capacity() {
                (true, Some(prepared))
            } else {
                let cur_cap = target.capacity();
                match target.replace_backing_deferred(prepared) {
                    Ok(old_backing) => {
                        let new_cap = target.capacity();
                        self.adjust_total_capacity(cur_cap, new_cap);
                        (true, Some(old_backing))
                    }
                    Err(unused) => (false, Some(unused)),
                }
            }
        };
        drop(retired);
        ok
    }

    /// Fill one batch in ascending page order. A bucket repeats after 128
    /// stripes. Scan one cycle in file order, keeping the nearest hit from
    /// a later cycle only if all the remaining stripes in this one are empty.
    fn fill_inode_batch(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
        out: &mut [Option<Arc<PageCacheEntry>>],
    ) -> usize {
        if first > last || out.is_empty() || self.len() == 0 {
            return 0;
        }
        let start = first >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let end = (last >> PAGE_CACHE_INDEX_BUCKET_SHIFT)
            .min(start + PAGE_CACHE_INDEX_BUCKETS as u64 - 1);
        let mut later: Option<Arc<PageCacheEntry>> = None;
        for stripe in start..=end {
            let lo = first.max(stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT);
            let stripe_end = lo | PAGE_CACHE_INDEX_STRIPE_MASK;
            let bucket_idx = Self::bucket_index_for_stripe(inode_id, stripe);
            #[cfg(test)]
            self.walk_visits.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test probe count)
            let guard = self.buckets[bucket_idx].map.read();
            let mut hits = guard.range((inode_id, lo)..=(inode_id, last));
            let Some((&(_, index), page)) = hits.next() else {
                continue;
            };
            if index > stripe_end {
                if later.as_ref().is_none_or(|best| index < best.index) {
                    later = Some(Arc::clone(page));
                }
                continue;
            }
            out[0] = Some(Arc::clone(page));
            let mut count = 1;
            for (slot, (&(_, index), page)) in out[1..].iter_mut().zip(hits) {
                if index > stripe_end {
                    break;
                }
                *slot = Some(Arc::clone(page));
                count += 1;
            }
            return count;
        }
        if let Some(page) = later {
            out[0] = Some(page);
            return 1;
        }
        0
    }

    fn for_each_in_inode_range<F>(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
        mut f: F,
    ) where
        F: FnMut(PageIndex, &Arc<PageCacheEntry>),
    {
        if first > last || self.len() == 0 {
            return;
        }
        let first_stripe = first >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let last_stripe = last >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        if last_stripe - first_stripe < PAGE_CACHE_INDEX_BUCKETS as u64 {
            for stripe in first_stripe..=last_stripe {
                let stripe_lo = first.max(stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT);
                let stripe_hi = last
                    .min((stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT) | PAGE_CACHE_INDEX_STRIPE_MASK);
                let bucket_idx = Self::bucket_index_for_stripe(inode_id, stripe);
                let guard = self.buckets[bucket_idx].map.read();
                for (&(_, page_idx), page) in
                    guard.range((inode_id, stripe_lo)..=(inode_id, stripe_hi))
                {
                    f(page_idx, page);
                }
            }
        } else {
            for bucket in &self.buckets {
                let guard = bucket.map.read();
                if guard.is_empty() {
                    continue;
                }
                for (&(_, page_idx), page) in guard.range((inode_id, first)..=(inode_id, last)) {
                    f(page_idx, page);
                }
            }
        }
    }
}

/// Cache-line-isolated weak-reference overflow bucket for detached `MAP_SHARED`
/// pages. Never holds strong references (so physical frames still free the
/// instant the last `SharedFilePages` drops) and guarantees every `MAP_SHARED`,
/// `read(2)`, `write(2)`, and `truncate(2)` path observes the single canonical
/// physical frame even when `PAGE_CACHE` is saturated.
#[repr(align(64))]
struct ShardedDetachedBucket {
    map: RwLock<FallibleOrderedMap<(InodeId, PageIndex), Weak<PageCacheEntry>>>,
}

impl ShardedDetachedBucket {
    const fn new() -> Self {
        Self {
            map: RwLock::new(FallibleOrderedMap::new()),
        }
    }
}

/// Sharded weak-reference side index for detached `MAP_SHARED` overflow pages.
///
/// Lock hierarchy: strictly below `PageCacheIndex::buckets[b]` and never
/// acquires `index`, `lru`, or `pfn_buckets`.
struct DetachedPageIndex {
    buckets: [ShardedDetachedBucket; PAGE_CACHE_INDEX_BUCKETS],
    total_slots: AtomicUsize,
}

impl DetachedPageIndex {
    const fn new() -> Self {
        Self {
            buckets: [const { ShardedDetachedBucket::new() }; PAGE_CACHE_INDEX_BUCKETS],
            total_slots: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn has_slots(&self) -> bool {
        self.total_slots.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn bucket(
        &self,
        bucket_idx: usize,
    ) -> &RwLock<FallibleOrderedMap<(InodeId, PageIndex), Weak<PageCacheEntry>>> {
        &self.buckets[bucket_idx].map
    }

    #[inline]
    fn find_live(&self, key: (InodeId, PageIndex)) -> Option<Arc<PageCacheEntry>> {
        if !self.has_slots() {
            return None;
        }
        let b = PageCacheIndex::bucket_index(key);
        let expired = {
            let guard = self.buckets[b].map.read();
            match guard.get(&key) {
                Some(weak) => {
                    if let Some(page) = weak.upgrade() {
                        return Some(page);
                    }
                    true
                }
                None => false,
            }
        };
        if expired {
            if let Some(mut guard) = self.buckets[b].map.try_write() {
                if guard.get(&key).is_some_and(|w| w.strong_count() == 0) {
                    let _ = guard.remove(&key);
                    self.total_slots.fetch_sub(1, Ordering::AcqRel);
                    guard.release_empty_capacity();
                }
            }
        }
        None
    }

    /// Prune expired weak entries in bucket `b` and, if still at capacity,
    /// fallibly grow the bucket strictly outside `PageCacheIndex` locks.
    fn ensure_bucket_space(&self, b: usize) -> bool {
        let mut guard = self.buckets[b].map.write();
        if guard.len() < guard.capacity() {
            return true;
        }
        let before = guard.len();
        guard.retain(|_, weak| weak.strong_count() > 0);
        let removed = before.saturating_sub(guard.len());
        if removed > 0 {
            self.total_slots.fetch_sub(removed, Ordering::AcqRel);
        }
        if guard.len() < guard.capacity() {
            return true;
        }
        let grow = guard.capacity().max(16).min(256);
        if guard.try_reserve_exact(grow).is_ok() {
            return true;
        }
        guard.try_reserve_exact(1).is_ok()
    }

    fn remove_if_ptr_eq(&self, key: (InodeId, PageIndex), page: &Arc<PageCacheEntry>) {
        if !self.has_slots() {
            return;
        }
        let b = PageCacheIndex::bucket_index(key);
        let mut guard = self.buckets[b].map.write();
        // Only remove a live entry if this caller holds the sole strong ref;
        // another waiter on `page.lock_io()` may still retry and succeed.
        let should_remove = guard.get(&key).is_some_and(|w| {
            w.strong_count() == 0
                || (Arc::strong_count(page) == 1 && core::ptr::eq(w.as_ptr(), Arc::as_ptr(page)))
        });
        if should_remove {
            let _ = guard.remove(&key);
            self.total_slots.fetch_sub(1, Ordering::AcqRel);
            guard.release_empty_capacity();
        }
    }

    /// Scan one detached bucket for the first live entry of `inode_id` in
    /// `[lo..=hi]`, bulk-pruning any expired weak run encountered so repeated
    /// range walks never rescan dead slots.
    fn first_live_in_bucket(
        &self,
        bucket_idx: usize,
        inode_id: InodeId,
        lo: PageIndex,
        hi: PageIndex,
    ) -> Option<(PageIndex, Arc<PageCacheEntry>)> {
        if lo > hi {
            return None;
        }
        let mut hit: Option<(PageIndex, Arc<PageCacheEntry>)> = None;
        let mut dead_bounds: Option<(PageIndex, PageIndex)> = None;
        {
            let guard = self.buckets[bucket_idx].map.read();
            if guard.is_empty() {
                return None;
            }
            for (&(_, page_idx), weak) in guard.range((inode_id, lo)..=(inode_id, hi)) {
                if let Some(page) = weak.upgrade() {
                    hit = Some((page_idx, page));
                    break;
                }
                dead_bounds = match dead_bounds {
                    Some((d_lo, _)) => Some((d_lo, page_idx)),
                    None => Some((page_idx, page_idx)),
                };
            }
        }
        if let Some((d_lo, d_hi)) = dead_bounds {
            let mut guard = self.buckets[bucket_idx].map.write();
            let removed = guard.retain_range((inode_id, d_lo)..=(inode_id, d_hi), |_, w| {
                w.strong_count() > 0
            });
            if removed > 0 {
                self.total_slots.fetch_sub(removed, Ordering::AcqRel);
                guard.release_empty_capacity();
            }
        }
        hit
    }

    fn next_inode_page(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> Option<(PageIndex, Arc<PageCacheEntry>)> {
        if first > last || !self.has_slots() {
            return None;
        }
        // Always probe `first_stripe` first in order so sequential walks over a
        // dense detached prefix finish in O(log n) on one bucket without ever
        // falling into the all-bucket scan.
        let first_stripe = first >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let first_stripe_hi = last
            .min((first_stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT) | PAGE_CACHE_INDEX_STRIPE_MASK);
        let first_bucket = PageCacheIndex::bucket_index_for_stripe(inode_id, first_stripe);
        if let Some(hit) = self.first_live_in_bucket(first_bucket, inode_id, first, first_stripe_hi)
        {
            return Some(hit);
        }
        let Some(next_lo) = first_stripe_hi.checked_add(1) else {
            return None;
        };
        if next_lo > last {
            return None;
        }
        let next_stripe = next_lo >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let last_stripe = last >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        if last_stripe - next_stripe < PAGE_CACHE_INDEX_BUCKETS as u64 {
            for stripe in next_stripe..=last_stripe {
                let stripe_lo = next_lo.max(stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT);
                let stripe_hi = last
                    .min((stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT) | PAGE_CACHE_INDEX_STRIPE_MASK);
                let bucket_idx = PageCacheIndex::bucket_index_for_stripe(inode_id, stripe);
                if let Some(hit) =
                    self.first_live_in_bucket(bucket_idx, inode_id, stripe_lo, stripe_hi)
                {
                    return Some(hit);
                }
            }
            None
        } else {
            let mut best: Option<(PageIndex, Arc<PageCacheEntry>)> = None;
            for bucket_idx in 0..PAGE_CACHE_INDEX_BUCKETS {
                let hi = match best {
                    Some((best_idx, _)) => match best_idx.checked_sub(1) {
                        Some(bound) if bound >= next_lo => bound,
                        _ => break,
                    },
                    None => last,
                };
                if let Some((page_idx, page)) =
                    self.first_live_in_bucket(bucket_idx, inode_id, next_lo, hi)
                {
                    best = Some((page_idx, page));
                }
            }
            best
        }
    }

    fn retire_inode(&self, inode_id: InodeId) {
        if !self.has_slots() {
            return;
        }
        let key_range = (inode_id, 0)..=(inode_id, u64::MAX);
        for bucket in &self.buckets {
            {
                let guard = bucket.map.read();
                if guard.is_empty() || guard.range(key_range.clone()).next().is_none() {
                    continue;
                }
            }
            let mut guard = bucket.map.write();
            let removed = guard.remove_range(key_range.clone());
            if removed > 0 {
                self.total_slots.fetch_sub(removed, Ordering::AcqRel);
                guard.release_empty_capacity();
            }
        }
    }
}

// ============================================================================
// Global Page Cache
// ============================================================================

/// Fixed per-call scan budget for `shrink_owner` so a cgroup at `memory.max`
/// never walks `3 * global_resident` foreign pages on a single cache miss
/// (`#455 mm-alloc-cache-6`).
const OWNER_SHRINK_SCAN_BUDGET: usize = 1024;

/// Per-page metadata allowance reserved for `OwnerLruTracker` overflow entries
/// inside [`PAGE_CACHE_METADATA_BYTES_PER_PAGE`], keeping the overflow table
/// strictly within the cache's declared `PageCacheMeta` budget.
const OWNER_LRU_OVERFLOW_BYTES_PER_PAGE: usize = 16;

/// Number of direct-indexed lock-free cgroup owner slots (`cgroup_id < 64`).
/// Higher cgroup IDs spill into the budget-bounded overflow table.
const OWNER_LRU_INLINE_SLOTS: usize = 64;

const OWNER_CURSOR_NONE_U64: u64 = u64::MAX;
const OWNER_REM_NONE_U32: u32 = u32::MAX;
const OWNER_FLAG_IN_ACTIVE: u8 = 1 << 0;
const OWNER_FLAG_ACTIVE_CLEARED_REF: u8 = 1 << 1;
const OWNER_FLAG_ACTIVE_SECOND_PASS: u8 = 1 << 2;
const OWNER_FLAG_IN_UNEVICTABLE: u8 = 1 << 3;
const OWNER_FLAG_FULL_SWEEP_NO_PROGRESS: u8 = 1 << 4;

/// Compact persistent per-owner LRU scan state (16 bytes).
///
/// Only one scan phase (`Inactive`, `Active`, or `Unevictable`) is ever active
/// at a time, so a single `(cursor_raw, rem_raw, flags)` tuple tracks all three
/// phases with sentinel values instead of wide `Option<u64/usize>` tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OwnerLruCursors {
    cursor_raw: u64,
    rem_raw: u32,
    flags: u8,
}

impl OwnerLruCursors {
    const fn reset() -> Self {
        Self {
            cursor_raw: OWNER_CURSOR_NONE_U64,
            rem_raw: OWNER_REM_NONE_U32,
            flags: OWNER_FLAG_FULL_SWEEP_NO_PROGRESS,
        }
    }

    #[inline]
    fn from_state(
        cursor: Option<u64>,
        rem: Option<usize>,
        in_active_phase: bool,
        active_cleared_ref: bool,
        active_second_pass: bool,
        in_unevictable_phase: bool,
        full_sweep_without_progress: bool,
    ) -> Self {
        let mut flags = 0u8;
        if in_active_phase {
            flags |= OWNER_FLAG_IN_ACTIVE;
        }
        if active_cleared_ref {
            flags |= OWNER_FLAG_ACTIVE_CLEARED_REF;
        }
        if active_second_pass {
            flags |= OWNER_FLAG_ACTIVE_SECOND_PASS;
        }
        if in_unevictable_phase {
            flags |= OWNER_FLAG_IN_UNEVICTABLE;
        }
        if full_sweep_without_progress {
            flags |= OWNER_FLAG_FULL_SWEEP_NO_PROGRESS;
        }
        Self {
            cursor_raw: cursor.unwrap_or(OWNER_CURSOR_NONE_U64),
            rem_raw: rem
                .map(|r| r.min((OWNER_REM_NONE_U32 - 1) as usize) as u32)
                .unwrap_or(OWNER_REM_NONE_U32),
            flags,
        }
    }

    #[inline]
    fn cursor(self) -> Option<u64> {
        (self.cursor_raw != OWNER_CURSOR_NONE_U64).then_some(self.cursor_raw)
    }

    #[inline]
    fn rem(self) -> Option<usize> {
        (self.rem_raw != OWNER_REM_NONE_U32).then_some(self.rem_raw as usize)
    }

    #[inline]
    fn in_active_phase(self) -> bool {
        (self.flags & OWNER_FLAG_IN_ACTIVE) != 0
    }

    #[inline]
    fn active_cleared_ref(self) -> bool {
        (self.flags & OWNER_FLAG_ACTIVE_CLEARED_REF) != 0
    }

    #[inline]
    fn active_second_pass(self) -> bool {
        (self.flags & OWNER_FLAG_ACTIVE_SECOND_PASS) != 0
    }

    #[inline]
    fn in_unevictable_phase(self) -> bool {
        (self.flags & OWNER_FLAG_IN_UNEVICTABLE) != 0
    }

    #[inline]
    fn full_sweep_without_progress(self) -> bool {
        (self.flags & OWNER_FLAG_FULL_SWEEP_NO_PROGRESS) != 0
    }
}

#[derive(Clone, Copy)]
struct OwnerLruCursorEntry {
    cursors: OwnerLruCursors,
    /// Monotonic version bumped on EVERY cursor commit and EVERY last-page
    /// reset so neither a delayed concurrent scanner nor an eviction of the
    /// owner's last page can overwrite newer cursor state.
    cursor_gen: u64,
}

impl OwnerLruCursorEntry {
    const fn new(cursor_gen: u64) -> Self {
        Self {
            cursors: OwnerLruCursors::reset(),
            cursor_gen,
        }
    }
}

struct OwnerLruSlot {
    resident_pages: AtomicUsize,
    cursor: Mutex<OwnerLruCursorEntry>,
}

impl OwnerLruSlot {
    const fn new() -> Self {
        Self {
            resident_pages: AtomicUsize::new(0),
            cursor: Mutex::new(OwnerLruCursorEntry::new(0)),
        }
    }
}

const OWNER_LRU_EXACT_SPILL_SLOTS: usize = 64;
const OWNER_LRU_BLOOM_WORDS: usize = 16;

#[derive(Clone, Copy)]
struct OwnerLruOverflowEntry {
    resident_pages: usize,
    cursor: OwnerLruCursorEntry,
}

impl OwnerLruOverflowEntry {
    const fn empty() -> Self {
        Self {
            resident_pages: 0,
            cursor: OwnerLruCursorEntry::new(0),
        }
    }
}

struct OwnerLruOverflowState {
    entries: Vec<(u64, OwnerLruOverflowEntry)>,
    /// Static zero-allocation exact spill table for up to
    /// [`OWNER_LRU_EXACT_SPILL_SLOTS`] overflow owners when `entries` hits its
    /// per-page heap budget or host OOM, preserving exact zero-resident
    /// short-circuiting and per-owner bounded cursors with zero Bloom collisions.
    untracked_exact: [(u64, OwnerLruOverflowEntry); OWNER_LRU_EXACT_SPILL_SLOTS],
    untracked_exact_slots_used: usize,
    next_cursor_gen: u64,
}

impl OwnerLruOverflowState {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            untracked_exact: [(0, OwnerLruOverflowEntry::empty()); OWNER_LRU_EXACT_SPILL_SLOTS],
            untracked_exact_slots_used: 0,
            next_cursor_gen: 1,
        }
    }

    #[inline]
    fn alloc_cursor_gen(&mut self) -> u64 {
        let gen = self.next_cursor_gen;
        self.next_cursor_gen = self.next_cursor_gen.wrapping_add(1).max(1);
        gen
    }

    #[inline]
    fn find_exact_spill(&self, owner: u64) -> Option<usize> {
        if self.untracked_exact_slots_used == 0 {
            return None;
        }
        self.untracked_exact
            .iter()
            .position(|(k, e)| *k == owner && e.resident_pages > 0)
    }

    #[inline]
    fn find_free_exact_spill(&self) -> Option<usize> {
        if self.untracked_exact_slots_used >= OWNER_LRU_EXACT_SPILL_SLOTS {
            return None;
        }
        self.untracked_exact
            .iter()
            .position(|(_, e)| e.resident_pages == 0)
    }
}

/// Per-owner resident page counters and persistent LRU scan cursors
/// (`#455 mm-alloc-cache-6`).
///
/// Lock order: strictly leaf locks below `PageCacheIndex` buckets and `LruList`.
/// Neither `inline[i].cursor` nor `overflow` is EVER held across heap
/// allocation or deallocation, preventing recursive reclaim deadlocks during
/// slab refill / cgroup reparenting.
struct OwnerLruTracker {
    inline: [OwnerLruSlot; OWNER_LRU_INLINE_SLOTS],
    overflow: Mutex<OwnerLruOverflowState>,
    /// Hard cap on total simultaneously live overflow Vec capacity (active
    /// backing Vec + any in-flight growth / pending drop Vecs) so peak heap
    /// usage never exceeds `max_pages * OWNER_LRU_OVERFLOW_BYTES_PER_PAGE`.
    max_total_overflow_entries: usize,
    /// Per-Vec capacity ceiling (`max_total_overflow_entries / 2`) so growing
    /// an existing table up to the ceiling still fits old + new allocations
    /// simultaneously within `max_total_overflow_entries`.
    max_single_overflow_entries: usize,
    /// Atomic sum of capacities across `overflow.entries` and all in-flight
    /// growth / pending-drop Vecs.
    overflow_live_capacity: AtomicUsize,
    /// Combined atomic count of resident pages across BOTH `overflow.entries`
    /// and `overflow.untracked_exact` (updated under `overflow.lock()`), so the
    /// lock-free single-owner zero-resident fast path can never observe a torn
    /// `(vec == 0, spill == 0)` snapshot across concurrent vec/spill transitions.
    overflow_exact_total: AtomicUsize,
    /// Number of currently resident overflow-owned pages that spilled beyond
    /// BOTH `overflow.entries` AND all 64 static `untracked_exact` slots.
    /// Zero in all normal and budget-exhaustion workloads up to 64 spilled
    /// owners; while `> 0`, owners matching all 4 probes of
    /// `untracked_owner_bloom` use bounded fallback reclaim.
    overflow_untracked_bloom_pages: AtomicUsize,
    /// 1024-bit 4-probe lock-free bloom filter recording overflow owner IDs
    /// that spilled beyond `untracked_exact` (mutated strictly under
    /// `overflow` lock so clearing on `overflow_untracked_bloom_pages == 0`
    /// never races a new fallback).
    untracked_owner_bloom: [AtomicU64; OWNER_LRU_BLOOM_WORDS],
    /// Active insert/reparent count + monotonic completion epoch so
    /// multi-cgroup zero-resident short-circuits (`shrink_subtree*`) can never
    /// observe a transient all-zero snapshot across either a concurrent
    /// reparent OR a concurrent `insert(B)` + `remove(A)` interleaving.
    mutation_active: AtomicUsize,
    mutation_epoch: AtomicU64,
    /// Seqlock counter (odd while `transfer_owner_no_alloc` atomically updates
    /// destination count, page ownership, and source count during reparenting;
    /// even otherwise) so `resident_pages()` readers never observe a double-
    /// counted intermediate state where both `from` and `to` count the same page.
    transfer_seq: AtomicU64,
}

struct OwnerMutationGuard<'a>(&'a OwnerLruTracker);

impl Drop for OwnerMutationGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.end_mutation();
    }
}

impl OwnerLruTracker {
    fn new(max_pages: u64) -> Self {
        let entry_bytes = core::mem::size_of::<(u64, OwnerLruOverflowEntry)>().max(1);
        let budget_bytes = (max_pages as usize).saturating_mul(OWNER_LRU_OVERFLOW_BYTES_PER_PAGE);
        let max_total_overflow_entries = budget_bytes / entry_bytes;
        let max_single_overflow_entries = max_total_overflow_entries / 2;
        Self {
            inline: [const { OwnerLruSlot::new() }; OWNER_LRU_INLINE_SLOTS],
            overflow: Mutex::new(OwnerLruOverflowState::new()),
            max_total_overflow_entries,
            max_single_overflow_entries,
            overflow_live_capacity: AtomicUsize::new(0),
            overflow_exact_total: AtomicUsize::new(0),
            overflow_untracked_bloom_pages: AtomicUsize::new(0),
            untracked_owner_bloom: [const { AtomicU64::new(0) }; OWNER_LRU_BLOOM_WORDS],
            mutation_active: AtomicUsize::new(0),
            mutation_epoch: AtomicU64::new(0),
            transfer_seq: AtomicU64::new(0),
        }
    }

    #[inline]
    fn try_reserve_overflow_cap(&self, delta: usize) -> bool {
        self.overflow_live_capacity
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(delta)?;
                (next <= self.max_total_overflow_entries).then_some(next)
            })
            .is_ok()
    }

    #[inline]
    fn bloom_probes(owner: u64) -> [(usize, u64); 4] {
        let mut h1 = owner.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h1 = (h1 ^ (h1 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h1 ^= h1 >> 27;
        let mut h2 = owner
            .wrapping_add(0xD1B5_4A32_D192_ED03)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        h2 = (h2 ^ (h2 >> 31)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h2 ^= h2 >> 29;
        let p = |v: u64| -> (usize, u64) {
            let idx = (v as usize) & (OWNER_LRU_BLOOM_WORDS * 64 - 1);
            (idx >> 6, 1u64 << (idx & 63))
        };
        [p(h1), p(h1 >> 16), p(h2), p(h2 >> 16)]
    }

    #[inline]
    fn bloom_may_contain(&self, owner: u64) -> bool {
        if self.overflow_untracked_bloom_pages.load(Ordering::Acquire) == 0 {
            return false;
        }
        Self::bloom_probes(owner)
            .into_iter()
            .all(|(w, b)| (self.untracked_owner_bloom[w].load(Ordering::Acquire) & b) != 0)
    }

    #[inline]
    fn record_spilled_overflow_owner(&self, owner: u64) -> OwnerTrackKind {
        let mut state = self.overflow.lock();
        // If another thread already inserted `owner` into `state.entries` while
        // our growth/reservation attempt ran, keep all of `owner`'s pages in
        // `state.entries` so an owner never splits across `entries` and
        // `untracked_exact`.
        if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            state.entries[idx].1.resident_pages =
                state.entries[idx].1.resident_pages.saturating_add(1);
            // lint-fetch-add: allow (bounded by page-cache resident pages)
            self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
            return OwnerTrackKind::OverflowVec;
        }
        if let Some(idx) = state.find_exact_spill(owner) {
            state.untracked_exact[idx].1.resident_pages = state.untracked_exact[idx]
                .1
                .resident_pages
                .saturating_add(1);
            // lint-fetch-add: allow (bounded by page-cache resident pages)
            self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
            return OwnerTrackKind::UntrackedExact;
        }
        if !self.bloom_may_contain(owner) {
            if let Some(free_idx) = state.find_free_exact_spill() {
                let gen = state.alloc_cursor_gen();
                state.untracked_exact[free_idx] = (
                    owner,
                    OwnerLruOverflowEntry {
                        resident_pages: 1,
                        cursor: OwnerLruCursorEntry::new(gen),
                    },
                );
                state.untracked_exact_slots_used += 1;
                // lint-fetch-add: allow (bounded by page-cache resident pages)
                self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                return OwnerTrackKind::UntrackedExact;
            }
        }
        for (w, b) in Self::bloom_probes(owner) {
            self.untracked_owner_bloom[w].fetch_or(b, Ordering::Release);
        }
        let bloom_pages = &self.overflow_untracked_bloom_pages;
        // lint-fetch-add: allow (bounded by page-cache resident pages)
        bloom_pages.fetch_add(1, Ordering::AcqRel);
        OwnerTrackKind::UntrackedBloom
    }

    #[inline]
    fn remove_bloom_overflow_page_locked(&self) {
        let prev = self
            .overflow_untracked_bloom_pages
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                Some(c.saturating_sub(1))
            })
            .unwrap_or(0);
        if prev <= 1 && self.overflow_untracked_bloom_pages.load(Ordering::Acquire) == 0 {
            for word in &self.untracked_owner_bloom {
                word.store(0, Ordering::Release);
            }
        }
    }

    #[inline]
    fn remove_exact_spill_locked(&self, state: &mut OwnerLruOverflowState, owner: u64) {
        if let Some(idx) = state.find_exact_spill(owner) {
            let entry = &mut state.untracked_exact[idx].1;
            if entry.resident_pages > 0 {
                entry.resident_pages -= 1;
                let _ = self.overflow_exact_total.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| Some(c.saturating_sub(1)),
                );
            }
            if entry.resident_pages == 0 {
                state.untracked_exact[idx] = (0, OwnerLruOverflowEntry::empty());
                state.untracked_exact_slots_used =
                    state.untracked_exact_slots_used.saturating_sub(1);
            }
        }
    }

    #[inline]
    fn begin_mutation(&self) -> OwnerMutationGuard<'_> {
        // lint-fetch-add: allow (active insert/reparent nesting count)
        self.mutation_active.fetch_add(1, Ordering::AcqRel);
        OwnerMutationGuard(self)
    }

    #[inline]
    fn end_mutation(&self) {
        // Bump epoch BEFORE clearing `mutation_active` so observers checking
        // `(active0 == 0 && active1 == 0 && epoch0 == epoch1)` can never miss
        // an insert or reparent that overlapped their multi-owner scan.
        // lint-fetch-add: allow (monotonic insert/reparent completion epoch)
        self.mutation_epoch.fetch_add(1, Ordering::AcqRel);
        self.mutation_active.fetch_sub(1, Ordering::AcqRel);
    }

    /// Pre-grow `self.overflow.entries` outside all bucket/tracker locks so a
    /// subsequent [`Self::on_insert_no_alloc`] under `bucket.map.read()` can
    /// commit a reparented destination owner without allocating and without
    /// exposing any speculative resident count before validation succeeds.
    #[inline]
    fn prepare_overflow_capacity_unlocked(&self, owner: u64) {
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            return;
        }
        loop {
            let needed_cap = {
                let state = self.overflow.lock();
                if state
                    .entries
                    .binary_search_by_key(&owner, |(k, _)| *k)
                    .is_ok()
                    || state.find_exact_spill(owner).is_some()
                    || state.entries.len() < state.entries.capacity()
                    || state.entries.len() >= self.max_single_overflow_entries
                {
                    return;
                }
                state
                    .entries
                    .len()
                    .saturating_mul(2)
                    .max(8)
                    .min(self.max_single_overflow_entries)
            };
            if !self.try_reserve_overflow_cap(needed_cap) {
                return;
            }
            let mut grown: Vec<(u64, OwnerLruOverflowEntry)> = Vec::new();
            if grown.try_reserve_exact(needed_cap).is_err() {
                self.overflow_live_capacity
                    .fetch_sub(needed_cap, Ordering::AcqRel);
                return;
            }
            let actual_cap = grown.capacity();
            if actual_cap > self.max_single_overflow_entries
                || (actual_cap > needed_cap
                    && !self.try_reserve_overflow_cap(actual_cap - needed_cap))
            {
                drop(grown);
                self.overflow_live_capacity
                    .fetch_sub(needed_cap, Ordering::AcqRel);
                return;
            }
            let to_drop = {
                let mut state = self.overflow.lock();
                if grown.capacity() > state.entries.capacity()
                    && grown.capacity() >= state.entries.len()
                {
                    grown.extend_from_slice(&state.entries);
                    core::mem::replace(&mut state.entries, grown)
                } else {
                    grown
                }
            };
            let to_drop_cap = to_drop.capacity();
            drop(to_drop);
            if to_drop_cap > 0 {
                self.overflow_live_capacity
                    .fetch_sub(to_drop_cap, Ordering::AcqRel);
            }
        }
    }

    #[inline]
    fn insert_overflow_no_alloc_locked(
        &self,
        state: &mut OwnerLruOverflowState,
        owner: u64,
    ) -> OwnerTrackKind {
        match state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            Ok(idx) => {
                state.entries[idx].1.resident_pages =
                    state.entries[idx].1.resident_pages.saturating_add(1);
                // lint-fetch-add: allow (bounded by page-cache resident pages)
                self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                OwnerTrackKind::OverflowVec
            }
            Err(idx) => {
                if let Some(spill_idx) = state.find_exact_spill(owner) {
                    state.untracked_exact[spill_idx].1.resident_pages = state.untracked_exact
                        [spill_idx]
                        .1
                        .resident_pages
                        .saturating_add(1);
                    // lint-fetch-add: allow (bounded by page-cache resident pages)
                    self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                    return OwnerTrackKind::UntrackedExact;
                }
                if state.entries.len() < state.entries.capacity() {
                    let gen = state.alloc_cursor_gen();
                    let fresh = OwnerLruOverflowEntry {
                        resident_pages: 1,
                        cursor: OwnerLruCursorEntry::new(gen),
                    };
                    state.entries.insert(idx, (owner, fresh));
                    // lint-fetch-add: allow (bounded by page-cache resident pages)
                    self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                    return OwnerTrackKind::OverflowVec;
                }
                if !self.bloom_may_contain(owner) {
                    if let Some(free_idx) = state.find_free_exact_spill() {
                        let gen = state.alloc_cursor_gen();
                        state.untracked_exact[free_idx] = (
                            owner,
                            OwnerLruOverflowEntry {
                                resident_pages: 1,
                                cursor: OwnerLruCursorEntry::new(gen),
                            },
                        );
                        state.untracked_exact_slots_used += 1;
                        // lint-fetch-add: allow (bounded by page-cache resident pages)
                        self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                        return OwnerTrackKind::UntrackedExact;
                    }
                }
                for (w, b) in Self::bloom_probes(owner) {
                    self.untracked_owner_bloom[w].fetch_or(b, Ordering::Release);
                }
                let bloom_pages = &self.overflow_untracked_bloom_pages;
                // lint-fetch-add: allow (bounded by page-cache resident pages)
                bloom_pages.fetch_add(1, Ordering::AcqRel);
                OwnerTrackKind::UntrackedBloom
            }
        }
    }

    #[inline]
    fn remove_overflow_no_drop_locked(
        &self,
        state: &mut OwnerLruOverflowState,
        owner: u64,
        kind: OwnerTrackKind,
    ) -> Option<Vec<(u64, OwnerLruOverflowEntry)>> {
        match kind {
            OwnerTrackKind::InlineOrNone => None,
            OwnerTrackKind::UntrackedBloom => {
                self.remove_bloom_overflow_page_locked();
                None
            }
            OwnerTrackKind::UntrackedExact => {
                self.remove_exact_spill_locked(state, owner);
                None
            }
            OwnerTrackKind::OverflowVec => {
                if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
                    let entry = &mut state.entries[idx].1;
                    if entry.resident_pages > 0 {
                        entry.resident_pages -= 1;
                        let _ = self.overflow_exact_total.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |c| Some(c.saturating_sub(1)),
                        );
                    }
                    if entry.resident_pages == 0 {
                        state.entries.remove(idx);
                        if state.entries.is_empty() && state.entries.capacity() > 0 {
                            return Some(core::mem::take(&mut state.entries));
                        }
                    }
                }
                None
            }
        }
    }

    #[inline]
    fn release_retired_overflow_vec(&self, retired: Option<Vec<(u64, OwnerLruOverflowEntry)>>) {
        if let Some(v) = retired {
            let freed_cap = v.capacity();
            drop(v);
            if freed_cap > 0 {
                self.overflow_live_capacity
                    .fetch_sub(freed_cap, Ordering::AcqRel);
            }
        }
    }

    /// Atomically transfer one resident page count from `from` (`old_kind`) to
    /// `to` while publishing page ownership via `publish_owner(new_kind)`, with
    /// zero heap allocation or deallocation.
    ///
    /// Serialized by `GlobalPageCache::reparent_lock` and wrapped in
    /// `self.transfer_seq` so concurrent `resident_pages()` readers never
    /// observe a double-counted intermediate snapshot where both `from` and
    /// `to` count the same page. Returns any emptied overflow Vec for the
    /// caller to drop via [`Self::release_retired_overflow_vec`] strictly
    /// outside all locks.
    #[inline]
    fn transfer_owner_no_alloc(
        &self,
        from: u64,
        old_kind: OwnerTrackKind,
        to: u64,
        publish_owner: impl FnOnce(OwnerTrackKind),
    ) -> Option<Vec<(u64, OwnerLruOverflowEntry)>> {
        // lint-fetch-add: allow (seqlock begin, serialized by reparent_lock)
        self.transfer_seq.fetch_add(1, Ordering::AcqRel);
        let from_inline = from < OWNER_LRU_INLINE_SLOTS as u64;
        let to_inline = to < OWNER_LRU_INLINE_SLOTS as u64;
        let retired = if !from_inline && !to_inline {
            let mut state = self.overflow.lock();
            let new_kind = self.insert_overflow_no_alloc_locked(&mut state, to);
            publish_owner(new_kind);
            self.remove_overflow_no_drop_locked(&mut state, from, old_kind)
        } else {
            let new_kind = if to_inline {
                self.inline[to as usize]
                    .resident_pages
                    .fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (bounded by page-cache resident pages)
                OwnerTrackKind::InlineOrNone
            } else {
                let mut state = self.overflow.lock();
                self.insert_overflow_no_alloc_locked(&mut state, to)
            };
            publish_owner(new_kind);
            if from_inline {
                let slot = &self.inline[from as usize];
                let prev = slot
                    .resident_pages
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                        Some(c.saturating_sub(1))
                    })
                    .unwrap_or(0);
                if prev <= 1 {
                    let mut guard = slot.cursor.lock();
                    guard.cursors = OwnerLruCursors::reset();
                    guard.cursor_gen = guard.cursor_gen.wrapping_add(1);
                }
                None
            } else {
                let mut state = self.overflow.lock();
                self.remove_overflow_no_drop_locked(&mut state, from, old_kind)
            }
        };
        // lint-fetch-add: allow (seqlock end, serialized by reparent_lock)
        self.transfer_seq.fetch_add(1, Ordering::Release);
        retired
    }

    /// Record one resident page for `owner` and return the exact storage
    /// bucket (`OwnerTrackKind`) to pack into `PageCacheEntry::owner_cgroup_id`.
    #[inline]
    fn on_insert(&self, owner: u64) -> OwnerTrackKind {
        let _mutation = self.begin_mutation();
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            self.inline[owner as usize]
                .resident_pages
                .fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (bounded by page-cache resident pages)
            return OwnerTrackKind::InlineOrNone;
        }
        loop {
            let needed_cap = {
                let mut state = self.overflow.lock();
                match state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
                    Ok(idx) => {
                        state.entries[idx].1.resident_pages =
                            state.entries[idx].1.resident_pages.saturating_add(1);
                        // lint-fetch-add: allow (bounded by page-cache resident pages)
                        self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                        return OwnerTrackKind::OverflowVec;
                    }
                    Err(idx) => {
                        // Never split one owner across both `entries` and
                        // `untracked_exact` (which would leave two cursors).
                        if let Some(spill_idx) = state.find_exact_spill(owner) {
                            state.untracked_exact[spill_idx].1.resident_pages = state
                                .untracked_exact[spill_idx]
                                .1
                                .resident_pages
                                .saturating_add(1);
                            // lint-fetch-add: allow (bounded by page-cache resident pages)
                            self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                            return OwnerTrackKind::UntrackedExact;
                        }
                        if state.entries.len() < state.entries.capacity() {
                            let gen = state.alloc_cursor_gen();
                            let fresh = OwnerLruOverflowEntry {
                                resident_pages: 1,
                                cursor: OwnerLruCursorEntry::new(gen),
                            };
                            state.entries.insert(idx, (owner, fresh));
                            // lint-fetch-add: allow (bounded by page-cache resident pages)
                            self.overflow_exact_total.fetch_add(1, Ordering::AcqRel);
                            return OwnerTrackKind::OverflowVec;
                        }
                        if state.entries.len() >= self.max_single_overflow_entries {
                            drop(state);
                            return self.record_spilled_overflow_owner(owner);
                        }
                        state
                            .entries
                            .len()
                            .saturating_mul(2)
                            .max(8)
                            .min(self.max_single_overflow_entries)
                    }
                }
            };
            if !self.try_reserve_overflow_cap(needed_cap) {
                return self.record_spilled_overflow_owner(owner);
            }
            // Grow backing storage strictly outside `self.overflow.lock()` so
            // slab refill -> low-watermark reclaim -> `on_remove` can never
            // recursively acquire `self.overflow.lock()` on the same CPU.
            let mut grown: Vec<(u64, OwnerLruOverflowEntry)> = Vec::new();
            if grown.try_reserve_exact(needed_cap).is_err() {
                self.overflow_live_capacity
                    .fetch_sub(needed_cap, Ordering::AcqRel);
                return self.record_spilled_overflow_owner(owner);
            }
            let actual_cap = grown.capacity();
            if actual_cap > self.max_single_overflow_entries
                || (actual_cap > needed_cap
                    && !self.try_reserve_overflow_cap(actual_cap - needed_cap))
            {
                drop(grown);
                self.overflow_live_capacity
                    .fetch_sub(needed_cap, Ordering::AcqRel);
                return self.record_spilled_overflow_owner(owner);
            }
            let to_drop = {
                let mut state = self.overflow.lock();
                if grown.capacity() > state.entries.capacity()
                    && grown.capacity() >= state.entries.len()
                {
                    grown.extend_from_slice(&state.entries);
                    core::mem::replace(&mut state.entries, grown)
                } else {
                    grown
                }
            };
            let to_drop_cap = to_drop.capacity();
            drop(to_drop);
            if to_drop_cap > 0 {
                self.overflow_live_capacity
                    .fetch_sub(to_drop_cap, Ordering::AcqRel);
            }
        }
    }

    #[inline]
    fn on_remove(&self, owner: u64, kind: OwnerTrackKind) {
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            let slot = &self.inline[owner as usize];
            let prev = slot
                .resident_pages
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                    Some(c.saturating_sub(1))
                })
                .unwrap_or(0);
            if prev <= 1 {
                let mut guard = slot.cursor.lock();
                guard.cursors = OwnerLruCursors::reset();
                guard.cursor_gen = guard.cursor_gen.wrapping_add(1);
            }
            return;
        }
        match kind {
            OwnerTrackKind::InlineOrNone => return,
            OwnerTrackKind::UntrackedBloom => {
                let _state = self.overflow.lock();
                self.remove_bloom_overflow_page_locked();
                return;
            }
            OwnerTrackKind::UntrackedExact => {
                let mut state = self.overflow.lock();
                self.remove_exact_spill_locked(&mut state, owner);
                return;
            }
            OwnerTrackKind::OverflowVec => {}
        }
        let empty_vec = {
            let mut state = self.overflow.lock();
            if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
                let entry = &mut state.entries[idx].1;
                if entry.resident_pages > 0 {
                    entry.resident_pages -= 1;
                    let _ = self.overflow_exact_total.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |c| Some(c.saturating_sub(1)),
                    );
                }
                if entry.resident_pages == 0 {
                    state.entries.remove(idx);
                    if state.entries.is_empty() && state.entries.capacity() > 0 {
                        Some(core::mem::take(&mut state.entries))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        // Release empty Vec strictly outside `self.overflow.lock()` before
        // returning its capacity to `overflow_live_capacity`.
        if let Some(v) = empty_vec {
            let freed_cap = v.capacity();
            drop(v);
            if freed_cap > 0 {
                self.overflow_live_capacity
                    .fetch_sub(freed_cap, Ordering::AcqRel);
            }
        }
    }

    /// Nonblocking pre-acquisition of any tracker lock needed to commit a page
    /// removal during `nonblocking` / OOM reclaim. Returns `None` on contention
    /// BEFORE the caller mutates the index bucket or LRU.
    #[inline]
    fn try_lock_for_remove<'a>(
        &'a self,
        owner: u64,
        kind: OwnerTrackKind,
    ) -> Option<OwnerLruRemoveLock<'a>> {
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            let slot = &self.inline[owner as usize];
            let cursor = slot.cursor.try_lock()?;
            Some(OwnerLruRemoveLock::Inline { slot, cursor })
        } else {
            let state = self.overflow.try_lock()?;
            Some(OwnerLruRemoveLock::Overflow {
                tracker: self,
                state,
                owner,
                kind,
            })
        }
    }

    #[inline]
    fn resident_pages_raw(&self, owner: u64) -> Option<usize> {
        if owner < OWNER_LRU_INLINE_SLOTS as u64 {
            return Some(
                self.inline[owner as usize]
                    .resident_pages
                    .load(Ordering::Acquire),
            );
        }
        if self.bloom_may_contain(owner) {
            return None;
        }
        if self.overflow_exact_total.load(Ordering::Acquire) == 0 {
            return if self.bloom_may_contain(owner) {
                None
            } else {
                Some(0)
            };
        }
        let state = self.overflow.lock();
        if self.bloom_may_contain(owner) {
            return None;
        }
        if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            return Some(state.entries[idx].1.resident_pages);
        }
        if let Some(idx) = state.find_exact_spill(owner) {
            return Some(state.untracked_exact[idx].1.resident_pages);
        }
        Some(0)
    }

    /// Return `Some(count)` when exact, or `None` if `owner` may have a page
    /// that spilled past BOTH `overflow.entries` AND `untracked_exact` into
    /// `untracked_owner_bloom`. Synchronized with [`Self::transfer_owner_no_alloc`]
    /// via `self.transfer_seq` so readers never observe double-counted reparent
    /// intermediate states.
    #[inline]
    fn resident_pages(&self, owner: u64) -> Option<usize> {
        loop {
            let seq0 = self.transfer_seq.load(Ordering::Acquire);
            if (seq0 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let res = self.resident_pages_raw(owner);
            core::sync::atomic::fence(Ordering::Acquire);
            if self.transfer_seq.load(Ordering::Acquire) == seq0 {
                return res;
            }
        }
    }

    /// Return `true` only when every cgroup in `cgroup_ids` is provably at
    /// zero resident pages with no overlapping insert or reparent transition.
    #[inline]
    fn all_zero_without_concurrent_mutation(&self, cgroup_ids: &[u64]) -> bool {
        let epoch0 = self.mutation_epoch.load(Ordering::Acquire);
        if self.mutation_active.load(Ordering::Acquire) != 0 {
            return false;
        }
        let all_zero = cgroup_ids
            .iter()
            .all(|&id| self.resident_pages(id) == Some(0));
        if !all_zero {
            return false;
        }
        self.mutation_active.load(Ordering::Acquire) == 0
            && self.mutation_epoch.load(Ordering::Acquire) == epoch0
    }

    /// Mark the start of a fresh admission reclaim attempt for `owner`:
    /// unconditionally bumps `cursor_gen` (preventing any older delayed scanner
    /// from later overwriting the cursor with a stale `FULL_SWEEP_NO_PROGRESS`
    /// snapshot) and, when a saved mid-sweep cursor exists, clears
    /// `OWNER_FLAG_FULL_SWEEP_NO_PROGRESS` so this attempt is guaranteed to
    /// wrap once to a fresh full sweep before declaring exhaustion.
    #[inline]
    fn prepare_new_admission_sweep(&self, owner: u64) {
        let is_mid_sweep = |c: OwnerLruCursors| {
            c.in_active_phase()
                || c.in_unevictable_phase()
                || c.cursor().is_some()
                || c.rem().is_some()
        };
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            let mut guard = self.inline[owner as usize].cursor.lock();
            if is_mid_sweep(guard.cursors) {
                guard.cursors.flags &= !OWNER_FLAG_FULL_SWEEP_NO_PROGRESS;
            }
            guard.cursor_gen = guard.cursor_gen.wrapping_add(1);
            return;
        }
        let mut state = self.overflow.lock();
        if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            let next_gen = state.alloc_cursor_gen();
            let entry = &mut state.entries[idx].1.cursor;
            if is_mid_sweep(entry.cursors) {
                entry.cursors.flags &= !OWNER_FLAG_FULL_SWEEP_NO_PROGRESS;
            }
            entry.cursor_gen = next_gen;
        } else if let Some(idx) = state.find_exact_spill(owner) {
            let next_gen = state.alloc_cursor_gen();
            let entry = &mut state.untracked_exact[idx].1.cursor;
            if is_mid_sweep(entry.cursors) {
                entry.cursors.flags &= !OWNER_FLAG_FULL_SWEEP_NO_PROGRESS;
            }
            entry.cursor_gen = next_gen;
        }
    }

    #[inline]
    fn load_cursors(&self, owner: u64) -> (OwnerLruCursors, u64) {
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            let guard = self.inline[owner as usize].cursor.lock();
            return (guard.cursors, guard.cursor_gen);
        }
        let state = self.overflow.lock();
        if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            let entry = state.entries[idx].1.cursor;
            return (entry.cursors, entry.cursor_gen);
        }
        if let Some(idx) = state.find_exact_spill(owner) {
            let entry = state.untracked_exact[idx].1.cursor;
            return (entry.cursors, entry.cursor_gen);
        }
        (OwnerLruCursors::reset(), 0)
    }

    #[inline]
    fn save_cursors(&self, owner: u64, expected_gen: u64, cursors: OwnerLruCursors) {
        if (owner as usize) < OWNER_LRU_INLINE_SLOTS {
            let slot = &self.inline[owner as usize];
            let mut guard = slot.cursor.lock();
            if guard.cursor_gen == expected_gen && slot.resident_pages.load(Ordering::Acquire) > 0 {
                guard.cursors = cursors;
                guard.cursor_gen = guard.cursor_gen.wrapping_add(1);
            }
            return;
        }
        let mut state = self.overflow.lock();
        if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
            let next_gen = state.alloc_cursor_gen();
            let entry = &mut state.entries[idx].1;
            if entry.cursor.cursor_gen == expected_gen && entry.resident_pages > 0 {
                entry.cursor.cursors = cursors;
                entry.cursor.cursor_gen = next_gen;
            }
            return;
        }
        if let Some(idx) = state.find_exact_spill(owner) {
            let next_gen = state.alloc_cursor_gen();
            let entry = &mut state.untracked_exact[idx].1;
            if entry.cursor.cursor_gen == expected_gen && entry.resident_pages > 0 {
                entry.cursor.cursors = cursors;
                entry.cursor.cursor_gen = next_gen;
            }
        }
    }
}

/// Nonblocking pre-acquired lock guard for `OwnerLruTracker` removal.
enum OwnerLruRemoveLock<'a> {
    Inline {
        slot: &'a OwnerLruSlot,
        cursor: spin::MutexGuard<'a, OwnerLruCursorEntry>,
    },
    Overflow {
        tracker: &'a OwnerLruTracker,
        state: spin::MutexGuard<'a, OwnerLruOverflowState>,
        owner: u64,
        kind: OwnerTrackKind,
    },
}

impl OwnerLruRemoveLock<'_> {
    /// Commit the removal without blocking or invoking the heap allocator.
    #[inline]
    fn commit(self) {
        match self {
            OwnerLruRemoveLock::Inline { slot, mut cursor } => {
                let prev = slot
                    .resident_pages
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                        Some(c.saturating_sub(1))
                    })
                    .unwrap_or(0);
                if prev <= 1 {
                    cursor.cursors = OwnerLruCursors::reset();
                    cursor.cursor_gen = cursor.cursor_gen.wrapping_add(1);
                }
            }
            OwnerLruRemoveLock::Overflow {
                tracker,
                mut state,
                owner,
                kind,
            } => {
                match kind {
                    OwnerTrackKind::InlineOrNone => return,
                    OwnerTrackKind::UntrackedBloom => {
                        tracker.remove_bloom_overflow_page_locked();
                        return;
                    }
                    OwnerTrackKind::UntrackedExact => {
                        tracker.remove_exact_spill_locked(&mut state, owner);
                        return;
                    }
                    OwnerTrackKind::OverflowVec => {}
                }
                if let Ok(idx) = state.entries.binary_search_by_key(&owner, |(k, _)| *k) {
                    let entry = &mut state.entries[idx].1;
                    if entry.resident_pages > 0 {
                        entry.resident_pages -= 1;
                        let _ = tracker.overflow_exact_total.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |c| Some(c.saturating_sub(1)),
                        );
                    }
                    if entry.resident_pages == 0 {
                        state.entries.remove(idx);
                        // Leave backing Vec capacity intact during nonblocking
                        // reclaim to avoid heap deallocation under allocator /
                        // OOM lock contexts; future blocking `on_remove` frees it.
                    }
                }
            }
        }
    }
}

/// Global page cache
pub struct GlobalPageCache {
    /// Per-bucket `RwLock`-sharded index with aggregate retained-capacity
    /// enforcement and O(1) PFN reverse lookup table.
    index: PageCacheIndex,
    /// Sharded weak-reference side index for detached `MAP_SHARED` overflow
    /// frames so multiple mappings and VFS read/write/truncate remain coherent.
    detached: DetachedPageIndex,
    /// LRU list for reclamation
    lru: Mutex<LruList>,
    /// Per-owner resident counts and persistent LRU scan cursors (`#455 mm-alloc-cache-6`).
    owner_lru: OwnerLruTracker,
    /// Outermost serialization lock acquired solely by [`Self::reparent_cgroup`]
    /// so concurrent `A -> B` and `B -> C` reparents never reorder charge
    /// accounting callbacks across page ownership transitions.
    reparent_lock: Mutex<()>,
    /// Workingset shadow table tracking recently evicted file pages for refault
    /// activation. Strictly a leaf lock ordered AFTER index buckets and `lru`
    /// so batched eviction can publish shadows while still serialized by the
    /// key's index bucket lock without re-acquiring `lru`.
    workingset: Mutex<WorkingsetShadows>,
    /// Total number of cached pages
    nr_pages: AtomicU64,
    /// Exact resident file-page counts on the Active and Inactive lists for `/proc/vmstat`.
    nr_active: AtomicUsize,
    nr_inactive: AtomicUsize,
    /// Quarantined pinned file-page count (`LruListKind::Unevictable`).
    nr_unevictable: AtomicUsize,
    /// Subset of `nr_unevictable` originally quarantined from `Active`.
    nr_unevictable_active: AtomicUsize,
    /// Total number of dirty pages
    nr_dirty: AtomicU64,
    /// Maximum number of pages to cache (runtime RAM-scaled in N3.1c)
    max_pages: AtomicU64,
    /// Resident pages plus in-flight admissions. Unlike a total-free heap
    /// probe, this is a real atomic reservation and cannot be oversubscribed by
    /// concurrent readers.
    allocated_slots: AtomicU64,
    /// Monotonic generation bumped on every cache admission, dirty-clear, or
    /// Active->Inactive demotion so bounded LRU sweeps never miss newly
    /// reclaimable entries.
    sweep_epoch: AtomicU64,
    /// Monotonic generation bumped ONLY on cache admission or dirty-clear
    /// (never on cache-hit `touch`, `age_active`, or `kswapd` rotations) so the
    /// key-ordered OOM eligibility scan detects new admissions/cleanups without
    /// ever being starved by read hits or LRU list reordering.
    oom_invalidation_epoch: AtomicU64,
    /// Optional cgroup v2 reclaim protection callback (`fn(u64) -> MemcgProtection`).
    memcg_protection_hook: AtomicUsize,
    /// Optional cgroup v2 `memory.low` breach notification callback (`fn(u64)`).
    memcg_low_breach_hook: AtomicUsize,
    /// Number of LRU candidates currently detached in flight by
    /// `shrink_matching_batched` before their slots are released or restored.
    /// Allows concurrent admission and cgroup-charge callers to distinguish
    /// transient batch isolation from permanent exhaustion.
    isolated_in_flight: AtomicUsize,
    /// Monotonic counter bumped on every batch isolation enter and release so
    /// concurrent scans detect a batch that started and finished mid-scan
    /// (whether it evicted or restored candidates).
    isolated_epoch: AtomicU64,
    // Per-cache, one-shot test rendezvous at the actual isolation wait. This
    // field and its use are absent from production kernel builds.
    #[cfg(all(test, feature = "host_harness"))]
    isolation_wait_pause: Mutex<Option<TestIsolationWaitPause>>,
}

#[cfg(all(test, feature = "host_harness"))]
struct TestIsolationWaitPause {
    reached: std::sync::mpsc::Sender<()>,
    resume: std::sync::mpsc::Receiver<()>,
}

/// Bounded wait parameters when concurrent batch isolation temporarily hides
/// reclaimable victims from `reserve_admission` or cgroup charge retries.
const MAX_IN_FLIGHT_WAIT_ROUNDS: usize = 64;
const IN_FLIGHT_SPIN_ITERS: usize = 256;

enum CgroupChargeOutcome {
    Charged,
    Existing(Arc<PageCacheEntry>),
    Denied,
}

/// RAII guard tracking candidates detached from `self.lru` during
/// `shrink_matching_batched` so concurrent admission and cgroup-charge callers
/// never misinterpret transient batch isolation as permanent exhaustion.
struct IsolatedFlightGuard<'a> {
    cache: &'a GlobalPageCache,
    self_bumps: &'a mut u64,
    remaining: usize,
}

impl<'a> IsolatedFlightGuard<'a> {
    #[inline]
    fn enter(cache: &'a GlobalPageCache, count: usize, self_bumps: &'a mut u64) -> Self {
        if count > 0 {
            cache.isolated_in_flight.fetch_add(count, Ordering::AcqRel);
            // lint-fetch-add: allow (epoch counter)
            cache.isolated_epoch.fetch_add(1, Ordering::Release);
            *self_bumps = self_bumps.wrapping_add(1);
        }
        Self {
            cache,
            self_bumps,
            remaining: count,
        }
    }

    #[inline]
    fn release(&mut self, count: usize) {
        let n = count.min(self.remaining);
        if n > 0 {
            self.remaining -= n;
            self.cache.isolated_in_flight.fetch_sub(n, Ordering::AcqRel);
            // lint-fetch-add: allow (epoch counter)
            self.cache.isolated_epoch.fetch_add(1, Ordering::Release);
            *self.self_bumps = self.self_bumps.wrapping_add(1);
        }
    }
}

impl Drop for IsolatedFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.remaining > 0 {
            self.cache
                .isolated_in_flight
                .fetch_sub(self.remaining, Ordering::AcqRel);
            // lint-fetch-add: allow (epoch counter)
            self.cache.isolated_epoch.fetch_add(1, Ordering::Release);
            *self.self_bumps = self.self_bumps.wrapping_add(1);
            self.remaining = 0;
        }
    }
}

/// RAII slot reservation acquired after cgroup admission and before frame/Arc
/// allocation. A successful publication commits the slot; every error path
/// releases it automatically.
struct CacheAdmission<'a> {
    cache: &'a GlobalPageCache,
    committed: bool,
}

impl CacheAdmission<'_> {
    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for CacheAdmission<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.cache.release_slot();
        }
    }
}

/// RAII ownership for one successful cgroup charge. Ownership
/// moves into `PageCacheEntry` before its fallible Arc allocation; every other
/// exit uncharges automatically.
#[must_use = "a successful page-cache charge must be transferred or refunded"]
struct CacheCharge {
    owner_cgroup_id: u64,
    bytes: u64,
    uncharge_cgroup: PageCacheUnchargeFn,
    armed: bool,
}

impl CacheCharge {
    fn new(owner_cgroup_id: u64, uncharge_cgroup: PageCacheUnchargeFn) -> Self {
        Self {
            owner_cgroup_id,
            bytes: PAGE_CACHE_CGROUP_CHARGE_BYTES,
            uncharge_cgroup,
            armed: true,
        }
    }

    fn into_entry(mut self, pfn: u64, inode_id: InodeId, index: PageIndex) -> PageCacheEntry {
        self.armed = false;
        PageCacheEntry::new_charged(
            pfn,
            inode_id,
            index,
            self.owner_cgroup_id,
            self.bytes,
            self.uncharge_cgroup,
        )
    }

    fn into_detached_entry(
        mut self,
        pfn: u64,
        inode_id: InodeId,
        index: PageIndex,
    ) -> PageCacheEntry {
        self.armed = false;
        PageCacheEntry::new_detached(
            pfn,
            inode_id,
            index,
            self.owner_cgroup_id,
            self.bytes,
            self.uncharge_cgroup,
        )
    }
}

impl Drop for CacheCharge {
    fn drop(&mut self) {
        if self.armed {
            (self.uncharge_cgroup)(self.owner_cgroup_id, self.bytes);
        }
    }
}

enum CacheInsertResult {
    Inserted(Arc<PageCacheEntry>),
    Existing(Arc<PageCacheEntry>),
    OutOfMemory(Arc<PageCacheEntry>),
}

impl GlobalPageCache {
    /// Create a new global page cache
    pub fn new(requested_max_pages: u64) -> Self {
        Self::new_inner(requested_max_pages.min(runtime_page_cache_max_pages()))
    }

    #[cfg(test)]
    fn new_with_explicit_cap(max_pages: u64) -> Self {
        Self::new_inner(max_pages)
    }

    fn new_inner(max_pages: u64) -> Self {
        Self {
            index: PageCacheIndex::new(),
            detached: DetachedPageIndex::new(),
            lru: Mutex::new(LruList::new(max_pages as usize)),
            owner_lru: OwnerLruTracker::new(max_pages),
            reparent_lock: Mutex::new(()),
            workingset: Mutex::new(WorkingsetShadows::new()),
            nr_pages: AtomicU64::new(0),
            nr_active: AtomicUsize::new(0),
            nr_inactive: AtomicUsize::new(0),
            nr_unevictable: AtomicUsize::new(0),
            nr_unevictable_active: AtomicUsize::new(0),
            nr_dirty: AtomicU64::new(0),
            max_pages: AtomicU64::new(max_pages),
            allocated_slots: AtomicU64::new(0),
            sweep_epoch: AtomicU64::new(0),
            oom_invalidation_epoch: AtomicU64::new(0),
            memcg_protection_hook: AtomicUsize::new(0),
            memcg_low_breach_hook: AtomicUsize::new(0),
            isolated_in_flight: AtomicUsize::new(0),
            isolated_epoch: AtomicU64::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            isolation_wait_pause: Mutex::new(None),
        }
    }

    /// Register cgroup v2 `memory.min` / `memory.low` reclaim protection hooks
    /// on this page cache instance.
    pub fn register_memcg_protection_hooks(
        &self,
        check: MemcgProtectionFn,
        on_low_breach: MemcgLowBreachFn,
    ) {
        self.memcg_protection_hook
            .store(check as usize, Ordering::Release);
        self.memcg_low_breach_hook
            .store(on_low_breach as usize, Ordering::Release);
    }

    /// Reparent all indexed and detached `PageCacheEntry` objects currently owned
    /// by `from_cgroup_id` to `to_cgroup_id`, invoking `reparent_fn(from, to, bytes)`
    /// strictly outside every bucket and tracker lock while holding an
    /// `Arc<PageCacheEntry>` so `Drop` cannot race the charge transfer.
    ///
    /// Serialized by `self.reparent_lock` so concurrent `A -> B` and `B -> C`
    /// reparents cannot execute charge callbacks out of ownership order;
    /// `reparent_fn` is a non-reentrant accounting callback (e.g.
    /// `cgroup::reparent_memory_charge`) and must not recursively invoke
    /// `reparent_cgroup` on the same cache.
    ///
    /// Returns the total reparented byte count.
    pub fn reparent_cgroup(
        &self,
        from_cgroup_id: u64,
        to_cgroup_id: u64,
        reparent_fn: fn(u64, u64, u64),
    ) -> u64 {
        const REPARENT_BATCH: usize = 32;
        if from_cgroup_id == 0 || from_cgroup_id == to_cgroup_id {
            return 0;
        }

        #[inline]
        fn next_key(key: (InodeId, PageIndex)) -> Option<(InodeId, PageIndex)> {
            if let Some(next_idx) = key.1.checked_add(1) {
                Some((key.0, next_idx))
            } else {
                key.0.checked_add(1).map(|next_ino| (next_ino, 0))
            }
        }

        let _reparent_guard = self.reparent_lock.lock();
        let mut reparented_bytes = 0u64;
        // Keep the mutation epoch active across the entire reparent pass (and
        // all `reparent_fn` callbacks) so multi-owner zero-resident shortcuts
        // never observe a transient all-zero snapshot mid-transfer.
        let _reparent_epoch = self.owner_lru.begin_mutation();

        if self.index.len() > 0 {
            for bucket in &self.index.buckets {
                let mut start_key = Some((0u64, 0u64));
                while let Some(lo) = start_key {
                    let mut batch: [Option<((InodeId, PageIndex), Arc<PageCacheEntry>)>;
                        REPARENT_BATCH] = [const { None }; REPARENT_BATCH];
                    let mut batch_len = 0usize;
                    let mut last_key: Option<(InodeId, PageIndex)> = None;
                    {
                        let guard = bucket.map.read();
                        if guard.is_empty() {
                            break;
                        }
                        for (&key, page) in guard.range(lo..=(u64::MAX, u64::MAX)) {
                            last_key = Some(key);
                            if page.owner_cgroup_id() == from_cgroup_id {
                                batch[batch_len] = Some((key, Arc::clone(page)));
                                batch_len += 1;
                                if batch_len == REPARENT_BATCH {
                                    break;
                                }
                            }
                        }
                    }
                    // Pre-grow destination overflow capacity outside all bucket
                    // locks, then validate membership and commit the destination
                    // count + ownership atomically under `bucket.map.read()` so
                    // no speculative resident count is ever exposed on mismatch.
                    for slot in &mut batch[..batch_len] {
                        if let Some((key, page)) = slot.take() {
                            if page.owner_cgroup_id() != from_cgroup_id {
                                continue;
                            }
                            self.owner_lru
                                .prepare_overflow_capacity_unlocked(to_cgroup_id);
                            let (transferred, retired_vec) = {
                                let guard = bucket.map.read();
                                if guard.get(&key).is_some_and(|cur| Arc::ptr_eq(cur, &page)) {
                                    let (cur_owner, old_kind) = page.owner_and_track();
                                    if cur_owner == from_cgroup_id {
                                        // Holding `reparent_lock` + `bucket.map.read()`
                                        // guarantees `page` remains indexed and owned
                                        // by `from_cgroup_id`, so committing
                                        // `to_cgroup_id` and removing `from_cgroup_id`
                                        // inside the `transfer_seq` seqlock is atomic
                                        // with respect to concurrent `resident_pages()`
                                        // readers and never rolls back.
                                        let retired = self.owner_lru.transfer_owner_no_alloc(
                                            from_cgroup_id,
                                            old_kind,
                                            to_cgroup_id,
                                            |new_kind| {
                                                page.set_owner_track_kind(to_cgroup_id, new_kind);
                                            },
                                        );
                                        (true, retired)
                                    } else {
                                        (false, None)
                                    }
                                } else {
                                    (false, None)
                                }
                            };
                            self.owner_lru.release_retired_overflow_vec(retired_vec);
                            if transferred {
                                reparent_fn(from_cgroup_id, to_cgroup_id, page.cgroup_charge_bytes);
                                reparented_bytes =
                                    reparented_bytes.saturating_add(page.cgroup_charge_bytes);
                            }
                        }
                    }
                    if batch_len < REPARENT_BATCH {
                        break;
                    }
                    start_key = last_key.and_then(next_key);
                }
            }
        }

        if self.detached.has_slots() {
            for bucket in &self.detached.buckets {
                let mut start_key = Some((0u64, 0u64));
                while let Some(lo) = start_key {
                    let mut batch: [Option<Arc<PageCacheEntry>>; REPARENT_BATCH] =
                        [const { None }; REPARENT_BATCH];
                    let mut batch_len = 0usize;
                    let mut last_key: Option<(InodeId, PageIndex)> = None;
                    {
                        let guard = bucket.map.read();
                        if guard.is_empty() {
                            break;
                        }
                        for (&key, weak) in guard.range(lo..=(u64::MAX, u64::MAX)) {
                            last_key = Some(key);
                            if let Some(page) = weak.upgrade() {
                                if page.owner_cgroup_id() == from_cgroup_id {
                                    batch[batch_len] = Some(page);
                                    batch_len += 1;
                                    if batch_len == REPARENT_BATCH {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    for slot in &mut batch[..batch_len] {
                        if let Some(page) = slot.as_ref() {
                            if page
                                .owner_cgroup_id
                                .compare_exchange(
                                    from_cgroup_id,
                                    to_cgroup_id,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                            {
                                reparent_fn(from_cgroup_id, to_cgroup_id, page.cgroup_charge_bytes);
                                reparented_bytes =
                                    reparented_bytes.saturating_add(page.cgroup_charge_bytes);
                            }
                        }
                        *slot = None;
                    }
                    if batch_len < REPARENT_BATCH {
                        break;
                    }
                    start_key = last_key.and_then(next_key);
                }
            }
        }

        reparented_bytes
    }

    #[inline]
    fn query_memcg_protection(&self, owner_cgroup_id: u64) -> MemcgProtection {
        if owner_cgroup_id == 0 {
            return MemcgProtection::None;
        }
        let raw = self.memcg_protection_hook.load(Ordering::Acquire);
        if raw == 0 {
            return MemcgProtection::None;
        }
        // SAFETY: `raw` was published by `register_memcg_protection_hooks`.
        let hook: MemcgProtectionFn = unsafe { core::mem::transmute(raw) };
        hook(owner_cgroup_id)
    }

    #[inline]
    fn notify_memcg_low_breach(&self, owner_cgroup_id: u64) {
        if owner_cgroup_id == 0 {
            return;
        }
        let raw = self.memcg_low_breach_hook.load(Ordering::Acquire);
        if raw == 0 {
            return;
        }
        // SAFETY: `raw` was published by `register_memcg_protection_hooks`.
        let hook: MemcgLowBreachFn = unsafe { core::mem::transmute(raw) };
        hook(owner_cgroup_id);
    }

    #[inline]
    fn sync_lru_counts(&self, lru: &LruList) {
        self.nr_active.store(
            lru.active_count
                .saturating_add(lru.unevictable_active_count),
            Ordering::Release,
        );
        self.nr_inactive.store(
            lru.inactive_count.saturating_add(
                lru.unevictable_count
                    .saturating_sub(lru.unevictable_active_count),
            ),
            Ordering::Release,
        );
        self.nr_unevictable
            .store(lru.unevictable_count, Ordering::Release);
        self.nr_unevictable_active
            .store(lru.unevictable_active_count, Ordering::Release);
    }

    /// Lock-free snapshot of `(active_file_pages, inactive_file_pages)` covering
    /// every resident entry in this page cache (no fixed tracking cap).
    #[inline]
    pub fn active_inactive_counts(&self) -> (usize, usize) {
        (
            self.nr_active.load(Ordering::Acquire),
            self.nr_inactive.load(Ordering::Acquire),
        )
    }

    /// Lock-free snapshot of `(actual_active, actual_inactive, unevictable)`
    /// counts strictly per LRU list (excluding quarantined entries from
    /// `actual_active` and `actual_inactive`) so `kswapd` sweep sizing only
    /// doubles pages genuinely on `Active` and counts each quarantined page once.
    #[inline]
    pub fn lru_list_counts(&self) -> (usize, usize, usize) {
        let unev = self.nr_unevictable.load(Ordering::Acquire);
        let unev_act = self.nr_unevictable_active.load(Ordering::Acquire).min(unev);
        let unev_inact = unev.saturating_sub(unev_act);
        let act = self
            .nr_active
            .load(Ordering::Acquire)
            .saturating_sub(unev_act);
        let inact = self
            .nr_inactive
            .load(Ordering::Acquire)
            .saturating_sub(unev_inact);
        (act, inact, unev)
    }

    /// Lock-free snapshot of pinned entries currently quarantined on the
    /// `Unevictable` list (excluded from hot reclaim scans until unpinned).
    #[inline]
    pub fn unevictable_count(&self) -> usize {
        self.nr_unevictable.load(Ordering::Acquire)
    }

    /// Age up to `nr_to_scan` pages from the Active list tail into Inactive
    /// (giving referenced Active pages a second chance). Returns `(scanned, demoted)`.
    pub fn age_active(&self, nr_to_scan: usize, nonblocking: bool) -> (usize, usize) {
        if nr_to_scan == 0 {
            return (0, 0);
        }
        let mut lru = if nonblocking {
            let Some(guard) = self.lru.try_lock() else {
                return (0, 0);
            };
            guard
        } else {
            self.lru.lock()
        };
        let mut ws_guard = if nonblocking {
            let Some(ws) = self.workingset.try_lock() else {
                return (0, 0);
            };
            Some(ws)
        } else {
            None
        };
        let res = lru.age_active(nr_to_scan);
        if res.1 > 0 {
            if let Some(mut ws) = ws_guard.take() {
                ws.bump_age_by(res.1 as u64);
            } else {
                self.workingset.lock().bump_age_by(res.1 as u64);
            }
            self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (sweep invalidation epoch)
            lru.clear_exhausted();
        }
        self.sync_lru_counts(&lru);
        res
    }

    /// Periodically probe up to `max_probe` quarantined `Unevictable` entries,
    /// returning newly unpinned pages back into normal LRU circulation (clean
    /// pages to `Inactive` tail). Returns `(probed, rescued)` so budgeted
    /// callers (`kswapd` proactive trim) can charge every examined entry to
    /// their scan budget and vmstat counters.
    pub fn probe_unevictable_budgeted(
        &self,
        max_probe: usize,
        nonblocking: bool,
    ) -> (usize, usize) {
        if max_probe == 0 || self.nr_unevictable.load(Ordering::Acquire) == 0 {
            return (0, 0);
        }
        let mut lru = if nonblocking {
            let Some(guard) = self.lru.try_lock() else {
                return (0, 0);
            };
            guard
        } else {
            self.lru.lock()
        };
        let step = if lru.sweep_phase == SweepPhase::Unevictable && lru.sweep_remaining > 0 {
            max_probe.min(lru.sweep_remaining)
        } else {
            max_probe
        };
        let (probed, rescued) = lru.rescue_unpinned_to_circulation(step);
        if lru.sweep_phase == SweepPhase::Unevictable {
            lru.sweep_remaining = lru.sweep_remaining.saturating_sub(probed);
        }
        if rescued > 0 {
            // lint-fetch-add: allow (sweep invalidation epoch)
            self.sweep_epoch.fetch_add(1, Ordering::Release);
            lru.clear_exhausted();
        }
        self.sync_lru_counts(&lru);
        (probed, rescued)
    }

    #[inline]
    pub fn max_pages(&self) -> u64 {
        self.max_pages.load(Ordering::Acquire)
    }

    /// Update the cache ceiling (used once at boot after buddy zones publish).
    pub fn set_max_pages(&self, new_max_pages: u64) {
        let capped = new_max_pages.min(runtime_page_cache_max_pages());
        let mut lru = self.lru.lock();
        lru.set_max_entries(capped as usize);
        self.max_pages.store(capped, Ordering::Release);
    }

    /// True when a large cache (`max_pages >= 2048`) has crossed its 93.75%
    /// high watermark so `kswapd0` can asynchronously trim clean pages ahead
    /// of the hard cap before callers stall synchronously in `reserve_admission`.
    #[inline]
    pub fn needs_proactive_trim(&self) -> bool {
        let cap = self.max_pages();
        if cap < PROACTIVE_TRIM_MIN_MAX_PAGES {
            return false;
        }
        let high_wm = cap.saturating_sub(cap / 16);
        self.allocated_slots.load(Ordering::Acquire) >= high_wm
    }

    /// Number of pages to trim asynchronously toward the 87.5% target watermark
    /// when starting a proactive trim cycle at or above the 93.75% high watermark.
    #[inline]
    pub fn proactive_trim_target(&self) -> usize {
        if !self.needs_proactive_trim() {
            return 0;
        }
        self.proactive_trim_remaining()
    }

    /// Remaining pages above the 87.5% proactive-trim low target for an
    /// already-active proactive trim cycle (hysteresis: started by
    /// [`Self::needs_proactive_trim`] at 93.75%, continues until 87.5%).
    #[inline]
    pub fn proactive_trim_remaining(&self) -> usize {
        let cap = self.max_pages();
        if cap < PROACTIVE_TRIM_MIN_MAX_PAGES {
            return 0;
        }
        let low_target = cap.saturating_sub(cap / 8);
        self.allocated_slots
            .load(Ordering::Acquire)
            .saturating_sub(low_target) as usize
    }

    fn try_hold_slot(&self) -> bool {
        let cap = self.max_pages();
        let res = self
            .allocated_slots
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                if used < cap {
                    Some(used + 1)
                } else {
                    None
                }
            });
        match res {
            Ok(prev_used) => {
                if cap >= PROACTIVE_TRIM_MIN_MAX_PAGES {
                    let new_used = prev_used + 1;
                    let high_wm = cap.saturating_sub(cap / 16);
                    if new_used >= high_wm && (new_used & 63) == 0 {
                        let _ = crate::reclaim::wakeup_kswapd_for_cache_trim();
                    }
                }
                true
            }
            Err(_) => false,
        }
    }

    /// Reserve capacity, reclaiming clean unpinned pages before refusing an
    /// admission at the hard cap. No current-total-free observation is used as
    /// a reservation: `allocated_slots` is the concurrency-safe authority.
    ///
    /// On large caches, reclaiming a small speculative batch amortizes LRU lock
    /// acquisition across concurrent CPUs so subsequent admissions hit the
    /// lock-free `try_hold_slot()` fast path, while small caches (`<= 1024`
    /// pages) continue reclaiming 1 page at a time.
    ///
    /// Retry across transient SMP contention where another CPU claims the
    /// slot(s) freed by reclaim before our `try_hold_slot()` CAS runs.
    /// Snapshot `(isolated_in_flight, isolated_epoch)` in `Acquire` order
    /// (`in_flight` first, `epoch` second) so any overlapping batch isolation
    /// either shows `in_flight > 0` or advances `epoch`.
    #[inline]
    fn isolated_flight_snapshot(&self) -> (usize, u64) {
        let in_flight = self.isolated_in_flight.load(Ordering::Acquire);
        let epoch = self.isolated_epoch.load(Ordering::Acquire);
        (in_flight, epoch)
    }

    #[inline]
    fn wait_for_isolated_in_flight(&self, wait_for_free_slot: bool) {
        let start_epoch = self.isolated_epoch.load(Ordering::Acquire);
        #[cfg(all(test, feature = "host_harness"))]
        let mut pause = self.isolation_wait_pause.lock().take();
        for _ in 0..IN_FLIGHT_SPIN_ITERS {
            if self.isolated_in_flight.load(Ordering::Acquire) == 0
                || self.isolated_epoch.load(Ordering::Acquire) != start_epoch
                || (wait_for_free_slot
                    && self.allocated_slots.load(Ordering::Acquire) < self.max_pages())
            {
                break;
            }
            // Rendezvous only after observing the actual blocked condition,
            // not merely when the calling thread has started. The test can
            // let the competing reclaimer settle before this waiter resumes.
            #[cfg(all(test, feature = "host_harness"))]
            if let Some(pause) = pause.take() {
                pause.reached.send(()).expect("test wait observer dropped");
                pause.resume.recv().expect("test wait controller dropped");
            }
            #[cfg(test)]
            std::thread::yield_now();
            #[cfg(not(test))]
            core::hint::spin_loop();
        }
    }

    /// Wait (without scanning the LRU) while a competing batch isolation is
    /// still in flight, invoking `try_ready` after each wait step so callers
    /// claim newly freed slots or cgroup headroom as soon as Phase 4 finishes.
    #[inline]
    fn wait_while_isolated_in_flight<F>(&self, wait_for_free_slot: bool, mut try_ready: F) -> bool
    where
        F: FnMut() -> bool,
    {
        for _ in 0..MAX_IN_FLIGHT_WAIT_ROUNDS {
            if try_ready() {
                return true;
            }
            if self.isolated_in_flight.load(Ordering::Acquire) == 0 {
                return try_ready();
            }
            self.wait_for_isolated_in_flight(wait_for_free_slot);
        }
        try_ready()
    }

    /// Wait purely on atomic batch-isolation state (without invoking any
    /// cgroup accounting callback or scanning the LRU) until
    /// `isolated_in_flight` drops to 0 or the wait budget expires.
    #[inline]
    fn wait_for_isolated_progress(&self) {
        for _ in 0..MAX_IN_FLIGHT_WAIT_ROUNDS {
            if self.isolated_in_flight.load(Ordering::Acquire) == 0 {
                return;
            }
            self.wait_for_isolated_in_flight(false);
        }
    }

    /// Charge `owner_cgroup_id` for one page-cache entry, reclaiming only
    /// pages owned by that cgroup on `memory.max` refusal and retrying across
    /// transient concurrent `shrink_matching_batched` isolation without
    /// polling the accounting callback while waiting.
    fn charge_owner_or_reclaim<C>(
        &self,
        inode_id: InodeId,
        index: PageIndex,
        owner_cgroup_id: u64,
        try_charge_cgroup: &mut C,
    ) -> CgroupChargeOutcome
    where
        C: FnMut(u64, u64) -> bool,
    {
        const MAX_COMPETING_RESCANS: usize = 1;
        let mut owner_reclaims = 0u64;
        let mut competing_rescans = 0usize;
        while !try_charge_cgroup(owner_cgroup_id, PAGE_CACHE_CGROUP_CHARGE_BYTES) {
            if let Some(page) = self.find_get_page(inode_id, index) {
                return CgroupChargeOutcome::Existing(page);
            }
            if owner_reclaims >= self.max_pages() {
                return CgroupChargeOutcome::Denied;
            }
            let (in_flight_before, epoch_before) = self.isolated_flight_snapshot();
            // Advance bounded `OWNER_SHRINK_SCAN_BUDGET` passes until either a
            // page is reclaimed or the owner's full LRU sweep is exhausted,
            // without polling `try_charge_cgroup` between incomplete passes (so
            // we never record spurious `memory.events max` hits or raise false
            // `NoMem` / `SIGBUS` when reclaimable owner pages sit behind >1,024
            // foreign pages).
            // Cover a resumed multi-phase sweep plus a wrapped fresh sweep
            // (Inactive + Active 1st/2nd pass + Unevictable) in worst-case
            // referenced/dirty caches before declaring Denial.
            let max_scan_passes = ((self.max_pages() as usize).saturating_mul(6)
                / OWNER_SHRINK_SCAN_BUDGET)
                .max(16)
                .saturating_add(8);
            self.owner_lru.prepare_new_admission_sweep(owner_cgroup_id);
            let mut bloom_cursors = OwnerLruCursors::reset();
            let mut saw_bloom_fallback = false;
            let mut reclaimed = 0usize;
            let mut last_exhausted = false;
            for _ in 0..max_scan_passes {
                let (outcome, used_bloom) =
                    self.shrink_owner_for_admission_pass(owner_cgroup_id, 1, &mut bloom_cursors);
                saw_bloom_fallback |= used_bloom;
                reclaimed = outcome.reclaimed;
                last_exhausted = outcome.exhausted;
                if reclaimed > 0 || last_exhausted {
                    break;
                }
                if let Some(page) = self.find_get_page(inode_id, index) {
                    return CgroupChargeOutcome::Existing(page);
                }
            }
            // If repeated concurrent cursor invalidations (e.g. foreign page
            // removals at the saved cursor slot) prevented the bounded passes
            // from completing a full sweep for a provably resident, non-Bloom
            // owner (`resident_pages(owner) == Some(n > 0)`), run one direct
            // owner sweep before declaring Denial so a continuously reclaimable
            // buried page is never falsely rejected. Bloom-positive owners
            // (`resident_pages == None`) and zero-resident owners (`Some(0)`)
            // never enter this path and stay strictly bounded to
            // `OWNER_SHRINK_SCAN_BUDGET` per pass.
            if reclaimed == 0
                && !last_exhausted
                && !saw_bloom_fallback
                && self
                    .owner_lru
                    .resident_pages(owner_cgroup_id)
                    .is_some_and(|n| n > 0)
            {
                let ids = [owner_cgroup_id];
                let fallback = self.shrink_matching_with_cursors(
                    1,
                    None,
                    Some(&ids),
                    false,
                    true,
                    false,
                    true,
                    None,
                    None,
                );
                reclaimed = fallback.reclaimed;
            }
            if reclaimed == 0 {
                let (in_flight_after, epoch_after) = self.isolated_flight_snapshot();
                if in_flight_before > 0 || in_flight_after > 0 || epoch_before != epoch_after {
                    // Poll ONLY atomic isolation state (never `try_charge_cgroup`,
                    // which records `memory.events max` and hierarchical PSI on
                    // every failed charge) until the competing batch settles.
                    if in_flight_after > 0 {
                        self.wait_for_isolated_progress();
                    }
                    if let Some(page) = self.find_get_page(inode_id, index) {
                        return CgroupChargeOutcome::Existing(page);
                    }
                    if competing_rescans < MAX_COMPETING_RESCANS {
                        competing_rescans += 1;
                        continue;
                    }
                    // Final single charge recheck only if competing isolation
                    // actually made progress during the bounded wait.
                    if self.isolated_epoch.load(Ordering::Acquire) != epoch_before
                        && try_charge_cgroup(owner_cgroup_id, PAGE_CACHE_CGROUP_CHARGE_BYTES)
                    {
                        return CgroupChargeOutcome::Charged;
                    }
                }
                return CgroupChargeOutcome::Denied;
            }
            competing_rescans = 0;
            owner_reclaims += 1;
        }
        CgroupChargeOutcome::Charged
    }

    fn reserve_admission(&self, _charge: &CacheCharge) -> Option<CacheAdmission<'_>> {
        const MAX_RECLAIM_ROUNDS: usize = 32;
        const MAX_COMPETING_RESCANS: usize = 1;
        let reclaim_batch = (self.max_pages() as usize / 1024).clamp(1, 32);
        let mut reclaim_rounds = 0usize;
        let mut competing_rescans = 0usize;
        while reclaim_rounds < MAX_RECLAIM_ROUNDS {
            if self.try_hold_slot() {
                return Some(CacheAdmission {
                    cache: self,
                    committed: false,
                });
            }
            let (in_flight_before, epoch_before) = self.isolated_flight_snapshot();
            let (reclaimed, self_epoch_bumps) = self.shrink_for_admission_with_epoch(reclaim_batch);
            if reclaimed == 0 {
                // Load the flight snapshot BEFORE re-checking `try_hold_slot()`
                // so any `release_slots` that happened-before `isolated_in_flight`
                // dropped to 0 is guaranteed visible to `try_hold_slot()`.
                let (in_flight_after, epoch_after) = self.isolated_flight_snapshot();
                if self.try_hold_slot() {
                    return Some(CacheAdmission {
                        cache: self,
                        committed: false,
                    });
                }
                let competing_epoch_changed =
                    epoch_after.wrapping_sub(epoch_before) != self_epoch_bumps;
                if in_flight_before > 0 || in_flight_after > 0 || competing_epoch_changed {
                    if self.wait_while_isolated_in_flight(true, || self.try_hold_slot()) {
                        return Some(CacheAdmission {
                            cache: self,
                            committed: false,
                        });
                    }
                    if competing_rescans < MAX_COMPETING_RESCANS {
                        competing_rescans += 1;
                        continue;
                    }
                }
                // Never invoke synchronous VFS writeback directly from cache
                // admission (callers may hold filesystem inode locks such as
                // `Ext2Inode::raw` or `meta_cache`). Signal urgent deferred
                // background writeback for safe top-level process context.
                if self.nr_dirty.load(Ordering::Acquire) > 0 {
                    request_background_writeback();
                }
                return None;
            }
            competing_rescans = 0;
            reclaim_rounds += 1;
        }
        if self.try_hold_slot() {
            Some(CacheAdmission {
                cache: self,
                committed: false,
            })
        } else {
            None
        }
    }

    fn release_slot(&self) {
        self.release_slots(1);
    }

    fn release_slots(&self, count: u64) {
        if count == 0 {
            return;
        }
        let result =
            self.allocated_slots
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    used.checked_sub(count)
                });
        debug_assert!(result.is_ok(), "page-cache slot accounting underflow");
    }

    /// Return `true` iff a cache entry currently exists for `(inode_id, index)`
    /// without cloning or dropping an `Arc<PageCacheEntry>` or touching LRU state.
    pub fn contains_page(&self, inode_id: InodeId, index: PageIndex) -> bool {
        let bucket = self.index.bucket_for((inode_id, index)).read();
        bucket.contains_key(&(inode_id, index))
    }

    /// Current reserved metadata slot count (resident pages plus in-flight
    /// admissions and forcibly retired entries whose external `Arc`s have not
    /// yet dropped).
    #[inline]
    pub fn allocated_slots(&self) -> u64 {
        self.allocated_slots.load(Ordering::Acquire)
    }

    /// Find a page in the cache
    ///
    /// Removed redundant page.get() call. The Arc clone already
    /// increments the reference count. The internal refcount field is now
    /// only used for explicit pinning by callers who need it.
    pub fn find_get_page(
        &self,
        inode_id: InodeId,
        index: PageIndex,
    ) -> Option<Arc<PageCacheEntry>> {
        let bucket = self.index.bucket_for((inode_id, index)).read();

        if let Some(page) = bucket.get(&(inode_id, index)) {
            // Lock-free fast path for Active, Unevictable, and first-hit Inactive
            // pages (Linux `folio_mark_accessed` analog): avoids bouncing the
            // global `self.lru` spinlock across CPUs while preserving exact
            // 2-list Inactive->Active promotion semantics on the 2nd hit.
            let lru_state = page.lru_state.load(Ordering::Acquire);
            if lru_state == LRU_STATE_ACTIVE_REF || lru_state == LRU_STATE_UNEVICTABLE {
                // Already Active+referenced or Unevictable: pure read-only hit.
            } else if lru_state == LRU_STATE_ACTIVE_UNREF
                && page
                    .lru_state
                    .compare_exchange(
                        LRU_STATE_ACTIVE_UNREF,
                        LRU_STATE_ACTIVE_REF,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                // Lock-free second-chance mark on an Active page.
            } else if lru_state == LRU_STATE_INACTIVE_UNREF
                && page
                    .lru_state
                    .compare_exchange(
                        LRU_STATE_INACTIVE_UNREF,
                        LRU_STATE_INACTIVE_REF,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                // Lock-free first-hit mark on an Inactive page; the 2nd hit
                // observes `LRU_STATE_INACTIVE_REF` and promotes to Active.
            } else {
                let lru_idx = page.lru_index.load(Ordering::Acquire);
                if lru_idx != u64::MAX {
                    let mut lru = self.lru.lock();
                    lru.touch(lru_idx);
                    self.sync_lru_counts(&lru);
                }
            }

            Some(page.clone())
        } else {
            drop(bucket);
            self.detached.find_live((inode_id, index))
        }
    }

    /// Publish a pre-charged page after an admission slot has been reserved.
    /// Every growth point reserves fallibly strictly outside bucket write locks.
    fn add_to_cache(
        &self,
        inode_id: InodeId,
        index: PageIndex,
        page: Arc<PageCacheEntry>,
    ) -> CacheInsertResult {
        let key = (inode_id, index);
        let b = PageCacheIndex::bucket_index(key);
        let max_pages = self.max_pages() as usize;

        loop {
            let mut bucket = self.index.bucket(b).write();

            // Check if page already exists in primary index or detached overflow.
            if let Some(existing) = bucket.get(&key) {
                let existing = existing.clone();
                drop(bucket);
                drop(page); // exact cgroup/frame rollback via PageCacheEntry::drop
                return CacheInsertResult::Existing(existing);
            }
            if let Some(existing) = self.detached.find_live(key) {
                drop(bucket);
                drop(page);
                return CacheInsertResult::Existing(existing);
            }

            if self.index.len() >= max_pages {
                drop(bucket);
                return CacheInsertResult::OutOfMemory(page);
            }

            if bucket.len() >= bucket.capacity() {
                drop(bucket);
                if !self.index.reserve_bucket_capacity_unlocked(b, max_pages) {
                    return CacheInsertResult::OutOfMemory(page);
                }
                continue;
            }

            // Lock order remains bucket -> LRU -> workingset / pfn_bucket. LRU
            // growth is fallible and occurs before index publication, so
            // rollback cannot expose a half-indexed page.
            let mut lru = self.lru.lock();
            let lru_idx =
                match lru.try_push_front_with_workingset(page.clone(), Some(&self.workingset)) {
                    Ok(Some(idx)) => idx,
                    Ok(None) | Err(_) => {
                        drop(lru);
                        drop(bucket);
                        return CacheInsertResult::OutOfMemory(page);
                    }
                };

            let pfn = page.pfn();
            let inserted_owner = page.owner_cgroup_id();
            match bucket.try_insert(key, page.clone()) {
                Ok(None) => {
                    self.index.total_len.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (sharded index entry count)
                    self.index.pfn_insert_best_effort(pfn, key);
                    let track_kind = self.owner_lru.on_insert(inserted_owner);
                    page.set_owner_track_kind(inserted_owner, track_kind);
                    self.nr_pages.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (sweep invalidation epoch)
                    self.oom_invalidation_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (OOM admission/clean epoch)
                    self.sync_lru_counts(&lru);
                    drop(lru);
                    drop(bucket);
                    return CacheInsertResult::Inserted(page);
                }
                // Exclusive bucket ownership plus the duplicate check above makes
                // replacement impossible. Restore defensively without allocation.
                Ok(Some(existing)) => {
                    let _ = bucket.try_insert(key, existing.clone());
                    let _ = lru.remove(lru_idx);
                    self.sync_lru_counts(&lru);
                    drop(lru);
                    drop(bucket);
                    drop(page);
                    return CacheInsertResult::Existing(existing);
                }
                Err(_) => {
                    let _ = lru.remove(lru_idx);
                    self.sync_lru_counts(&lru);
                    drop(lru);
                    drop(bucket);
                    return CacheInsertResult::OutOfMemory(page);
                }
            }
        }
    }

    /// Remove a clean, unlocked page from the cache.
    ///
    /// Returns false while any external Arc exists. This preserves the hard
    /// metadata bound: a slot is never reused before the removed entry dies.
    pub fn remove_from_cache(&self, inode_id: InodeId, index: PageIndex) -> bool {
        let key = (inode_id, index);
        let mut bucket = self.index.bucket_for(key).write();

        // A metadata slot cannot be released while an external Arc still keeps
        // that allocation alive. Explicit invalidation therefore succeeds only
        // for the same clean, unlocked, unpinned state accepted by reclaim.
        let Some(indexed) = bucket.get(&key) else {
            return false;
        };
        let lru_idx = indexed.lru_index.load(Ordering::Acquire);
        if lru_idx == u64::MAX {
            // A shrinker has popped this entry and owns the transient Arc. It
            // alone will either requeue or release the slot.
            return false;
        }
        let mut lru = self.lru.lock();
        let lru_matches = lru
            .entries
            .get(lru_idx as usize)
            .and_then(|entry| entry.entry.as_ref())
            .map(|entry| Arc::ptr_eq(entry, indexed))
            .unwrap_or(false);
        if !lru_matches || !PageCacheEntry::can_reclaim(indexed) {
            return false;
        }

        let page = match bucket.remove(&key) {
            Some(page) => page,
            None => return false,
        };
        self.index.total_len.fetch_sub(1, Ordering::AcqRel);
        self.index.pfn_remove(page.pfn(), key);
        let (removed_owner, removed_kind) = page.owner_and_track();
        self.owner_lru.on_remove(removed_owner, removed_kind);
        let lru_page = lru.remove(lru_idx);
        self.workingset.lock().erase_page(inode_id, index);
        self.sync_lru_counts(&lru);
        drop(lru);
        drop(bucket);

        self.nr_pages.fetch_sub(1, Ordering::Relaxed);
        drop(lru_page);
        drop(page);
        self.release_slot();

        true
    }

    /// Force-retire `(inode_id, index)` after its backing object has been
    /// permanently destroyed (e.g., final DRM PRIME teardown after atomic
    /// last-owner election).
    ///
    /// Unlike [`Self::remove_from_cache`], which declines removal whenever a
    /// transient external `Arc<PageCacheEntry>` (such as `reparent_cgroup` or
    /// an in-flight shrinker candidate) is alive, this unindexes the page
    /// immediately on the global [`PAGE_CACHE`] so stale pages cannot remain
    /// resident, and defers releasing its `allocated_slots` metadata count to
    /// [`PageCacheEntry::drop`] once the final `Arc` disappears — preserving
    /// the hard metadata capacity bound with zero spinning and zero allocation.
    pub fn retire_page_from_cache(&self, inode_id: InodeId, index: PageIndex) -> bool {
        let is_global = core::ptr::eq(self, &*PAGE_CACHE);
        let key = (inode_id, index);
        let mut bucket = self.index.bucket_for(key).write();

        let Some(indexed) = bucket.get(&key) else {
            return false;
        };
        let mut lru = self.lru.lock();
        let lru_idx = indexed.lru_index.load(Ordering::Acquire);
        let lru_matches = lru_idx != u64::MAX
            && lru
                .entries
                .get(lru_idx as usize)
                .and_then(|entry| entry.entry.as_ref())
                .is_some_and(|entry| Arc::ptr_eq(entry, indexed));

        if !is_global && (!lru_matches || !PageCacheEntry::can_reclaim(indexed)) {
            return false;
        }

        let page = match bucket.remove(&key) {
            Some(page) => page,
            None => return false,
        };
        self.index.total_len.fetch_sub(1, Ordering::AcqRel);
        self.index.pfn_remove(page.pfn(), key);
        let (removed_owner, removed_kind) = page.owner_and_track();
        self.owner_lru.on_remove(removed_owner, removed_kind);
        let lru_page = if lru_matches {
            lru.remove(lru_idx)
        } else {
            None
        };
        self.workingset.lock().erase_page(inode_id, index);
        self.sync_lru_counts(&lru);
        drop(lru);
        drop(bucket);

        self.nr_pages.fetch_sub(1, Ordering::Relaxed);
        self.clear_dirty(&page);

        if is_global {
            // Arm deferred slot release BEFORE dropping cache-owned Arcs so
            // there is no TOCTOU race with concurrent external Arc drops:
            // if no external Arc exists, `Drop` runs synchronously right here;
            // otherwise the slot stays reserved until the last external Arc dies.
            page.deferred_slot_release.store(true, Ordering::Release);
            drop(lru_page);
            drop(page);
        } else {
            drop(lru_page);
            drop(page);
            self.release_slot();
        }

        true
    }

    /// Find the next resident page without pinning any following entries.
    pub fn next_inode_page(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> Option<Arc<PageCacheEntry>> {
        self.inode_pages_inner::<1>(inode_id, first, last).next()
    }

    /// Walk an inclusive range under the caller's existing inode serialization.
    /// At most 64 Arcs are held, with no heap allocation or bucket lock across
    /// page I/O. Dropping the iterator releases any unconsumed entries.
    pub fn inode_pages(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> impl Iterator<Item = Arc<PageCacheEntry>> + '_ {
        self.inode_pages_inner::<64>(inode_id, first, last)
    }

    fn inode_pages_inner<const N: usize>(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> impl Iterator<Item = Arc<PageCacheEntry>> + '_ {
        let mut cursor = Some(first);
        let mut batch = [const { None }; N];
        let mut pos = 0;
        let mut len = 0;
        let mut indexed_done = false;
        core::iter::from_fn(move || {
            let first = cursor?;
            if first > last {
                return None;
            }
            if pos == len && !indexed_done {
                len = self
                    .index
                    .fill_inode_batch(inode_id, first, last, &mut batch);
                indexed_done = len == 0;
                pos = 0;
            }
            // Detached pages can sit in any gap, including the prefix before
            // the first indexed page and the tail after the index is exhausted.
            let gap_end = match batch[pos].as_ref() {
                Some(page) if page.index == first => None,
                Some(page) => Some(page.index - 1),
                None => Some(last),
            };
            if let Some((index, page)) =
                gap_end.and_then(|end| self.detached.next_inode_page(inode_id, first, end))
            {
                cursor = index.checked_add(1);
                return Some(page);
            }
            let page = batch[pos].take()?;
            pos += 1;
            cursor = page.index.checked_add(1);
            Some(page)
        })
    }

    /// Evict clean, unpinned cached pages of `inode_id` in `[first, last]`
    /// (inclusive). Dirty or actively pinned/in-I/O pages are left untouched.
    /// Used by `POSIX_FADV_DONTNEED` and `O_DIRECT` cache invalidation.
    pub fn invalidate_range(&self, inode_id: InodeId, first: PageIndex, last: PageIndex) -> usize {
        if first > last {
            return 0;
        }
        let mut evicted = 0usize;
        let first_stripe = first >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let last_stripe = last >> PAGE_CACHE_INDEX_BUCKET_SHIFT;
        if last_stripe - first_stripe < PAGE_CACHE_INDEX_BUCKETS as u64 {
            for stripe in first_stripe..=last_stripe {
                let mut cursor = first.max(stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT);
                let stripe_hi = last
                    .min((stripe << PAGE_CACHE_INDEX_BUCKET_SHIFT) | PAGE_CACHE_INDEX_STRIPE_MASK);
                let bucket_idx = PageCacheIndex::bucket_index_for_stripe(inode_id, stripe);
                while cursor <= stripe_hi {
                    let next_idx = {
                        let bucket = self.index.bucket(bucket_idx).read();
                        let res = bucket
                            .range((inode_id, cursor)..=(inode_id, stripe_hi))
                            .next()
                            .map(|(key, _)| key.1);
                        res
                    };
                    let Some(page_index) = next_idx else {
                        break;
                    };
                    if self.remove_from_cache(inode_id, page_index) {
                        evicted += 1;
                    }
                    let Some(next) = page_index.checked_add(1) else {
                        break;
                    };
                    cursor = next;
                }
            }
        } else {
            for bucket_idx in 0..PAGE_CACHE_INDEX_BUCKETS {
                let mut cursor = first;
                while cursor <= last {
                    let next_idx = {
                        let bucket = self.index.bucket(bucket_idx).read();
                        let res = bucket
                            .range((inode_id, cursor)..=(inode_id, last))
                            .next()
                            .map(|(key, _)| key.1);
                        res
                    };
                    let Some(page_index) = next_idx else {
                        break;
                    };
                    if self.remove_from_cache(inode_id, page_index) {
                        evicted += 1;
                    }
                    let Some(next) = page_index.checked_add(1) else {
                        break;
                    };
                    cursor = next;
                }
            }
        }
        evicted
    }

    /// Return `true` if `(inode_id, page_index)` is currently resident and `Uptodate`.
    #[inline]
    pub fn is_page_uptodate(&self, inode_id: InodeId, page_index: PageIndex) -> bool {
        if self
            .index
            .bucket_for((inode_id, page_index))
            .read()
            .get(&(inode_id, page_index))
            .is_some_and(|p| p.is_uptodate())
        {
            return true;
        }
        self.detached
            .find_live((inode_id, page_index))
            .is_some_and(|p| p.is_uptodate())
    }

    /// Return `true` if `PAGE_CACHE` has comfortable headroom for `want`
    /// speculative readahead pages (reserving >= 25% capacity for foreground I/O).
    #[inline]
    pub fn has_readahead_headroom(&self, want: u64) -> bool {
        let cap = self.max_pages();
        let ceiling = cap.saturating_mul(3) / 4;
        let used = self.allocated_slots.load(Ordering::Acquire);
        used.saturating_add(want) <= ceiling
    }

    /// Check `[first, last]` (inclusive) for any resident page carrying the
    /// `PG_readahead` marker, atomically clearing it and recording a readahead hit.
    pub fn check_and_clear_readahead_marker(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> bool {
        if first > last {
            return false;
        }
        let mut hit = false;
        self.index
            .for_each_in_inode_range(inode_id, first, last, |_, page| {
                if page.take_readahead() {
                    hit = true;
                }
            });
        if hit {
            record_readahead_hit();
        }
        hit
    }

    /// Retire a write-through inode after its final reference disappears.
    /// The caller guarantees no new I/O can use this identity. Walk only cache
    /// entries, including sparse files with huge offsets, without allocating.
    pub fn retire_inode(&self, inode_id: InodeId) {
        for bucket_idx in 0..PAGE_CACHE_INDEX_BUCKETS {
            let mut first = 0u64;
            loop {
                let next = {
                    let bucket = self.index.bucket(bucket_idx).read();
                    let res = bucket
                        .range((inode_id, first)..=(inode_id, u64::MAX))
                        .next()
                        .map(|(key, page)| (key.1, page.clone()));
                    res
                };
                let Some((page_idx, page)) = next else {
                    break;
                };
                {
                    let _io = page.lock_io();
                    self.clear_dirty(&page);
                }
                drop(page);
                // A shrinker can retain a transient Arc; the clean page will then
                // be reclaimed by it, and the retired identity is never reused.
                self.remove_from_cache(inode_id, page_idx);
                let Some(next) = page_idx.checked_add(1) else {
                    break;
                };
                first = next;
            }
        }
        self.detached.retire_inode(inode_id);
        self.workingset.lock().erase_inode(inode_id);
    }

    /// Mark a page as dirty, recording the current monotonic clock hint.
    pub fn mark_dirty(&self, page: &PageCacheEntry) {
        self.mark_dirty_at(page, CURRENT_WRITEBACK_CLOCK_MS.load(Ordering::Relaxed));
    }

    /// Mark a page as dirty with an explicit monotonic timestamp (ms).
    pub fn mark_dirty_at(&self, page: &PageCacheEntry, now_ms: u64) {
        let prev = page
            .dirty_state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next_gen = (cur >> 1).wrapping_add(1);
                Some((next_gen << 1) | 1)
            })
            .unwrap_or(0);
        let was_dirty = (prev & 1) != 0;
        if page.detached {
            if !was_dirty {
                page.dirty_since_ms.store(now_ms, Ordering::Release);
            }
            return;
        }
        // Only increment global dirty count on a clean -> dirty transition while
        // still advancing the dirty generation on every re-dirty.
        if !was_dirty {
            page.dirty_since_ms.store(now_ms, Ordering::Release);
            let new_dirty = self
                .nr_dirty
                .fetch_add(1, Ordering::Relaxed) // lint-fetch-add: allow (statistics counter)
                .saturating_add(1);
            if core::ptr::eq(self, &*PAGE_CACHE) {
                let max_pages = self.max_pages();
                let total_dirty =
                    new_dirty.saturating_add(EXTERNAL_DIRTY_PAGES.load(Ordering::Acquire));
                let (bg_thresh, _) =
                    dirty_thresholds_pages(max_pages, dirty_background_ratio(), dirty_ratio());
                if max_pages > 0 && total_dirty >= bg_thresh {
                    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
                }
            }
        }
    }

    /// Clear dirty flag on a page unconditionally.
    pub fn clear_dirty(&self, page: &PageCacheEntry) {
        let prev = page.dirty_state.fetch_and(!1u64, Ordering::AcqRel);
        if (prev & 1) != 0 {
            page.dirty_since_ms.store(0, Ordering::Release);
            if !page.detached {
                self.nr_dirty.fetch_sub(1, Ordering::Relaxed);
                self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (sweep invalidation epoch)
                self.oom_invalidation_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (OOM admission/clean epoch)
                if let Some(mut lru) = self.lru.try_lock() {
                    lru.clear_exhausted();
                }
            }
        }
    }

    /// Clear dirty flag on `page` ONLY if its current dirty generation still
    /// matches `expected_gen`. Preserves any newer dirty mark made after the
    /// writeback snapshot was taken.
    pub fn clear_dirty_if_gen(&self, page: &PageCacheEntry, expected_gen: u64) -> bool {
        let expected = (expected_gen << 1) | 1;
        let cleared = expected_gen << 1;
        if page
            .dirty_state
            .compare_exchange(expected, cleared, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        page.dirty_since_ms.store(0, Ordering::Release);
        if !page.detached {
            self.nr_dirty.fetch_sub(1, Ordering::Relaxed);
            self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (sweep invalidation epoch)
            self.oom_invalidation_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (OOM admission/clean epoch)
            if let Some(mut lru) = self.lru.try_lock() {
                lru.clear_exhausted();
            }
        }
        true
    }

    /// Query the current dirty generation for `(inode_id, page_index)` if
    /// resident (cached or detached) and dirty.
    pub fn page_dirty_generation(&self, inode_id: InodeId, page_index: PageIndex) -> Option<u64> {
        let page = self.find_get_page(inode_id, page_index)?;
        let gen = page.dirty_generation();
        page.put();
        gen
    }

    /// Clear dirty state for `(inode_id, page_index)` strictly if its dirty
    /// generation still equals `expected_gen`.
    pub fn clear_page_dirty_if_gen(
        &self,
        inode_id: InodeId,
        page_index: PageIndex,
        expected_gen: u64,
    ) -> bool {
        let Some(page) = self.find_get_page(inode_id, page_index) else {
            return false;
        };
        let _io = page.lock_io();
        let cleared = self.clear_dirty_if_gen(&page, expected_gen);
        drop(_io);
        page.put();
        cleared
    }

    /// Clear dirty state across all resident
    /// cache pages of `inode_id` in `[first, last]` after a durable filesystem
    /// writeback / JBD2 commit barrier completes, making those pages immediately
    /// eligible for clean LRU reclaim under memory pressure. Allocation-free.
    pub fn clear_inode_dirty_range(
        &self,
        inode_id: InodeId,
        first: PageIndex,
        last: PageIndex,
    ) -> usize {
        if first > last {
            return 0;
        }
        let mut cleared = 0usize;
        for page in self.inode_pages(inode_id, first, last) {
            let _io = page.lock_io();
            if (page.dirty_state.fetch_and(!1u64, Ordering::AcqRel) & 1) != 0 {
                page.dirty_since_ms.store(0, Ordering::Release);
                if !page.detached {
                    self.nr_dirty.fetch_sub(1, Ordering::Relaxed);
                }
                cleared += 1;
            }
        }
        if cleared > 0 {
            self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (sweep invalidation epoch)
            self.oom_invalidation_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (OOM admission/clean epoch)
            if let Some(mut lru) = self.lru.try_lock() {
                lru.clear_exhausted();
            }
        }
        cleared
    }

    /// Clear dirty state on all resident cache pages belonging to `inode_id`.
    pub fn clear_inode_dirty(&self, inode_id: InodeId) -> usize {
        self.clear_inode_dirty_range(inode_id, 0, u64::MAX)
    }

    /// Try to reclaim pages to free memory
    ///
    /// Returns the number of pages reclaimed.
    ///
    /// Continue scanning LRU instead of stopping at first non-reclaimable page.
    /// An attacker could keep pages dirty/pinned to block reclamation if we stopped early.
    ///
    /// Lock ordering: index lock -> LRU lock (same as find_get_page/add_to_cache).
    /// To avoid deadlock, we release LRU before acquiring the index lock.
    pub fn shrink(&self, nr_to_reclaim: usize) -> usize {
        let out = self.shrink_matching(nr_to_reclaim, None, None, false, true, false, false, None);
        if out.reclaimed < nr_to_reclaim && out.low_protected_skipped > 0 {
            let extra = self.shrink_matching(
                nr_to_reclaim - out.reclaimed,
                None,
                None,
                false,
                true,
                false,
                true,
                None,
            );
            return out.reclaimed.saturating_add(extra.reclaimed);
        }
        out.reclaimed
    }

    /// Hard-cap admission reclaim: guarantees a full scan to free at least 1
    /// slot, then caps extra speculative batch scanning to `target_batch * 4`
    /// entries so near-exhausted caches never pay a full-cache walk for extra
    /// headroom, and never breaches `memory.low` for speculative extras.
    #[cfg(test)]
    fn shrink_for_admission(&self, target_batch: usize) -> usize {
        self.shrink_for_admission_with_epoch(target_batch).0
    }

    /// Variant of `shrink_for_admission` that also returns the count of
    /// `isolated_epoch` increments performed by this call itself so
    /// `reserve_admission` discounts its own isolation passes when checking
    /// for competing in-flight batches.
    fn shrink_for_admission_with_epoch(&self, target_batch: usize) -> (usize, u64) {
        let speculative_cap = if target_batch > 1 {
            Some(target_batch.saturating_mul(4))
        } else {
            None
        };
        let out = self.shrink_matching(
            target_batch,
            None,
            None,
            false,
            true,
            false,
            false,
            speculative_cap,
        );
        if out.reclaimed > 0 {
            return (out.reclaimed, out.isolated_epoch_bumps);
        }
        if out.low_protected_skipped > 0 {
            let out2 = self.shrink_matching(1, None, None, false, true, false, true, None);
            return (
                out2.reclaimed,
                out.isolated_epoch_bumps
                    .wrapping_add(out2.isolated_epoch_bumps),
            );
        }
        (0, out.isolated_epoch_bumps)
    }

    /// Nonblocking variant for allocator-triggered low-watermark reclaim:
    /// advances the persistent 2-phase (Inactive -> Active) sweep cursor in
    /// bounded batches, returning `(reclaimed, busy_or_incomplete)`.
    ///
    /// When a full sweep completes with 0 reclaims, `LruList::sweep_exhausted`
    /// remains latched so an immediate `shrink_nonblocking_for_oom` call
    /// observes exhaustion instead of restarting a fresh sweep from zero.
    pub fn shrink_nonblocking(&self, nr_to_reclaim: usize) -> (usize, bool) {
        let resident = self.nr_pages.load(Ordering::Relaxed) as usize;
        if resident == 0 {
            return (0, false);
        }
        let budget = nr_to_reclaim.saturating_mul(4).clamp(64, 512);
        let out = self.shrink_matching(
            nr_to_reclaim,
            Some(budget),
            None,
            true,
            true,
            true,
            false,
            None,
        );
        if out.reclaimed > 0 {
            return (out.reclaimed, out.contended);
        }
        if out.contended {
            return (0, true);
        }
        if out.low_protected_skipped > 0 {
            let fallback = self.shrink_matching(
                nr_to_reclaim,
                Some(budget),
                None,
                true,
                true,
                false,
                true,
                None,
            );
            if fallback.reclaimed > 0 {
                return (fallback.reclaimed, fallback.contended);
            }
            if fallback.contended {
                return (0, true);
            }
            return (0, !fallback.exhausted);
        }
        (0, !out.exhausted)
    }

    /// OOM-killer counterpart to [`Self::shrink_nonblocking`]: traverses the
    /// ordered cache index (`(InodeId, PageIndex)`) by saved key in bounded
    /// lock-hold micro-batches (`LOCK_HOLD_SCAN_BUDGET = 64` entries examined
    /// and up to `BATCH_CAP = 16` evictions per lock hold, dropping both locks
    /// before freeing physical frames).
    ///
    /// Because traversal order depends only on immutable `(InodeId, PageIndex)`
    /// keys, concurrent cache-hit `touch()` promotions, `age_active` demotions,
    /// `kswapd` rotations, and `shrink_owner` scans can never invalidate the
    /// cursor or prevent convergence when all pages remain pinned.
    pub fn shrink_nonblocking_for_oom(&self, nr_to_reclaim: usize) -> (usize, bool) {
        use core::ops::Bound;

        let resident_start = self.nr_pages.load(Ordering::Relaxed) as usize;
        if nr_to_reclaim == 0 || resident_start == 0 {
            return (0, false);
        }

        const BATCH_CAP: usize = 16;
        const LOCK_HOLD_SCAN_BUDGET: usize = 64;
        let max_lock_holds = (resident_start / LOCK_HOLD_SCAN_BUDGET)
            .saturating_add(4)
            .saturating_mul(2)
            .max(16);

        let start_epoch = self.oom_invalidation_epoch.load(Ordering::Acquire);
        let mut reclaimed = 0usize;
        let mut saw_detached = false;
        let mut cursor_bucket = 0usize;
        let mut cursor_key: Option<(InodeId, PageIndex)> = None;

        for _ in 0..max_lock_holds {
            if reclaimed >= nr_to_reclaim {
                return (reclaimed, false);
            }

            let mut batch: [Option<(Arc<PageCacheEntry>, Option<Arc<PageCacheEntry>>)>; BATCH_CAP] =
                [const { None }; BATCH_CAP];
            let mut batch_len = 0usize;
            let mut done_all = false;
            let mut contended = false;

            {
                let want = (nr_to_reclaim - reclaimed).min(BATCH_CAP);
                let mut evict_keys = [(0u64, 0u64); BATCH_CAP];
                let mut evict_low_breach = [0u64; BATCH_CAP];
                let mut evict_len = 0usize;
                let mut examined = 0usize;
                let mut hit_budget_or_want = false;

                while cursor_bucket < PAGE_CACHE_INDEX_BUCKETS {
                    let Some(mut bucket) = self.index.bucket(cursor_bucket).try_write() else {
                        contended = true;
                        hit_budget_or_want = true;
                        break;
                    };
                    let Some(mut lru) = self.lru.try_lock() else {
                        drop(bucket);
                        contended = true;
                        hit_budget_or_want = true;
                        break;
                    };

                    let lower = match cursor_key {
                        Some(k) => Bound::Excluded(k),
                        None => Bound::Unbounded,
                    };
                    let mut bucket_evict_start = evict_len;
                    for (&key, page) in bucket.range((lower, Bound::Unbounded)) {
                        if examined >= LOCK_HOLD_SCAN_BUDGET || evict_len >= want {
                            hit_budget_or_want = true;
                            break;
                        }
                        cursor_key = Some(key);
                        examined += 1;
                        // Skip nodes currently detached by an in-flight blocking
                        // shrinker (between `detach()` and `bucket.write()`): such a
                        // page still has strong_count == 2 (index + shrinker stack),
                        // so only its owning shrinker may remove/release its slot.
                        let lru_idx = page.lru_index.load(Ordering::Acquire);
                        let lru_matches = lru_idx != u64::MAX
                            && lru
                                .entries
                                .get(lru_idx as usize)
                                .and_then(|entry| entry.entry.as_ref())
                                .map(|entry| Arc::ptr_eq(entry, page))
                                .unwrap_or(false);
                        if !lru_matches {
                            saw_detached = true;
                            continue;
                        }
                        let owner_cg = page.owner_cgroup_id();
                        let prot = self.query_memcg_protection(owner_cg);
                        if prot == MemcgProtection::Min {
                            continue;
                        }
                        if PageCacheEntry::can_reclaim(page) {
                            evict_keys[evict_len] = key;
                            evict_low_breach[evict_len] = if prot == MemcgProtection::Low {
                                owner_cg
                            } else {
                                0
                            };
                            evict_len += 1;
                        }
                    }

                    let mut removed_in_bucket = false;
                    if bucket_evict_start < evict_len {
                        let Some(mut ws) = self.workingset.try_lock() else {
                            evict_len = bucket_evict_start;
                            drop(lru);
                            drop(bucket);
                            contended = true;
                            hit_budget_or_want = true;
                            break;
                        };
                        while bucket_evict_start < evict_len {
                            let key = evict_keys[bucket_evict_start];
                            let owner_lock = if let Some(indexed_arc) = bucket.get(&key) {
                                let (removed_owner, track_kind) = indexed_arc.owner_and_track();
                                match self
                                    .owner_lru
                                    .try_lock_for_remove(removed_owner, track_kind)
                                {
                                    Some(lock) => Some(lock),
                                    None => {
                                        evict_len = bucket_evict_start;
                                        contended = true;
                                        hit_budget_or_want = true;
                                        break;
                                    }
                                }
                            } else {
                                None
                            };
                            if let Some(indexed_arc) = bucket.remove(&key) {
                                self.index.total_len.fetch_sub(1, Ordering::AcqRel);
                                let removed_owner = indexed_arc.owner_cgroup_id();
                                // Commit and release the leaf `owner_lru` lock
                                // strictly BEFORE `pfn_remove()` acquires its
                                // PFN bucket write lock.
                                if let Some(lock) = owner_lock {
                                    lock.commit();
                                }
                                self.index.pfn_remove(indexed_arc.pfn(), key);
                                let lru_idx = indexed_arc.lru_index.load(Ordering::Acquire);
                                let lru_arc = lru.remove(lru_idx);
                                debug_assert!(lru_arc.is_some());
                                ws.record_eviction(
                                    indexed_arc.inode_id,
                                    indexed_arc.index,
                                    removed_owner,
                                );
                                batch[batch_len] = Some((indexed_arc, lru_arc));
                                batch_len += 1;
                                removed_in_bucket = true;
                            } else {
                                evict_low_breach[bucket_evict_start] = 0;
                            }
                            bucket_evict_start += 1;
                        }
                    }
                    if removed_in_bucket {
                        lru.reset_sweep();
                        self.sync_lru_counts(&lru);
                    }
                    drop(lru);
                    drop(bucket);

                    if hit_budget_or_want {
                        break;
                    }
                    cursor_bucket += 1;
                    cursor_key = None;
                }
                if !hit_budget_or_want {
                    done_all = true;
                }
                for &cg_id in evict_low_breach.iter().take(evict_len) {
                    if cg_id != 0 {
                        self.notify_memcg_low_breach(cg_id);
                    }
                }
            }

            for slot in batch.iter_mut().take(batch_len) {
                drop(slot.take());
                self.nr_pages.fetch_sub(1, Ordering::Relaxed);
                self.release_slot();
                reclaimed += 1;
                PAGES_RECLAIMED_TOTAL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
            }

            if contended {
                return (reclaimed, true);
            }

            if reclaimed >= nr_to_reclaim {
                return (reclaimed, false);
            }
            if done_all {
                if reclaimed == 0
                    && (saw_detached
                        || self.oom_invalidation_epoch.load(Ordering::Acquire) != start_epoch)
                {
                    return (0, true);
                }
                return (reclaimed, false);
            }
        }

        // Index grew continuously across all bounded lock holds: report
        // incomplete so OOM retries rather than prematurely killing.
        (reclaimed, true)
    }

    /// Bounded nonblocking reclaim for `kswapd0` / direct reclaim: scans strictly
    /// up to `max_scan` entries (from the Inactive list when `allow_active_demote`
    /// is `false`, protecting Active hot pages until aged) and returns the exact
    /// examined and reclaimed counts.
    pub fn shrink_nonblocking_budgeted(
        &self,
        nr_to_reclaim: usize,
        max_scan: usize,
        allow_active_demote: bool,
    ) -> ShrinkOutcome {
        self.shrink_nonblocking_budgeted_with_low(
            nr_to_reclaim,
            max_scan,
            allow_active_demote,
            false,
        )
    }

    /// Bounded nonblocking reclaim with explicit `memory.low` breach control
    /// (`ignore_low_protection = false` on pass 1, `true` on pass 2 if pass 1
    /// skipped `memory.low`-protected pages while `memory.min` remains strictly
    /// honored on both passes).
    pub fn shrink_nonblocking_budgeted_with_low(
        &self,
        nr_to_reclaim: usize,
        max_scan: usize,
        allow_active_demote: bool,
        ignore_low_protection: bool,
    ) -> ShrinkOutcome {
        self.shrink_matching(
            nr_to_reclaim,
            Some(max_scan),
            None,
            true,
            allow_active_demote,
            false,
            ignore_low_protection,
            None,
        )
    }

    /// Return the exact tracked resident page-cache count for `owner_cgroup_id`
    /// (`None` only if an overflow owner entry failed to allocate under OOM).
    #[inline]
    pub fn owner_resident_pages(&self, owner_cgroup_id: u64) -> Option<usize> {
        self.owner_lru.resident_pages(owner_cgroup_id)
    }

    /// Single-decision-point helper for `charge_owner_or_reclaim` returning
    /// `(outcome, used_bloom_fallback)` so the sticky `saw_bloom_fallback` flag
    /// can never diverge from whether the pass took the Bloom fallback path.
    fn shrink_owner_for_admission_pass(
        &self,
        owner_cgroup_id: u64,
        nr_to_reclaim: usize,
        bloom_cursors: &mut OwnerLruCursors,
    ) -> (ShrinkOutcome, bool) {
        if nr_to_reclaim == 0 || self.owner_lru.resident_pages(owner_cgroup_id) == Some(0) {
            return (
                ShrinkOutcome {
                    reclaimed: 0,
                    scanned: 0,
                    unevictable_scanned: 0,
                    promoted: 0,
                    contended: false,
                    exhausted: true,
                    low_protected_skipped: 0,
                    isolated_epoch_bumps: 0,
                },
                false,
            );
        }
        let ids = [owner_cgroup_id];
        if owner_cgroup_id >= OWNER_LRU_INLINE_SLOTS as u64
            && self.owner_lru.bloom_may_contain(owner_cgroup_id)
        {
            let outcome = self.shrink_matching_with_cursors(
                nr_to_reclaim,
                Some(OWNER_SHRINK_SCAN_BUDGET),
                Some(&ids),
                false,
                true,
                false,
                true,
                None,
                Some(bloom_cursors),
            );
            return (outcome, true);
        }
        let (mut cursors, cursor_gen) = self.owner_lru.load_cursors(owner_cgroup_id);
        let outcome = self.shrink_matching_with_cursors(
            nr_to_reclaim,
            Some(OWNER_SHRINK_SCAN_BUDGET),
            Some(&ids),
            false,
            true,
            false,
            true,
            None,
            Some(&mut cursors),
        );
        self.owner_lru
            .save_cursors(owner_cgroup_id, cursor_gen, cursors);
        (outcome, false)
    }

    /// Reclaim only pages charged to one origin cgroup, returning full scan
    /// telemetry. Short-circuits in O(1) without touching `self.lru` when the
    /// owner has zero resident cached pages, resumes from the owner's persistent
    /// LRU cursors, and bounds each call to [`OWNER_SHRINK_SCAN_BUDGET`] nodes
    /// (`#455 mm-alloc-cache-6`).
    fn shrink_owner_with_outcome(
        &self,
        owner_cgroup_id: u64,
        nr_to_reclaim: usize,
    ) -> ShrinkOutcome {
        let mut local_cursors = OwnerLruCursors::reset();
        self.shrink_owner_for_admission_pass(owner_cgroup_id, nr_to_reclaim, &mut local_cursors)
            .0
    }

    /// Reclaim only pages charged to one origin cgroup. Used after a memory.max
    /// refusal so a tenant can replace its own clean working set without
    /// evicting another tenant merely to retry the same charge.
    fn shrink_owner(&self, owner_cgroup_id: u64, nr_to_reclaim: usize) -> usize {
        self.shrink_owner_with_outcome(owner_cgroup_id, nr_to_reclaim)
            .reclaimed
    }

    /// Reclaim clean cached pages charged to any cgroup in `cgroup_ids`
    /// (supporting hierarchical cgroup v2 `memory.reclaim` and `memory.high`
    /// subtree reclaim without disturbing unrelated tenants), honoring child
    /// `memory.min` unconditionally and `memory.low` unless `ignore_low_protection`
    /// is set. Returns `(reclaimed, low_protected_skipped)`.
    pub fn shrink_subtree_with_low(
        &self,
        cgroup_ids: &[u64],
        nr_to_reclaim: usize,
        ignore_low_protection: bool,
    ) -> (usize, usize) {
        if cgroup_ids.is_empty()
            || nr_to_reclaim == 0
            || self
                .owner_lru
                .all_zero_without_concurrent_mutation(cgroup_ids)
        {
            return (0, 0);
        }
        let outcome = self.shrink_matching(
            nr_to_reclaim,
            None,
            Some(cgroup_ids),
            false,
            true,
            false,
            ignore_low_protection,
            None,
        );
        (outcome.reclaimed, outcome.low_protected_skipped)
    }

    /// Reclaim clean cached pages charged to any cgroup in `cgroup_ids`
    /// (pass 1 respects `memory.min` and `memory.low`; pass 2 only reclaims
    /// `memory.low` if pass 1 fell short and skipped low-protected pages).
    pub fn shrink_subtree(&self, cgroup_ids: &[u64], nr_to_reclaim: usize) -> usize {
        let (reclaimed, low_skipped) =
            self.shrink_subtree_with_low(cgroup_ids, nr_to_reclaim, false);
        if reclaimed < nr_to_reclaim && low_skipped > 0 {
            let (extra, _) =
                self.shrink_subtree_with_low(cgroup_ids, nr_to_reclaim - reclaimed, true);
            reclaimed.saturating_add(extra)
        } else {
            reclaimed
        }
    }

    /// Check whether `pfn` currently belongs to a clean, `Uptodate`, unpinned
    /// resident `PageCacheEntry` that `kcompactd0` can migrate in place (O(1)
    /// via the sharded PFN reverse lookup table).
    pub fn is_clean_migratable_pfn(&self, pfn: u64) -> bool {
        if pfn == 0 || self.nr_pages.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let check_entry = |page: &Arc<PageCacheEntry>| -> bool {
            page.pfn() == pfn
                && page.lru_index.load(Ordering::Acquire) != u64::MAX
                && Arc::strong_count(page) == 2
                && page.refcount() == 0
                && !page.is_dirty()
                && page.state() == PageState::Uptodate
                && page.io_lock.try_lock().is_some()
        };
        if let Some(Some(key)) = self.index.try_lookup_pfn(pfn) {
            let Some(bucket) = self.index.bucket_for(key).try_read() else {
                return false;
            };
            if let Some(page) = bucket.get(&key) {
                return check_entry(page);
            }
            return false;
        }
        if !self.index.pfn_index_incomplete.load(Ordering::Acquire) {
            return false;
        }
        // Slow fallback only if an earlier OOM left the PFN side-table incomplete.
        for b in 0..PAGE_CACHE_INDEX_BUCKETS {
            let Some(bucket) = self.index.bucket(b).try_read() else {
                continue;
            };
            for (_, page) in bucket.iter() {
                if page.pfn() == pfn {
                    return check_entry(page);
                }
            }
        }
        false
    }

    /// Migrate a clean, unpinned `PageCacheEntry` backing `src_pfn` to `dst_pfn`
    /// using `copy_fn(src_pfn, dst_pfn)` to copy the 4 KiB contents while holding
    /// exclusive bucket + LRU + page I/O locks so no concurrent reader, writer,
    /// `mmap`, or shrinker can observe a torn frame or old PFN.
    ///
    /// Returns `true` iff ownership of `dst_pfn` transferred into the
    /// `PageCacheEntry` (caller is then responsible for freeing `src_pfn`).
    /// On `false`, `PageCacheEntry` is untouched and caller must free `dst_pfn`.
    pub fn migrate_clean_page_frame_with<F>(&self, src_pfn: u64, dst_pfn: u64, copy_fn: F) -> bool
    where
        F: FnOnce(u64, u64) -> bool,
    {
        if src_pfn == 0 || dst_pfn == 0 || src_pfn == dst_pfn {
            return false;
        }
        if self.nr_pages.load(Ordering::Relaxed) == 0 {
            return false;
        }
        // Phase 1: O(1) lookup via sharded PFN reverse table (falling back to
        // per-bucket scan only if an earlier OOM marked the table incomplete).
        let candidate_key = self.index.lookup_pfn(src_pfn).or_else(|| {
            if !self.index.pfn_index_incomplete.load(Ordering::Acquire) {
                return None;
            }
            for b in 0..PAGE_CACHE_INDEX_BUCKETS {
                let bucket = self.index.bucket(b).read();
                for (&key, page) in bucket.iter() {
                    if page.pfn() == src_pfn {
                        return Some(key);
                    }
                }
            }
            None
        });
        let Some(key) = candidate_key else {
            return false;
        };

        // Phase 2: canonical `bucket.write() -> lru.lock() -> page.io_lock.try_lock()`
        // guarantees zero concurrent readers/mmaps/shrinkers hold an external Arc.
        let bucket = self.index.bucket_for(key).write();
        let Some(page) = bucket.get(&key) else {
            return false;
        };
        if page.pfn() != src_pfn {
            return false;
        }
        let lru = self.lru.lock();
        let lru_idx = page.lru_index.load(Ordering::Acquire);
        let lru_matches = lru_idx != u64::MAX
            && lru
                .entries
                .get(lru_idx as usize)
                .and_then(|e| e.entry.as_ref())
                .map(|e| Arc::ptr_eq(e, page))
                .unwrap_or(false);
        if !lru_matches
            || Arc::strong_count(page) != 2
            || page.refcount() != 0
            || page.is_dirty()
            || page.state() != PageState::Uptodate
        {
            return false;
        }
        let Some(_io) = page.io_lock.try_lock() else {
            return false;
        };
        if !copy_fn(src_pfn, dst_pfn) {
            return false;
        }
        page.pfn.store(dst_pfn, Ordering::Release);
        self.index.pfn_migrate(src_pfn, dst_pfn, key);
        drop(_io);
        drop(lru);
        drop(bucket);
        true
    }

    /// Bare-metal physical-frame migration wrapper for `kcompactd0`.
    pub fn migrate_clean_page_frame(&self, src_pfn: u64, dst_pfn: u64) -> bool {
        self.migrate_clean_page_frame_with(src_pfn, dst_pfn, |s_pfn, d_pfn| {
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                let Some(src_virt) = crate::try_phys_to_virt(
                    PhysAddr::new(s_pfn * PAGE_SIZE as u64),
                    PAGE_SIZE as u64,
                ) else {
                    return false;
                };
                let Some(dst_virt) = crate::try_phys_to_virt(
                    PhysAddr::new(d_pfn * PAGE_SIZE as u64),
                    PAGE_SIZE as u64,
                ) else {
                    return false;
                };
                // SAFETY: Both `src_virt` and `dst_virt` are distinct, exclusively owned
                // direct-mapped 4 KiB physical frames validated by `try_phys_to_virt`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src_virt.as_ptr::<u8>(),
                        dst_virt.as_mut_ptr::<u8>(),
                        PAGE_SIZE,
                    );
                }
                true
            }
            #[cfg(any(test, feature = "host_harness"))]
            {
                let _ = (s_pfn, d_pfn);
                false
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn shrink_matching(
        &self,
        nr_to_reclaim: usize,
        max_scan_budget: Option<usize>,
        owner_cgroup_ids: Option<&[u64]>,
        nonblocking: bool,
        allow_active_demote: bool,
        persist_sweep: bool,
        ignore_low_protection: bool,
        speculative_scan_cap_after_first: Option<usize>,
    ) -> ShrinkOutcome {
        self.shrink_matching_with_cursors(
            nr_to_reclaim,
            max_scan_budget,
            owner_cgroup_ids,
            nonblocking,
            allow_active_demote,
            persist_sweep,
            ignore_low_protection,
            speculative_scan_cap_after_first,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn shrink_matching_with_cursors(
        &self,
        nr_to_reclaim: usize,
        max_scan_budget: Option<usize>,
        owner_cgroup_ids: Option<&[u64]>,
        nonblocking: bool,
        allow_active_demote: bool,
        persist_sweep: bool,
        ignore_low_protection: bool,
        speculative_scan_cap_after_first: Option<usize>,
        mut persistent_owner_cursors: Option<&mut OwnerLruCursors>,
    ) -> ShrinkOutcome {
        let mut reclaimed = 0usize;
        let mut contended = false;
        let mut exhausted = false;
        let mut scanned = 0usize;
        let mut unevictable_scanned = 0usize;
        let mut promoted = 0usize;
        let mut low_protected_skipped = 0usize;
        let resident = self.nr_pages.load(Ordering::Relaxed) as usize;
        // Interleaved global reclaim can perform up to 1 Inactive pass + 2 Active
        // passes + 1 final Active rescan for late Inactive promotions (< 4 * resident).
        let default_scan_multiplier = if allow_active_demote && owner_cgroup_ids.is_none() {
            4
        } else {
            3
        };
        let mut max_scan = match max_scan_budget {
            Some(budget) => budget,
            None => resident.saturating_mul(default_scan_multiplier).max(4),
        };
        if nr_to_reclaim == 0 || max_scan == 0 || resident == 0 {
            return ShrinkOutcome {
                reclaimed: 0,
                scanned: 0,
                unevictable_scanned: 0,
                promoted: 0,
                contended: false,
                exhausted: resident == 0,
                low_protected_skipped: 0,
                isolated_epoch_bumps: 0,
            };
        }

        // Blocking multi-page global reclaim (e.g. `shrink_for_admission(32)`
        // and `shrink(n)`) uses Linux-style batch isolation (`isolate_lru_folios`)
        // to cut global `self.lru` spinlock round-trips from 2*N down to ~2.
        if !nonblocking && owner_cgroup_ids.is_none() && nr_to_reclaim > 1 {
            return self.shrink_matching_batched(
                nr_to_reclaim,
                max_scan_budget,
                max_scan,
                allow_active_demote,
                ignore_low_protection,
                speculative_scan_cap_after_first,
            );
        }

        // Non-persistent sweep state (used by blocking admission / kswapd),
        // seeded from persistent owner cursors when invoked via `shrink_owner*`.
        let mut local_inactive_rem: Option<usize> = match persistent_owner_cursors.as_deref() {
            Some(c) if c.in_active_phase() || c.in_unevictable_phase() => Some(0),
            Some(c) => c.rem(),
            None => None,
        };
        let mut local_active_rem: Option<usize> = match persistent_owner_cursors.as_deref() {
            Some(c) if c.in_unevictable_phase() => Some(0),
            Some(c) if c.in_active_phase() => c.rem(),
            _ => None,
        };
        let mut local_unevictable_rem: Option<usize> = match persistent_owner_cursors.as_deref() {
            Some(c) if c.in_unevictable_phase() => c.rem(),
            _ => None,
        };
        let mut local_unevictable_probed = false;
        let mut local_prefer_active = false;
        let mut local_owner_inactive_cursor: Option<u64> = match persistent_owner_cursors.as_deref()
        {
            Some(c) if !c.in_active_phase() && !c.in_unevictable_phase() => c.cursor(),
            _ => None,
        };
        let mut local_owner_active_cursor: Option<u64> = match persistent_owner_cursors.as_deref() {
            Some(c) if c.in_active_phase() && !c.in_unevictable_phase() => c.cursor(),
            _ => None,
        };
        let mut local_owner_unevictable_cursor: Option<u64> =
            match persistent_owner_cursors.as_deref() {
                Some(c) if c.in_unevictable_phase() => c.cursor(),
                _ => None,
            };
        let mut local_active_cleared_ref = persistent_owner_cursors.as_deref().is_some_and(|c| {
            c.in_active_phase() && !c.in_unevictable_phase() && c.active_cleared_ref()
        });
        let mut local_active_second_pass = persistent_owner_cursors.as_deref().is_some_and(|c| {
            c.in_unevictable_phase() || (c.in_active_phase() && c.active_second_pass())
        });
        let mut local_pending_active_rescan = false;
        let mut local_full_sweep_without_progress = persistent_owner_cursors
            .as_deref()
            .map(|c| c.full_sweep_without_progress())
            .unwrap_or(true);
        // For budgeted non-persistent sweeps (e.g. kswapd), reserve up to 25%
        // (capped at `UNEVICTABLE_RESCUE_PROBE`) at the tail of the scan budget
        // so repeated budgeted calls still walk `Unevictable` when `Inactive`
        // is filled with protected/dirty pages, while paying zero probe cost on
        // the fast path when `Inactive` already yields clean victims.
        let budgeted_probe_reserve = if !persist_sweep && max_scan_budget.is_some() {
            UNEVICTABLE_RESCUE_PROBE.min(max_scan / 4)
        } else {
            0
        };

        while reclaimed < nr_to_reclaim && scanned < max_scan {
            let remaining_budget = max_scan - scanned;
            // Phase 1 & 2 lock acquisition:
            // - On the nonblocking reclaim path, acquire `lru.try_lock()`, pick
            //   the candidate, then nonblockingly `try_write()` the target index
            //   bucket while retaining `lru` (zero blocking `self.lru.lock()`
            //   and deadlock-free via `try_write`). If the bucket is contended,
            //   restore the detached node in place before dropping `lru`.
            // - On the blocking admission path, detach under `lru.lock()`, drop
            //   `lru`, then lock the target bucket in canonical `bucket -> lru` order.
            let (mut bucket, mut held_lru, detached_idx, page, was_active) = if nonblocking {
                let Some(mut lru) = self.lru.try_lock() else {
                    contended = true;
                    break;
                };
                let reserve = if budgeted_probe_reserve > 0
                    && reclaimed == 0
                    && !local_unevictable_probed
                    && lru.unevictable_count > 0
                {
                    budgeted_probe_reserve
                } else {
                    0
                };
                let (selection, extra_scanned, extra_promoted) = if persist_sweep {
                    self.select_persistent_candidate(
                        &mut lru,
                        remaining_budget,
                        &mut unevictable_scanned,
                    )
                } else if reserve > 0 && remaining_budget <= reserve {
                    local_unevictable_probed = true;
                    let before_unev = lru.unevictable_count;
                    let mut step = remaining_budget.min(lru.unevictable_count);
                    if lru.sweep_phase == SweepPhase::Unevictable && lru.sweep_remaining > 0 {
                        step = step.min(lru.sweep_remaining);
                    }
                    let (cand, unev_extra) =
                        lru.detach_unevictable_reclaim_candidate(step, owner_cgroup_ids);
                    unevictable_scanned = unevictable_scanned
                        .saturating_add(unev_extra.saturating_add(usize::from(cand.is_some())));
                    if lru.sweep_phase == SweepPhase::Unevictable {
                        lru.sweep_remaining = lru
                            .sweep_remaining
                            .saturating_sub(unev_extra.saturating_add(usize::from(cand.is_some())));
                        if lru.unevictable_count < before_unev {
                            self.sweep_epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (epoch counter)
                        }
                    }
                    let sel = match cand {
                        Some((idx, page, was_active)) => CandidateSelection::Candidate {
                            idx,
                            page,
                            was_active,
                        },
                        None if unev_extra < remaining_budget => CandidateSelection::Yield,
                        None => CandidateSelection::Stop { exhausted: false },
                    };
                    (sel, unev_extra, 0)
                } else {
                    let step_budget = remaining_budget.saturating_sub(reserve);
                    Self::select_local_candidate(
                        &mut lru,
                        step_budget,
                        allow_active_demote,
                        owner_cgroup_ids,
                        &mut local_inactive_rem,
                        &mut local_active_rem,
                        &mut local_unevictable_rem,
                        &mut local_prefer_active,
                        &mut local_owner_inactive_cursor,
                        &mut local_owner_active_cursor,
                        &mut local_owner_unevictable_cursor,
                        &mut local_active_cleared_ref,
                        &mut local_active_second_pass,
                        &mut local_pending_active_rescan,
                        &mut unevictable_scanned,
                    )
                };
                self.sync_lru_counts(&lru);
                scanned = scanned.saturating_add(extra_scanned);
                promoted = promoted.saturating_add(extra_promoted);
                let (detached_idx, page, was_active) = match selection {
                    CandidateSelection::Candidate {
                        idx,
                        page,
                        was_active,
                    } => (idx, page, was_active),
                    CandidateSelection::Yield => {
                        drop(lru);
                        continue;
                    }
                    CandidateSelection::Stop {
                        exhausted: hit_exhausted,
                    } => {
                        if hit_exhausted {
                            exhausted = true;
                            break;
                        }
                        if reserve > 0 && scanned < max_scan {
                            // Main budget slice hit `reserve` without finding a
                            // victim; continue into the reserved Unevictable
                            // probe slice on the next loop iteration.
                            drop(lru);
                            continue;
                        }
                        break;
                    }
                };
                let Some(bucket) = self
                    .index
                    .bucket_for((page.inode_id, page.index))
                    .try_write()
                else {
                    if persist_sweep && lru.sweep_phase == SweepPhase::Unevictable {
                        lru.restore_detached_tail_to_unevictable(detached_idx, page);
                    } else {
                        lru.restore_detached_tail_to(detached_idx, page, was_active);
                    }
                    if persist_sweep {
                        lru.sweep_remaining = lru.sweep_remaining.saturating_add(1);
                    }
                    self.sync_lru_counts(&lru);
                    contended = true;
                    break;
                };
                (bucket, Some(lru), detached_idx, page, was_active)
            } else {
                let (selection, extra_scanned, extra_promoted, hit_probe_reserve) = {
                    let mut lru = self.lru.lock();
                    let reserve = if budgeted_probe_reserve > 0
                        && reclaimed == 0
                        && !local_unevictable_probed
                        && lru.unevictable_count > 0
                    {
                        budgeted_probe_reserve
                    } else {
                        0
                    };
                    let (sel, extra, prom) = if reserve > 0 && remaining_budget <= reserve {
                        local_unevictable_probed = true;
                        let before_unev = lru.unevictable_count;
                        let mut step = remaining_budget.min(lru.unevictable_count);
                        if lru.sweep_phase == SweepPhase::Unevictable && lru.sweep_remaining > 0 {
                            step = step.min(lru.sweep_remaining);
                        }
                        let (cand, unev_extra) =
                            lru.detach_unevictable_reclaim_candidate(step, owner_cgroup_ids);
                        unevictable_scanned = unevictable_scanned
                            .saturating_add(unev_extra.saturating_add(usize::from(cand.is_some())));
                        if lru.sweep_phase == SweepPhase::Unevictable {
                            lru.sweep_remaining = lru.sweep_remaining.saturating_sub(
                                unev_extra.saturating_add(usize::from(cand.is_some())),
                            );
                            if lru.unevictable_count < before_unev {
                                // lint-fetch-add: allow (epoch counter)
                                self.sweep_epoch.fetch_add(1, Ordering::Release);
                            }
                        }
                        let sel = match cand {
                            Some((idx, page, was_active)) => CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            None if unev_extra < remaining_budget => CandidateSelection::Yield,
                            None => CandidateSelection::Stop { exhausted: false },
                        };
                        (sel, unev_extra, 0)
                    } else {
                        let step_budget = remaining_budget.saturating_sub(reserve);
                        Self::select_local_candidate(
                            &mut lru,
                            step_budget,
                            allow_active_demote,
                            owner_cgroup_ids,
                            &mut local_inactive_rem,
                            &mut local_active_rem,
                            &mut local_unevictable_rem,
                            &mut local_prefer_active,
                            &mut local_owner_inactive_cursor,
                            &mut local_owner_active_cursor,
                            &mut local_owner_unevictable_cursor,
                            &mut local_active_cleared_ref,
                            &mut local_active_second_pass,
                            &mut local_pending_active_rescan,
                            &mut unevictable_scanned,
                        )
                    };
                    self.sync_lru_counts(&lru);
                    (sel, extra, prom, reserve > 0)
                };
                scanned = scanned.saturating_add(extra_scanned);
                promoted = promoted.saturating_add(extra_promoted);
                let (detached_idx, page, was_active) = match selection {
                    CandidateSelection::Candidate {
                        idx,
                        page,
                        was_active,
                    } => (idx, page, was_active),
                    CandidateSelection::Yield => continue,
                    CandidateSelection::Stop {
                        exhausted: hit_exhausted,
                    } => {
                        if hit_exhausted {
                            if persistent_owner_cursors.is_some()
                                && !local_full_sweep_without_progress
                                && reclaimed == 0
                            {
                                // Resumed from a mid-sweep cursor after prior
                                // reclaim progress and reached the end without
                                // finding a victim (e.g. replacement clean pages
                                // were inserted onto Inactive while the cursor
                                // entered an empty Active phase). Wrap once to a
                                // fresh Inactive sweep within the remaining budget.
                                local_full_sweep_without_progress = true;
                                local_inactive_rem = None;
                                local_active_rem = None;
                                local_unevictable_rem = None;
                                local_prefer_active = false;
                                local_owner_inactive_cursor = None;
                                local_owner_active_cursor = None;
                                local_owner_unevictable_cursor = None;
                                local_active_cleared_ref = false;
                                local_active_second_pass = false;
                                local_pending_active_rescan = false;
                                if scanned < max_scan {
                                    continue;
                                }
                                break;
                            }
                            exhausted = true;
                            break;
                        }
                        if hit_probe_reserve && scanned < max_scan {
                            continue;
                        }
                        break;
                    }
                };
                let bucket = self.index.bucket_for((page.inode_id, page.index)).write();
                (bucket, None, detached_idx, page, was_active)
            };
            scanned = scanned.saturating_add(1);
            let still_indexed = bucket
                .get(&(page.inode_id, page.index))
                .map(|indexed| Arc::ptr_eq(indexed, &page))
                .unwrap_or(false);

            if !still_indexed {
                // A concurrent explicit removal won the race and performed all
                // accounting. Never remove a newer same-key page by key alone.
                // Recycle the detached LRU node BEFORE dropping `page` so any
                // deferred slot release in `PageCacheEntry::drop` sees the
                // recycled node back on `free_head`.
                let mut lru = held_lru.take().unwrap_or_else(|| self.lru.lock());
                lru.recycle_detached(detached_idx);
                self.sync_lru_counts(&lru);
                drop(lru);
                drop(bucket);
                drop(page);
                continue;
            }

            let owner_cg = page.owner_cgroup_id();
            let owner_matches = owner_cgroup_ids
                .map(|owners| owners.contains(&owner_cg))
                .unwrap_or(true);
            // N-23: Always enforce child cgroup memory.min/memory.low protection
            // even during hierarchical subtree reclaim (`owner_cgroup_ids.is_some()`).
            let prot = self.query_memcg_protection(owner_cg);
            let blocked_by_prot = match prot {
                MemcgProtection::Min => true,
                MemcgProtection::Low if !ignore_low_protection => {
                    low_protected_skipped = low_protected_skipped.saturating_add(1);
                    true
                }
                _ => false,
            };
            if !owner_matches || blocked_by_prot || !PageCacheEntry::can_reclaim(&page) {
                // Keep bucket -> LRU order while restoring the reserved node so
                // explicit removal cannot detach the index entry between
                // validation and publication. No allocation can occur here.
                let mut lru = held_lru.take().unwrap_or_else(|| self.lru.lock());
                lru.restore_detached_to(detached_idx, page, was_active);
                self.sync_lru_counts(&lru);
                drop(lru);
                drop(bucket);
                continue;
            }

            let breached_low_cgroup = if prot == MemcgProtection::Low {
                owner_cg
            } else {
                0
            };
            let evict_inode = page.inode_id;
            let evict_index = page.index;
            let evict_cgroup = owner_cg;
            let evict_pfn = page.pfn();

            // In nonblocking reclaim, acquire `workingset` and any required
            // `owner_lru` tracker lock nonblockingly BEFORE committing the
            // bucket removal so we never spin while holding `bucket` and `lru`.
            let (mut ws_guard, mut owner_remove_lock) = if nonblocking {
                let Some(ws) = self.workingset.try_lock() else {
                    let mut lru = held_lru.take().unwrap_or_else(|| self.lru.lock());
                    if persist_sweep && lru.sweep_phase == SweepPhase::Unevictable {
                        lru.restore_detached_tail_to_unevictable(detached_idx, page);
                    } else {
                        lru.restore_detached_tail_to(detached_idx, page, was_active);
                    }
                    if persist_sweep {
                        lru.sweep_remaining = lru.sweep_remaining.saturating_add(1);
                    }
                    self.sync_lru_counts(&lru);
                    drop(lru);
                    drop(bucket);
                    contended = true;
                    break;
                };
                let (remove_owner, track_kind) = page.owner_and_track();
                let Some(owner_lock) = self.owner_lru.try_lock_for_remove(remove_owner, track_kind)
                else {
                    drop(ws);
                    let mut lru = held_lru.take().unwrap_or_else(|| self.lru.lock());
                    if persist_sweep && lru.sweep_phase == SweepPhase::Unevictable {
                        lru.restore_detached_tail_to_unevictable(detached_idx, page);
                    } else {
                        lru.restore_detached_tail_to(detached_idx, page, was_active);
                    }
                    if persist_sweep {
                        lru.sweep_remaining = lru.sweep_remaining.saturating_add(1);
                    }
                    self.sync_lru_counts(&lru);
                    drop(lru);
                    drop(bucket);
                    contended = true;
                    break;
                };
                (Some(ws), Some(owner_lock))
            } else {
                (None, None)
            };

            let removed = bucket.remove(&(evict_inode, evict_index));
            debug_assert!(removed.is_some());
            if let Some(ref removed_page) = removed {
                self.index.total_len.fetch_sub(1, Ordering::AcqRel);
                // Commit and release the leaf `owner_lru` lock strictly BEFORE
                // `pfn_remove()` acquires its PFN bucket write lock.
                if let Some(lock) = owner_remove_lock.take() {
                    lock.commit();
                } else {
                    let (removed_owner, removed_kind) = removed_page.owner_and_track();
                    self.owner_lru.on_remove(removed_owner, removed_kind);
                }
                self.index.pfn_remove(evict_pfn, (evict_inode, evict_index));
            }
            let mut lru = held_lru.take().unwrap_or_else(|| self.lru.lock());
            lru.recycle_detached(detached_idx);
            if let Some(mut ws) = ws_guard.take() {
                ws.record_eviction(evict_inode, evict_index, evict_cgroup);
            } else {
                self.workingset
                    .lock()
                    .record_eviction(evict_inode, evict_index, evict_cgroup);
            }
            lru.reset_sweep();
            let continuing_quarantine =
                local_unevictable_rem.is_some() && reclaimed.saturating_add(1) < nr_to_reclaim;
            let (_, rescued_to_circulation) = if !nonblocking
                && !persist_sweep
                && max_scan_budget.is_none()
                && owner_cgroup_ids.is_none()
                && !continuing_quarantine
                && lru.unevictable_count > 0
            {
                lru.rescue_unpinned_to_circulation(UNEVICTABLE_RESCUE_PROBE)
            } else {
                (0, 0)
            };
            self.sync_lru_counts(&lru);
            // Refresh local sweep allowances after reclaim progress without
            // throwing away the Inactive-fallback progress when reclaiming a
            // batch from Active past pinned Inactive pages, or throwing away
            // exhausted ordinary lists when draining quarantine victims.
            if local_unevictable_rem.is_some() && rescued_to_circulation == 0 {
                local_prefer_active = false;
                local_inactive_rem = Some(0);
                local_active_rem = Some(0);
                local_unevictable_rem = Some(
                    local_unevictable_rem
                        .unwrap_or(lru.unevictable_count)
                        .min(lru.unevictable_count),
                );
                local_active_cleared_ref = false;
                local_active_second_pass = false;
                local_pending_active_rescan = false;
            } else if was_active && owner_cgroup_ids.is_none() && rescued_to_circulation == 0 {
                local_prefer_active = true;
                local_active_rem = Some(lru.active_count);
                local_active_cleared_ref = false;
                local_active_second_pass = false;
                local_pending_active_rescan = false;
            } else if owner_cgroup_ids.is_some() {
                // Keep per-owner cursors and remaining sweep counts advancing
                // forward past the evicted node instead of resetting back to
                // the full list length or jumping back to the global LRU tail.
                if let Some(rem) = local_inactive_rem.as_mut() {
                    *rem = (*rem).min(lru.inactive_count);
                }
                if let Some(rem) = local_active_rem.as_mut() {
                    *rem = (*rem).min(lru.active_count);
                }
            } else {
                local_prefer_active = false;
                local_inactive_rem = Some(lru.inactive_count);
                local_active_rem = None;
                local_unevictable_rem = None;
                local_owner_inactive_cursor = None;
                local_owner_active_cursor = None;
                local_owner_unevictable_cursor = None;
                local_active_cleared_ref = false;
                local_active_second_pass = false;
                local_pending_active_rescan = false;
            }
            drop(lru);
            drop(bucket);

            if breached_low_cgroup != 0 {
                self.notify_memcg_low_breach(breached_low_cgroup);
            }

            // Destroy both cache-owned Arcs (and therefore the entry/frame/
            // cgroup charge) before making the metadata slot reusable.
            drop(removed);
            drop(page);
            self.nr_pages.fetch_sub(1, Ordering::Relaxed);
            self.release_slot();
            reclaimed += 1;
            PAGES_RECLAIMED_TOTAL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
            if reclaimed == 1 {
                if let Some(cap) = speculative_scan_cap_after_first {
                    max_scan = max_scan.min(scanned.saturating_add(cap));
                }
            }

            // Physical frame is freed by Drop impl when Arc refcount reaches 0
        }

        if let Some(saved) = persistent_owner_cursors.as_deref_mut() {
            let full_sweep_flag = if reclaimed > 0 {
                false
            } else {
                local_full_sweep_without_progress
            };
            let inactive_done =
                local_inactive_rem == Some(0) || local_owner_inactive_cursor == Some(u64::MAX);
            let active_hit_end =
                local_active_rem == Some(0) || local_owner_active_cursor == Some(u64::MAX);
            let active_done =
                active_hit_end && !(local_active_cleared_ref && !local_active_second_pass);
            let unevictable_done = local_unevictable_rem == Some(0)
                || local_owner_unevictable_cursor == Some(u64::MAX);
            let unevictable_pending =
                !exhausted && inactive_done && active_done && !unevictable_done;
            if unevictable_pending {
                *saved = OwnerLruCursors::from_state(
                    local_owner_unevictable_cursor.filter(|&c| c != u64::MAX),
                    local_unevictable_rem,
                    true,
                    false,
                    true,
                    true,
                    full_sweep_flag,
                );
            } else if exhausted || (inactive_done && active_done) {
                *saved = OwnerLruCursors::reset();
            } else if inactive_done {
                if active_hit_end && local_active_cleared_ref && !local_active_second_pass {
                    *saved = OwnerLruCursors::from_state(
                        None,
                        None,
                        true,
                        false,
                        true,
                        false,
                        full_sweep_flag,
                    );
                } else {
                    *saved = OwnerLruCursors::from_state(
                        local_owner_active_cursor.filter(|&c| c != u64::MAX),
                        local_active_rem,
                        true,
                        local_active_cleared_ref,
                        local_active_second_pass,
                        false,
                        full_sweep_flag,
                    );
                }
            } else {
                *saved = OwnerLruCursors::from_state(
                    local_owner_inactive_cursor.filter(|&c| c != u64::MAX),
                    local_inactive_rem,
                    false,
                    false,
                    false,
                    false,
                    full_sweep_flag,
                );
            }
        }

        ShrinkOutcome {
            reclaimed,
            scanned,
            unevictable_scanned,
            promoted,
            contended,
            exhausted,
            low_protected_skipped,
            isolated_epoch_bumps: 0,
        }
    }

    /// Batched blocking global reclaim (Linux `isolate_lru_folios` +
    /// `shrink_folio_list` analog):
    /// 1. Acquires `self.lru.lock()` ONCE to isolate up to [`ISOLATE_BATCH_CAP`]
    ///    clean-looking candidates into a stack array (zero heap allocation).
    /// 2. Drops `self.lru.lock()` and validates/removes each candidate under its
    ///    sharded index bucket write lock (preserving canonical `bucket -> lru`
    ///    lock order on the rare restore path).
    /// 3. Acquires `self.lru.lock()` ONCE to recycle all evicted/stale nodes and
    ///    record workingset evictions.
    /// 4. Drops evicted `Arc<PageCacheEntry>` frames strictly outside all locks
    ///    and releases slots in a single atomic update.
    #[allow(clippy::too_many_arguments)]
    fn shrink_matching_batched(
        &self,
        nr_to_reclaim: usize,
        max_scan_budget: Option<usize>,
        mut max_scan: usize,
        allow_active_demote: bool,
        ignore_low_protection: bool,
        speculative_scan_cap_after_first: Option<usize>,
    ) -> ShrinkOutcome {
        let mut reclaimed = 0usize;
        let mut exhausted = false;
        let mut scanned = 0usize;
        let mut unevictable_scanned = 0usize;
        let mut promoted = 0usize;
        let mut low_protected_skipped = 0usize;
        let mut isolated_epoch_bumps = 0u64;

        let mut local_inactive_rem: Option<usize> = None;
        let mut local_active_rem: Option<usize> = None;
        let mut local_unevictable_rem: Option<usize> = None;
        let mut local_unevictable_probed = false;
        let mut local_prefer_active = false;
        let mut local_owner_inactive_cursor: Option<u64> = None;
        let mut local_owner_active_cursor: Option<u64> = None;
        let mut local_owner_unevictable_cursor: Option<u64> = None;
        let mut local_active_cleared_ref = false;
        let mut local_active_second_pass = false;
        let mut local_pending_active_rescan = false;
        let budgeted_probe_reserve = if max_scan_budget.is_some() {
            UNEVICTABLE_RESCUE_PROBE.min(max_scan / 4)
        } else {
            0
        };

        while reclaimed < nr_to_reclaim && scanned < max_scan {
            // For speculative hard-cap admission (`speculative_scan_cap_after_first`),
            // isolate strictly 1 victim before releasing the first slot
            // (`reclaimed == 0`) so a stall on bucket 1 never withholds the
            // remaining clean victim(s) from a concurrent `reserve_admission`.
            // Once the first slot is freed, batch the remaining speculative
            // victims in one `lru.lock()` hold.
            let want = if speculative_scan_cap_after_first.is_some() && reclaimed == 0 {
                1
            } else {
                (nr_to_reclaim - reclaimed).min(ISOLATE_BATCH_CAP)
            };
            let mut isolated: [Option<(u64, Arc<PageCacheEntry>, bool)>; ISOLATE_BATCH_CAP] =
                [const { None }; ISOLATE_BATCH_CAP];
            let mut isolated_len = 0usize;
            let mut phase1_exhausted = false;
            let mut phase1_stopped = false;
            let mut extra_after_first = 0usize;

            // Phase 1: Isolate up to `want` candidates in a single `lru.lock()` hold.
            // Publish `isolated_in_flight` BEFORE releasing `self.lru.lock()` so
            // there is zero window where victims are detached yet invisible to
            // concurrent `reserve_admission`.
            let mut in_flight = {
                let mut lru = self.lru.lock();
                let mut lock_extra = 0usize;
                while isolated_len < want
                    && scanned.saturating_add(isolated_len) < max_scan
                    && lock_extra < LRU_LOCK_SCAN_BATCH
                {
                    let rem_overall = max_scan.saturating_sub(scanned.saturating_add(isolated_len));
                    let rem_lock = LRU_LOCK_SCAN_BATCH.saturating_sub(lock_extra);
                    let reserve = if budgeted_probe_reserve > 0
                        && reclaimed == 0
                        && isolated_len == 0
                        && !local_unevictable_probed
                        && lru.unevictable_count > 0
                    {
                        budgeted_probe_reserve
                    } else {
                        0
                    };
                    if reserve > 0 && rem_overall <= reserve {
                        local_unevictable_probed = true;
                        let before_unev = lru.unevictable_count;
                        let mut step = rem_overall.min(lru.unevictable_count);
                        if lru.sweep_phase == SweepPhase::Unevictable && lru.sweep_remaining > 0 {
                            step = step.min(lru.sweep_remaining);
                        }
                        let (cand, unev_extra) =
                            lru.detach_unevictable_reclaim_candidate(step, None);
                        unevictable_scanned = unevictable_scanned
                            .saturating_add(unev_extra.saturating_add(usize::from(cand.is_some())));
                        if lru.sweep_phase == SweepPhase::Unevictable {
                            lru.sweep_remaining = lru.sweep_remaining.saturating_sub(
                                unev_extra.saturating_add(usize::from(cand.is_some())),
                            );
                            if lru.unevictable_count < before_unev {
                                // lint-fetch-add: allow (epoch counter)
                                self.sweep_epoch.fetch_add(1, Ordering::Release);
                            }
                        }
                        scanned = scanned.saturating_add(unev_extra);
                        lock_extra = lock_extra.saturating_add(unev_extra);
                        if let Some((idx, page, was_active)) = cand {
                            isolated[isolated_len] = Some((idx, page, was_active));
                            isolated_len += 1;
                            continue;
                        }
                        if unev_extra < rem_overall {
                            continue;
                        }
                        phase1_stopped = true;
                        break;
                    }
                    // Once we already hold isolated victims, limit per-candidate
                    // extra scanning inside this lock hold to 4 entries so
                    // contiguous clean lists still isolate all 32 in one shot,
                    // while sparse lists immediately release `lru.lock()` and
                    // evict the victims already in hand.
                    let step_cap = if isolated_len == 0 {
                        rem_overall.saturating_sub(reserve)
                    } else {
                        rem_overall.min(rem_lock).min(4)
                    };
                    if step_cap == 0 {
                        break;
                    }
                    let (selection, extra_scanned, extra_promoted) = Self::select_local_candidate(
                        &mut lru,
                        step_cap,
                        allow_active_demote,
                        None,
                        &mut local_inactive_rem,
                        &mut local_active_rem,
                        &mut local_unevictable_rem,
                        &mut local_prefer_active,
                        &mut local_owner_inactive_cursor,
                        &mut local_owner_active_cursor,
                        &mut local_owner_unevictable_cursor,
                        &mut local_active_cleared_ref,
                        &mut local_active_second_pass,
                        &mut local_pending_active_rescan,
                        &mut unevictable_scanned,
                    );
                    scanned = scanned.saturating_add(extra_scanned);
                    promoted = promoted.saturating_add(extra_promoted);
                    lock_extra = lock_extra.saturating_add(extra_scanned);
                    if isolated_len > 0 {
                        extra_after_first = extra_after_first.saturating_add(extra_scanned);
                    }
                    match selection {
                        CandidateSelection::Candidate {
                            idx,
                            page,
                            was_active,
                        } => {
                            isolated[isolated_len] = Some((idx, page, was_active));
                            isolated_len += 1;
                        }
                        CandidateSelection::Yield => break,
                        CandidateSelection::Stop { exhausted: hit } => {
                            if hit {
                                phase1_exhausted = true;
                            } else if reserve > 0 && isolated_len == 0 && scanned < max_scan {
                                continue;
                            }
                            if isolated_len == 0 {
                                phase1_stopped = true;
                            }
                            break;
                        }
                    }
                }
                self.sync_lru_counts(&lru);
                IsolatedFlightGuard::enter(self, isolated_len, &mut isolated_epoch_bumps)
            };

            if isolated_len == 0 {
                if phase1_exhausted {
                    exhausted = true;
                    break;
                }
                if phase1_stopped || scanned >= max_scan {
                    break;
                }
                continue;
            }

            // Phase 2: Validate and remove each isolated candidate under its
            // sharded index bucket lock without holding `self.lru.lock()`.
            // Each evicted `(removed_arc, page)` pair is dropped strictly
            // outside its bucket lock BEFORE checking the next candidate so
            // hierarchical cgroup uncharges are immediately visible to
            // `query_memcg_protection` (preventing `memory.min`/`memory.low`
            // batch overshoot).
            let mut to_recycle: [u64; ISOLATE_BATCH_CAP] = [0; ISOLATE_BATCH_CAP];
            let mut to_recycle_len = 0usize;
            let mut to_recycle_stale: [u64; ISOLATE_BATCH_CAP] = [0; ISOLATE_BATCH_CAP];
            let mut to_recycle_stale_pages: [Option<Arc<PageCacheEntry>>; ISOLATE_BATCH_CAP] =
                [const { None }; ISOLATE_BATCH_CAP];
            let mut to_recycle_stale_len = 0usize;
            let mut evicted_from_active = false;
            let mut evicted_from_inactive = false;

            for slot in isolated.iter_mut().take(isolated_len) {
                let Some((detached_idx, page, was_active)) = slot.take() else {
                    continue;
                };
                scanned = scanned.saturating_add(1);
                let mut bucket = self.index.bucket_for((page.inode_id, page.index)).write();
                let still_indexed = bucket
                    .get(&(page.inode_id, page.index))
                    .map(|indexed| Arc::ptr_eq(indexed, &page))
                    .unwrap_or(false);
                if !still_indexed {
                    drop(bucket);
                    to_recycle_stale[to_recycle_stale_len] = detached_idx;
                    // Retain `page` and keep `isolated_in_flight` armed until
                    // Phase 3 recycles `detached_idx` onto `lru.free_head` AND
                    // drops `page` (completing any deferred slot release).
                    to_recycle_stale_pages[to_recycle_stale_len] = Some(page);
                    to_recycle_stale_len += 1;
                    continue;
                }

                let owner_cg = page.owner_cgroup_id();
                let prot = self.query_memcg_protection(owner_cg);
                let blocked_by_prot = match prot {
                    MemcgProtection::Min => true,
                    MemcgProtection::Low if !ignore_low_protection => {
                        low_protected_skipped = low_protected_skipped.saturating_add(1);
                        true
                    }
                    _ => false,
                };
                if blocked_by_prot || !PageCacheEntry::can_reclaim(&page) {
                    // Canonical `bucket -> lru` lock order on restore.
                    let mut lru = self.lru.lock();
                    lru.restore_detached_to(detached_idx, page, was_active);
                    self.sync_lru_counts(&lru);
                    in_flight.release(1);
                    drop(lru);
                    drop(bucket);
                    continue;
                }

                let evict_inode = page.inode_id;
                let evict_index = page.index;
                let evict_pfn = page.pfn();
                let removed = bucket.remove(&(evict_inode, evict_index));
                debug_assert!(removed.is_some());
                if let Some(ref removed_page) = removed {
                    self.index.total_len.fetch_sub(1, Ordering::AcqRel);
                    self.index.pfn_remove(evict_pfn, (evict_inode, evict_index));
                    let (removed_owner, removed_kind) = removed_page.owner_and_track();
                    self.owner_lru.on_remove(removed_owner, removed_kind);
                    // Publish the eviction shadow while the key is still
                    // serialized by its bucket write lock so concurrent
                    // refaults observe it and `retire_inode` cannot race ahead
                    // of shadow publication.
                    self.workingset
                        .lock()
                        .record_eviction(evict_inode, evict_index, owner_cg);
                }
                drop(bucket);

                // Drop both Arcs strictly outside all page-cache locks so the
                // physical frame is freed and `uncharge_cgroup` runs before
                // the next candidate's `memory.min`/`memory.low` check.
                drop(removed);
                drop(page);
                if prot == MemcgProtection::Low && owner_cg != 0 {
                    self.notify_memcg_low_breach(owner_cg);
                }

                to_recycle[to_recycle_len] = detached_idx;
                to_recycle_len += 1;
                if was_active {
                    evicted_from_active = true;
                } else {
                    evicted_from_inactive = true;
                }
            }

            // Phase 3: Recycle all evicted/stale LRU nodes in a single `lru.lock()` hold.
            if to_recycle_len > 0 || to_recycle_stale_len > 0 {
                let mut lru = self.lru.lock();
                for &idx in to_recycle_stale.iter().take(to_recycle_stale_len) {
                    lru.recycle_detached(idx);
                }
                for &idx in to_recycle.iter().take(to_recycle_len) {
                    lru.recycle_detached(idx);
                }
                if to_recycle_len > 0 {
                    lru.reset_sweep();
                    let continuing_quarantine = local_unevictable_rem.is_some()
                        && reclaimed.saturating_add(to_recycle_len) < nr_to_reclaim;
                    let (_, rescued_to_circulation) = if max_scan_budget.is_none()
                        && !continuing_quarantine
                        && lru.unevictable_count > 0
                    {
                        lru.rescue_unpinned_to_circulation(UNEVICTABLE_RESCUE_PROBE)
                    } else {
                        (0, 0)
                    };
                    if local_unevictable_rem.is_some() && rescued_to_circulation == 0 {
                        // Already exhausted ordinary Inactive/Active lists and
                        // actively draining `Unevictable`: preserve exhausted
                        // ordinary lists and remaining quarantine allowance so
                        // subsequent batches do not rescan dirty/protected
                        // Inactive pages after every sparse quarantine victim.
                        local_prefer_active = false;
                        local_inactive_rem = Some(0);
                        local_active_rem = Some(0);
                        local_unevictable_rem = Some(
                            local_unevictable_rem
                                .unwrap_or(lru.unevictable_count)
                                .min(lru.unevictable_count),
                        );
                        local_active_cleared_ref = false;
                        local_active_second_pass = false;
                        local_pending_active_rescan = false;
                    } else if evicted_from_active
                        && !evicted_from_inactive
                        && rescued_to_circulation == 0
                    {
                        local_prefer_active = true;
                        local_active_rem = Some(lru.active_count);
                        local_active_cleared_ref = false;
                        local_active_second_pass = false;
                        local_pending_active_rescan = false;
                    } else {
                        local_prefer_active = false;
                        local_inactive_rem = Some(lru.inactive_count);
                        local_active_rem = None;
                        local_unevictable_rem = None;
                        local_owner_inactive_cursor = None;
                        local_owner_active_cursor = None;
                        local_active_cleared_ref = false;
                        local_active_second_pass = false;
                        local_pending_active_rescan = false;
                    }
                }
                self.sync_lru_counts(&lru);
            }

            // Drop any stale detached Arcs strictly AFTER Phase 3 returned
            // their LRU nodes to `free_head` and released `lru.lock()`, and
            // signal `in_flight` completion only after deferred slot release
            // has completed.
            if to_recycle_stale_len > 0 {
                for stale_page in to_recycle_stale_pages.iter_mut().take(to_recycle_stale_len) {
                    drop(stale_page.take());
                }
                in_flight.release(to_recycle_stale_len);
            }

            // Phase 4: Release slot reservations and update statistics after
            // LRU nodes are recycled onto `free_head`.
            if to_recycle_len > 0 {
                let was_zero = reclaimed == 0;
                self.nr_pages
                    .fetch_sub(to_recycle_len as u64, Ordering::Relaxed);
                self.release_slots(to_recycle_len as u64);
                in_flight.release(to_recycle_len);
                reclaimed += to_recycle_len;
                PAGES_RECLAIMED_TOTAL.fetch_add(to_recycle_len as u64, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                if was_zero {
                    if let Some(cap) = speculative_scan_cap_after_first {
                        let rem_cap = cap.saturating_sub(extra_after_first);
                        max_scan = max_scan.min(scanned.saturating_add(rem_cap));
                    }
                }
            } else if phase1_exhausted {
                exhausted = true;
                break;
            }
        }

        ShrinkOutcome {
            reclaimed,
            scanned,
            unevictable_scanned,
            promoted,
            contended: false,
            exhausted,
            low_protected_skipped,
            isolated_epoch_bumps,
        }
    }

    /// Single-call candidate selector for non-persistent `shrink_matching` calls
    /// (`kswapd`, direct reclaim, and blocking hard-cap admission).
    ///
    /// - Caps each `self.lru.lock()` hold to [`LRU_LOCK_SCAN_BATCH`] entries,
    ///   returning [`CandidateSelection::Yield`] so concurrent readers/admissions
    ///   are never starved on SMP systems.
    /// - Quarantines pinned entries onto `LruListKind::Unevictable` when no
    ///   persistent OOM sweep is active (`lru.sweep_phase == SweepPhase::Idle`),
    ///   eliminating repeated scans on future reclaims and unblocking `kswapd`.
    /// - Before reporting `exhausted = true`, rescues any entries in
    ///   `Unevictable` whose external pin was subsequently dropped.
    #[allow(clippy::too_many_arguments)]
    fn select_local_candidate(
        lru: &mut LruList,
        remaining_budget: usize,
        allow_active_demote: bool,
        owner_cgroup_ids: Option<&[u64]>,
        local_inactive_rem: &mut Option<usize>,
        local_active_rem: &mut Option<usize>,
        local_unevictable_rem: &mut Option<usize>,
        local_prefer_active: &mut bool,
        local_owner_inactive_cursor: &mut Option<u64>,
        local_owner_active_cursor: &mut Option<u64>,
        local_owner_unevictable_cursor: &mut Option<u64>,
        local_active_cleared_ref: &mut bool,
        local_active_second_pass: &mut bool,
        local_pending_active_rescan: &mut bool,
        unevictable_scanned: &mut usize,
    ) -> (CandidateSelection, usize, usize) {
        let mut total_extra = 0usize;
        let mut total_promoted = 0usize;
        let lock_budget = remaining_budget.min(LRU_LOCK_SCAN_BATCH);
        let interleave_active = allow_active_demote && owner_cgroup_ids.is_none();
        let quarantine_pinned = lru.sweep_phase == SweepPhase::Idle;

        loop {
            let budget = lock_budget.saturating_sub(total_extra);
            if budget == 0 {
                let selection = if total_extra < remaining_budget {
                    CandidateSelection::Yield
                } else {
                    CandidateSelection::Stop { exhausted: false }
                };
                return (selection, total_extra, total_promoted);
            }

            if owner_cgroup_ids.is_some() {
                if let Some(c) = *local_owner_inactive_cursor {
                    if c != u64::MAX && !lru.is_cursor_valid(c, LruListKind::Inactive) {
                        *local_owner_inactive_cursor = None;
                        *local_inactive_rem = Some(lru.inactive_count);
                    }
                }
            }
            let rem_inact = if owner_cgroup_ids.is_some() {
                (*local_inactive_rem.get_or_insert(lru.inactive_count)).min(lru.inactive_count)
            } else {
                *local_inactive_rem.get_or_insert(lru.inactive_count)
            };
            let try_active_first = interleave_active && *local_prefer_active;

            if !try_active_first && rem_inact > 0 {
                let step_budget = budget.min(rem_inact);
                let (cand, extra, extra_promoted, reached_end, cleared_ref) =
                    if let Some(owners) = owner_cgroup_ids {
                        let (c, e, end, clr) = lru.detach_owner_reclaim_candidate(
                            false,
                            owners,
                            step_budget,
                            local_owner_inactive_cursor,
                        );
                        (c, e, usize::from(clr), end, clr)
                    } else {
                        let (c, e, p) =
                            lru.detach_reclaim_candidate(step_budget, false, quarantine_pinned);
                        (c, e, p, lru.inactive_tail == u64::MAX, false)
                    };
                let _ = cleared_ref;
                total_extra = total_extra.saturating_add(extra);
                total_promoted = total_promoted.saturating_add(extra_promoted);
                if extra_promoted > 0 && local_active_rem.is_some() {
                    *local_pending_active_rescan = true;
                }
                let consumed = extra.saturating_add(usize::from(cand.is_some()));
                let next_rem = rem_inact.saturating_sub(consumed);
                *local_inactive_rem = Some(if reached_end { 0 } else { next_rem });
                if let Some((idx, page, was_active)) = cand {
                    return (
                        CandidateSelection::Candidate {
                            idx,
                            page,
                            was_active,
                        },
                        total_extra,
                        total_promoted,
                    );
                }
                if *local_inactive_rem == Some(0) {
                    if interleave_active {
                        *local_prefer_active = true;
                    }
                    continue;
                }
                let active_has_work = lru.active_count > 0
                    && (*local_active_rem != Some(0)
                        || (*local_active_cleared_ref && !*local_active_second_pass));
                if interleave_active && active_has_work {
                    *local_prefer_active = true;
                }
                let selection = if total_extra < remaining_budget {
                    CandidateSelection::Yield
                } else {
                    CandidateSelection::Stop { exhausted: false }
                };
                return (selection, total_extra, total_promoted);
            }

            let mut active_exhausted = !allow_active_demote;
            if allow_active_demote {
                if owner_cgroup_ids.is_some() {
                    if let Some(c) = *local_owner_active_cursor {
                        if c != u64::MAX && !lru.is_cursor_valid(c, LruListKind::Active) {
                            *local_owner_active_cursor = None;
                            *local_active_rem = Some(lru.active_count);
                        }
                    }
                }
                let rem_act = if owner_cgroup_ids.is_some() {
                    (*local_active_rem.get_or_insert(lru.active_count)).min(lru.active_count)
                } else {
                    *local_active_rem.get_or_insert(lru.active_count)
                };
                if rem_act == 0 || lru.active_count == 0 {
                    if *local_active_cleared_ref
                        && !*local_active_second_pass
                        && lru.active_count > 0
                    {
                        *local_active_second_pass = true;
                        *local_active_cleared_ref = false;
                        *local_pending_active_rescan = false;
                        *local_owner_active_cursor = None;
                        *local_active_rem = Some(lru.active_count);
                        continue;
                    }
                    *local_active_rem = Some(0);
                    if interleave_active && rem_inact > 0 {
                        *local_prefer_active = false;
                        continue;
                    }
                    if *local_pending_active_rescan && lru.active_count > 0 {
                        *local_pending_active_rescan = false;
                        *local_active_rem = Some(lru.active_count);
                        continue;
                    }
                    active_exhausted = true;
                } else {
                    let step_budget = budget.min(rem_act);
                    let (cand, extra, reached_end, cleared_ref) =
                        if let Some(owners) = owner_cgroup_ids {
                            lru.detach_owner_reclaim_candidate(
                                true,
                                owners,
                                step_budget,
                                local_owner_active_cursor,
                            )
                        } else {
                            let res = lru.detach_active_reclaim_candidate(
                                step_budget,
                                step_budget,
                                quarantine_pinned,
                            );
                            (
                                res.candidate,
                                res.scanned,
                                lru.active_tail == u64::MAX,
                                res.cleared_ref,
                            )
                        };
                    if cleared_ref {
                        *local_active_cleared_ref = true;
                    }
                    total_extra = total_extra.saturating_add(extra);
                    let consumed = extra.saturating_add(usize::from(cand.is_some()));
                    let next_rem = rem_act.saturating_sub(consumed);
                    *local_active_rem = Some(if reached_end { 0 } else { next_rem });
                    if let Some((idx, page, was_active)) = cand {
                        return (
                            CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            total_extra,
                            total_promoted,
                        );
                    }
                    if *local_active_rem == Some(0) {
                        if *local_active_cleared_ref
                            && !*local_active_second_pass
                            && lru.active_count > 0
                        {
                            *local_active_second_pass = true;
                            *local_active_cleared_ref = false;
                            *local_pending_active_rescan = false;
                            *local_owner_active_cursor = None;
                            *local_active_rem = Some(lru.active_count);
                            continue;
                        }
                        if interleave_active && rem_inact > 0 {
                            *local_prefer_active = false;
                            continue;
                        }
                        if *local_pending_active_rescan && lru.active_count > 0 {
                            *local_pending_active_rescan = false;
                            *local_active_rem = Some(lru.active_count);
                            continue;
                        }
                        active_exhausted = true;
                    } else {
                        if interleave_active && rem_inact > 0 {
                            *local_prefer_active = false;
                        }
                        let selection = if total_extra < remaining_budget {
                            CandidateSelection::Yield
                        } else {
                            CandidateSelection::Stop { exhausted: false }
                        };
                        return (selection, total_extra, total_promoted);
                    }
                }
            }

            if active_exhausted {
                // Before declaring exhaustion, scan quarantined `Unevictable`
                // entries whose external pin was dropped, rescuing dirty or
                // non-matching ones to `Inactive` head and directly detaching
                // the first clean matching candidate without re-scanning
                // existing `Inactive` pages.
                if owner_cgroup_ids.is_some() {
                    if let Some(c) = *local_owner_unevictable_cursor {
                        if c != u64::MAX && !lru.is_cursor_valid(c, LruListKind::Unevictable) {
                            *local_owner_unevictable_cursor = None;
                            *local_unevictable_rem = Some(lru.unevictable_count);
                        }
                    }
                }
                let rem_unev = if owner_cgroup_ids.is_some() {
                    (*local_unevictable_rem.get_or_insert(lru.unevictable_count))
                        .min(lru.unevictable_count)
                } else {
                    *local_unevictable_rem.get_or_insert(lru.unevictable_count)
                };
                let rescue_budget = lock_budget.saturating_sub(total_extra);
                if rem_unev > 0 && lru.unevictable_count > 0 {
                    if rescue_budget == 0 {
                        let selection = if total_extra < remaining_budget {
                            CandidateSelection::Yield
                        } else {
                            CandidateSelection::Stop { exhausted: false }
                        };
                        return (selection, total_extra, total_promoted);
                    }
                    let step_budget = rescue_budget.min(rem_unev);
                    let (cand, unev_extra, reached_end) = if let Some(owners) = owner_cgroup_ids {
                        lru.detach_owner_unevictable_reclaim_candidate(
                            owners,
                            step_budget,
                            local_owner_unevictable_cursor,
                        )
                    } else {
                        let (c, e) = lru.detach_unevictable_reclaim_candidate(step_budget, None);
                        (c, e, lru.unevictable_count == 0)
                    };
                    total_extra = total_extra.saturating_add(unev_extra);
                    let consumed = unev_extra.saturating_add(usize::from(cand.is_some()));
                    *unevictable_scanned = unevictable_scanned.saturating_add(consumed);
                    let next_rem = rem_unev.saturating_sub(consumed);
                    *local_unevictable_rem = Some(if reached_end || lru.unevictable_count == 0 {
                        0
                    } else {
                        next_rem
                    });
                    if let Some((idx, page, was_active)) = cand {
                        return (
                            CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            total_extra,
                            total_promoted,
                        );
                    }
                    if *local_unevictable_rem == Some(0) {
                        return (
                            CandidateSelection::Stop { exhausted: true },
                            total_extra,
                            total_promoted,
                        );
                    }
                    let selection = if total_extra < remaining_budget {
                        CandidateSelection::Yield
                    } else {
                        CandidateSelection::Stop { exhausted: false }
                    };
                    return (selection, total_extra, total_promoted);
                }
                return (
                    CandidateSelection::Stop { exhausted: true },
                    total_extra,
                    total_promoted,
                );
            }
        }
    }

    /// Persistent multi-phase candidate selector shared across consecutive bounded
    /// nonblocking reclaim calls (`Inactive` -> `Active` -> `Unevictable` rescue ->
    /// latched `sweep_exhausted`). Guarantees that even when `inactive_count > max_scan`,
    /// bounded calls advance across batches and reach clean Active or newly unpinned
    /// Unevictable entries before declaring exhaustion.
    fn select_persistent_candidate(
        &self,
        lru: &mut LruList,
        remaining_budget: usize,
        unevictable_scanned: &mut usize,
    ) -> (CandidateSelection, usize, usize) {
        let mut total_extra = 0usize;
        let mut total_promoted = 0usize;
        let lock_budget = remaining_budget.min(LRU_LOCK_SCAN_BATCH);
        loop {
            // Evaluate phase transitions and exhaustion BEFORE the budget==0
            // check so completing the final remaining entries in a phase
            // immediately records exhaustion instead of returning incomplete.
            match lru.sweep_phase {
                SweepPhase::Inactive if lru.sweep_remaining == 0 => {
                    if lru.active_count > 0 {
                        lru.sweep_phase = SweepPhase::Active;
                        lru.sweep_remaining = lru.active_count;
                    } else if lru.unevictable_count > 0 {
                        lru.sweep_phase = SweepPhase::Unevictable;
                        lru.sweep_remaining = lru.unevictable_count;
                    } else {
                        let now_epoch = self.sweep_epoch.load(Ordering::Acquire);
                        if now_epoch != lru.sweep_start_epoch && lru.sweep_restarts == 0 {
                            lru.sweep_phase = SweepPhase::Idle;
                            lru.sweep_remaining = 0;
                            lru.sweep_exhausted = false;
                            lru.sweep_restarts = 1;
                        } else {
                            lru.sweep_phase = SweepPhase::Idle;
                            lru.sweep_remaining = 0;
                            lru.sweep_restarts = 0;
                            lru.sweep_exhausted = true;
                            lru.sweep_exhausted_epoch = now_epoch;
                            return (
                                CandidateSelection::Stop { exhausted: true },
                                total_extra,
                                total_promoted,
                            );
                        }
                    }
                }
                SweepPhase::Active if lru.sweep_remaining == 0 => {
                    if lru.unevictable_count > 0 {
                        lru.sweep_phase = SweepPhase::Unevictable;
                        lru.sweep_remaining = lru.unevictable_count;
                    } else {
                        let now_epoch = self.sweep_epoch.load(Ordering::Acquire);
                        if now_epoch != lru.sweep_start_epoch && lru.sweep_restarts == 0 {
                            lru.sweep_phase = SweepPhase::Idle;
                            lru.sweep_remaining = 0;
                            lru.sweep_exhausted = false;
                            lru.sweep_restarts = 1;
                        } else {
                            lru.sweep_phase = SweepPhase::Idle;
                            lru.sweep_remaining = 0;
                            lru.sweep_restarts = 0;
                            lru.sweep_exhausted = true;
                            lru.sweep_exhausted_epoch = now_epoch;
                            return (
                                CandidateSelection::Stop { exhausted: true },
                                total_extra,
                                total_promoted,
                            );
                        }
                    }
                }
                SweepPhase::Unevictable if lru.sweep_remaining == 0 => {
                    let now_epoch = self.sweep_epoch.load(Ordering::Acquire);
                    if now_epoch != lru.sweep_start_epoch && lru.sweep_restarts == 0 {
                        lru.sweep_phase = SweepPhase::Idle;
                        lru.sweep_remaining = 0;
                        lru.sweep_exhausted = false;
                        lru.sweep_restarts = 1;
                    } else {
                        lru.sweep_phase = SweepPhase::Idle;
                        lru.sweep_remaining = 0;
                        lru.sweep_restarts = 0;
                        lru.sweep_exhausted = true;
                        lru.sweep_exhausted_epoch = now_epoch;
                        return (
                            CandidateSelection::Stop { exhausted: true },
                            total_extra,
                            total_promoted,
                        );
                    }
                }
                _ => {}
            }

            let budget = lock_budget.saturating_sub(total_extra);
            if budget == 0 {
                let selection = if total_extra < remaining_budget {
                    CandidateSelection::Yield
                } else {
                    CandidateSelection::Stop { exhausted: false }
                };
                return (selection, total_extra, total_promoted);
            }

            if lru.sweep_phase == SweepPhase::Idle {
                let epoch = self.sweep_epoch.load(Ordering::Acquire);
                lru.sweep_start_epoch = epoch;
                if lru.inactive_count > 0 {
                    lru.sweep_phase = SweepPhase::Inactive;
                    lru.sweep_remaining = lru.inactive_count;
                } else if lru.active_count > 0 {
                    lru.sweep_phase = SweepPhase::Active;
                    lru.sweep_remaining = lru.active_count;
                } else if lru.unevictable_count > 0 {
                    lru.sweep_phase = SweepPhase::Unevictable;
                    lru.sweep_remaining = lru.unevictable_count;
                } else {
                    lru.sweep_exhausted = true;
                    lru.sweep_exhausted_epoch = epoch;
                    return (
                        CandidateSelection::Stop { exhausted: true },
                        total_extra,
                        total_promoted,
                    );
                }
            }

            match lru.sweep_phase {
                SweepPhase::Inactive => {
                    let step_budget = budget.min(lru.sweep_remaining);
                    let (cand, extra, extra_promoted) =
                        lru.detach_reclaim_candidate(step_budget, false, false);
                    total_extra = total_extra.saturating_add(extra);
                    total_promoted = total_promoted.saturating_add(extra_promoted);
                    lru.sweep_remaining = lru
                        .sweep_remaining
                        .saturating_sub(extra.saturating_add(usize::from(cand.is_some())));
                    if let Some((idx, page, was_active)) = cand {
                        return (
                            CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            total_extra,
                            total_promoted,
                        );
                    }
                    if lru.sweep_remaining == 0 || lru.inactive_tail == u64::MAX {
                        lru.sweep_remaining = 0;
                        continue;
                    }
                    let selection = if total_extra < remaining_budget {
                        CandidateSelection::Yield
                    } else {
                        CandidateSelection::Stop { exhausted: false }
                    };
                    return (selection, total_extra, total_promoted);
                }
                SweepPhase::Active => {
                    let res =
                        lru.detach_active_reclaim_candidate(budget, lru.sweep_remaining, false);
                    total_extra = total_extra.saturating_add(res.scanned);
                    lru.sweep_remaining = lru.sweep_remaining.saturating_sub(
                        res.skipped_unreclaimable
                            .saturating_add(usize::from(res.candidate.is_some())),
                    );
                    if let Some((idx, page, was_active)) = res.candidate {
                        return (
                            CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            total_extra,
                            total_promoted,
                        );
                    }
                    if lru.sweep_remaining == 0 || lru.active_tail == u64::MAX {
                        lru.sweep_remaining = 0;
                        continue;
                    }
                    let selection = if total_extra < remaining_budget {
                        CandidateSelection::Yield
                    } else {
                        CandidateSelection::Stop { exhausted: false }
                    };
                    return (selection, total_extra, total_promoted);
                }
                SweepPhase::Unevictable => {
                    let step_budget = budget.min(lru.sweep_remaining);
                    let (cand, unev_extra) =
                        lru.detach_unevictable_reclaim_candidate(step_budget, None);
                    total_extra = total_extra.saturating_add(unev_extra);
                    let consumed = unev_extra.saturating_add(usize::from(cand.is_some()));
                    *unevictable_scanned = unevictable_scanned.saturating_add(consumed);
                    lru.sweep_remaining = lru.sweep_remaining.saturating_sub(consumed);
                    if let Some((idx, page, was_active)) = cand {
                        return (
                            CandidateSelection::Candidate {
                                idx,
                                page,
                                was_active,
                            },
                            total_extra,
                            total_promoted,
                        );
                    }
                    if lru.sweep_remaining == 0 || lru.unevictable_tail == u64::MAX {
                        lru.sweep_remaining = 0;
                        continue;
                    }
                    let selection = if total_extra < remaining_budget {
                        CandidateSelection::Yield
                    } else {
                        CandidateSelection::Stop { exhausted: false }
                    };
                    return (selection, total_extra, total_promoted);
                }
                SweepPhase::Idle => unreachable!(),
            }
        }
    }

    /// Return the age in milliseconds of the oldest dirty page currently in the
    /// LRU (scanning from Inactive tail then Active tail), or `0` if none have
    /// a recorded dirty timestamp.
    pub fn oldest_dirty_age_ms(&self, now_ms: u64) -> u64 {
        if self.nr_dirty.load(Ordering::Relaxed) == 0 || now_ms == 0 {
            return 0;
        }
        let Some(lru) = self.lru.try_lock() else {
            return 0;
        };
        let mut max_age = 0u64;
        for start in [lru.inactive_tail, lru.active_tail, lru.unevictable_tail] {
            let mut idx = start;
            let mut scanned = 0usize;
            while idx != u64::MAX && scanned < 64 {
                if let Some(entry) = &lru.entries[idx as usize].entry {
                    if entry.is_dirty() {
                        let since = entry.dirty_since_ms();
                        if since != 0 && now_ms >= since {
                            max_age = max_age.max(now_ms - since);
                        }
                    }
                }
                idx = lru.entries[idx as usize].prev;
                scanned += 1;
            }
        }
        max_age
    }

    /// Get cache statistics
    /// Lock-free atomic count of resident cached pages (for `sysinfo(2)`).
    #[inline]
    pub fn nr_pages(&self) -> u64 {
        self.nr_pages.load(Ordering::Relaxed)
    }

    /// Lock-free atomic estimate of clean reclaimable cached pages (for
    /// try-only `#PF` overcommit admission without locking `self.lru`).
    #[inline]
    pub fn reclaimable_pages_fast(&self) -> usize {
        self.nr_pages
            .load(Ordering::Relaxed)
            .saturating_sub(self.nr_dirty.load(Ordering::Relaxed)) as usize
    }

    pub fn stats(&self) -> PageCacheStats {
        let index_capacity = self.index.capacity() as u64;
        PageCacheStats {
            nr_pages: self.nr_pages.load(Ordering::Relaxed),
            nr_dirty: self.nr_dirty.load(Ordering::Relaxed),
            max_pages: self.max_pages(),
            lru_len: self.lru.lock().len() as u64,
            index_capacity,
        }
    }

    /// Check if cache is under memory pressure
    pub fn under_pressure(&self) -> bool {
        let cap = self.max_pages();
        cap == 0 || self.nr_pages.load(Ordering::Relaxed) >= cap * 90 / 100
    }
}

/// Page cache statistics
#[derive(Debug, Clone, Copy)]
pub struct PageCacheStats {
    /// Total number of cached pages
    pub nr_pages: u64,
    /// Number of dirty pages
    pub nr_dirty: u64,
    /// Maximum cache size
    pub max_pages: u64,
    /// LRU list length
    pub lru_len: u64,
    /// Retained slots in the single global index.
    pub index_capacity: u64,
}

// ============================================================================
// Global Instance
// ============================================================================

use lazy_static::lazy_static;

lazy_static! {
    /// heap-arbiter & RAM-proportional page cache.
    pub static ref PAGE_CACHE: GlobalPageCache =
        GlobalPageCache::new(runtime_page_cache_max_pages());
}

/// Initialize the page cache
pub fn init() {
    // Force lazy static initialization
    let stats = PAGE_CACHE.stats();
    klog!(
        Info,
        "Page cache initialized: max_pages={}, current={}",
        stats.max_pages,
        stats.nr_pages
    );
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Allocate a single physical frame for a page-cache miss.
///
/// Unlike [`buddy_allocator::alloc_physical_pages`], if buddy returns
/// `AllocError::Busy` because nonblocking low-watermark reclaim encountered
/// transient page-cache lock contention, callers of [`find_or_create_page`]
/// hold no page-cache locks here and can wait on blocking `PAGE_CACHE.shrink(1)`
/// and retry instead of surfacing a spurious buffered-read `EIO`.
pub fn alloc_page_cache_pfn() -> Option<u64> {
    for _ in 0..4 {
        match buddy_allocator::try_alloc_physical_pages(1) {
            Ok(frame) => return Some(frame.start_address().as_u64() / PAGE_SIZE as u64),
            Err(
                buddy_allocator::AllocError::MetadataCorrupt
                | buddy_allocator::AllocError::AllocatorPoisoned,
            ) => {
                panic!("physical allocator metadata is corrupt/poisoned");
            }
            Err(buddy_allocator::AllocError::Busy) => {
                let _ = PAGE_CACHE.shrink(1);
                core::hint::spin_loop();
            }
            Err(_) => return None,
        }
    }
    match buddy_allocator::try_alloc_physical_pages(1) {
        Ok(frame) => Some(frame.start_address().as_u64() / PAGE_SIZE as u64),
        Err(
            buddy_allocator::AllocError::MetadataCorrupt
            | buddy_allocator::AllocError::AllocatorPoisoned,
        ) => {
            panic!("physical allocator metadata is corrupt/poisoned");
        }
        Err(_) => None,
    }
}

/// Reserve `len` bytes in a filesystem I/O scratch buffer with bounded
/// blocking page-cache reclaim on failure. Safe only when the caller holds
/// neither `PAGE_CACHE.index` nor `PAGE_CACHE.lru` (e.g. inside `read_page`'s
/// disk-fill callback).
pub fn try_reserve_scratch_buf(buf: &mut alloc::vec::Vec<u8>, len: usize) -> Result<(), ()> {
    if buf.try_reserve_exact(len).is_ok() {
        return Ok(());
    }
    let pages_needed = len.div_ceil(PAGE_SIZE).max(1);
    for _ in 0..4 {
        let shrunk = PAGE_CACHE.shrink(pages_needed);
        if buf.try_reserve_exact(len).is_ok() {
            return Ok(());
        }
        if shrunk == 0 {
            break;
        }
    }
    Err(())
}

/// Find or create a page in the cache
pub fn find_or_create_page<C, A>(
    inode_id: InodeId,
    index: PageIndex,
    owner_cgroup_id: u64,
    try_charge_cgroup: C,
    uncharge_cgroup: PageCacheUnchargeFn,
    alloc_pfn: A,
) -> Option<Arc<PageCacheEntry>>
where
    C: FnMut(u64, u64) -> bool,
    A: FnOnce() -> Option<u64>,
{
    find_or_create_page_in(
        &PAGE_CACHE,
        inode_id,
        index,
        owner_cgroup_id,
        try_charge_cgroup,
        uncharge_cgroup,
        alloc_pfn,
    )
}

fn find_or_create_page_in<C, A>(
    cache: &GlobalPageCache,
    inode_id: InodeId,
    index: PageIndex,
    owner_cgroup_id: u64,
    mut try_charge_cgroup: C,
    uncharge_cgroup: PageCacheUnchargeFn,
    alloc_pfn: A,
) -> Option<Arc<PageCacheEntry>>
where
    C: FnMut(u64, u64) -> bool,
    A: FnOnce() -> Option<u64>,
{
    // Try to find existing page
    if let Some(page) = cache.find_get_page(inode_id, index) {
        return Some(page);
    }

    // Cgroup admission precedes unrestricted global reclaim. A
    // denied tenant may replace its own clean pages, but cannot evict another
    // tenant and then fail its charge. Recheck after refusal because a racing
    // publisher may already have satisfied this key without a new charge, and
    // retry across transient concurrent batch isolation.
    match cache.charge_owner_or_reclaim(inode_id, index, owner_cgroup_id, &mut try_charge_cgroup) {
        CgroupChargeOutcome::Charged => {}
        CgroupChargeOutcome::Existing(page) => return Some(page),
        CgroupChargeOutcome::Denied => return None,
    }
    let charge = CacheCharge::new(owner_cgroup_id, uncharge_cgroup);

    if let Some(page) = cache.find_get_page(inode_id, index) {
        return Some(page);
    }

    // The live charge token is a compile-time ordering witness: only an
    // admitted requester may trigger global-cap reclaim. Recheck after the
    // slot reservation because another CPU may have won the same key.
    let admission = cache.reserve_admission(&charge)?;
    if let Some(page) = cache.find_get_page(inode_id, index) {
        return Some(page);
    }

    // Reserve the physical data frame FIRST so a slab refill for the metadata
    // `Arc` cannot consume the sole evictable data frame ahead of `alloc_pfn`.
    // Holding `entry` on the stack guarantees its `Drop` frees the frame and
    // reverses the cgroup charge if the `Arc` allocation ultimately fails.
    let pfn = alloc_pfn()?;
    let entry = charge.into_entry(pfn, inode_id, index);

    let mut page_slot = Arc::<PageCacheEntry>::try_new_uninit();
    if page_slot.is_err() {
        for _ in 0..4 {
            let shrunk = cache.shrink(1);
            page_slot = Arc::<PageCacheEntry>::try_new_uninit();
            if page_slot.is_ok() || shrunk == 0 {
                break;
            }
        }
    }
    let mut page_uninit = page_slot.ok()?;
    Arc::get_mut(&mut page_uninit)
        .expect("unique uninit PageCacheEntry Arc")
        .write(entry);
    // SAFETY: The line immediately above initialized `page_uninit`.
    let page = unsafe { page_uninit.assume_init() };

    // Try to add to cache. If metadata growth hits transient heap pressure,
    // reclaim a clean entry (recycling its LRU node onto `free_head`) and retry.
    let mut pending = page;
    for attempt in 0..=4 {
        match cache.add_to_cache(inode_id, index, pending) {
            CacheInsertResult::Inserted(page) => {
                admission.commit();
                return Some(page);
            }
            CacheInsertResult::Existing(existing) => return Some(existing),
            CacheInsertResult::OutOfMemory(returned) => {
                if attempt == 4 || cache.shrink(1) == 0 {
                    drop(returned);
                    return None;
                }
                pending = returned;
            }
        }
    }
    None
}

/// Read a page from cache, or load from disk if not cached
pub fn read_page<F, C, A>(
    inode_id: InodeId,
    index: PageIndex,
    owner_cgroup_id: u64,
    try_charge_cgroup: C,
    uncharge_cgroup: PageCacheUnchargeFn,
    alloc_pfn: A,
    read_from_disk: F,
) -> Option<Arc<PageCacheEntry>>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
    C: FnMut(u64, u64) -> bool,
    A: FnOnce() -> Option<u64>,
{
    // Find or create the page
    let page = find_or_create_page(
        inode_id,
        index,
        owner_cgroup_id,
        try_charge_cgroup,
        uncharge_cgroup,
        alloc_pfn,
    )?;

    // If page is already up-to-date, return it
    if page.is_uptodate() {
        return Some(page);
    }

    // Perform I/O with lock held in a block scope
    let success = {
        // Lock page for I/O
        let _io_lock = page.lock_io();

        // Double-check after acquiring lock
        if page.is_uptodate() {
            true
        } else {
            // Set state to reading
            page.set_state(PageState::Reading);

            // Read from disk
            if read_from_disk(&page).is_ok() {
                page.set_state(PageState::Uptodate);
                true
            } else {
                page.set_state(PageState::Error);
                false
            }
        }
    };

    if success {
        Some(page)
    } else {
        None
    }
}

/// Allocate and populate a detached (overflow) `PageCacheEntry` backed by
/// a buddy frame, charged to `owner_cgroup_id`, and registered in
/// `PAGE_CACHE.detached` via a `Weak` reference.
///
/// Used as a `MAP_SHARED` overflow path when a file mapping exceeds the global
/// `PAGE_CACHE` metadata-slot ceiling (e.g. a 20 MiB Go linker output binary
/// mapped on a 15 MiB page cache) so `SharedFilePages` can still back the VMA
/// cleanly from buddy RAM, share the exact canonical physical frame across
/// multiple `MAP_SHARED` mappings and `read(2)`/`write(2)`/`truncate(2)`, and
/// sync/free every frame automatically when the last `SharedFilePages` drops.
pub fn read_detached_page<F, C, A>(
    inode_id: InodeId,
    index: PageIndex,
    owner_cgroup_id: u64,
    try_charge_cgroup: C,
    uncharge_cgroup: PageCacheUnchargeFn,
    alloc_pfn: A,
    read_from_disk: F,
) -> Option<Arc<PageCacheEntry>>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
    C: FnMut(u64, u64) -> bool,
    A: FnOnce() -> Option<u64>,
{
    read_detached_page_in(
        &PAGE_CACHE,
        inode_id,
        index,
        owner_cgroup_id,
        try_charge_cgroup,
        uncharge_cgroup,
        alloc_pfn,
        read_from_disk,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_detached_page_in<F, C, A>(
    cache: &GlobalPageCache,
    inode_id: InodeId,
    index: PageIndex,
    owner_cgroup_id: u64,
    mut try_charge_cgroup: C,
    uncharge_cgroup: PageCacheUnchargeFn,
    alloc_pfn: A,
    read_from_disk: F,
) -> Option<Arc<PageCacheEntry>>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
    C: FnMut(u64, u64) -> bool,
    A: FnOnce() -> Option<u64>,
{
    let key = (inode_id, index);
    let page = if let Some(existing) = cache.find_get_page(inode_id, index) {
        existing
    } else {
        match cache.charge_owner_or_reclaim(
            inode_id,
            index,
            owner_cgroup_id,
            &mut try_charge_cgroup,
        ) {
            CgroupChargeOutcome::Charged => {}
            CgroupChargeOutcome::Existing(existing) => {
                return finish_read_detached_page(cache, key, existing, read_from_disk);
            }
            CgroupChargeOutcome::Denied => return None,
        }
        let charge = CacheCharge::new(owner_cgroup_id, uncharge_cgroup);
        if let Some(existing) = cache.find_get_page(inode_id, index) {
            return finish_read_detached_page(cache, key, existing, read_from_disk);
        }
        let pfn = alloc_pfn()?;
        let entry = charge.into_detached_entry(pfn, inode_id, index);
        let Ok(candidate) = Arc::try_new(entry) else {
            return None;
        };

        let b = PageCacheIndex::bucket_index(key);
        let published = loop {
            let needs_space = {
                let db = cache.detached.bucket(b).read();
                db.len() >= db.capacity() && !db.contains_key(&key)
            };
            if needs_space && !cache.detached.ensure_bucket_space(b) {
                return None;
            }
            let idx_bucket = cache.index.bucket(b).read();
            if let Some(existing) = idx_bucket.get(&key) {
                let existing = existing.clone();
                drop(idx_bucket);
                drop(candidate);
                break existing;
            }
            let mut db = cache.detached.bucket(b).write();
            if let Some(existing) = db.get(&key).and_then(|w| w.upgrade()) {
                drop(db);
                drop(idx_bucket);
                drop(candidate);
                break existing;
            }
            if db.contains_key(&key) {
                let _ = db.remove(&key);
                cache.detached.total_slots.fetch_sub(1, Ordering::AcqRel);
            } else if db.len() >= db.capacity() {
                drop(db);
                drop(idx_bucket);
                continue;
            }
            if db.try_insert(key, Arc::downgrade(&candidate)).is_ok() {
                cache.detached.total_slots.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (detached weak slot count)
                drop(db);
                drop(idx_bucket);
                break candidate;
            }
            drop(db);
            drop(idx_bucket);
            return None;
        };
        published
    };

    finish_read_detached_page(cache, key, page, read_from_disk)
}

fn finish_read_detached_page<F>(
    cache: &GlobalPageCache,
    key: (InodeId, PageIndex),
    page: Arc<PageCacheEntry>,
    read_from_disk: F,
) -> Option<Arc<PageCacheEntry>>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
{
    if page.is_uptodate() {
        return Some(page);
    }
    let success = {
        let _io_lock = page.lock_io();
        if page.is_uptodate() {
            true
        } else {
            page.set_state(PageState::Reading);
            if read_from_disk(&page).is_ok() {
                page.set_state(PageState::Uptodate);
                true
            } else {
                page.set_state(PageState::Error);
                false
            }
        }
    };
    if success {
        Some(page)
    } else {
        if page.detached {
            cache.detached.remove_if_ptr_eq(key, &page);
        }
        None
    }
}

/// Write a page from this cache to disk (for writeback).
pub fn writeback_page_in<F>(
    cache: &GlobalPageCache,
    page: &PageCacheEntry,
    write_to_disk: F,
) -> Result<(), ()>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
{
    if !page.is_dirty() {
        return Ok(());
    }

    // Lock page for I/O
    let _io_lock = page.lock_io();

    // Double-check dirty flag
    if !page.is_dirty() {
        return Ok(());
    }

    // Set state to writeback
    page.set_state(PageState::Writeback);

    // Write to disk
    let result = write_to_disk(page);

    if result.is_ok() {
        cache.clear_dirty(page);
        page.set_state(PageState::Uptodate);
    } else {
        page.set_state(PageState::Error);
    }

    result
}

impl GlobalPageCache {
    /// Write one page through the cache that owns its dirty counter.  Keeping
    /// the owner explicit prevents a private/test cache from accidentally
    /// decrementing the global cache's `nr_dirty` statistic.
    pub fn writeback_page<F>(&self, page: &PageCacheEntry, write_to_disk: F) -> Result<(), ()>
    where
        F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
    {
        writeback_page_in(self, page, write_to_disk)
    }
}

/// Write a page from the global cache to disk (for legacy callers).
pub fn writeback_page<F>(page: &PageCacheEntry, write_to_disk: F) -> Result<(), ()>
where
    F: FnOnce(&PageCacheEntry) -> Result<(), ()>,
{
    writeback_page_in(&PAGE_CACHE, page, write_to_disk)
}

// ============================================================================
// Writeback and Reclaim
// ============================================================================

/// Writeback statistics
#[derive(Debug, Clone, Copy, Default)]
pub struct WritebackStats {
    /// Number of pages written back
    pub pages_written: u64,
    /// Number of pages that failed writeback
    pub pages_failed: u64,
    /// Number of pages skipped (already clean)
    pub pages_skipped: u64,
}

/// Scan the LRU list and writeback dirty pages
///
/// Returns writeback statistics.
pub fn writeback_dirty_pages<F>(max_pages: usize, write_fn: F) -> WritebackStats
where
    F: Fn(&PageCacheEntry) -> Result<(), ()>,
{
    let mut stats = WritebackStats::default();
    let mut pages_to_writeback = Vec::new();
    // No cache instance can contain more than the heap-derived hard cap. Reserve
    // that bounded collection fallibly before taking/cloning any page Arcs.
    let collect_cap = max_pages.min(runtime_page_cache_max_pages() as usize);
    if pages_to_writeback.try_reserve_exact(collect_cap).is_err() {
        stats.pages_skipped = collect_cap as u64;
        return stats;
    }

    // Phase 1: Collect dirty pages from Inactive then Active tails (with LRU lock)
    {
        let lru = PAGE_CACHE.lru.lock();

        for start in [lru.inactive_tail, lru.active_tail, lru.unevictable_tail] {
            let mut idx = start;
            while idx != u64::MAX && pages_to_writeback.len() < collect_cap {
                if let Some(entry) = &lru.entries[idx as usize].entry {
                    if entry.is_dirty() {
                        pages_to_writeback.push(entry.clone());
                    }
                }
                idx = lru.entries[idx as usize].prev;
            }
        }
    }
    // LRU lock released

    // Phase 2: Write back each dirty page (no global locks held)
    for page in pages_to_writeback {
        if !page.is_dirty() {
            stats.pages_skipped += 1;
            continue;
        }

        // Try to lock page for I/O
        if let Some(_io_lock) = page.io_lock.try_lock() {
            // Double-check dirty flag
            if !page.is_dirty() {
                stats.pages_skipped += 1;
                continue;
            }

            // Set state to writeback
            page.set_state(PageState::Writeback);

            // Write to disk
            if write_fn(&page).is_ok() {
                PAGE_CACHE.clear_dirty(&page);
                page.set_state(PageState::Uptodate);
                stats.pages_written += 1;
            } else {
                page.set_state(PageState::Error);
                stats.pages_failed += 1;
            }
        } else {
            // Page is locked by another I/O operation, skip it
            stats.pages_skipped += 1;
        }
    }

    stats
}

/// Filesystem dirty-writeback callback registered by VFS at boot.
///
/// Arguments: `(target_pages, nonblocking)`. Returns the number of dirty pages
/// persisted and made clean/freeable. When `nonblocking == true`, the callback
/// MUST only use `try_lock`/`try_read`/`try_write` on filesystem locks so
/// buddy/page-cache pressure reclaim can never self-deadlock on a caller that
/// already holds an inode or mount lock.
pub type DirtyWritebackHook = fn(usize, bool) -> usize;

/// Cumulative reclaim and dirty writeback metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageCacheWritebackStats {
    pub pages_reclaimed: u64,
    pub dirty_writeback_flushed: u64,
    pub dirty_writeback_runs: u64,
}

static DIRTY_WRITEBACK_HOOK: AtomicUsize = AtomicUsize::new(0);
static WRITEBACK_RECLAIM_ACTIVE: AtomicBool = AtomicBool::new(false);
static WRITEBACK_URGENT: AtomicBool = AtomicBool::new(false);
static WRITEBACK_BG_WAKE_HINT: AtomicBool = AtomicBool::new(false);
static EXTERNAL_DIRTY_HINT: AtomicBool = AtomicBool::new(false);
/// Distinct buffered dirty pages held by mounted filesystems (e.g. ext2) that
/// are not concurrently marked dirty inside `PAGE_CACHE`.
static EXTERNAL_DIRTY_PAGES: AtomicU64 = AtomicU64::new(0);
static CURRENT_WRITEBACK_CLOCK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_BG_WRITEBACK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_BG_PERIODIC_FLUSH_MS: AtomicU64 = AtomicU64::new(0);
static PAGES_RECLAIMED_TOTAL: AtomicU64 = AtomicU64::new(0);
static DIRTY_WRITEBACK_FLUSHED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Cumulative count of completed dirty-page writes across both explicit flushes
/// (`fsync`/`fdatasync`/`sync`) and background writeback (`bdi-flush`/`kswapd`).
static PAGES_WRITTEN_TOTAL: AtomicU64 = AtomicU64::new(0);
static DIRTY_WRITEBACK_RUNS: AtomicU64 = AtomicU64::new(0);
static DIRTY_THROTTLE_EVENTS: AtomicU64 = AtomicU64::new(0);
static PGREADAHEAD_PAGES_TOTAL: AtomicU64 = AtomicU64::new(0);
static PGREADAHEAD_HITS_TOTAL: AtomicU64 = AtomicU64::new(0);
static DIRECT_IO_READS_TOTAL: AtomicU64 = AtomicU64::new(0);
static DIRECT_IO_WRITES_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Default per-file readahead window in 4 KiB pages (128 KiB, Linux `VM_READAHEAD_PAGES`).
pub const RA_DEFAULT_PAGES: u32 = 32;
/// Maximum per-file readahead window in 4 KiB pages (256 KiB, `POSIX_FADV_SEQUENTIAL`).
pub const RA_MAX_PAGES: u32 = 64;
/// Linux `POSIX_FADV_*` advice constants.
pub const RA_ADVICE_NORMAL: u8 = 0;
pub const RA_ADVICE_RANDOM: u8 = 1;
pub const RA_ADVICE_SEQUENTIAL: u8 = 2;
pub const RA_ADVICE_WILLNEED: u8 = 3;
pub const RA_ADVICE_DONTNEED: u8 = 4;
pub const RA_ADVICE_NOREUSE: u8 = 5;

/// Planned speculative readahead window returned by [`FileReadaheadState::plan_readahead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadaheadPlan {
    /// First page index to prefetch into `PAGE_CACHE`.
    pub start: PageIndex,
    /// Number of pages to prefetch (`1..=RA_MAX_PAGES`).
    pub size: u32,
    /// Index within `0..size` that should carry `PG_readahead` to trigger the next async window.
    pub async_marker_offset: u32,
}

/// Per-open-file adaptive readahead state machine (Linux `struct file_ra_state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileReadaheadState {
    pub start: PageIndex,
    pub size: u32,
    pub async_size: u32,
    pub ra_pages: u32,
    pub prev_index: PageIndex,
    pub advice: u8,
}

impl Default for FileReadaheadState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FileReadaheadState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            start: 0,
            size: 0,
            async_size: 0,
            ra_pages: RA_DEFAULT_PAGES,
            prev_index: u64::MAX,
            advice: RA_ADVICE_NORMAL,
        }
    }

    /// Update per-FD access pattern advice (`POSIX_FADV_NORMAL`/`RANDOM`/`SEQUENTIAL`/`NOREUSE`).
    #[inline]
    pub fn set_advice(&mut self, advice: u8) {
        self.advice = advice;
        match advice {
            RA_ADVICE_RANDOM => {
                self.ra_pages = 0;
                self.size = 0;
                self.async_size = 0;
            }
            RA_ADVICE_SEQUENTIAL => {
                self.ra_pages = RA_MAX_PAGES;
            }
            _ => {
                self.ra_pages = RA_DEFAULT_PAGES;
            }
        }
    }

    /// Compute the next readahead window (if any) after reading `[first_page, first_page + req_pages)`.
    pub fn plan_readahead(
        &mut self,
        first_page: PageIndex,
        req_pages: u32,
        hit_marker: bool,
    ) -> Option<ReadaheadPlan> {
        let req = req_pages.max(1);
        let last_page = first_page.saturating_add(u64::from(req) - 1);
        if self.ra_pages == 0 {
            self.prev_index = last_page;
            return None;
        }
        let max_ra = self.ra_pages.min(RA_MAX_PAGES);
        let win_end = self.start.saturating_add(u64::from(self.size));
        let async_trigger = win_end.saturating_sub(u64::from(self.async_size));

        // 1. Async readahead marker hit or read crossed into async tail of active window.
        let crossed_async = self.size > 0
            && self.async_size > 0
            && last_page >= async_trigger
            && first_page <= win_end;
        if hit_marker || crossed_async {
            let next_start = win_end.max(last_page.saturating_add(1));
            let base = self.size.max(req).max(4);
            let next_size = if base < max_ra / 2 {
                base.saturating_mul(2)
            } else {
                max_ra
            }
            .min(max_ra);
            self.start = next_start;
            self.size = next_size;
            self.async_size = next_size;
            self.prev_index = last_page;
            return Some(ReadaheadPlan {
                start: next_start,
                size: next_size,
                async_marker_offset: 0,
            });
        }

        // 2. Read is still well inside the already-prefetched window.
        if self.size > 0 && first_page >= self.start && last_page < async_trigger {
            self.prev_index = last_page;
            return None;
        }

        // 3. Initial sequential read (offset 0, contiguous continuation, or FADV_SEQUENTIAL).
        let is_sequential = first_page == 0
            || self.advice == RA_ADVICE_SEQUENTIAL
            || (self.prev_index != u64::MAX
                && (first_page == self.prev_index
                    || first_page == self.prev_index.saturating_add(1)));
        if is_sequential {
            let init_size = if self.advice == RA_ADVICE_SEQUENTIAL {
                max_ra
            } else {
                req.saturating_mul(2).clamp(4, max_ra)
            };
            let ra_start = last_page.saturating_add(1);
            let async_size = (init_size / 2).max(1);
            let async_marker_offset = init_size.saturating_sub(async_size);
            self.start = ra_start;
            self.size = init_size;
            self.async_size = async_size;
            self.prev_index = last_page;
            return Some(ReadaheadPlan {
                start: ra_start,
                size: init_size,
                async_marker_offset,
            });
        }

        // 4. Random jump: reset active window and avoid speculative I/O.
        self.start = first_page;
        self.size = 0;
        self.async_size = 0;
        self.prev_index = last_page;
        None
    }
}

/// Global readahead and direct-I/O telemetry snapshot for `/proc/vmstat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadaheadDirectIoStats {
    pub pgreadahead_pages: u64,
    pub pgreadahead_hits: u64,
    pub direct_io_reads: u64,
    pub direct_io_writes: u64,
}

#[inline]
pub fn record_readahead_pages(pages: u64) {
    if pages > 0 {
        PGREADAHEAD_PAGES_TOTAL.fetch_add(pages, Ordering::Relaxed);
    }
}

#[inline]
pub fn record_readahead_hit() {
    PGREADAHEAD_HITS_TOTAL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic vmstat counter)
}

#[inline]
pub fn record_direct_io_read() {
    DIRECT_IO_READS_TOTAL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic vmstat counter)
}

#[inline]
pub fn record_direct_io_write() {
    DIRECT_IO_WRITES_TOTAL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic vmstat counter)
}

#[inline]
pub fn readahead_direct_io_stats() -> ReadaheadDirectIoStats {
    ReadaheadDirectIoStats {
        pgreadahead_pages: PGREADAHEAD_PAGES_TOTAL.load(Ordering::Relaxed),
        pgreadahead_hits: PGREADAHEAD_HITS_TOTAL.load(Ordering::Relaxed),
        direct_io_reads: DIRECT_IO_READS_TOTAL.load(Ordering::Relaxed),
        direct_io_writes: DIRECT_IO_WRITES_TOTAL.load(Ordering::Relaxed),
    }
}

/// Linux-compatible `/proc/sys/vm/dirty_background_ratio` default (10%).
pub const DEFAULT_DIRTY_BACKGROUND_RATIO: u64 = 10;
/// Linux-compatible `/proc/sys/vm/dirty_ratio` default (20%).
pub const DEFAULT_DIRTY_RATIO: u64 = 20;
/// Linux-compatible `/proc/sys/vm/dirty_writeback_centisecs` default (500 = 5 s).
pub const DEFAULT_DIRTY_WRITEBACK_CENTISECS: u64 = 500;
/// Linux-compatible `/proc/sys/vm/dirty_expire_centisecs` default (3000 = 30 s).
pub const DEFAULT_DIRTY_EXPIRE_CENTISECS: u64 = 3000;
/// Maximum allowed centisecs value for writeback/expire sysctls (1 hour).
pub const MAX_DIRTY_CENTISECS: u64 = 360_000;

static DIRTY_BACKGROUND_RATIO: AtomicU64 = AtomicU64::new(DEFAULT_DIRTY_BACKGROUND_RATIO);
static DIRTY_RATIO: AtomicU64 = AtomicU64::new(DEFAULT_DIRTY_RATIO);
static DIRTY_WRITEBACK_CENTISECS: AtomicU64 = AtomicU64::new(DEFAULT_DIRTY_WRITEBACK_CENTISECS);
static DIRTY_EXPIRE_CENTISECS: AtomicU64 = AtomicU64::new(DEFAULT_DIRTY_EXPIRE_CENTISECS);

/// Minimum interval between background writeback threshold checks (ms).
const BG_WRITEBACK_CHECK_INTERVAL_MS: u64 = 250;
/// Maximum dirty pages flushed per background writeback pass.
const BG_WRITEBACK_BATCH_PAGES: usize = 64;

/// Current `/proc/sys/vm/dirty_background_ratio` (`0..=100`).
#[inline]
pub fn dirty_background_ratio() -> u64 {
    DIRTY_BACKGROUND_RATIO.load(Ordering::Acquire)
}

/// Update `/proc/sys/vm/dirty_background_ratio` (`0..=100`).
pub fn set_dirty_background_ratio(val: u64) -> Result<(), ()> {
    if val > 100 {
        return Err(());
    }
    DIRTY_BACKGROUND_RATIO.store(val, Ordering::Release);
    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
    Ok(())
}

/// Current `/proc/sys/vm/dirty_ratio` (`1..=100`).
#[inline]
pub fn dirty_ratio() -> u64 {
    DIRTY_RATIO.load(Ordering::Acquire)
}

/// Update `/proc/sys/vm/dirty_ratio` (`1..=100`).
pub fn set_dirty_ratio(val: u64) -> Result<(), ()> {
    if val == 0 || val > 100 {
        return Err(());
    }
    DIRTY_RATIO.store(val, Ordering::Release);
    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
    Ok(())
}

/// Current `/proc/sys/vm/dirty_writeback_centisecs` (`0..=360_000`; `0` disables periodic flush).
#[inline]
pub fn dirty_writeback_centisecs() -> u64 {
    DIRTY_WRITEBACK_CENTISECS.load(Ordering::Acquire)
}

/// Update `/proc/sys/vm/dirty_writeback_centisecs` (`0..=360_000`).
pub fn set_dirty_writeback_centisecs(val: u64) -> Result<(), ()> {
    if val > MAX_DIRTY_CENTISECS {
        return Err(());
    }
    let prev = DIRTY_WRITEBACK_CENTISECS.swap(val, Ordering::AcqRel);
    if val > 0 && val > prev {
        let now_ms = CURRENT_WRITEBACK_CLOCK_MS.load(Ordering::Relaxed);
        if now_ms != 0 {
            LAST_BG_PERIODIC_FLUSH_MS.store(now_ms, Ordering::Release);
        }
    }
    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
    Ok(())
}

/// Current `/proc/sys/vm/dirty_expire_centisecs` (`0..=360_000`).
#[inline]
pub fn dirty_expire_centisecs() -> u64 {
    DIRTY_EXPIRE_CENTISECS.load(Ordering::Acquire)
}

/// Update `/proc/sys/vm/dirty_expire_centisecs` (`0..=360_000`).
pub fn set_dirty_expire_centisecs(val: u64) -> Result<(), ()> {
    if val > MAX_DIRTY_CENTISECS {
        return Err(());
    }
    DIRTY_EXPIRE_CENTISECS.store(val, Ordering::Release);
    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
    Ok(())
}

/// Compute `(background_threshold_pages, dirty_throttle_limit_pages)` for a
/// page cache of capacity `max_pages`.
///
/// - `dirty_limit` is at least 1 page whenever `max_pages > 0`.
/// - When `bg_ratio == 0`, `bg_thresh == 0` (any dirty page triggers background flush).
/// - When `bg_ratio > 0`, `bg_thresh` is at least 1 and never exceeds `dirty_limit`.
#[inline]
pub fn dirty_thresholds_pages(max_pages: u64, bg_ratio: u64, throttle_ratio: u64) -> (u64, u64) {
    if max_pages == 0 {
        return (0, 0);
    }
    let clamped_dirty = throttle_ratio.clamp(1, 100);
    let dirty_limit = (max_pages.saturating_mul(clamped_dirty) / 100).max(1);
    let bg_thresh = if bg_ratio == 0 {
        0
    } else {
        let clamped_bg = bg_ratio.min(100);
        (max_pages.saturating_mul(clamped_bg) / 100)
            .max(1)
            .min(dirty_limit)
    };
    (bg_thresh, dirty_limit)
}

/// Record `delta` newly buffered dirty pages in an external filesystem store
/// (such as ext2 dirty buffers on a `PAGE_CACHE` miss) that are not already
/// counted in `PAGE_CACHE.nr_dirty`.
#[inline]
pub fn add_external_dirty_pages(delta: u64) {
    if delta == 0 {
        return;
    }
    let prev = EXTERNAL_DIRTY_PAGES.fetch_add(delta, Ordering::AcqRel);
    EXTERNAL_DIRTY_HINT.store(true, Ordering::Release);
    let max_pages = PAGE_CACHE.max_pages();
    if max_pages > 0 {
        let total_dirty = PAGE_CACHE
            .nr_dirty
            .load(Ordering::Acquire)
            .saturating_add(prev.saturating_add(delta));
        let (bg_thresh, _) =
            dirty_thresholds_pages(max_pages, dirty_background_ratio(), dirty_ratio());
        if total_dirty >= bg_thresh {
            WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
        }
    }
}

/// Remove `delta` external filesystem dirty pages that have been flushed,
/// discarded, or transitioned to resident dirty tracking in `PAGE_CACHE`.
#[inline]
pub fn sub_external_dirty_pages(delta: u64) {
    if delta == 0 {
        return;
    }
    let _ = EXTERNAL_DIRTY_PAGES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        Some(cur.saturating_sub(delta))
    });
}

/// Current number of distinct outstanding dirty pages tracked across both
/// `PAGE_CACHE` and external filesystem dirty buffers (e.g. ext2).
#[inline]
pub fn dirty_page_count() -> u64 {
    PAGE_CACHE
        .nr_dirty
        .load(Ordering::Acquire)
        .saturating_add(EXTERNAL_DIRTY_PAGES.load(Ordering::Acquire))
}

/// Record `pages` completed durable dirty-page writes at a filesystem's common
/// flush completion point (covering both explicit `fsync`/`sync` and background
/// writeback exactly once).
#[inline]
pub fn record_pages_written(pages: u64) {
    if pages > 0 {
        PAGES_WRITTEN_TOTAL.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Cumulative count of completed dirty-page writes for `/proc/vmstat` `nr_written`.
#[inline]
pub fn pages_written_count() -> u64 {
    PAGES_WRITTEN_TOTAL.load(Ordering::Relaxed)
}

/// Record one `balance_dirty_pages` writer throttle event.
#[inline]
pub fn record_dirty_throttle() {
    DIRTY_THROTTLE_EVENTS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
}

/// Cumulative count of `balance_dirty_pages` writer throttle events.
#[inline]
pub fn dirty_throttle_events() -> u64 {
    DIRTY_THROTTLE_EVENTS.load(Ordering::Relaxed)
}

/// Advance the monotonic millisecond clock hint used to timestamp dirty pages.
#[inline]
pub fn update_writeback_clock(now_ms: u64) {
    if now_ms != 0 {
        CURRENT_WRITEBACK_CLOCK_MS.store(now_ms, Ordering::Relaxed);
    }
}

/// Seed the periodic writeback baseline timestamp once if unset, so a freshly
/// booted system waits one full `dirty_writeback_centisecs` interval before
/// periodic expiry writeback runs.
#[inline]
pub fn seed_periodic_writeback_clock(now_ms: u64) {
    if now_ms != 0 {
        let _ = LAST_BG_PERIODIC_FLUSH_MS.compare_exchange(
            0,
            now_ms,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }
}

/// Mark a periodic writeback window as completed at `now_ms`.
#[inline]
pub fn mark_periodic_writeback_done(now_ms: u64) {
    if now_ms != 0 {
        LAST_BG_PERIODIC_FLUSH_MS.store(now_ms, Ordering::Release);
    }
}

#[inline]
fn periodic_writeback_due(now_ms: u64, writeback_ms: u64) -> bool {
    if writeback_ms == 0 || now_ms == 0 {
        return false;
    }
    let last_periodic = LAST_BG_PERIODIC_FLUSH_MS.load(Ordering::Acquire);
    now_ms.saturating_sub(last_periodic) >= writeback_ms
}

/// Return `true` when the configured `dirty_writeback_centisecs` periodic
/// interval has elapsed since the previous periodic writeback pass.
#[inline]
pub fn is_periodic_writeback_due(now_ms: u64) -> bool {
    let writeback_ms = dirty_writeback_centisecs().saturating_mul(10);
    periodic_writeback_due(now_ms, writeback_ms)
}

/// Consume and return whether any dirty-threshold transition or sysctl update
/// asked `bdi-flush` to wake up.
#[inline]
pub fn take_bg_wake_hint() -> bool {
    WRITEBACK_BG_WAKE_HINT.swap(false, Ordering::AcqRel)
}

/// Return `true` when buffered writers should enter `balance_dirty_pages`
/// throttling because dirty pages have reached `dirty_ratio` and a writeback
/// hook is registered.
#[inline]
pub fn needs_dirty_throttle() -> bool {
    if DIRTY_WRITEBACK_HOOK.load(Ordering::Acquire) == 0 {
        return false;
    }
    let nr_dirty = dirty_page_count();
    if nr_dirty == 0 {
        return false;
    }
    let max_pages = PAGE_CACHE.max_pages();
    if max_pages == 0 {
        return false;
    }
    let (_, dirty_limit) =
        dirty_thresholds_pages(max_pages, dirty_background_ratio(), dirty_ratio());
    nr_dirty >= dirty_limit
}

/// Return `true` when background writeback (`bdi-flush` or fallback tick) has
/// work to flush right now according to urgent reclaim hints, `dirty_background_ratio`,
/// `dirty_expire_centisecs`, and `dirty_writeback_centisecs`.
pub fn needs_background_writeback(now_ms: u64) -> bool {
    if DIRTY_WRITEBACK_HOOK.load(Ordering::Acquire) == 0 {
        return false;
    }
    if WRITEBACK_URGENT.load(Ordering::Acquire) {
        return true;
    }
    let max_pages = PAGE_CACHE.max_pages();
    let nr_dirty = dirty_page_count();
    let (bg_thresh, _) = dirty_thresholds_pages(max_pages, dirty_background_ratio(), dirty_ratio());
    if max_pages > 0 && nr_dirty > 0 && nr_dirty >= bg_thresh {
        return true;
    }
    let writeback_ms = dirty_writeback_centisecs().saturating_mul(10);
    if !periodic_writeback_due(now_ms, writeback_ms) {
        return false;
    }
    let expire_ms = dirty_expire_centisecs().saturating_mul(10);
    let cache_dirty = PAGE_CACHE.nr_dirty.load(Ordering::Acquire);
    if cache_dirty > 0 && PAGE_CACHE.oldest_dirty_age_ms(now_ms) >= expire_ms {
        return true;
    }
    EXTERNAL_DIRTY_HINT.load(Ordering::Acquire) || EXTERNAL_DIRTY_PAGES.load(Ordering::Acquire) > 0
}

/// Execute one bounded writeback batch in safe top-level process context
/// (`IF=1`, zero VFS/PT locks held), returning `Some(flushed)` when the hook
/// ran or `None` if writeback was contended/unavailable.
pub fn run_writeback_batch(max_pages: usize, nonblocking: bool, now_ms: u64) -> Option<usize> {
    update_writeback_clock(now_ms);
    let urgent_taken = WRITEBACK_URGENT.swap(false, Ordering::AcqRel);
    let external_dirty = EXTERNAL_DIRTY_HINT.load(Ordering::Acquire)
        || EXTERNAL_DIRTY_PAGES.load(Ordering::Acquire) > 0;
    let Some(flushed) = invoke_writeback_hook(max_pages, nonblocking, external_dirty) else {
        if urgent_taken {
            WRITEBACK_URGENT.store(true, Ordering::Release);
        }
        return None;
    };
    Some(flushed)
}

/// Register the VFS dirty-writeback callback invoked by periodic background
/// writeback in safe top-level process context (`IF=1`, no locks held).
pub fn register_writeback_hook(hook: DirtyWritebackHook) {
    DIRTY_WRITEBACK_HOOK.store(hook as usize, Ordering::Release);
}

/// Scoped RAII guard that temporarily replaces the global dirty-page writeback
/// hook with a typed [`DirtyWritebackHook`] and restores the previous hook on
/// drop. Keeps raw pointer storage private so callers can never install an
/// arbitrary integer address.
pub struct ScopedWritebackHookGuard {
    prev_raw: usize,
}

impl ScopedWritebackHookGuard {
    /// Atomically replace the active dirty-page writeback hook with `hook` and
    /// return a guard that restores the prior hook when dropped.
    pub fn replace(hook: DirtyWritebackHook) -> Self {
        let prev_raw = DIRTY_WRITEBACK_HOOK.swap(hook as *const () as usize, Ordering::AcqRel);
        Self { prev_raw }
    }
}

impl Drop for ScopedWritebackHookGuard {
    fn drop(&mut self) {
        DIRTY_WRITEBACK_HOOK.store(self.prev_raw, Ordering::Release);
    }
}

/// Signal that dirty pages should be written back on the next safe top-level
/// deferred-work pass (callable from any lock or IRQ context).
#[inline]
pub fn request_background_writeback() {
    WRITEBACK_URGENT.store(true, Ordering::Release);
    WRITEBACK_BG_WAKE_HINT.store(true, Ordering::Release);
}

/// Hint that a mounted filesystem buffered dirty pages outside `PAGE_CACHE.nr_dirty`
/// so periodic background writeback wakes up without polling idle systems.
#[inline]
pub fn note_external_dirty_pages() {
    EXTERNAL_DIRTY_HINT.store(true, Ordering::Release);
}

/// Snapshot cumulative page-cache reclaim and dirty-writeback counters.
pub fn writeback_reclaim_stats() -> PageCacheWritebackStats {
    PageCacheWritebackStats {
        pages_reclaimed: PAGES_RECLAIMED_TOTAL.load(Ordering::Relaxed),
        dirty_writeback_flushed: DIRTY_WRITEBACK_FLUSHED_TOTAL.load(Ordering::Relaxed),
        dirty_writeback_runs: DIRTY_WRITEBACK_RUNS.load(Ordering::Relaxed),
    }
}

struct WritebackActiveGuard;
impl Drop for WritebackActiveGuard {
    fn drop(&mut self) {
        WRITEBACK_RECLAIM_ACTIVE.store(false, Ordering::Release);
    }
}

/// Invoke the registered VFS writeback hook strictly in safe top-level process
/// context (`IF=1`, no page-table lock held), guarded against re-entrancy.
///
/// Returns `None` if writeback could not be invoked right now (unsafe context,
/// hook unregistered, or another writeback pass is already active), preserving
/// `EXTERNAL_DIRTY_HINT`. Otherwise clears `EXTERNAL_DIRTY_HINT` (when
/// requested) immediately before invoking the hook and returns `Some(flushed)`.
fn invoke_writeback_hook(
    target_pages: usize,
    nonblocking: bool,
    clear_external_dirty_hint: bool,
) -> Option<usize> {
    if target_pages == 0 {
        return Some(0);
    }
    #[cfg(not(feature = "host_harness"))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || crate::page_table::pt_lock_held_by_current_cpu()
        {
            return None;
        }
        let cpu = cpu_local::current_cpu();
        if cpu.in_irq() || cpu.in_soft_progress() {
            return None;
        }
    }
    let raw = DIRTY_WRITEBACK_HOOK.load(Ordering::Acquire);
    if raw == 0 {
        return None;
    }
    if WRITEBACK_RECLAIM_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return None;
    }
    let _guard = WritebackActiveGuard;
    // Clear the external dirty hint only once we own WRITEBACK_RECLAIM_ACTIVE
    // and are guaranteed to run the hook, so concurrent writers or skipped
    // filesystems re-arming the hint are never lost.
    if clear_external_dirty_hint {
        EXTERNAL_DIRTY_HINT.store(false, Ordering::Release);
    }
    // SAFETY: `raw` was stored from a `DirtyWritebackHook` (`fn(usize, bool) -> usize`).
    let hook: DirtyWritebackHook = unsafe { core::mem::transmute(raw) };
    let flushed = hook(target_pages, nonblocking);
    if flushed > 0 {
        DIRTY_WRITEBACK_RUNS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        DIRTY_WRITEBACK_FLUSHED_TOTAL.fetch_add(flushed as u64, Ordering::Relaxed);
    }
    Some(flushed)
}

/// Periodic background dirty-writeback trigger called from deferred tick work
/// in safe top-level process context (`IF=1`, no locks held).
///
/// Flushes a bounded batch of dirty pages when:
/// - Memory/cache reclaim raised `WRITEBACK_URGENT`, OR
/// - Page-cache dirty ratio reaches >= 25% of cache capacity, OR
/// - The oldest dirty page in the LRU exceeds `DIRTY_PAGE_EXPIRE_MS` (5 s), OR
/// - A filesystem buffered dirty pages and `DIRTY_PAGE_EXPIRE_MS` has elapsed.
pub fn maybe_run_background_writeback(now_ms: u64) -> usize {
    maybe_run_background_writeback_inner(now_ms, true)
}

/// Variant for `kswapd0` that flushes dirty pages without invoking an unbounded
/// synchronous `PAGE_CACHE.shrink()`, leaving newly cleaned pages for `kswapd0`'s
/// own budgeted, accounted reclaim rounds.
pub fn maybe_run_background_writeback_no_evict(now_ms: u64) -> usize {
    maybe_run_background_writeback_inner(now_ms, false)
}

fn maybe_run_background_writeback_inner(now_ms: u64, evict_after_flush: bool) -> usize {
    if now_ms == 0 {
        return 0;
    }
    CURRENT_WRITEBACK_CLOCK_MS.store(now_ms, Ordering::Relaxed);
    let urgent = WRITEBACK_URGENT.load(Ordering::Acquire);
    let last_check = LAST_BG_WRITEBACK_MS.load(Ordering::Relaxed);
    if !urgent
        && last_check != 0
        && now_ms.saturating_sub(last_check) < BG_WRITEBACK_CHECK_INTERVAL_MS
    {
        return 0;
    }
    if LAST_BG_WRITEBACK_MS
        .compare_exchange(last_check, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return 0;
    }

    let urgent_taken = WRITEBACK_URGENT.swap(false, Ordering::AcqRel);
    let max_pages = PAGE_CACHE.max_pages();
    let nr_dirty = dirty_page_count();
    let (bg_thresh, _) = dirty_thresholds_pages(max_pages, dirty_background_ratio(), dirty_ratio());
    let dirty_ratio_high = max_pages > 0 && nr_dirty > 0 && nr_dirty >= bg_thresh;
    let writeback_ms = dirty_writeback_centisecs().saturating_mul(10);
    let periodic_window = periodic_writeback_due(now_ms, writeback_ms);
    let expire_ms = dirty_expire_centisecs().saturating_mul(10);
    let cache_dirty = PAGE_CACHE.nr_dirty.load(Ordering::Relaxed);
    let dirty_age_expired =
        periodic_window && cache_dirty > 0 && PAGE_CACHE.oldest_dirty_age_ms(now_ms) >= expire_ms;
    let external_dirty = EXTERNAL_DIRTY_HINT.load(Ordering::Acquire)
        || EXTERNAL_DIRTY_PAGES.load(Ordering::Acquire) > 0;
    let periodic_due = periodic_window && external_dirty;

    if !urgent_taken && !dirty_ratio_high && !dirty_age_expired && !periodic_due {
        return 0;
    }
    let Some(flushed) = invoke_writeback_hook(BG_WRITEBACK_BATCH_PAGES, true, external_dirty)
    else {
        if urgent_taken {
            WRITEBACK_URGENT.store(true, Ordering::Release);
        }
        return 0;
    };
    if dirty_age_expired || periodic_due {
        LAST_BG_PERIODIC_FLUSH_MS.store(now_ms, Ordering::Release);
    }
    if evict_after_flush && flushed > 0 && urgent_taken {
        // Evict newly cleaned pages from the LRU now that we are in safe context.
        let _ = PAGE_CACHE.shrink(flushed);
    }
    flushed
}

/// Exact `(nr_active_file, nr_inactive_file)` resident counts across the
/// entire global page cache for `/proc/vmstat`.
#[inline]
pub fn active_inactive_file_counts() -> (usize, usize) {
    PAGE_CACHE.active_inactive_counts()
}

/// Quarantined pinned file-page count (`LruListKind::Unevictable`).
#[inline]
pub fn unevictable_file_count() -> usize {
    PAGE_CACHE.unevictable_count()
}

/// Lock-free snapshot of `(actual_active, actual_inactive, unevictable)`
/// per-list counts in the global page cache (excluding quarantined entries from
/// Active/Inactive for accurate `kswapd` sweep sizing).
#[inline]
pub fn lru_list_counts() -> (usize, usize, usize) {
    PAGE_CACHE.lru_list_counts()
}

/// True when the global page cache crossed its 93.75% high watermark and
/// should be proactively trimmed by `kswapd0` ahead of hard-cap stalls.
#[inline]
pub fn needs_proactive_trim() -> bool {
    PAGE_CACHE.needs_proactive_trim()
}

/// Number of clean pages `kswapd0` should trim toward the 87.5% target watermark
/// when initiating a proactive trim cycle at or above the 93.75% high watermark.
#[inline]
pub fn proactive_trim_target() -> usize {
    PAGE_CACHE.proactive_trim_target()
}

/// Remaining pages above the 87.5% proactive-trim low target for an active
/// `kswapd0` proactive trim cycle.
#[inline]
pub fn proactive_trim_remaining() -> usize {
    PAGE_CACHE.proactive_trim_remaining()
}

/// Age up to `nr_to_scan` pages from the global page cache Active tail into
/// Inactive (`(scanned, demoted)`). Nonblocking so `kswapd`/reclaim never stalls.
pub fn age_active_pages(nr_to_scan: usize) -> (usize, usize) {
    PAGE_CACHE.age_active(nr_to_scan, true)
}

/// Probe up to `max_probe` quarantined `Unevictable` pages in the global page
/// cache, returning `(probed, rescued)` so budgeted callers can charge exact
/// scan work while gradually returning unpinned pages to normal circulation.
pub fn probe_unevictable_budgeted(max_probe: usize, nonblocking: bool) -> (usize, usize) {
    PAGE_CACHE.probe_unevictable_budgeted(max_probe, nonblocking)
}

/// Register global cgroup v2 `memory.min` / `memory.low` reclaim protection
/// hooks on [`PAGE_CACHE`].
pub fn register_memcg_protection_hooks(check: MemcgProtectionFn, on_low_breach: MemcgLowBreachFn) {
    PAGE_CACHE.register_memcg_protection_hooks(check, on_low_breach);
}

/// Bounded nonblocking reclaim returning exact examined (`scanned`), `reclaimed`,
/// `contended`, and `low_protected_skipped` counts. When `allow_active_demote`
/// is `false` (used by `kswapd0`), victims are drawn strictly from the Inactive
/// list so hot Active pages are spared until aged.
pub fn reclaim_pages_budgeted(
    nr_to_reclaim: usize,
    max_scan: usize,
    allow_active_demote: bool,
) -> ShrinkOutcome {
    reclaim_pages_budgeted_with_low(nr_to_reclaim, max_scan, allow_active_demote, false)
}

/// Bounded nonblocking reclaim with explicit `memory.low` breach control.
pub fn reclaim_pages_budgeted_with_low(
    nr_to_reclaim: usize,
    max_scan: usize,
    allow_active_demote: bool,
    ignore_low_protection: bool,
) -> ShrinkOutcome {
    if nr_to_reclaim == 0 || max_scan == 0 {
        return ShrinkOutcome::default();
    }
    let out = PAGE_CACHE.shrink_nonblocking_budgeted_with_low(
        nr_to_reclaim,
        max_scan,
        allow_active_demote,
        ignore_low_protection,
    );
    if out.reclaimed < nr_to_reclaim
        && (dirty_page_count() > 0 || EXTERNAL_DIRTY_HINT.load(Ordering::Relaxed))
    {
        request_background_writeback();
    }
    out
}

/// Bounded nonblocking reclaim for proactive page-cache trimming ahead of the
/// hard cap. Honors `memory.min` and `memory.low` and deliberately skips
/// `request_background_writeback()` (`WRITEBACK_URGENT`) so fallback writeback
/// cannot trigger follow-up `PAGE_CACHE.shrink()` ignoring `memory.low` when
/// physical RAM is healthy.
pub fn reclaim_pages_for_proactive_trim(nr_to_reclaim: usize, max_scan: usize) -> ShrinkOutcome {
    if nr_to_reclaim == 0 || max_scan == 0 {
        return ShrinkOutcome::default();
    }
    PAGE_CACHE.shrink_nonblocking_budgeted_with_low(nr_to_reclaim, max_scan, true, false)
}

/// Reclaim up to `nr_to_reclaim` clean cached pages owned by any cgroup in `cgroup_ids`.
pub fn reclaim_cgroup_subtree_pages(cgroup_ids: &[u64], nr_to_reclaim: usize) -> usize {
    PAGE_CACHE.shrink_subtree(cgroup_ids, nr_to_reclaim)
}

/// Reclaim up to `nr_to_reclaim` clean cached pages owned by any cgroup in `cgroup_ids`,
/// returning `(reclaimed, low_protected_skipped)` with explicit `memory.low` control.
pub fn reclaim_cgroup_subtree_pages_with_low(
    cgroup_ids: &[u64],
    nr_to_reclaim: usize,
    ignore_low_protection: bool,
) -> (usize, usize) {
    PAGE_CACHE.shrink_subtree_with_low(cgroup_ids, nr_to_reclaim, ignore_low_protection)
}

/// Nonblocking allocator/OOM reclaim returning `(reclaimed_pages, contended)`.
///
/// When `contended` is `true`, clean evictable pages may remain behind a held
/// page-cache lock and callers such as the OOM killer should defer victim
/// selection rather than killing on transient lock contention.
pub fn reclaim_pages_with_status(nr_to_reclaim: usize) -> (usize, bool) {
    if nr_to_reclaim == 0 {
        return (0, false);
    }
    let (reclaimed, contended) = PAGE_CACHE.shrink_nonblocking(nr_to_reclaim);
    if reclaimed < nr_to_reclaim
        && (dirty_page_count() > 0 || EXTERNAL_DIRTY_HINT.load(Ordering::Relaxed))
    {
        request_background_writeback();
    }
    (reclaimed, contended)
}

/// OOM-killer counterpart to [`reclaim_pages_with_status`]: consumes any
/// full-sweep exhaustion latched by preceding allocator reclaim passes so
/// `poll_and_handle_oom` selects a victim instead of restarting from zero.
pub fn reclaim_pages_for_oom_with_status(nr_to_reclaim: usize) -> (usize, bool) {
    if nr_to_reclaim == 0 {
        return (0, false);
    }
    let (reclaimed, busy_or_incomplete) = PAGE_CACHE.shrink_nonblocking_for_oom(nr_to_reclaim);
    if reclaimed < nr_to_reclaim
        && (PAGE_CACHE.nr_dirty.load(Ordering::Relaxed) > 0
            || EXTERNAL_DIRTY_HINT.load(Ordering::Relaxed))
    {
        request_background_writeback();
    }
    (reclaimed, busy_or_incomplete)
}

/// Reclaim memory by evicting clean LRU pages immediately and signaling deferred
/// background writeback if clean eviction fell short of `nr_to_reclaim`.
///
/// Synchronous filesystem writeback is intentionally NOT executed here because
/// callers may hold filesystem locks (`Ext2Fs::meta_cache`, `Ext2Inode::raw`)
/// or low-level memory locks. Returns the exact number of clean physical pages
/// evicted.
pub fn reclaim_pages(nr_to_reclaim: usize) -> usize {
    reclaim_pages_with_status(nr_to_reclaim).0
}

// focused policy probes. These callbacks deliberately contain no heap
// work so the test exercises the same lifetime protocol as cgroup accounting.
static PAGE_CACHE_TEST_CHARGES: AtomicU64 = AtomicU64::new(0);
static PAGE_CACHE_TEST_UNCHARGES: AtomicU64 = AtomicU64::new(0);
static PAGE_CACHE_TEST_CHARGED_BYTES: AtomicU64 = AtomicU64::new(0);
static PAGE_CACHE_TEST_UNCHARGED_BYTES: AtomicU64 = AtomicU64::new(0);
static PAGE_CACHE_TEST_ALLOCS: AtomicU64 = AtomicU64::new(0);
static PAGE_CACHE_TEST_PRESSURE_ATTEMPTS: AtomicU64 = AtomicU64::new(0);

fn page_cache_test_charge(_owner: u64, bytes: u64) -> bool {
    PAGE_CACHE_TEST_CHARGES.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
    PAGE_CACHE_TEST_CHARGED_BYTES.fetch_add(bytes, Ordering::SeqCst);
    true
}

fn page_cache_test_reject(_owner: u64, _bytes: u64) -> bool {
    false
}

fn page_cache_test_reject_once(owner: u64, bytes: u64) -> bool {
    let attempt = PAGE_CACHE_TEST_PRESSURE_ATTEMPTS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
    attempt != 0 && page_cache_test_charge(owner, bytes)
}

fn page_cache_test_uncharge(_owner: u64, bytes: u64) {
    PAGE_CACHE_TEST_UNCHARGES.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
    PAGE_CACHE_TEST_UNCHARGED_BYTES.fetch_add(bytes, Ordering::SeqCst);
}

/// Boot-time regression test for RF178-11's non-allocating initialization,
/// hard-cap clamp, pre-allocation charge gate, duplicate-race accounting, and
/// reclaim/drop uncharge symmetry.
pub fn run_page_cache_policy_self_test() {
    PAGE_CACHE_TEST_CHARGES.store(0, Ordering::SeqCst);
    PAGE_CACHE_TEST_UNCHARGES.store(0, Ordering::SeqCst);
    PAGE_CACHE_TEST_CHARGED_BYTES.store(0, Ordering::SeqCst);
    PAGE_CACHE_TEST_UNCHARGED_BYTES.store(0, Ordering::SeqCst);
    PAGE_CACHE_TEST_ALLOCS.store(0, Ordering::SeqCst);
    PAGE_CACHE_TEST_PRESSURE_ATTEMPTS.store(0, Ordering::SeqCst);

    {
        let capped = GlobalPageCache::new(u64::MAX);
        assert_eq!(capped.stats().max_pages, runtime_page_cache_max_pages());
        let structural_bytes = core::mem::size_of::<PageCacheEntry>()
            + 2 * core::mem::size_of::<usize>() // Arc strong/weak header
            + 2 * core::mem::size_of::<((InodeId, PageIndex), Arc<PageCacheEntry>)>()
            + 2 * core::mem::size_of::<LruEntry>()
            + OWNER_LRU_OVERFLOW_BYTES_PER_PAGE;
        assert!(
            structural_bytes <= PAGE_CACHE_METADATA_BYTES_PER_PAGE,
            "per-page metadata estimate must cover structures, 2x Vec slack, and owner overflow budget"
        );
        assert_eq!(
            capped.lru.lock().entries.capacity(),
            0,
            "LRU construction must not preallocate heap metadata"
        );
        assert_eq!(
            capped.stats().index_capacity,
            0,
            "page-cache index construction must not preallocate metadata"
        );
    }

    // A rejected memory.max charge must happen before the frame allocator.
    {
        let rejected = GlobalPageCache::new(1);
        let result = find_or_create_page_in(
            &rejected,
            1,
            0,
            77,
            page_cache_test_reject,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        );
        assert!(result.is_none());
        assert_eq!(PAGE_CACHE_TEST_ALLOCS.load(Ordering::SeqCst), 0);
        assert_eq!(rejected.stats().nr_pages, 0);
        assert_eq!(rejected.allocated_slots.load(Ordering::SeqCst), 0);
    }

    // A successful charge followed by either metadata-admission failure or
    // frame-allocation failure is refunded exactly once by the RAII token.
    {
        let charges = PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst);
        let uncharges = PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst);
        let zero_capacity = GlobalPageCache::new(0);
        assert!(find_or_create_page_in(
            &zero_capacity,
            10,
            0,
            80,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || None,
        )
        .is_none());
        assert_eq!(PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst), charges + 1);
        assert_eq!(
            PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst),
            uncharges + 1
        );
        assert_eq!(zero_capacity.allocated_slots.load(Ordering::SeqCst), 0);
    }
    {
        let charges = PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst);
        let uncharges = PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst);
        let no_frame = GlobalPageCache::new(1);
        assert!(find_or_create_page_in(
            &no_frame,
            11,
            0,
            81,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || None,
        )
        .is_none());
        assert_eq!(PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst), charges + 1);
        assert_eq!(
            PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst),
            uncharges + 1
        );
        assert_eq!(no_frame.allocated_slots.load(Ordering::SeqCst), 0);
    }

    // A denied tenant at the global cap may scan only its own pages. It must
    // neither evict another owner nor reach the frame allocator.
    {
        let cache = GlobalPageCache::new(1);
        let seed = find_or_create_page_in(
            &cache,
            12,
            0,
            90,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("cross-tenant ordering seed");
        drop(seed);
        let allocs = PAGE_CACHE_TEST_ALLOCS.load(Ordering::SeqCst);
        let uncharges = PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst);
        let denied = find_or_create_page_in(
            &cache,
            13,
            0,
            91,
            page_cache_test_reject,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                None
            },
        );
        assert!(denied.is_none());
        assert_eq!(PAGE_CACHE_TEST_ALLOCS.load(Ordering::SeqCst), allocs);
        assert_eq!(PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst), uncharges);
        assert!(cache.find_get_page(12, 0).is_some());
        assert_eq!(cache.stats().nr_pages, 1);
        assert_eq!(cache.allocated_slots.load(Ordering::SeqCst), 1);
        drop(cache);
    }

    // Deterministic shrink/admission interleaving: the detached tail node is
    // reserved, so a concurrent-style admission must use another node and the
    // old page can be restored without allocation or capacity growth.
    {
        let cache = GlobalPageCache::new(2);
        let seed = find_or_create_page_in(
            &cache,
            14,
            0,
            92,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("detached-node interleaving seed");
        drop(seed);

        let (detached_idx, detached_page) =
            cache.lru.lock().detach_tail().expect("detach seeded tail");
        {
            let lru = cache.lru.lock();
            assert_ne!(lru.free_head, detached_idx);
            assert!(lru.entries[detached_idx as usize].entry.is_none());
        }

        let admitted = find_or_create_page_in(
            &cache,
            15,
            0,
            93,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("admission while old LRU node is reserved");

        let cache_index = cache.index.bucket_for((14, 0)).write();
        assert!(cache_index
            .get(&(14, 0))
            .map(|indexed| Arc::ptr_eq(indexed, &detached_page))
            .unwrap_or(false));
        let mut lru = cache.lru.lock();
        let capacity_before_restore = lru.entries.capacity();
        lru.restore_detached(detached_idx, detached_page);
        assert_eq!(lru.entries.capacity(), capacity_before_restore);
        assert_eq!(lru.len(), 2);
        drop(lru);
        drop(cache_index);

        assert!(cache.find_get_page(14, 0).is_some());
        assert_eq!(cache.stats().nr_pages, 2);
        drop(admitted);
        drop(cache);
    }

    {
        let base_charges = PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst);
        let base_uncharges = PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst);
        let base_allocs = PAGE_CACHE_TEST_ALLOCS.load(Ordering::SeqCst);
        let cache = GlobalPageCache::new(1);
        let alloc_page = || {
            PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
            buddy_allocator::alloc_physical_pages(1)
                .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
        };
        let first = find_or_create_page_in(
            &cache,
            2,
            0,
            42,
            page_cache_test_charge,
            page_cache_test_uncharge,
            alloc_page,
        )
        .expect("page-cache test first admission");
        assert_eq!(first.owner_cgroup_id(), 42);
        let retained_index_capacity = cache.stats().index_capacity;
        assert!(retained_index_capacity >= 1);

        let duplicate = find_or_create_page_in(
            &cache,
            2,
            0,
            99,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                None
            },
        )
        .expect("page-cache duplicate lookup");
        assert!(Arc::ptr_eq(&first, &duplicate));
        assert_eq!(
            PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst),
            base_charges + 1
        );
        assert_eq!(
            PAGE_CACHE_TEST_ALLOCS.load(Ordering::SeqCst),
            base_allocs + 1
        );
        assert_eq!(cache.allocated_slots.load(Ordering::SeqCst), 1);
        // Resident write paths must make the writeback oracle
        // observable, and repeated dirty notifications must not double-count.
        cache.mark_dirty(&first);
        cache.mark_dirty(&first);
        assert!(first.is_dirty());
        assert_eq!(cache.stats().nr_dirty, 1);
        assert!(cache.writeback_page(&first, |_| Ok(())).is_ok());
        assert!(!first.is_dirty());
        assert_eq!(cache.stats().nr_dirty, 0);
        assert!(
            !cache.remove_from_cache(2, 0),
            "external Arcs must prevent early slot/accounting release"
        );
        assert_eq!(cache.allocated_slots.load(Ordering::SeqCst), 1);
        drop(first);
        drop(duplicate);

        // Capacity one forces reclaim before the second admission. The first
        // origin is uncharged before the second page is published.
        let replacement = find_or_create_page_in(
            &cache,
            2,
            1,
            43,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("page-cache reclaim-first replacement");
        assert_eq!(replacement.owner_cgroup_id(), 43);
        assert_eq!(cache.stats().nr_pages, 1);
        assert_eq!(cache.stats().lru_len, 1);
        assert_eq!(cache.stats().index_capacity, retained_index_capacity);
        assert_eq!(cache.allocated_slots.load(Ordering::SeqCst), 1);
        assert_eq!(
            PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst),
            base_uncharges + 1
        );
        drop(replacement);
        drop(cache);
    }

    // A memory.max refusal below the global cap reclaims only the same owner's
    // clean page, retries the atomic charge, and then admits the replacement.
    {
        let cache = GlobalPageCache::new(2);
        let old = find_or_create_page_in(
            &cache,
            3,
            0,
            55,
            page_cache_test_charge,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("page-cache owner-pressure seed");
        drop(old);

        let replacement = find_or_create_page_in(
            &cache,
            3,
            1,
            55,
            page_cache_test_reject_once,
            page_cache_test_uncharge,
            || {
                PAGE_CACHE_TEST_ALLOCS.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (self-test counter)
                buddy_allocator::alloc_physical_pages(1)
                    .map(|frame| frame.start_address().as_u64() / PAGE_SIZE as u64)
            },
        )
        .expect("page-cache owner-pressure replacement");
        assert_eq!(PAGE_CACHE_TEST_PRESSURE_ATTEMPTS.load(Ordering::SeqCst), 2);
        assert!(cache.find_get_page(3, 0).is_none());
        assert_eq!(cache.stats().nr_pages, 1);
        drop(replacement);
        drop(cache);
    }

    assert_eq!(PAGE_CACHE_TEST_CHARGES.load(Ordering::SeqCst), 9);
    assert_eq!(PAGE_CACHE_TEST_UNCHARGES.load(Ordering::SeqCst), 9);
    assert_eq!(
        PAGE_CACHE_TEST_CHARGED_BYTES.load(Ordering::SeqCst),
        PAGE_CACHE_TEST_UNCHARGED_BYTES.load(Ordering::SeqCst),
        "every accepted page-cache cgroup charge must telescope exactly"
    );
}

/// Memory pressure callback interface
///
/// Called by the memory allocator when memory is low.
pub trait MemoryPressureHandler: Send + Sync {
    /// Called when memory pressure is detected
    fn on_memory_pressure(&self, nr_pages_needed: usize) -> usize;
}

/// Page cache memory pressure handler
pub struct PageCachePressureHandler;

impl PageCachePressureHandler {
    /// Reclaim clean pages under memory pressure and report whether a
    /// page-cache lock was contended or a full sweep has not yet finished.
    pub fn on_memory_pressure_with_status(&self, nr_pages_needed: usize) -> (usize, bool) {
        let (freed, contended) = reclaim_pages_for_oom_with_status(nr_pages_needed);

        if freed < nr_pages_needed && !contended {
            klog!(
                Warn,
                "Page cache: memory pressure, freed {} pages (needed {})",
                freed,
                nr_pages_needed
            );
        }

        (freed, contended)
    }
}

impl MemoryPressureHandler for PageCachePressureHandler {
    fn on_memory_pressure(&self, nr_pages_needed: usize) -> usize {
        self.on_memory_pressure_with_status(nr_pages_needed).0
    }
}

/// Global memory pressure handler instance
pub static PRESSURE_HANDLER: PageCachePressureHandler = PageCachePressureHandler;

#[cfg(all(test, feature = "host_harness"))]
mod tests {
    use super::*;

    fn noop_uncharge(_owner: u64, _bytes: u64) {}

    fn pause_next_isolation_wait(
        cache: &GlobalPageCache,
    ) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
        let (reached, observed) = std::sync::mpsc::channel();
        let (resume, resumed) = std::sync::mpsc::channel();
        let old = cache
            .isolation_wait_pause
            .lock()
            .replace(TestIsolationWaitPause {
                reached,
                resume: resumed,
            });
        assert!(old.is_none(), "isolation wait hook already armed");
        (observed, resume)
    }

    // Do not use a fixed number of host yields as a synchronization protocol:
    // a descheduled controller can otherwise let the waiter exhaust its
    // deliberately bounded retry budget before the held bucket is released.
    // Always settle/unblock before asserting, including on observer timeout,
    // so a broken wait path cannot strand scoped worker threads.
    fn settle_observed_isolation_wait<T>(
        observed: std::sync::mpsc::Receiver<()>,
        resume: std::sync::mpsc::Sender<()>,
        settle: impl FnOnce() -> T,
    ) -> T {
        let reached = observed.recv_timeout(std::time::Duration::from_secs(10));
        let result = settle();
        let resumed = resume.send(());
        assert!(
            reached.is_ok(),
            "admission did not observe an in-flight wait"
        );
        assert!(resumed.is_ok(), "admission exited before resuming the wait");
        result
    }

    #[test]
    fn page_cache_ram_scaling_and_dirty_clear_for_writeback() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // 1) Pure RAM -> page-cache cap formula across 64 MiB .. 64 GiB.
        assert_eq!(compute_page_cache_max_pages_for_ram(64 * MIB, 1), 256);
        assert_eq!(compute_page_cache_max_pages_for_ram(192 * MIB, 1), 256);
        assert_eq!(compute_page_cache_max_pages_for_ram(445 * MIB, 3), 6_400);
        assert_eq!(compute_page_cache_max_pages_for_ram(950 * MIB, 7), 18_688);
        assert_eq!(compute_page_cache_max_pages_for_ram(1983 * MIB, 15), 43_264);
        assert_eq!(compute_page_cache_max_pages_for_ram(2984 * MIB, 23), 67_840);
        assert_eq!(compute_page_cache_max_pages_for_ram(4031 * MIB, 31), 92_416);
        assert_eq!(compute_page_cache_max_pages_for_ram(16 * GIB, 128), 390_400);
        // Very small RAM with an artificially high scale still respects 25% RAM cap
        // (floored at PAGE_CACHE_MAX_PAGES = 256).
        assert_eq!(compute_page_cache_max_pages_for_ram(8 * MIB, 16), 512);

        // 2) Dirty page marking blocks shrink, and clear_inode_dirty makes
        //    written-back pages immediately clean & reclaimable (ST-K4 alignment).
        let cache = GlobalPageCache::new(16);
        let p0 = find_or_create_page_in(&cache, 77, 0, 1, |_, _| true, noop_uncharge, || Some(100))
            .expect("insert page 0");
        let p1 = find_or_create_page_in(&cache, 77, 1, 1, |_, _| true, noop_uncharge, || Some(101))
            .expect("insert page 1");
        p0.set_state(PageState::Uptodate);
        p1.set_state(PageState::Uptodate);
        cache.mark_dirty(&p0);
        cache.mark_dirty(&p1);
        assert_eq!(cache.stats().nr_dirty, 2);
        drop(p0);
        drop(p1);

        // Dirty pages must NOT be evicted before durable writeback.
        assert_eq!(cache.shrink(4), 0);
        assert_eq!(cache.stats().nr_pages, 2);

        // After ST-K4 writeback clears dirty state, both pages are clean & reclaimable.
        assert_eq!(cache.clear_inode_dirty(77), 2);
        assert_eq!(cache.stats().nr_dirty, 0);
        assert_eq!(cache.shrink(4), 2);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn can_reclaim_rejects_pinned_reading_and_writeback_states() {
        let cache = GlobalPageCache::new(8);
        let p = find_or_create_page_in(&cache, 99, 0, 1, |_, _| true, noop_uncharge, || Some(200))
            .expect("insert page");
        p.set_state(PageState::Reading);
        assert!(!PageCacheEntry::can_reclaim(&p));
        p.set_state(PageState::Writeback);
        assert!(!PageCacheEntry::can_reclaim(&p));
        p.set_state(PageState::Uptodate);
        p.get();
        assert!(!PageCacheEntry::can_reclaim(&p));
        assert!(p.put());
        // Now clean, Uptodate, refcount==0, strong_count==3 (cache index + LRU + local `p`),
        // so after dropping `p` shrink() must evict it.
        drop(p);
        assert_eq!(cache.shrink(2), 1);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    static WRITEBACK_POLICY_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    #[test]
    fn dirty_age_and_writeback_hook_are_non_reentrant() {
        let _guard = WRITEBACK_POLICY_TEST_LOCK.lock();
        let cache = GlobalPageCache::new(8);
        let p = find_or_create_page_in(&cache, 105, 0, 1, |_, _| true, noop_uncharge, || Some(201))
            .expect("insert page");
        p.set_state(PageState::Uptodate);
        cache.mark_dirty_at(&p, 1_000);
        assert_eq!(p.dirty_since_ms(), 1_000);
        assert_eq!(cache.oldest_dirty_age_ms(6_500), 5_500);
        cache.clear_dirty(&p);
        assert_eq!(p.dirty_since_ms(), 0);
        drop(p);
        assert_eq!(cache.shrink(2), 1);

        static HOOK_CALLS: AtomicU64 = AtomicU64::new(0);
        fn test_writeback_hook(target: usize, _nonblocking: bool) -> usize {
            HOOK_CALLS.fetch_add(1, Ordering::AcqRel); // lint-fetch-add: allow (test counter)
                                                       // Re-entrant call while hook is active must be suppressed and must
                                                       // preserve EXTERNAL_DIRTY_HINT.
            note_external_dirty_pages();
            assert_eq!(invoke_writeback_hook(target, true, true), None);
            assert!(EXTERNAL_DIRTY_HINT.load(Ordering::Acquire));
            target.min(4)
        }
        let prev = DIRTY_WRITEBACK_HOOK.load(Ordering::Acquire);
        HOOK_CALLS.store(0, Ordering::Release);
        register_writeback_hook(test_writeback_hook);
        let before = writeback_reclaim_stats();
        let flushed = invoke_writeback_hook(8, true, true);
        assert_eq!(flushed, Some(4));
        assert!(EXTERNAL_DIRTY_HINT.load(Ordering::Acquire));
        EXTERNAL_DIRTY_HINT.store(false, Ordering::Release);
        assert_eq!(HOOK_CALLS.load(Ordering::Acquire), 1);
        let after = writeback_reclaim_stats();
        assert!(after.dirty_writeback_runs >= before.dirty_writeback_runs + 1);
        assert!(after.dirty_writeback_flushed >= before.dirty_writeback_flushed + 4);
        DIRTY_WRITEBACK_HOOK.store(prev, Ordering::Release);
    }

    #[test]
    fn page_cache_nonblocking_shrink_reports_contention_and_restores_lru() {
        let cache = GlobalPageCache::new(8);
        let cold =
            find_or_create_page_in(&cache, 108, 0, 1, |_, _| true, noop_uncharge, || Some(202))
                .expect("insert cold page");
        cold.set_state(PageState::Uptodate);
        drop(cold);
        let hot =
            find_or_create_page_in(&cache, 108, 1, 1, |_, _| true, noop_uncharge, || Some(203))
                .expect("insert hot page");
        hot.set_state(PageState::Uptodate);
        drop(hot);

        // Holding the target bucket's `read()` simulates a concurrent lookup on
        // another CPU: nonblocking reclaim must report `contended = true`
        // WITHOUT disturbing LRU order (cold page 0 must stay at the tail behind hot page 1).
        let index_reader = cache.index.bucket_for((108, 0)).read();
        assert_eq!(cache.shrink_nonblocking(1), (0, true));
        drop(index_reader);

        // Holding `lru.lock()` must also report `contended = true` without spinning.
        let lru_guard = cache.lru.lock();
        assert_eq!(cache.shrink_nonblocking(1), (0, true));
        drop(lru_guard);

        // Once locks are released, reclaiming 1 page must evict the cold tail
        // (index 0) and keep the newer hot page (index 1) resident.
        assert_eq!(cache.shrink_nonblocking(1), (1, false));
        assert!(cache.find_get_page(108, 0).is_none());
        assert!(cache.find_get_page(108, 1).is_some());
        assert_eq!(cache.shrink_nonblocking(1), (1, false));
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_two_list_lru_protects_hot_active_pages_and_counts_all_entries() {
        let cache = GlobalPageCache::new(16);
        let hot =
            find_or_create_page_in(&cache, 109, 0, 1, |_, _| true, noop_uncharge, || Some(300))
                .expect("insert hot");
        hot.set_state(PageState::Uptodate);
        drop(hot);
        assert_eq!(cache.active_inactive_counts(), (0, 1));

        // Access 3 times: 1st marks referenced, 2nd promotes to Active, 3rd marks Active referenced.
        assert!(cache.find_get_page(109, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (0, 1));
        assert!(cache.find_get_page(109, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (1, 0));
        assert!(cache.find_get_page(109, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Insert a newer untouched page on Inactive.
        let cold =
            find_or_create_page_in(&cache, 109, 1, 1, |_, _| true, noop_uncharge, || Some(301))
                .expect("insert cold");
        cold.set_state(PageState::Uptodate);
        drop(cold);
        assert_eq!(cache.active_inactive_counts(), (1, 1));

        // One aging pass clears Active referenced bit without demoting the hot page.
        assert_eq!(cache.age_active(4, false), (1, 0));
        assert_eq!(cache.active_inactive_counts(), (1, 1));

        // kswapd-style inactive-only reclaim evicts the untouched Inactive page
        // while sparing the hot Active page even though it was inserted earlier.
        let out = cache.shrink_nonblocking_budgeted(2, 16, false);
        assert_eq!(out.reclaimed, 1);
        assert!(!out.contended);
        assert!(cache.find_get_page(109, 1).is_none());
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // A second aging pass demotes the now-unreferenced Active page to Inactive,
        // allowing reclaim to evict it cleanly.
        assert_eq!(cache.age_active(4, false), (1, 1));
        assert_eq!(cache.active_inactive_counts(), (0, 1));
        let out2 = cache.shrink_nonblocking_budgeted(1, 16, false);
        assert_eq!(out2.reclaimed, 1);
        assert_eq!(cache.active_inactive_counts(), (0, 0));
    }

    #[test]
    fn page_cache_budgeted_shrink_bounds_scan_on_dirty_pages() {
        let cache = GlobalPageCache::new(32);
        for i in 0..10u64 {
            let p = find_or_create_page_in(
                &cache,
                110,
                i,
                1,
                |_, _| true,
                noop_uncharge,
                || Some(400 + i),
            )
            .expect("insert dirty page");
            p.set_state(PageState::Uptodate);
            cache.mark_dirty(&p);
        }
        assert_eq!(cache.active_inactive_counts(), (0, 10));

        // Scan budget of 3 must examine exactly 3 dirty pages and stop rather
        // than walking all 10 resident entries.
        let out = cache.shrink_nonblocking_budgeted(5, 3, false);
        assert_eq!(out.reclaimed, 0);
        assert_eq!(out.scanned, 3);
        assert!(!out.contended);
        assert_eq!(cache.active_inactive_counts(), (0, 10));

        cache.retire_inode(110);
        assert_eq!(cache.active_inactive_counts(), (0, 0));
    }

    #[test]
    fn page_cache_hard_cap_reclaim_ages_active_past_pinned_inactive_and_oom_tracks_incomplete_scan()
    {
        // Part 1: 1 pinned Inactive page + 1 clean Active page at hard cap 2.
        // Hard-cap admission must age and evict the clean Active page instead of
        // looping forever on the pinned Inactive page.
        let cache = GlobalPageCache::new(2);
        let active_p =
            find_or_create_page_in(&cache, 111, 0, 1, |_, _| true, noop_uncharge, || Some(500))
                .expect("insert active page");
        active_p.set_state(PageState::Uptodate);
        drop(active_p);
        // Promote page 0 to Active (referenced = true).
        assert!(cache.find_get_page(111, 0).is_some());
        assert!(cache.find_get_page(111, 0).is_some());
        assert!(cache.find_get_page(111, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Insert pinned page 1 on Inactive (retain Arc so it cannot be reclaimed).
        let pinned_inactive =
            find_or_create_page_in(&cache, 111, 1, 1, |_, _| true, noop_uncharge, || Some(501))
                .expect("insert pinned inactive");
        pinned_inactive.set_state(PageState::Uptodate);
        assert_eq!(cache.active_inactive_counts(), (1, 1));

        // Inserting a 3rd page at hard cap 2 must evict clean Active page 0!
        let third =
            find_or_create_page_in(&cache, 111, 2, 1, |_, _| true, noop_uncharge, || Some(502))
                .expect("admission must age and reclaim clean active page past pinned inactive");
        third.set_state(PageState::Uptodate);
        assert!(cache.find_get_page(111, 0).is_none());
        drop(pinned_inactive);
        drop(third);
        cache.retire_inode(111);

        // Part 2: OOM nonblocking reclaim with >64 pinned Inactive entries ahead
        // of clean entries must report `(0, true)` (incomplete) until it reaches
        // the clean entries farther down the list, and `(0, false)` once truly exhausted.
        let oom_cache = GlobalPageCache::new(128);
        let mut pinned_guards = Vec::new();
        for i in 0..80u64 {
            let p = find_or_create_page_in(
                &oom_cache,
                112,
                i,
                1,
                |_, _| true,
                noop_uncharge,
                || Some(600 + i),
            )
            .expect("insert pinned");
            p.set_state(PageState::Uptodate);
            pinned_guards.push(p);
        }
        for i in 80..90u64 {
            let p = find_or_create_page_in(
                &oom_cache,
                112,
                i,
                1,
                |_, _| true,
                noop_uncharge,
                || Some(600 + i),
            )
            .expect("insert clean tail");
            p.set_state(PageState::Uptodate);
        }
        // Pass 1 (budget = 64): examines first 64 pinned entries -> MUST signal
        // incomplete `(0, true)` so OOM defers instead of killing!
        assert_eq!(oom_cache.shrink_nonblocking(1), (0, true));
        // Pass 2: advances past the remaining 16 pinned entries and reclaims a clean page!
        let (reclaimed, busy) = oom_cache.shrink_nonblocking(1);
        assert_eq!(reclaimed, 1);
        assert!(!busy);
        drop(pinned_guards);
        oom_cache.retire_inode(112);

        // Part 3: Persistent sweep across >budget pinned Inactive pages reaches a
        // clean Active page; and when all pages are pinned, allocator exhaustion
        // carries directly into `shrink_nonblocking_for_oom`.
        let sweep_cache = GlobalPageCache::new(160);
        // 1 clean Active page + 90 pinned Inactive pages (budget for target=1 is 64).
        let active_victim = find_or_create_page_in(
            &sweep_cache,
            113,
            0,
            1,
            |_, _| true,
            noop_uncharge,
            || Some(700),
        )
        .expect("insert active victim");
        active_victim.set_state(PageState::Uptodate);
        drop(active_victim);
        assert!(sweep_cache.find_get_page(113, 0).is_some());
        assert!(sweep_cache.find_get_page(113, 0).is_some());
        assert_eq!(sweep_cache.active_inactive_counts(), (1, 0));

        let mut pinned_90 = Vec::new();
        for i in 1..=90u64 {
            let p = find_or_create_page_in(
                &sweep_cache,
                113,
                i,
                1,
                |_, _| true,
                noop_uncharge,
                || Some(700 + i),
            )
            .expect("insert pinned inactive");
            p.set_state(PageState::Uptodate);
            pinned_90.push(p);
        }
        // Pass 1 (budget 64): scans 64/90 pinned Inactive -> incomplete `(0, true)`.
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, true));
        // Pass 2 (budget 64): finishes last 26 pinned Inactive, transitions to Active,
        // and reclaims the clean Active page!
        assert_eq!(sweep_cache.shrink_nonblocking(1), (1, false));
        assert_eq!(sweep_cache.active_inactive_counts(), (0, 90));

        // Mid-sweep admission check: with 90 pinned Inactive pages, Pass 1
        // scans 64 (leaving 26 remaining). Admitting a clean page at the head
        // between calls bumps `sweep_epoch`, so Pass 2 finishes the remaining
        // 26, restarts a fresh sweep instead of declaring exhaustion `(0, true)`,
        // and Pass 3 reaches and reclaims the newly admitted clean page `(1, false)`.
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, true));
        let fresh_clean = find_or_create_page_in(
            &sweep_cache,
            113,
            200,
            1,
            |_, _| true,
            noop_uncharge,
            || Some(999),
        )
        .expect("insert mid-sweep clean page");
        fresh_clean.set_state(PageState::Uptodate);
        drop(fresh_clean);
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, true));
        assert_eq!(sweep_cache.shrink_nonblocking(1), (1, false));
        assert_eq!(sweep_cache.active_inactive_counts(), (0, 90));

        // Mid-sweep Active demotion check (e.g., kswapd calls `age_active`
        // between bounded allocator passes, moving a clean Active page to the
        // Inactive head): Pass 2 MUST NOT declare exhaustion when `active_count`
        // becomes 0, and subsequent bounded passes must reach and reclaim the
        // demoted page.
        let demoted_victim = find_or_create_page_in(
            &sweep_cache,
            113,
            201,
            1,
            |_, _| true,
            noop_uncharge,
            || Some(1000),
        )
        .expect("insert active victim for demotion test");
        demoted_victim.set_state(PageState::Uptodate);
        drop(demoted_victim);
        assert!(sweep_cache.find_get_page(113, 201).is_some());
        assert!(sweep_cache.find_get_page(113, 201).is_some());
        assert_eq!(sweep_cache.active_inactive_counts(), (1, 90));
        // Pass 1 scans 64/90 pinned Inactive pages (`sweep_remaining = 26`).
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, true));
        // kswapd demotes the clean Active page to Inactive head (`active_count == 0`).
        assert_eq!(sweep_cache.age_active(1, false), (1, 1));
        assert_eq!(sweep_cache.active_inactive_counts(), (0, 91));
        // Even if kswapd rotates 60 pinned Inactive pages right afterward, the
        // allocator's next pass must NOT falsely declare exhaustion; within 2
        // bounded passes it must reach and reclaim the demoted clean page.
        let _ = sweep_cache.shrink_nonblocking_budgeted(1, 60, false);
        let mut reclaimed_demoted = 0usize;
        for _ in 0..3 {
            let (rec, incomplete) = sweep_cache.shrink_nonblocking(1);
            reclaimed_demoted += rec;
            if reclaimed_demoted > 0 {
                break;
            }
            assert!(
                incomplete,
                "bounded sweep must not report exhaustion while a demoted clean page exists"
            );
        }
        assert_eq!(reclaimed_demoted, 1);
        assert_eq!(sweep_cache.active_inactive_counts(), (0, 90));

        // Now all 90 remaining pages are pinned with no new admissions: even if
        // readers hit a pinned page (`find_get_page`) and kswapd scans pinned
        // pages between allocator passes, bounded passes still converge cleanly
        // to `(0, false)` and hand off to `shrink_nonblocking_for_oom`.
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, true));
        assert!(sweep_cache.find_get_page(113, 1).is_some());
        let _ = sweep_cache.shrink_nonblocking_budgeted(1, 60, false);
        assert_eq!(sweep_cache.shrink_nonblocking(1), (0, false));
        assert_eq!(sweep_cache.shrink_nonblocking_for_oom(64), (0, false));

        // Dropping the last external Arc to a clean page right after the
        // allocator sweep reported exhaustion MUST be caught live by
        // `shrink_nonblocking_for_oom` (never falsely letting OOM kill).
        let unpinned = pinned_90.pop().expect("pop one pinned page");
        drop(unpinned);
        assert_eq!(sweep_cache.shrink_nonblocking_for_oom(64), (1, false));
        assert_eq!(sweep_cache.shrink_nonblocking_for_oom(64), (0, false));
        drop(pinned_90);
        sweep_cache.retire_inode(113);
    }

    #[test]
    fn dirty_ratio_tunables_thresholds_and_throttle_bounds() {
        let _guard = WRITEBACK_POLICY_TEST_LOCK.lock();

        // Pure threshold calculation: defaults (10% bg, 20% throttle) on 1000-page cache.
        assert_eq!(dirty_thresholds_pages(1000, 10, 20), (100, 200));
        // bg_ratio == 0 triggers background writeback on the very first dirty page.
        assert_eq!(dirty_thresholds_pages(1000, 0, 20), (0, 200));
        // bg_ratio > dirty_ratio is clamped to dirty_limit so background flush
        // never sits strictly above the throttle ceiling.
        assert_eq!(dirty_thresholds_pages(1000, 50, 20), (200, 200));
        // Small cache clamps nonzero thresholds to at least 1 page.
        assert_eq!(dirty_thresholds_pages(4, 10, 20), (1, 1));
        assert_eq!(dirty_thresholds_pages(0, 10, 20), (0, 0));

        // Bounds validation on sysctl setters (restoring defaults afterward).
        assert!(set_dirty_background_ratio(101).is_err());
        assert!(set_dirty_ratio(0).is_err());
        assert!(set_dirty_ratio(101).is_err());
        assert!(set_dirty_writeback_centisecs(MAX_DIRTY_CENTISECS + 1).is_err());
        assert!(set_dirty_expire_centisecs(MAX_DIRTY_CENTISECS + 1).is_err());

        assert!(set_dirty_background_ratio(15).is_ok());
        assert_eq!(dirty_background_ratio(), 15);
        assert!(set_dirty_ratio(30).is_ok());
        assert_eq!(dirty_ratio(), 30);
        assert!(set_dirty_writeback_centisecs(250).is_ok());
        assert_eq!(dirty_writeback_centisecs(), 250);
        assert!(set_dirty_expire_centisecs(1500).is_ok());
        assert_eq!(dirty_expire_centisecs(), 1500);

        // External filesystem dirty pages (e.g. cold ext2 writes that miss PAGE_CACHE)
        // must count toward `dirty_page_count()`, `needs_dirty_throttle()`, and
        // `needs_background_writeback()` even when periodic writeback is disabled.
        fn noop_hook(_target: usize, _nonblocking: bool) -> usize {
            0
        }
        let prev_hook = DIRTY_WRITEBACK_HOOK.load(Ordering::Acquire);
        let prev_ext_hint = EXTERNAL_DIRTY_HINT.load(Ordering::Acquire);
        let prev_urgent = WRITEBACK_URGENT.load(Ordering::Acquire);
        let prev_last_periodic = LAST_BG_PERIODIC_FLUSH_MS.load(Ordering::Acquire);
        let prev_clock = CURRENT_WRITEBACK_CLOCK_MS.load(Ordering::Acquire);
        register_writeback_hook(noop_hook);
        WRITEBACK_URGENT.store(false, Ordering::Release);
        EXTERNAL_DIRTY_HINT.store(false, Ordering::Release);
        assert!(set_dirty_writeback_centisecs(0).is_ok());
        let max_pages = PAGE_CACHE.max_pages();
        let (bg_thresh, dirty_limit) = dirty_thresholds_pages(max_pages, 15, 30);
        let base_dirty = dirty_page_count();
        add_external_dirty_pages(dirty_limit);
        assert_eq!(dirty_page_count(), base_dirty + dirty_limit);
        assert!(needs_dirty_throttle());
        assert!(needs_background_writeback(1_000));
        sub_external_dirty_pages(dirty_limit);
        assert_eq!(dirty_page_count(), base_dirty);

        // Age-triggered expiry must honor `dirty_writeback_centisecs`: with
        // `dirty_expire_centisecs = 0` and `dirty_writeback_centisecs = 360_000` (1 h),
        // a single dirty page below `bg_thresh` must NOT trigger before 1 h elapses,
        // while urgent reclaim still triggers immediately.
        assert!(bg_thresh > 1);
        update_writeback_clock(10_000);
        LAST_BG_PERIODIC_FLUSH_MS.store(10_000, Ordering::Release);
        assert!(set_dirty_writeback_centisecs(360_000).is_ok());
        assert!(set_dirty_expire_centisecs(0).is_ok());
        EXTERNAL_DIRTY_HINT.store(false, Ordering::Release);
        add_external_dirty_pages(1);
        assert!(!needs_background_writeback(10_500));
        assert!(needs_background_writeback(10_000 + 3_600_000));
        request_background_writeback();
        assert!(needs_background_writeback(10_500));
        WRITEBACK_URGENT.store(false, Ordering::Release);
        sub_external_dirty_pages(1);

        // Unified `nr_written` counter records explicit and background flushes.
        let written_before = pages_written_count();
        record_pages_written(7);
        assert_eq!(pages_written_count(), written_before + 7);

        // Restore prior global state and Linux defaults.
        DIRTY_WRITEBACK_HOOK.store(prev_hook, Ordering::Release);
        EXTERNAL_DIRTY_HINT.store(prev_ext_hint, Ordering::Release);
        WRITEBACK_URGENT.store(prev_urgent, Ordering::Release);
        LAST_BG_PERIODIC_FLUSH_MS.store(prev_last_periodic, Ordering::Release);
        CURRENT_WRITEBACK_CLOCK_MS.store(prev_clock, Ordering::Release);
        assert!(set_dirty_background_ratio(DEFAULT_DIRTY_BACKGROUND_RATIO).is_ok());
        assert!(set_dirty_ratio(DEFAULT_DIRTY_RATIO).is_ok());
        assert!(set_dirty_writeback_centisecs(DEFAULT_DIRTY_WRITEBACK_CENTISECS).is_ok());
        assert!(set_dirty_expire_centisecs(DEFAULT_DIRTY_EXPIRE_CENTISECS).is_ok());
    }

    #[test]
    fn file_readahead_state_ramps_sequentially_doubles_on_async_hit_and_respects_fadvise() {
        let mut ra = FileReadaheadState::new();
        // Start-of-file read at page 0 (1 page) triggers initial 4-page ramp at pages 1..5.
        let p1 = ra
            .plan_readahead(0, 1, false)
            .expect("initial sequential ramp");
        assert_eq!(p1.start, 1);
        assert_eq!(p1.size, 4);
        assert_eq!(p1.async_marker_offset, 2);

        // Reading page 1 is ahead of async marker (page 3): no duplicate I/O.
        assert_eq!(ra.plan_readahead(1, 1, false), None);
        assert_eq!(ra.plan_readahead(2, 1, false), None);

        // Hitting page 3 (PG_readahead marker) doubles window to 8 pages starting at page 5.
        let p2 = ra
            .plan_readahead(3, 1, true)
            .expect("async marker doubles window");
        assert_eq!(p2.start, 5);
        assert_eq!(p2.size, 8);
        assert_eq!(p2.async_marker_offset, 0);

        // Random jump resets window without issuing speculative I/O.
        assert_eq!(ra.plan_readahead(200, 1, false), None);
        assert_eq!(ra.size, 0);

        // POSIX_FADV_RANDOM disables readahead completely even on sequential reads.
        ra.set_advice(RA_ADVICE_RANDOM);
        assert_eq!(ra.plan_readahead(0, 1, false), None);
        assert_eq!(ra.plan_readahead(1, 1, false), None);

        // POSIX_FADV_SEQUENTIAL jumps straight to RA_MAX_PAGES (64).
        ra.set_advice(RA_ADVICE_SEQUENTIAL);
        let p3 = ra
            .plan_readahead(10, 1, false)
            .expect("sequential advice maximizes window");
        assert_eq!(p3.start, 11);
        assert_eq!(p3.size, RA_MAX_PAGES);
    }

    #[test]
    fn page_cache_invalidate_range_evicts_clean_preserves_dirty_and_clears_readahead_marker() {
        let inode = 0x55AA_0001;
        let p0 = find_or_create_page(inode, 0, 0, |_, _| true, |_, _| {}, || Some(0x3000))
            .expect("page 0");
        p0.set_state(PageState::Uptodate);
        p0.set_readahead();
        drop(p0);

        let p1 = find_or_create_page(inode, 1, 0, |_, _| true, |_, _| {}, || Some(0x3001))
            .expect("page 1");
        p1.set_state(PageState::Uptodate);
        PAGE_CACHE.mark_dirty(&p1);
        drop(p1);

        let p2 = find_or_create_page(inode, 2, 0, |_, _| true, |_, _| {}, || Some(0x3002))
            .expect("page 2");
        p2.set_state(PageState::Uptodate);
        drop(p2);

        assert!(PAGE_CACHE.is_page_uptodate(inode, 0));
        let hits_before = readahead_direct_io_stats().pgreadahead_hits;
        assert!(PAGE_CACHE.check_and_clear_readahead_marker(inode, 0, 2));
        assert_eq!(
            readahead_direct_io_stats().pgreadahead_hits,
            hits_before + 1
        );
        // Second check sees cleared marker.
        assert!(!PAGE_CACHE.check_and_clear_readahead_marker(inode, 0, 2));

        // invalidate_range evicts clean p0 and p2 while preserving dirty p1.
        assert_eq!(PAGE_CACHE.invalidate_range(inode, 0, 2), 2);
        assert!(!PAGE_CACHE.is_page_uptodate(inode, 0));
        assert!(PAGE_CACHE.is_page_uptodate(inode, 1));
        assert!(!PAGE_CACHE.is_page_uptodate(inode, 2));

        PAGE_CACHE.clear_inode_dirty(inode);
        assert_eq!(PAGE_CACHE.invalidate_range(inode, 0, 2), 1);
    }

    #[test]
    fn workingset_refault_activates_thrashing_pages_and_spares_streaming_scans() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        let cache = GlobalPageCache::new(4);
        let inode = 0x7700_0001;
        let mut next_pfn = 0x4000u64;
        let mut alloc = || {
            let p = next_pfn;
            next_pfn += 1;
            Some(p)
        };

        // Fill cache with 4 pages (0..4), all landing on Inactive.
        for idx in 0..4 {
            let p =
                find_or_create_page_in(&cache, inode, idx, 10, |_, _| true, |_, _| {}, &mut alloc)
                    .expect("initial fill");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert_eq!(cache.active_inactive_counts(), (0, 4));

        // Insert page 4 -> evicts page 0 under pressure (records shadow for page 0).
        let p4 = find_or_create_page_in(&cache, inode, 4, 10, |_, _| true, |_, _| {}, &mut alloc)
            .expect("page 4");
        p4.set_state(PageState::Uptodate);
        drop(p4);
        assert!(cache.find_get_page(inode, 0).is_none());

        // Immediately refault page 0 (short refault distance <= working set size):
        // must activate directly onto Active and bump vmstat workingset counters.
        let before = crate::reclaim::vmstat_snapshot();
        let p0_refault =
            find_or_create_page_in(&cache, inode, 0, 10, |_, _| true, |_, _| {}, &mut alloc)
                .expect("refault page 0");
        p0_refault.set_state(PageState::Uptodate);
        drop(p0_refault);
        let after = crate::reclaim::vmstat_snapshot();
        assert!(after.workingset_refault_file > before.workingset_refault_file);
        assert!(after.workingset_activate_file > before.workingset_activate_file);
        let (act, _inact) = cache.active_inactive_counts();
        assert_eq!(act, 1, "refaulted thrashing page must land on Active");

        // Now stream 12 unrelated pages to push eviction distance far beyond cache size.
        let far_inode = 0x7700_0002;
        let p_far =
            find_or_create_page_in(&cache, far_inode, 0, 10, |_, _| true, |_, _| {}, &mut alloc)
                .expect("far page");
        p_far.set_state(PageState::Uptodate);
        drop(p_far);
        // Evict `p_far` + 8 more pages so `dist > 4`.
        for idx in 10..20 {
            let p = find_or_create_page_in(
                &cache,
                far_inode,
                idx,
                10,
                |_, _| true,
                |_, _| {},
                &mut alloc,
            )
            .expect("stream page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        // Re-insert `far_inode` page 0: shadow exists (if not collided) or expired -> must NOT activate.
        let act_before = cache.active_inactive_counts().0;
        let p_far2 =
            find_or_create_page_in(&cache, far_inode, 0, 10, |_, _| true, |_, _| {}, &mut alloc)
                .expect("far refault");
        p_far2.set_state(PageState::Uptodate);
        drop(p_far2);
        assert_eq!(
            cache.active_inactive_counts().0,
            act_before,
            "long-distance streaming refault must remain Inactive"
        );
    }

    #[test]
    fn memcg_min_low_protection_and_subtree_reclaim_isolation() {
        static LOW_BREACHES: AtomicUsize = AtomicUsize::new(0);
        fn mock_prot(cg: u64) -> MemcgProtection {
            match cg {
                101 => MemcgProtection::Min,
                102 => MemcgProtection::Low,
                _ => MemcgProtection::None,
            }
        }
        fn mock_low_breach(cg: u64) {
            if cg == 102 {
                LOW_BREACHES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            }
        }

        LOW_BREACHES.store(0, Ordering::Relaxed);
        let cache = GlobalPageCache::new(16);
        cache.register_memcg_protection_hooks(mock_prot, mock_low_breach);

        let mut pfn = 0x5000u64;
        for (inode, cg) in [(1, 101u64), (2, 102u64), (3, 103u64), (4, 104u64)] {
            let p = find_or_create_page_in(
                &cache,
                inode,
                0,
                cg,
                |_, _| true,
                |_, _| {},
                || {
                    let cur = pfn;
                    pfn += 1;
                    Some(cur)
                },
            )
            .expect("insert page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }

        // Pass 1 (honor memory.low & memory.min): only unprotected cgroups 103 & 104 reclaimed.
        let pass1 = cache.shrink_nonblocking_budgeted_with_low(4, 16, true, false);
        assert_eq!(pass1.reclaimed, 2);
        assert!(pass1.low_protected_skipped >= 1);
        assert!(cache.find_get_page(1, 0).is_some(), "memory.min spared");
        assert!(
            cache.find_get_page(2, 0).is_some(),
            "memory.low spared on pass 1"
        );
        assert_eq!(LOW_BREACHES.load(Ordering::Relaxed), 0);

        // Pass 2 (breach memory.low, still honor memory.min): cgroup 102 reclaimed + event recorded, 101 spared!
        let pass2 = cache.shrink_nonblocking_budgeted_with_low(4, 16, true, true);
        assert_eq!(pass2.reclaimed, 1);
        assert_eq!(LOW_BREACHES.load(Ordering::Relaxed), 1);
        assert!(
            cache.find_get_page(1, 0).is_some(),
            "memory.min strictly spared"
        );
        assert!(
            cache.find_get_page(2, 0).is_none(),
            "memory.low reclaimed on pass 2"
        );

        // N-23: Targeted subtree reclaim must strictly honor `memory.min`
        // (and respect `memory.low` on pass 1 before breaching on pass 2).
        let p_low = find_or_create_page_in(
            &cache,
            2,
            0,
            102,
            |_, _| true,
            |_, _| {},
            || {
                let cur = pfn;
                pfn += 1;
                Some(cur)
            },
        )
        .expect("re-insert memory.low page");
        p_low.set_state(PageState::Uptodate);
        drop(p_low);

        // Pass 1 (breach_low = false): both memory.min (101) and memory.low (102) spared.
        let (reclaimed1, low_skipped1) = cache.shrink_subtree_with_low(&[101, 102, 200], 4, false);
        assert_eq!(reclaimed1, 0);
        assert!(low_skipped1 >= 1, "memory.low skip counted on pass 1");
        assert!(
            cache.find_get_page(1, 0).is_some(),
            "memory.min spared in subtree"
        );
        assert!(
            cache.find_get_page(2, 0).is_some(),
            "memory.low spared on subtree pass 1"
        );

        // Pass 2 (breach_low = true): memory.low (102) reclaimed, memory.min (101) still spared.
        let (reclaimed2, _) = cache.shrink_subtree_with_low(&[101, 102, 200], 4, true);
        assert_eq!(reclaimed2, 1);
        assert!(
            cache.find_get_page(1, 0).is_some(),
            "memory.min strictly spared on subtree pass 2"
        );
        assert!(
            cache.find_get_page(2, 0).is_none(),
            "memory.low reclaimed on subtree pass 2"
        );
        assert_eq!(cache.shrink_subtree(&[101, 200], 4), 0);
        assert!(cache.find_get_page(1, 0).is_some());
    }

    #[test]
    fn clean_file_page_compaction_migration_swaps_pfn_and_rejects_dirty_or_pinned() {
        let cache = GlobalPageCache::new(8);
        let inode = 0x8800_0001;

        let p0 =
            find_or_create_page_in(&cache, inode, 0, 0, |_, _| true, |_, _| {}, || Some(0x6100))
                .expect("p0");
        p0.set_state(PageState::Uptodate);
        drop(p0);

        let p1 =
            find_or_create_page_in(&cache, inode, 1, 0, |_, _| true, |_, _| {}, || Some(0x6101))
                .expect("p1");
        p1.set_state(PageState::Uptodate);
        cache.mark_dirty(&p1);
        drop(p1);

        let p2_pinned =
            find_or_create_page_in(&cache, inode, 2, 0, |_, _| true, |_, _| {}, || Some(0x6102))
                .expect("p2");
        p2_pinned.set_state(PageState::Uptodate);

        assert!(cache.is_clean_migratable_pfn(0x6100));
        assert!(
            !cache.is_clean_migratable_pfn(0x6101),
            "dirty page must not migrate"
        );
        assert!(
            !cache.is_clean_migratable_pfn(0x6102),
            "externally pinned Arc must not migrate"
        );

        let mut copied = None;
        assert!(
            cache.migrate_clean_page_frame_with(0x6100, 0x7200, |src, dst| {
                copied = Some((src, dst));
                true
            })
        );
        assert_eq!(copied, Some((0x6100, 0x7200)));

        let migrated = cache
            .find_get_page(inode, 0)
            .expect("migrated page still resident");
        assert_eq!(migrated.pfn(), 0x7200);
        assert!(migrated.is_uptodate());
        assert!(!migrated.is_dirty());
        drop(migrated);

        // Dirty and pinned rejections leave PFNs untouched.
        assert!(!cache.migrate_clean_page_frame_with(0x6101, 0x7201, |_, _| true));
        assert!(!cache.migrate_clean_page_frame_with(0x6102, 0x7202, |_, _| true));
        assert_eq!(p2_pinned.pfn(), 0x6102);
        drop(p2_pinned);
    }

    #[test]
    fn wide_inode_walk_batches_dense_pages_without_rescanning_distant_buckets() {
        const COUNT: u64 = 40_000;
        const END: u64 = (1 << 30) / PAGE_SIZE as u64 - 1;
        let cache = GlobalPageCache::new_with_explicit_cap(COUNT + 256);
        let inode = 0x5500_0002;
        for i in 0..COUNT {
            let page = find_or_create_page_in(
                &cache,
                inode,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x1_0000 + i),
            )
            .unwrap();
            page.set_state(PageState::Uptodate);
            cache.mark_dirty(&page);
        }
        cache.index.walk_visits.store(0, Ordering::Relaxed);
        assert_eq!(cache.clear_inode_dirty_range(inode, 0, END), COUNT as usize);
        let visits = cache.index.walk_visits.load(Ordering::Relaxed);
        std::println!("wide inode walk: {COUNT} pages, {visits} bucket reads");
        // One read per 64 contiguous entries and one complete scan for the sparse tail.
        assert!(
            visits <= (COUNT as usize).div_ceil(64) + PAGE_CACHE_INDEX_BUCKETS,
            "{visits}"
        );
        cache.index.walk_visits.store(0, Ordering::Relaxed);
        assert_eq!(
            cache.next_inode_page(inode, 257, u64::MAX).unwrap().index,
            257
        );
        assert_eq!(cache.index.walk_visits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn wide_inode_walk_merges_detached_gaps_and_wrapped_stripes_in_order() {
        let cache = GlobalPageCache::new(32);
        let inode = 77;
        let cycle = (PAGE_CACHE_INDEX_BUCKETS as u64) << PAGE_CACHE_INDEX_BUCKET_SHIFT;
        let add = |index| {
            let p = find_or_create_page_in(
                &cache,
                inode,
                index,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x110 + index % 991),
            )
            .unwrap();
            p.set_state(PageState::Uptodate);
            p
        };
        let pinned = add(5);
        pinned.get();
        let refs = Arc::strong_count(&pinned);
        for i in [2, 255, 256, cycle, cycle + 257, 2 * cycle, u64::MAX] {
            drop(add(i));
        }
        let overflow = |i| {
            read_detached_page_in(
                &cache,
                inode,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x600 + i),
                |_| Ok(()),
            )
            .unwrap()
        };
        let _detached = [overflow(0), overflow(3), overflow(257)];
        assert_eq!(cache.inode_pages(inode, 0, 255).next().unwrap().index, 0);
        assert_eq!(Arc::strong_count(&pinned), refs);
        assert_eq!(pinned.refcount(), 1);
        assert!(pinned.put());
        let indices = |lo, hi| {
            cache
                .inode_pages(inode, lo, hi)
                .map(|p| p.index)
                .collect::<Vec<_>>()
        };
        assert_eq!(indices(0, 257), [0, 2, 3, 5, 255, 256, 257]);
        assert_eq!(indices(3, 5), [3, 5]);
        assert!(indices(6, 4).is_empty());
        assert_eq!(
            indices(258, u64::MAX),
            [cycle, cycle + 257, 2 * cycle, u64::MAX]
        );
        assert_eq!(indices(u64::MAX, u64::MAX), [u64::MAX]);
        assert!(cache.inode_pages(inode + 1, 0, u64::MAX).next().is_none());
        assert_eq!(
            cache.next_inode_page(inode, 258, u64::MAX).unwrap().index,
            cycle
        );
    }

    #[test]
    fn sharded_index_bounds_capacity_and_preserves_range_queries() {
        let max_pages = 256u64;
        let cache = GlobalPageCache::new(max_pages);
        assert_eq!(cache.stats().index_capacity, 0);

        // Spread pages across many stripes (> 128 buckets) and multiple inodes.
        let inode = 0x5500_0001u64;
        let mut next_pfn = 0x9000u64;
        for stripe in 0..140u64 {
            let page_idx = stripe * 256 + (stripe % 7);
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                inode,
                page_idx,
                0,
                |_, _| true,
                |_, _| {},
                || Some(pfn),
            )
            .expect("insert multi-stripe page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert!(
            cache.stats().index_capacity <= max_pages * 2,
            "retained index capacity {} exceeded 2x cap {}",
            cache.stats().index_capacity,
            max_pages * 2
        );

        // Cross-stripe ordered lookup must return the exact lowest page index.
        let first_after = cache
            .next_inode_page(inode, 256 * 5, u64::MAX)
            .expect("next_inode_page across >128 stripes");
        assert_eq!(first_after.index, 256 * 5 + 5);
        drop(first_after);

        let small_range = cache
            .next_inode_page(inode, 256 * 2, 256 * 4)
            .expect("next_inode_page within small stripe span");
        assert_eq!(small_range.index, 256 * 2 + 2);
        drop(small_range);

        // Churn across distinct inodes to verify trimming enforces the hard ceiling.
        for churn_inode in 1..400u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x6600_0000 + churn_inode,
                0,
                0,
                |_, _| true,
                |_, _| {},
                || Some(pfn),
            )
            .expect("churn admission");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(
                cache.stats().index_capacity <= max_pages * 2,
                "churn broke 2x index capacity bound: {}",
                cache.stats().index_capacity
            );
        }

        // Invalidate a range spanning multiple stripes and retire the original inode.
        let evicted_small = cache.invalidate_range(inode, 0, 256 * 10);
        assert!(evicted_small > 0 || cache.next_inode_page(inode, 0, 256 * 10).is_none());
        cache.retire_inode(inode);
        assert!(cache.next_inode_page(inode, 0, u64::MAX).is_none());
    }

    #[test]
    fn find_get_page_active_hit_skips_lru_lock_and_preserves_second_chance() {
        let cache = GlobalPageCache::new(16);
        let inode = 0x7700_0001;

        let p =
            find_or_create_page_in(&cache, inode, 0, 0, |_, _| true, |_, _| {}, || Some(0x9001))
                .expect("insert");
        p.set_state(PageState::Uptodate);
        drop(p);

        // Two hits promote Inactive -> Active (state becomes ACTIVE_UNREF).
        assert_eq!(cache.active_inactive_counts(), (0, 1));
        assert!(cache.find_get_page(inode, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (0, 1));
        assert!(cache.find_get_page(inode, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Hold `cache.lru.lock()` externally: both ACTIVE_UNREF -> ACTIVE_REF
        // and subsequent ACTIVE_REF hits MUST succeed without touching `lru.lock()`.
        {
            let _held_lru = cache.lru.lock();
            let hit1 = cache.find_get_page(inode, 0).expect("ACTIVE_UNREF hit");
            assert_eq!(hit1.lru_state.load(Ordering::Acquire), LRU_STATE_ACTIVE_REF);
            let hit2 = cache.find_get_page(inode, 0).expect("ACTIVE_REF hit");
            assert_eq!(hit2.lru_state.load(Ordering::Acquire), LRU_STATE_ACTIVE_REF);
        }

        // First `age_active` must honor the lock-free `ACTIVE_REF` mark (rotate,
        // not demote) and clear it back to `ACTIVE_UNREF`.
        {
            let mut lru = cache.lru.lock();
            let (scanned, demoted) = lru.age_active(1);
            assert_eq!((scanned, demoted), (1, 0));
            cache.sync_lru_counts(&lru);
        }
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Second `age_active` with no intervening hit demotes to Inactive.
        {
            let mut lru = cache.lru.lock();
            let (scanned, demoted) = lru.age_active(1);
            assert_eq!((scanned, demoted), (1, 1));
            cache.sync_lru_counts(&lru);
        }
        assert_eq!(cache.active_inactive_counts(), (0, 1));
    }

    #[test]
    fn pfn_reverse_index_tracks_insert_migrate_and_evict() {
        let cache = GlobalPageCache::new(16);
        let inode = 0x8800_0001;
        let src_pfn = 0x4100u64;
        let dst_pfn = 0x4200u64;

        let p = find_or_create_page_in(
            &cache,
            inode,
            3,
            0,
            |_, _| true,
            |_, _| {},
            || Some(src_pfn),
        )
        .expect("insert page");
        p.set_state(PageState::Uptodate);
        drop(p);

        assert!(cache.is_clean_migratable_pfn(src_pfn));
        assert!(!cache.is_clean_migratable_pfn(dst_pfn));

        assert!(
            cache.migrate_clean_page_frame_with(src_pfn, dst_pfn, |s, d| {
                assert_eq!((s, d), (src_pfn, dst_pfn));
                true
            })
        );
        assert!(!cache.is_clean_migratable_pfn(src_pfn));
        assert!(cache.is_clean_migratable_pfn(dst_pfn));

        assert!(cache.remove_from_cache(inode, 3));
        assert!(!cache.is_clean_migratable_pfn(dst_pfn));
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn chunked_lru_scales_across_multiple_chunks_and_recycles() {
        let mut lru = LruList::new(LRU_CHUNK_SIZE * 2 + 128);
        assert_eq!(lru.entries.capacity(), 0);
        let mut indices = Vec::new();
        for i in 0..(LRU_CHUNK_SIZE + 256) {
            let entry = Arc::new(PageCacheEntry::new_charged(
                0x5000 + i as u64,
                0x9900,
                i as u64,
                0,
                PAGE_CACHE_CGROUP_CHARGE_BYTES,
                |_, _| {},
            ));
            let idx = lru
                .try_push_front(entry)
                .expect("chunked push must not fail")
                .expect("within max_entries");
            indices.push(idx);
        }
        assert_eq!(lru.len(), LRU_CHUNK_SIZE + 256);
        assert_eq!(lru.entries.chunks.len(), 2);
        assert!(lru
            .entries
            .chunks
            .iter()
            .all(|c| c.capacity() <= LRU_CHUNK_SIZE));

        // Remove entries and verify free_head recycles without growing capacity.
        let cap_before = lru.entries.capacity();
        for &idx in &indices[..64] {
            assert!(lru.remove(idx).is_some());
        }
        for i in 0..64 {
            let entry = Arc::new(PageCacheEntry::new_charged(
                0x9000 + i as u64,
                0x9901,
                i as u64,
                0,
                PAGE_CACHE_CGROUP_CHARGE_BYTES,
                |_, _| {},
            ));
            let _ = lru.try_push_front(entry).expect("recycle").expect("slot");
        }
        assert_eq!(lru.entries.capacity(), cap_before);
        assert_eq!(lru.len(), LRU_CHUNK_SIZE + 256);
    }

    #[test]
    fn detached_map_shared_pages_share_canonical_frame_and_cleanup() {
        let cache = GlobalPageCache::new(4);
        let inode = 0x7700_0042;
        let mut alloc_calls = 0usize;
        let mut read_calls = 0usize;

        let p1 = read_detached_page_in(
            &cache,
            inode,
            7,
            0,
            |_, _| true,
            |_, _| {},
            || {
                alloc_calls += 1;
                Some(0x6100)
            },
            |_| {
                read_calls += 1;
                Ok(())
            },
        )
        .expect("first detached page");
        assert!(p1.is_detached());
        assert!(p1.is_uptodate());
        assert_eq!((alloc_calls, read_calls), (1, 1));

        // Second MAP_SHARED mapping on the same (inode, page_index) must share the
        // exact canonical Arc/frame without allocating a duplicate PFN.
        let p2 = read_detached_page_in(
            &cache,
            inode,
            7,
            0,
            |_, _| true,
            |_, _| {},
            || {
                alloc_calls += 1;
                Some(0x6200)
            },
            |_| {
                read_calls += 1;
                Ok(())
            },
        )
        .expect("second detached page");
        assert!(Arc::ptr_eq(&p1, &p2));
        assert_eq!(p2.pfn(), 0x6100);
        assert_eq!((alloc_calls, read_calls), (1, 1));

        // VFS read/write (`find_get_page`), truncate (`next_inode_page`), and
        // `find_or_create_page_in` must all resolve to the same live frame.
        let found = cache
            .find_get_page(inode, 7)
            .expect("find_get_page sees detached");
        assert!(Arc::ptr_eq(&p1, &found));
        assert!(cache.is_page_uptodate(inode, 7));

        let next = cache
            .next_inode_page(inode, 0, 16)
            .expect("next_inode_page sees detached");
        assert!(Arc::ptr_eq(&p1, &next));

        let via_primary =
            find_or_create_page_in(&cache, inode, 7, 0, |_, _| true, |_, _| {}, || Some(0x6300))
                .expect("find_or_create returns live detached");
        assert!(Arc::ptr_eq(&p1, &via_primary));

        // Clearing dirty state across inode must not underflow nr_dirty on detached pages,
        // and generation-checked clear must preserve post-snapshot re-dirties.
        cache.mark_dirty(&p1);
        let snap_gen = p1.dirty_generation().expect("dirty gen after mark");
        cache.mark_dirty(&p1);
        assert!(!cache.clear_page_dirty_if_gen(inode, 7, snap_gen));
        assert!(
            p1.is_dirty(),
            "post-snapshot mark_dirty must survive stale clear"
        );
        let latest_gen = p1.dirty_generation().expect("latest dirty gen");
        assert!(cache.clear_page_dirty_if_gen(inode, 7, latest_gen));
        assert!(!p1.is_dirty());
        cache.mark_dirty(&p1);
        assert_eq!(cache.stats().nr_dirty, 0);
        assert_eq!(cache.clear_inode_dirty(inode), 1);
        assert_eq!(cache.stats().nr_dirty, 0);
        assert!(!p1.is_dirty());

        // Drop all strong references: Weak expires and lookup prunes the dead slot.
        drop((p1, p2, found, next, via_primary));
        assert!(cache.find_get_page(inode, 7).is_none());
        assert_eq!(cache.detached.total_slots.load(Ordering::Acquire), 0);
    }

    #[test]
    fn page_cache_reparent_cgroup_transfers_indexed_and_detached_entries() {
        use core::sync::atomic::AtomicU64;

        static REPARENTED_FROM: AtomicU64 = AtomicU64::new(0);
        static REPARENTED_TO: AtomicU64 = AtomicU64::new(0);
        static REPARENTED_BYTES: AtomicU64 = AtomicU64::new(0);
        static UNCHARGED_CGROUP: AtomicU64 = AtomicU64::new(0);
        static UNCHARGED_BYTES: AtomicU64 = AtomicU64::new(0);

        fn record_reparent(from: u64, to: u64, bytes: u64) {
            REPARENTED_FROM.store(from, Ordering::SeqCst);
            REPARENTED_TO.store(to, Ordering::SeqCst);
            REPARENTED_BYTES.fetch_add(bytes, Ordering::SeqCst);
        }

        fn record_uncharge(cg: u64, bytes: u64) {
            UNCHARGED_CGROUP.store(cg, Ordering::SeqCst);
            UNCHARGED_BYTES.fetch_add(bytes, Ordering::SeqCst);
        }

        REPARENTED_FROM.store(0, Ordering::SeqCst);
        REPARENTED_TO.store(0, Ordering::SeqCst);
        REPARENTED_BYTES.store(0, Ordering::SeqCst);
        UNCHARGED_CGROUP.store(0, Ordering::SeqCst);
        UNCHARGED_BYTES.store(0, Ordering::SeqCst);

        let cache = GlobalPageCache::new(64);
        let inode = 0x3940_0001;

        let indexed = find_or_create_page_in(
            &cache,
            inode,
            0,
            42,
            |_, _| true,
            record_uncharge,
            || Some(0x7100),
        )
        .expect("indexed page");
        indexed.set_state(PageState::Uptodate);

        let detached = read_detached_page_in(
            &cache,
            inode,
            1,
            42,
            |_, _| true,
            record_uncharge,
            || Some(0x7200),
            |_| Ok(()),
        )
        .expect("detached page");

        let other = find_or_create_page_in(
            &cache,
            inode,
            2,
            99,
            |_, _| true,
            record_uncharge,
            || Some(0x7300),
        )
        .expect("unrelated owner page");
        other.set_state(PageState::Uptodate);

        let moved = cache.reparent_cgroup(42, 7, record_reparent);
        assert_eq!(moved, 2 * PAGE_CACHE_CGROUP_CHARGE_BYTES);
        assert_eq!(REPARENTED_FROM.load(Ordering::SeqCst), 42);
        assert_eq!(REPARENTED_TO.load(Ordering::SeqCst), 7);
        assert_eq!(
            REPARENTED_BYTES.load(Ordering::SeqCst),
            2 * PAGE_CACHE_CGROUP_CHARGE_BYTES
        );
        assert_eq!(indexed.owner_cgroup_id(), 7);
        assert_eq!(detached.owner_cgroup_id(), 7);
        assert_eq!(other.owner_cgroup_id(), 99);

        // Second reparent for the same source must be a no-op.
        assert_eq!(cache.reparent_cgroup(42, 7, record_reparent), 0);

        // Dropping the reparented entries must uncharge the new parent (7), not 42.
        drop(indexed);
        assert_eq!(cache.invalidate_range(inode, 0, 0), 1);
        drop(detached);
        assert_eq!(UNCHARGED_CGROUP.load(Ordering::SeqCst), 7);
        assert_eq!(
            UNCHARGED_BYTES.load(Ordering::SeqCst),
            2 * PAGE_CACHE_CGROUP_CHARGE_BYTES
        );

        // Clean up the unrelated entry.
        drop(other);
        assert_eq!(cache.invalidate_range(inode, 2, 2), 1);
    }

    #[test]
    fn page_cache_hard_cap_reclaim_bypasses_large_pinned_inactive_prefix_in_bounded_scans() {
        // Reproduce the desktop KVM livelock: thousands of pinned Inactive pages
        // (e.g. MAP_SHARED RamFS frames with Arc::strong_count == 3) sitting ahead
        // of thousands of clean Active pages at the hard cap.
        let max_pages = 4096u64;
        let cache = GlobalPageCache::new_with_explicit_cap(max_pages);
        let mut next_pfn = 0x10_0000u64;

        // 1. Insert 2048 clean Active pages (promoted via 2 hits + unreferenced via age_active).
        for i in 0..2048u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x2001,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert active page");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(cache.find_get_page(0x2001, i).is_some());
            assert!(cache.find_get_page(0x2001, i).is_some());
        }
        assert_eq!(cache.active_inactive_counts(), (2048, 0));

        // 2. Insert 2048 pinned Inactive pages (retaining external Arc so strong_count == 3).
        let mut pinned_guards = Vec::with_capacity(2048);
        for i in 0..2048u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                (1u64 << 63) | 0x17,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned ramfs page");
            p.set_state(PageState::Uptodate);
            pinned_guards.push(p);
        }
        assert_eq!(cache.active_inactive_counts(), (2048, 2048));
        assert_eq!(cache.stats().nr_pages, max_pages);

        // 3. A 32-page admission reclaim must NOT scan all 2048 pinned Inactive
        // pages: it probes at most one LRU_LOCK_SCAN_BATCH (64) on Inactive,
        // switches to Active, and evicts all 32 clean Active pages in O(1) each.
        let out = cache.shrink_matching(32, None, None, false, true, false, false, Some(128));
        assert_eq!(out.reclaimed, 32);
        assert!(
            out.scanned <= LRU_LOCK_SCAN_BATCH + 32,
            "expected bounded scan <= {}, got {}",
            LRU_LOCK_SCAN_BATCH + 32,
            out.scanned
        );
        assert_eq!(cache.active_inactive_counts(), (2016, 2048));

        // 4. Subsequent hard-cap admissions across >batch pages succeed cleanly
        // without starving on the 2048 pinned Inactive entries.
        for i in 0..96u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x2002,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("hard-cap admission must succeed past pinned inactive");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert!(cache.stats().nr_pages <= max_pages);

        drop(pinned_guards);
        cache.retire_inode(0x2001);
        cache.retire_inode(0x2002);
        cache.retire_inode((1u64 << 63) | 0x17);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_interleaved_reclaim_finds_buried_clean_inactive_and_exhausts_cleanly() {
        // Part A: 300 pinned Inactive pages + 1 clean Inactive page buried at the
        // MRU head + 150 pinned Active pages (all referenced = true). Interleaved
        // scanning must still reach and reclaim the buried clean Inactive page.
        let cache = GlobalPageCache::new_with_explicit_cap(512);
        let mut next_pfn = 0x20_0000u64;
        let mut pinned = Vec::new();

        for i in 0..150u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x3001,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned active");
            p.set_state(PageState::Uptodate);
            // Promote to Active and mark referenced = true.
            assert!(cache.find_get_page(0x3001, i).is_some());
            assert!(cache.find_get_page(0x3001, i).is_some());
            assert!(cache.find_get_page(0x3001, i).is_some());
            pinned.push(p);
        }
        for i in 0..300u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x3002,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned inactive");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        // Buried clean page at the Inactive MRU head (behind all 300 pinned tail pages).
        let buried_pfn = next_pfn;
        next_pfn += 1;
        let buried = find_or_create_page_in(
            &cache,
            0x3003,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(buried_pfn),
        )
        .expect("insert buried clean inactive");
        buried.set_state(PageState::Uptodate);
        drop(buried);

        assert_eq!(cache.shrink(1), 1);
        assert!(
            cache.find_get_page(0x3003, 0).is_none(),
            "buried clean Inactive page must be reclaimed even when Active is all pinned"
        );

        // Part B: With 0 clean pages left across both Inactive and Active (including
        // referenced Active entries), both blocking shrink and persistent nonblocking
        // sweep must terminate cleanly and report exhaustion.
        let out = cache.shrink_matching(1, None, None, false, true, false, false, None);
        assert_eq!(out.reclaimed, 0);
        assert!(out.exhausted);

        let mut converged = false;
        for _ in 0..32 {
            let (rec, incomplete) = cache.shrink_nonblocking(1);
            assert_eq!(rec, 0);
            if !incomplete {
                converged = true;
                break;
            }
        }
        assert!(
            converged,
            "persistent nonblocking sweep must converge when all Inactive and Active entries are pinned"
        );

        drop(pinned);
        cache.retire_inode(0x3001);
        cache.retire_inode(0x3002);

        // Part C: Near-exhaustion speculative cap bounds scanning after reclaiming
        // the few available clean Active pages instead of walking 2048 pinned entries.
        let cap_cache = GlobalPageCache::new_with_explicit_cap(4096);
        let mut cap_pinned = Vec::new();
        for i in 0..3u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cap_cache,
                0x3010,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert 3 clean active");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(cap_cache.find_get_page(0x3010, i).is_some());
            assert!(cap_cache.find_get_page(0x3010, i).is_some());
        }
        for i in 0..2048u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cap_cache,
                0x3011,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert 2048 pinned inactive");
            p.set_state(PageState::Uptodate);
            cap_pinned.push(p);
        }
        let spec_out =
            cap_cache.shrink_matching(32, None, None, false, true, false, false, Some(128));
        assert_eq!(spec_out.reclaimed, 3);
        assert!(
            spec_out.scanned <= LRU_LOCK_SCAN_BATCH + 128 + 3,
            "speculative cap should stop near-exhausted batch reclaim early, got {} scans",
            spec_out.scanned
        );
        drop(cap_pinned);
        cap_cache.retire_inode(0x3011);
    }

    #[test]
    fn page_cache_admission_never_breaches_memory_low_for_speculative_batch() {
        use core::sync::atomic::AtomicU64;

        static SPEC_LOW_BREACHES: AtomicU64 = AtomicU64::new(0);
        fn mock_prot(cg_id: u64) -> MemcgProtection {
            if cg_id == 702 {
                MemcgProtection::Low
            } else {
                MemcgProtection::None
            }
        }
        fn mock_breach(cg_id: u64) {
            if cg_id == 702 {
                SPEC_LOW_BREACHES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            }
        }

        SPEC_LOW_BREACHES.store(0, Ordering::Relaxed);
        let cache = GlobalPageCache::new_with_explicit_cap(2048);
        cache.register_memcg_protection_hooks(mock_prot, mock_breach);

        let mut next_pfn = 0x30_0000u64;
        // 1 memory.low clean page + 1 unprotected clean page.
        let p_low = find_or_create_page_in(
            &cache,
            0x4001,
            0,
            702,
            |_, _| true,
            noop_uncharge,
            || {
                let p = next_pfn;
                next_pfn += 1;
                Some(p)
            },
        )
        .expect("insert memory.low page");
        p_low.set_state(PageState::Uptodate);
        drop(p_low);

        let p_free = find_or_create_page_in(
            &cache,
            0x4002,
            0,
            703,
            |_, _| true,
            noop_uncharge,
            || {
                let p = next_pfn;
                next_pfn += 1;
                Some(p)
            },
        )
        .expect("insert unprotected page");
        p_free.set_state(PageState::Uptodate);
        drop(p_free);

        // Speculative batch of 4 must reclaim the 1 unprotected page and MUST NOT
        // enter pass 2 to breach memory.low for speculative extra slots.
        assert_eq!(cache.shrink_for_admission(4), 1);
        assert_eq!(SPEC_LOW_BREACHES.load(Ordering::Relaxed), 0);
        assert!(cache.find_get_page(0x4001, 0).is_some());
        assert!(cache.find_get_page(0x4002, 0).is_none());

        // Now that 0 unprotected pages remain, admission falls back to breaching
        // memory.low for strictly 1 page.
        assert_eq!(cache.shrink_for_admission(4), 1);
        assert_eq!(SPEC_LOW_BREACHES.load(Ordering::Relaxed), 1);
        assert!(cache.find_get_page(0x4001, 0).is_none());
    }

    #[test]
    fn page_cache_interleaved_reclaim_rescans_active_for_later_inactive_promotions() {
        // Exact regression for P1 review finding:
        // Full 256-page cache with:
        // - 1 pinned, unreferenced Active page
        // - 254 pinned Inactive pages at the tail
        // - 1 clean Inactive page at the head with 1 hit (`referenced = true`)
        //
        // During interleaved reclaim:
        // - First 64 Inactive skips hand off to Active, which skips the 1 pinned
        //   Active page and sets `local_active_rem = Some(0)`.
        // - Later Inactive quanta promote the clean referenced head page to Active.
        // - Active MUST be rescanned to evict that newly promoted clean page so
        //   hard-cap admission succeeds instead of spuriously returning `None`.
        let cache = GlobalPageCache::new_with_explicit_cap(256);
        let mut next_pfn = 0x40_0000u64;
        let mut pinned = Vec::with_capacity(255);

        // 1 pinned, unreferenced Active page.
        let p_act = find_or_create_page_in(
            &cache,
            0x5001,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || {
                let p = next_pfn;
                next_pfn += 1;
                Some(p)
            },
        )
        .expect("insert pinned active");
        p_act.set_state(PageState::Uptodate);
        assert!(cache.find_get_page(0x5001, 0).is_some());
        assert!(cache.find_get_page(0x5001, 0).is_some());
        pinned.push(p_act);
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // 254 pinned Inactive pages.
        for i in 0..254u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x5002,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned inactive");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }

        // 1 clean Inactive page at the head with a single hit (`referenced = true`).
        let clean_pfn = next_pfn;
        next_pfn += 1;
        let clean = find_or_create_page_in(
            &cache,
            0x5003,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(clean_pfn),
        )
        .expect("insert clean inactive head");
        clean.set_state(PageState::Uptodate);
        drop(clean);
        // Single hit marks `referenced = true` on Inactive (moves to head, stays Inactive).
        assert!(cache.find_get_page(0x5003, 0).is_some());
        assert_eq!(cache.active_inactive_counts(), (1, 255));

        // Admitting a 257th page at hard cap 256 MUST promote and then evict
        // the clean page (0x5003, 0) instead of failing with None/ENOMEM.
        let admitted = find_or_create_page_in(
            &cache,
            0x5004,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || {
                let p = next_pfn;
                next_pfn += 1;
                Some(p)
            },
        )
        .expect("admission must rescan Active after later Inactive promotion");
        admitted.set_state(PageState::Uptodate);
        assert!(
            cache.find_get_page(0x5003, 0).is_none(),
            "promoted clean page must have been evicted"
        );
        assert_eq!(cache.stats().nr_pages, 256);

        // Once all 256 pages are pinned (even if all Inactive pages are referenced
        // and promoted during the scan), shrink must still terminate cleanly with 0.
        pinned.push(admitted);
        for i in 0..254u64 {
            assert!(cache.find_get_page(0x5002, i).is_some());
        }
        let exhausted = cache.shrink_matching(1, None, None, false, true, false, false, None);
        assert_eq!(exhausted.reclaimed, 0);
        assert!(exhausted.exhausted);

        drop(pinned);
        cache.retire_inode(0x5001);
        cache.retire_inode(0x5002);
        cache.retire_inode(0x5004);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_subtree_reclaim_rotates_pinned_owner_pages_to_avoid_rescan() {
        // Exact regression for P2 review finding #1:
        // 64 pinned Inactive pages at tail followed by 8 clean Inactive pages in
        // one unprotected cgroup (72 resident -> default max_scan = 216).
        // Rotating skipped matching pinned pages to head lets `shrink_subtree`
        // reclaim all 8 clean pages (32 KiB) in ~72 scans instead of 8 * 65.
        let cache = GlobalPageCache::new_with_explicit_cap(128);
        let cg = 808u64;
        let mut next_pfn = 0x50_0000u64;
        let mut pinned = Vec::with_capacity(64);

        for i in 0..64u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x6001,
                i,
                cg,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned owner page");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        for i in 0..8u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x6002,
                i,
                cg,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert clean owner page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }

        assert_eq!(cache.shrink_subtree(&[cg], 8), 8);
        assert_eq!(cache.stats().nr_pages, 64);
        drop(pinned);
        cache.retire_inode(0x6001);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_persistent_active_sweep_bounds_unreclaimable_step_by_remaining() {
        // Exact regression for P2 review finding #2:
        // 450 pinned, unreferenced Active pages and 0 Inactive pages.
        // `shrink_nonblocking(32)` has budget 128 per call:
        // Call 1: 450 -> 322, Call 2: 322 -> 194, Call 3: 194 -> 66,
        // Call 4: 64 + 2 -> 0 (MUST immediately report exhaustion `(0, false)` on
        // the 4th call instead of overshooting 64 skips and returning `(0, true)`).
        let cache = GlobalPageCache::new_with_explicit_cap(512);
        let mut next_pfn = 0x60_0000u64;
        let mut pinned = Vec::with_capacity(450);

        for i in 0..450u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x7001,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned active");
            p.set_state(PageState::Uptodate);
            // Promote to Active (referenced = false after 2 hits on Inactive).
            assert!(cache.find_get_page(0x7001, i).is_some());
            assert!(cache.find_get_page(0x7001, i).is_some());
            pinned.push(p);
        }
        assert_eq!(cache.active_inactive_counts(), (450, 0));

        assert_eq!(cache.shrink_nonblocking(32), (0, true));
        assert_eq!(cache.shrink_nonblocking(32), (0, true));
        assert_eq!(cache.shrink_nonblocking(32), (0, true));
        assert_eq!(cache.shrink_nonblocking(32), (0, false));

        drop(pinned);
        cache.retire_inode(0x7001);

        // Also confirm referenced clean Active pages still receive their second
        // chance and get reclaimed when `sweep_remaining == 2`.
        let ref_cache = GlobalPageCache::new_with_explicit_cap(16);
        for i in 0..2u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &ref_cache,
                0x7002,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert referenced clean active");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(ref_cache.find_get_page(0x7002, i).is_some());
            assert!(ref_cache.find_get_page(0x7002, i).is_some());
            assert!(ref_cache.find_get_page(0x7002, i).is_some());
        }
        assert_eq!(ref_cache.active_inactive_counts(), (2, 0));
        assert_eq!(ref_cache.shrink_nonblocking(1), (1, false));
        ref_cache.retire_inode(0x7002);
    }

    #[test]
    fn page_cache_interleaved_default_scan_budget_covers_final_active_rescan() {
        // Exact regression for P2 review finding:
        // 256 slots filled with:
        // - 127 referenced Active pages under `memory.min`
        // - 128 once-hit (`referenced = true`) Inactive pages under `memory.min`
        // - 1 unprotected once-hit (`referenced = true`) Inactive page at head
        // Default interleaved scan budget (4 * resident) must cover the final
        // Active rescan so hard-cap admission reclaims the promoted unprotected page.
        fn mock_min_prot(cg_id: u64) -> MemcgProtection {
            if cg_id == 901 {
                MemcgProtection::Min
            } else {
                MemcgProtection::None
            }
        }
        fn noop_breach(_cg_id: u64) {}

        let cache = GlobalPageCache::new_with_explicit_cap(256);
        cache.register_memcg_protection_hooks(mock_min_prot, noop_breach);
        let mut next_pfn = 0x70_0000u64;

        // 127 referenced Active pages under memory.min.
        for i in 0..127u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x8001,
                i,
                901,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert protected active");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(cache.find_get_page(0x8001, i).is_some());
            assert!(cache.find_get_page(0x8001, i).is_some());
            assert!(cache.find_get_page(0x8001, i).is_some());
        }

        // 128 once-hit Inactive pages under memory.min.
        for i in 0..128u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x8002,
                i,
                901,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert protected inactive");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(cache.find_get_page(0x8002, i).is_some());
        }

        // 1 unprotected once-hit Inactive page at head.
        let free_pfn = next_pfn;
        next_pfn += 1;
        let free_page = find_or_create_page_in(
            &cache,
            0x8003,
            0,
            902,
            |_, _| true,
            noop_uncharge,
            || Some(free_pfn),
        )
        .expect("insert unprotected once-hit inactive");
        free_page.set_state(PageState::Uptodate);
        drop(free_page);
        assert!(cache.find_get_page(0x8003, 0).is_some());

        assert_eq!(cache.active_inactive_counts(), (127, 129));
        assert_eq!(cache.stats().nr_pages, 256);

        // Hard-cap admission MUST reclaim the promoted unprotected page (0x8003, 0).
        let admitted = find_or_create_page_in(
            &cache,
            0x8004,
            0,
            902,
            |_, _| true,
            noop_uncharge,
            || {
                let p = next_pfn;
                next_pfn += 1;
                Some(p)
            },
        )
        .expect("admission must reach promoted unprotected page within default interleaved budget");
        admitted.set_state(PageState::Uptodate);
        drop(admitted);
        assert!(cache.find_get_page(0x8003, 0).is_none());
        assert_eq!(cache.stats().nr_pages, 256);

        cache.retire_inode(0x8001);
        cache.retire_inode(0x8002);
        cache.retire_inode(0x8004);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_unevictable_quarantines_pinned_and_rescues_on_unpin() {
        let cache = GlobalPageCache::new_with_explicit_cap(512);
        let mut next_pfn = 0x80_0000u64;
        let mut pinned = Vec::with_capacity(160);

        // Insert 64 clean Active pages.
        for i in 0..64u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x9001,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert clean active");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(cache.find_get_page(0x9001, i).is_some());
            assert!(cache.find_get_page(0x9001, i).is_some());
        }
        // Insert 160 pinned Inactive pages (MAP_SHARED RamFS analog).
        for i in 0..160u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                (1u64 << 63) | 0x99,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert pinned inactive");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        assert_eq!(cache.active_inactive_counts(), (64, 160));
        assert_eq!(cache.unevictable_count(), 0);

        // Reclaim sweeps quarantine pinned Inactive pages onto Unevictable while
        // keeping `/proc/vmstat` active/inactive residency totals exact.
        for _ in 0..3 {
            let _ = cache.shrink_nonblocking_budgeted(1, 64, false);
        }
        assert_eq!(cache.unevictable_count(), 160);
        assert_eq!(cache.active_inactive_counts(), (64, 160));

        // Now kswapd ages 8 clean Active pages to Inactive and runs inactive-only
        // reclaim: because all 160 pinned pages are quarantined in Unevictable,
        // kswapd reclaims all 8 immediately in <= 8 scans (previously stalled on 160 pinned!).
        assert_eq!(cache.age_active(8, false), (8, 8));
        let kswapd_out = cache.shrink_nonblocking_budgeted(8, 16, false);
        assert_eq!(kswapd_out.reclaimed, 8);
        assert_eq!(kswapd_out.scanned, 8);

        // Evict remaining 56 clean Active pages.
        assert_eq!(cache.shrink(56), 56);
        assert_eq!(cache.stats().nr_pages, 160);
        assert_eq!(cache.unevictable_count(), 160);

        // Unpin all 160 quarantined pages (simulating munmap) and confirm both
        // blocking shrink and persistent nonblocking sweep rescue & reclaim all 160.
        drop(pinned);
        assert_eq!(cache.shrink_nonblocking(1), (1, false));
        assert_eq!(cache.shrink(159), 159);
        assert_eq!(cache.stats().nr_pages, 0);
        assert_eq!(cache.unevictable_count(), 0);
        assert_eq!(cache.active_inactive_counts(), (0, 0));
    }

    #[test]
    fn page_cache_batched_isolate_reclaim_handles_mixed_protected_and_clean_pages() {
        use core::sync::atomic::AtomicU64;

        static BATCH_LOW_BREACHES: AtomicU64 = AtomicU64::new(0);
        fn mock_prot(cg_id: u64) -> MemcgProtection {
            match cg_id {
                951 => MemcgProtection::Min,
                952 => MemcgProtection::Low,
                _ => MemcgProtection::None,
            }
        }
        fn mock_breach(cg_id: u64) {
            if cg_id == 952 {
                BATCH_LOW_BREACHES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            }
        }

        BATCH_LOW_BREACHES.store(0, Ordering::Relaxed);
        let cache = GlobalPageCache::new_with_explicit_cap(256);
        cache.register_memcg_protection_hooks(mock_prot, mock_breach);
        let mut next_pfn = 0x90_0000u64;

        // 10 memory.min + 10 memory.low + 40 unprotected clean pages on Inactive.
        for i in 0..10u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x9101,
                i,
                951,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert min");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        for i in 0..10u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x9102,
                i,
                952,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert low");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        for i in 0..40u64 {
            let pfn = next_pfn;
            next_pfn += 1;
            let p = find_or_create_page_in(
                &cache,
                0x9103,
                i,
                953,
                |_, _| true,
                noop_uncharge,
                || Some(pfn),
            )
            .expect("insert unprotected");
            p.set_state(PageState::Uptodate);
            drop(p);
        }

        // Batched shrink(45): pass 1 reclaims all 40 unprotected without breaching
        // memory.low; pass 2 breaches memory.low for the remaining 5 while sparing
        // all 10 memory.min pages.
        assert_eq!(cache.shrink(45), 45);
        assert_eq!(cache.stats().nr_pages, 15);
        assert_eq!(BATCH_LOW_BREACHES.load(Ordering::Relaxed), 5);
        for i in 0..10u64 {
            assert!(
                cache.find_get_page(0x9101, i).is_some(),
                "memory.min spared"
            );
        }

        cache.retire_inode(0x9101);
        cache.retire_inode(0x9102);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_find_get_page_inactive_first_hit_is_lock_free_and_promotes_on_second() {
        let cache = GlobalPageCache::new_with_explicit_cap(32);
        let p = find_or_create_page_in(
            &cache,
            0x9201,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xA0_0000),
        )
        .expect("insert inactive page");
        p.set_state(PageState::Uptodate);
        drop(p);
        assert_eq!(cache.active_inactive_counts(), (0, 1));

        // Hold `cache.lru.lock()` on the current thread while performing the 1st
        // cache hit: if `find_get_page` attempted to acquire `lru.lock()`, this
        // would self-deadlock immediately.
        {
            let _lru_guard = cache.lru.lock();
            let hit1 = cache
                .find_get_page(0x9201, 0)
                .expect("1st hit on Inactive must succeed lock-free");
            assert_eq!(
                hit1.lru_state.load(Ordering::Acquire),
                LRU_STATE_INACTIVE_REF
            );
            drop(hit1);
        }
        assert_eq!(cache.active_inactive_counts(), (0, 1));

        // 2nd hit observes `LRU_STATE_INACTIVE_REF` and promotes to Active.
        let hit2 = cache.find_get_page(0x9201, 0).expect("2nd hit promotes");
        assert_eq!(
            hit2.lru_state.load(Ordering::Acquire),
            LRU_STATE_ACTIVE_UNREF
        );
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Quarantine `hit2` (still pinned via `hit2` Arc) onto Unevictable and
        // verify subsequent hits on Unevictable are also completely lock-free.
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 1);
        {
            let _lru_guard = cache.lru.lock();
            let hit_unev = cache
                .find_get_page(0x9201, 0)
                .expect("hit on Unevictable must succeed lock-free");
            assert_eq!(
                hit_unev.lru_state.load(Ordering::Acquire),
                LRU_STATE_UNEVICTABLE
            );
            drop(hit_unev);
        }

        drop(hit2);
        cache.retire_inode(0x9201);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_proactive_trim_watermarks_gate_small_and_trigger_large_caches() {
        // Small caches (< 2048) never trigger proactive trim.
        let small = GlobalPageCache::new_with_explicit_cap(256);
        for i in 0..250u64 {
            let p = find_or_create_page_in(
                &small,
                0x9301,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xB0_0000 + i),
            )
            .expect("insert small");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert!(!small.needs_proactive_trim());
        assert_eq!(small.proactive_trim_target(), 0);
        small.retire_inode(0x9301);

        // Large cache (2048): high watermark = 1920 (93.75%), target = 1792 (87.5%).
        let large = GlobalPageCache::new_with_explicit_cap(2048);
        for i in 0..1919u64 {
            let p = find_or_create_page_in(
                &large,
                0x9302,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xC0_0000 + i),
            )
            .expect("insert large");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert!(!large.needs_proactive_trim());
        let p_tip = find_or_create_page_in(
            &large,
            0x9302,
            1919,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xC0_0000 + 1919),
        )
        .expect("cross high watermark");
        p_tip.set_state(PageState::Uptodate);
        drop(p_tip);

        assert!(large.needs_proactive_trim());
        assert_eq!(large.proactive_trim_target(), 128);
        assert_eq!(large.proactive_trim_remaining(), 128);
        // After reclaiming one 64-page batch, occupancy drops below the 93.75%
        // high watermark (1856 < 1920), but an active trim cycle still sees 64
        // pages remaining above the 87.5% low target (1792).
        assert_eq!(large.shrink(64), 64);
        assert!(!large.needs_proactive_trim());
        assert_eq!(large.proactive_trim_target(), 0);
        assert_eq!(large.proactive_trim_remaining(), 64);
        assert_eq!(large.shrink(64), 64);
        assert_eq!(large.proactive_trim_remaining(), 0);
        large.retire_inode(0x9302);
    }

    #[test]
    fn page_cache_admission_remains_bounded_when_competing_shrink_cannot_progress() {
        // The production wait is intentionally finite. Prove that a stalled
        // reclaimer cannot keep admission blocked indefinitely and that a
        // subsequent admission succeeds after the slots are actually freed.
        let cache = GlobalPageCache::new_with_explicit_cap(2);
        let first = (0x94A0u64, 0u64);
        let mut second_index = 1u64;
        while core::ptr::eq(
            cache.index.bucket_for(first),
            cache.index.bucket_for((first.0, second_index)),
        ) {
            second_index += 1;
        }
        for (i, key) in [first, (first.0, second_index)].into_iter().enumerate() {
            let page = find_or_create_page_in(
                &cache,
                key.0,
                key.1,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xD7_0000 + i as u64),
            )
            .expect("insert clean victim");
            page.set_state(PageState::Uptodate);
            drop(page);
        }
        let hold_bucket = cache.index.bucket_for(first).read();
        let (before_release, shrunk, admitted) = std::thread::scope(|s| {
            let h_shrink = s.spawn(|| cache.shrink(2));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while cache.isolated_in_flight.load(Ordering::Acquire) < 2 {
                if std::time::Instant::now() >= deadline {
                    drop(hold_bucket);
                    h_shrink.join().expect("shrink joined");
                    panic!("shrink never isolated both victims");
                }
                std::thread::yield_now();
            }
            let (done, observed) = std::sync::mpsc::channel();
            let cache_ref = &cache;
            let h_admission = s.spawn(move || {
                let result = find_or_create_page_in(
                    cache_ref,
                    0x94A1,
                    0,
                    0,
                    |_, _| true,
                    noop_uncharge,
                    || Some(0xD7_0002),
                );
                // A denied cgroup charge with no owner victims must also
                // respect the bounded wait and never poll the accounting
                // callback while the competing shrink cannot make progress.
                let calls = AtomicUsize::new(0);
                let denied = find_or_create_page_in(
                    cache_ref,
                    0x94A2,
                    0,
                    8197,
                    |_, _| {
                        // lint-fetch-add: allow (test counter)
                        calls.fetch_add(1, Ordering::Relaxed);
                        false
                    },
                    noop_uncharge,
                    || panic!("denied charge must not allocate a frame"),
                )
                .is_none();
                done.send((result.is_none(), denied, calls.load(Ordering::Acquire)))
                    .expect("admission observer dropped");
                result
            });
            // Deliberately keep the victim bucket locked until admission
            // reports its bounded refusal, or the test watchdog expires.
            let before_release = observed.recv_timeout(std::time::Duration::from_secs(10));
            drop(hold_bucket);
            (
                before_release,
                h_shrink.join().expect("shrink joined"),
                h_admission.join().expect("admission joined"),
            )
        });
        let (capacity_refused, charge_refused, charge_calls) = before_release
            .expect("admission and charge must return before a stalled shrink settles");
        assert!(capacity_refused && charge_refused);
        assert!(
            (1..=2).contains(&charge_calls),
            "charge callback must not be polled without isolation progress: got {charge_calls}"
        );
        assert!(admitted.is_none());
        assert_eq!(shrunk, 2);
        assert_eq!(cache.isolated_in_flight.load(Ordering::Acquire), 0);
        assert_eq!(cache.allocated_slots.load(Ordering::Acquire), 0);
        let recovered = find_or_create_page_in(
            &cache,
            0x94A1,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xD7_0003),
        )
        .expect("admission must succeed after shrink frees slots");
        recovered.set_state(PageState::Uptodate);
        drop(recovered);
        cache.retire_inode(0x94A1);
        assert_eq!(cache.allocated_slots.load(Ordering::Acquire), 0);
    }

    #[test]
    fn page_cache_batched_shrink_uncharges_immediately_to_enforce_memory_min_and_low() {
        use core::sync::atomic::AtomicU64;

        // Cgroup 4121 starts with 32 pages (32 * 4096) and `memory.min = 31 * 4096`:
        // only ONE page is above `memory.min`, so `shrink(32)` MUST evict exactly
        // 1 page and spare the remaining 31 instead of overshooting within one batch.
        static MIN_CG_BYTES: AtomicU64 = AtomicU64::new(0);
        // Cgroup 4122 starts with 32 pages and `memory.low = 31 * 4096`: speculative
        // hard-cap admission (`ignore_low_protection = false` on pass 1) MUST stop
        // after 1 eviction without breaching `memory.low`.
        static LOW_CG_BYTES: AtomicU64 = AtomicU64::new(0);
        static LOW_BREACHES: AtomicUsize = AtomicUsize::new(0);
        const MIN_LIMIT_BYTES: u64 = 31 * PAGE_CACHE_CGROUP_CHARGE_BYTES;
        const LOW_LIMIT_BYTES: u64 = 31 * PAGE_CACHE_CGROUP_CHARGE_BYTES;

        fn test_uncharge(cg: u64, bytes: u64) {
            if cg == 4121 {
                MIN_CG_BYTES.fetch_sub(bytes, Ordering::AcqRel);
            } else if cg == 4122 {
                LOW_CG_BYTES.fetch_sub(bytes, Ordering::AcqRel);
            }
        }

        fn check_prot(cg: u64) -> MemcgProtection {
            if cg == 4121 {
                if MIN_CG_BYTES.load(Ordering::Acquire) <= MIN_LIMIT_BYTES {
                    MemcgProtection::Min
                } else {
                    MemcgProtection::None
                }
            } else if cg == 4122 {
                if LOW_CG_BYTES.load(Ordering::Acquire) <= LOW_LIMIT_BYTES {
                    MemcgProtection::Low
                } else {
                    MemcgProtection::None
                }
            } else {
                MemcgProtection::None
            }
        }

        fn on_low_breach(cg: u64) {
            if cg == 4122 {
                LOW_BREACHES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            }
        }

        MIN_CG_BYTES.store(0, Ordering::Release);
        LOW_CG_BYTES.store(0, Ordering::Release);
        LOW_BREACHES.store(0, Ordering::Release);

        // Part 1: memory.min enforcement inside a single 32-page isolate batch.
        let cache_min = GlobalPageCache::new_with_explicit_cap(64);
        cache_min.register_memcg_protection_hooks(check_prot, on_low_breach);
        for i in 0..32u64 {
            let p = find_or_create_page_in(
                &cache_min,
                0x9401,
                i,
                4121,
                |cg, bytes| {
                    assert_eq!(cg, 4121);
                    MIN_CG_BYTES.fetch_add(bytes, Ordering::AcqRel);
                    true
                },
                test_uncharge,
                || Some(0xD0_0000 + i),
            )
            .expect("insert min-protected page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert_eq!(
            MIN_CG_BYTES.load(Ordering::Acquire),
            32 * PAGE_CACHE_CGROUP_CHARGE_BYTES
        );
        assert_eq!(cache_min.shrink(32), 1);
        assert_eq!(cache_min.stats().nr_pages, 31);
        assert_eq!(MIN_CG_BYTES.load(Ordering::Acquire), MIN_LIMIT_BYTES);
        cache_min.retire_inode(0x9401);
        assert_eq!(MIN_CG_BYTES.load(Ordering::Acquire), 0);

        // Part 2: memory.low enforcement during speculative hard-cap admission.
        let cache_low = GlobalPageCache::new_with_explicit_cap(32);
        cache_low.register_memcg_protection_hooks(check_prot, on_low_breach);
        for i in 0..32u64 {
            let p = find_or_create_page_in(
                &cache_low,
                0x9402,
                i,
                4122,
                |cg, bytes| {
                    assert_eq!(cg, 4122);
                    LOW_CG_BYTES.fetch_add(bytes, Ordering::AcqRel);
                    true
                },
                test_uncharge,
                || Some(0xD1_0000 + i),
            )
            .expect("insert low-protected page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        // Full 32-page cache with cgroup 4122 one page above `memory.low`:
        // admitting one new unprotected page triggers `reserve_admission` with
        // speculative batch size > 1; it MUST evict only the 1 unprotected page
        // above `memory.low` and MUST NOT breach `memory.low` for the remaining 31.
        let admitted = find_or_create_page_in(
            &cache_low,
            0x9403,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xD1_1000),
        )
        .expect("admit one page without breaching memory.low");
        admitted.set_state(PageState::Uptodate);
        drop(admitted);
        assert_eq!(LOW_BREACHES.load(Ordering::Relaxed), 0);
        assert_eq!(LOW_CG_BYTES.load(Ordering::Acquire), LOW_LIMIT_BYTES);
        cache_low.retire_inode(0x9402);
        cache_low.retire_inode(0x9403);
        assert_eq!(LOW_CG_BYTES.load(Ordering::Acquire), 0);

        // Concurrent full 2,048-slot cache with 2 clean Inactive victims and
        // 2,046 pinned pages:
        // 1) Speculative admission (`reclaim_batch = 2`) isolates only 1 victim
        //    before releasing its first slot, so a stall on victim 1's bucket
        //    write lock leaves victim 2 immediately available to CPU B.
        // 2) A non-admission batch isolator (`shrink(2)`) detaching both clean
        //    victims publishes `isolated_in_flight > 0` so CPU B's
        //    `reserve_admission` waits/retries until slots are released instead
        //    of failing spuriously with `None`.
        let cache_conc = GlobalPageCache::new_with_explicit_cap(2048);
        let v1_key = (0x9480u64, 0u64);
        let mut v2_idx = 1u64;
        while core::ptr::eq(
            cache_conc.index.bucket_for(v1_key),
            cache_conc.index.bucket_for((0x9480u64, v2_idx)),
        ) {
            v2_idx += 1;
        }
        let v2_key = (0x9480u64, v2_idx);
        for (idx, (inode, page_idx)) in [v1_key, v2_key].into_iter().enumerate() {
            let p = find_or_create_page_in(
                &cache_conc,
                inode,
                page_idx,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xD2_0000 + idx as u64),
            )
            .expect("insert clean victim");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        let mut conc_pinned = alloc::vec::Vec::with_capacity(2046);
        for i in 0..2046u64 {
            let p = find_or_create_page_in(
                &cache_conc,
                0x9481,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xD3_0000 + i),
            )
            .expect("insert pinned filler");
            p.set_state(PageState::Uptodate);
            conc_pinned.push(p);
        }

        // Case A: CPU A stalls on v1's bucket write lock during `reserve_admission`;
        // CPU B must still succeed immediately using v2 while v1's bucket is held.
        let v1_read = cache_conc.index.bucket_for(v1_key).read();
        let (admit_a, admit_b) = std::thread::scope(|s| {
            let h_a = s.spawn(|| {
                find_or_create_page_in(
                    &cache_conc,
                    0x9482,
                    0,
                    0,
                    |_, _| true,
                    noop_uncharge,
                    || Some(0xD4_0001),
                )
            });
            while cache_conc.isolated_in_flight.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            assert_eq!(cache_conc.isolated_in_flight.load(Ordering::Acquire), 1);
            let res_b = find_or_create_page_in(
                &cache_conc,
                0x9483,
                0,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xD4_0002),
            );
            drop(v1_read);
            let res_a = h_a.join().expect("thread A joined");
            (res_a, res_b)
        });
        let pa = admit_a.expect("CPU A must succeed after bucket unblocks");
        let pb = admit_b.expect("CPU B must succeed without waiting on CPU A");
        pa.set_state(PageState::Uptodate);
        pb.set_state(PageState::Uptodate);
        assert_eq!(cache_conc.isolated_in_flight.load(Ordering::Acquire), 0);

        // Case B: Drop pa & pb so they are the 2 clean Inactive victims in
        // distinct buckets, let `shrink(2)` isolate BOTH victims in flight, and
        // verify concurrent `reserve_admission` retries until slots are released.
        let k_a = (pa.inode_id, pa.index);
        let k_b = (pb.inode_id, pb.index);
        drop(pb);
        drop(pa);
        let first_key = if cache_conc.index.bucket_for(k_a).read().contains_key(&k_a) {
            k_a
        } else {
            k_b
        };
        let hold_bucket = cache_conc.index.bucket_for(first_key).read();
        let (shrunk, admit_c) = std::thread::scope(|s| {
            let h_shrink = s.spawn(|| cache_conc.shrink(2));
            while cache_conc.isolated_in_flight.load(Ordering::Acquire) < 2 {
                std::thread::yield_now();
            }
            let (observed, resume) = pause_next_isolation_wait(&cache_conc);
            let h_b = s.spawn(|| {
                find_or_create_page_in(
                    &cache_conc,
                    0x9484,
                    0,
                    0,
                    |_, _| true,
                    noop_uncharge,
                    || Some(0xD4_0003),
                )
            });
            let s_res = settle_observed_isolation_wait(observed, resume, || {
                drop(hold_bucket);
                h_shrink.join().expect("shrink thread joined")
            });
            let c_res = h_b.join().expect("admission thread joined");
            (s_res, c_res)
        });
        assert_eq!(shrunk, 2);
        let pc =
            admit_c.expect("concurrent admission must succeed after in-flight shrink finishes");
        pc.set_state(PageState::Uptodate);
        drop(pc);
        drop(conc_pinned);
        assert_eq!(cache_conc.isolated_in_flight.load(Ordering::Acquire), 0);
        cache_conc.retire_inode(0x9480);
        cache_conc.retire_inode(0x9481);
        cache_conc.retire_inode(0x9482);
        cache_conc.retire_inode(0x9483);
        cache_conc.retire_inode(0x9484);

        // Case C: Tenant B is at `memory.max` with 1 clean page behind Tenant A's
        // page. Background `shrink(2)` isolates BOTH pages and stalls on A's
        // bucket write lock. Both `find_or_create_page_in` and
        // `read_detached_page_in` must retry across the transient in-flight
        // isolation instead of returning spurious `None`.
        static CG_B_BYTES: AtomicU64 = AtomicU64::new(0);
        fn uncharge_cg_b(cg: u64, bytes: u64) {
            if cg == 8102 {
                CG_B_BYTES.fetch_sub(bytes, Ordering::AcqRel);
            }
        }
        let charge_cg_b = |cg: u64, bytes: u64| -> bool {
            if cg != 8102 {
                return true;
            }
            CG_B_BYTES
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    if cur.saturating_add(bytes) <= PAGE_CACHE_CGROUP_CHARGE_BYTES {
                        Some(cur + bytes)
                    } else {
                        None
                    }
                })
                .is_ok()
        };

        for is_detached in [false, true] {
            CG_B_BYTES.store(0, Ordering::Release);
            let cache_cg = GlobalPageCache::new_with_explicit_cap(32);
            let key_a = (0x9490u64, 0u64);
            let mut b_idx = 1u64;
            while core::ptr::eq(
                cache_cg.index.bucket_for(key_a),
                cache_cg.index.bucket_for((0x9491u64, b_idx)),
            ) {
                b_idx += 1;
            }
            let key_b = (0x9491u64, b_idx);
            let pa_cg = find_or_create_page_in(
                &cache_cg,
                key_a.0,
                key_a.1,
                8101,
                charge_cg_b,
                uncharge_cg_b,
                || Some(0xD5_0001),
            )
            .expect("insert A page");
            pa_cg.set_state(PageState::Uptodate);
            drop(pa_cg);
            let pb_cg = find_or_create_page_in(
                &cache_cg,
                key_b.0,
                key_b.1,
                8102,
                charge_cg_b,
                uncharge_cg_b,
                || Some(0xD5_0002),
            )
            .expect("insert B page at memory.max");
            pb_cg.set_state(PageState::Uptodate);
            drop(pb_cg);
            assert_eq!(
                CG_B_BYTES.load(Ordering::Acquire),
                PAGE_CACHE_CGROUP_CHARGE_BYTES
            );

            let hold_a = cache_cg.index.bucket_for(key_a).read();
            let (shrunk_cg, res_cg) = std::thread::scope(|s| {
                let h_shrink = s.spawn(|| cache_cg.shrink(2));
                while cache_cg.isolated_in_flight.load(Ordering::Acquire) < 2 {
                    std::thread::yield_now();
                }
                let (observed, resume) = pause_next_isolation_wait(&cache_cg);
                let h_b = s.spawn(|| {
                    if is_detached {
                        read_detached_page_in(
                            &cache_cg,
                            0x9492,
                            0,
                            8102,
                            charge_cg_b,
                            uncharge_cg_b,
                            || Some(0xD5_0003),
                            |_| Ok(()),
                        )
                    } else {
                        find_or_create_page_in(
                            &cache_cg,
                            0x9492,
                            0,
                            8102,
                            charge_cg_b,
                            uncharge_cg_b,
                            || Some(0xD5_0003),
                        )
                    }
                });
                let shrunk = settle_observed_isolation_wait(observed, resume, || {
                    drop(hold_a);
                    h_shrink.join().expect("shrink joined")
                });
                (shrunk, h_b.join().expect("tenant B joined"))
            });
            assert_eq!(shrunk_cg, 2);
            let new_b = res_cg.expect("tenant B must succeed after in-flight shrink uncharges B");
            new_b.set_state(PageState::Uptodate);
            drop(new_b);
            cache_cg.retire_inode(0x9490);
            cache_cg.retire_inode(0x9491);
            cache_cg.retire_inode(0x9492);
            assert_eq!(CG_B_BYTES.load(Ordering::Acquire), 0);
            assert_eq!(cache_cg.isolated_in_flight.load(Ordering::Acquire), 0);
        }

        // Charge-callback discipline:
        // 1) Uncontested `memory.max` denial with 0 owner pages invokes
        //    `try_charge_cgroup` strictly ONCE (never doubled).
        // 2) An unrelated stalled `shrink(2)` on Tenant A's pages while
        //    Tenant B is at `memory.max` with 0 reclaimable owner pages polls
        //    only atomic isolation state and invokes `try_charge_cgroup` at
        //    most TWICE (initial + single post-settle recheck), never 65x.
        let cache_cb = GlobalPageCache::new_with_explicit_cap(32);
        let uncontested_calls = AtomicUsize::new(0);
        assert!(find_or_create_page_in(
            &cache_cb,
            0x9495,
            0,
            8103,
            |_, _| {
                // lint-fetch-add: allow (test counter)
                uncontested_calls.fetch_add(1, Ordering::Relaxed);
                false
            },
            noop_uncharge,
            || Some(0xD5_1000),
        )
        .is_none());
        assert_eq!(uncontested_calls.load(Ordering::Acquire), 1);

        let ka1 = (0x9496u64, 0u64);
        let mut ka2_idx = 1u64;
        while core::ptr::eq(
            cache_cb.index.bucket_for(ka1),
            cache_cb.index.bucket_for((0x9496u64, ka2_idx)),
        ) {
            ka2_idx += 1;
        }
        let ka2 = (0x9496u64, ka2_idx);
        for (i, (ino, pidx)) in [ka1, ka2].into_iter().enumerate() {
            let p = find_or_create_page_in(
                &cache_cb,
                ino,
                pidx,
                8101,
                |_, _| true,
                noop_uncharge,
                || Some(0xD5_2000 + i as u64),
            )
            .expect("insert unrelated A page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        let hold_ka1 = cache_cb.index.bucket_for(ka1).read();
        let cb_calls = AtomicUsize::new(0);
        let (shrunk_a, denied_b) = std::thread::scope(|s| {
            let h_s = s.spawn(|| cache_cb.shrink(2));
            while cache_cb.isolated_in_flight.load(Ordering::Acquire) < 2 {
                std::thread::yield_now();
            }
            let (observed, resume) = pause_next_isolation_wait(&cache_cb);
            let h_b = s.spawn(|| {
                find_or_create_page_in(
                    &cache_cb,
                    0x9497,
                    0,
                    8103,
                    |_, _| {
                        // lint-fetch-add: allow (test counter)
                        cb_calls.fetch_add(1, Ordering::Relaxed);
                        false
                    },
                    noop_uncharge,
                    || Some(0xD5_3000),
                )
            });
            let shrunk = settle_observed_isolation_wait(observed, resume, || {
                drop(hold_ka1);
                h_s.join().expect("shrink A joined")
            });
            (shrunk, h_b.join().expect("B joined"))
        });
        assert_eq!(shrunk_a, 2);
        assert!(denied_b.is_none());
        let calls = cb_calls.load(Ordering::Acquire);
        assert!(
            calls <= 2,
            "charge callback must not be polled during in-flight wait: got {calls} calls"
        );
        cache_cb.retire_inode(0x9496);

        // Case D: Full 2,048-slot cache where every page is clean and
        // `memory.min`-protected, with NO competing reclaimer: admission's own
        // isolation epoch bumps MUST NOT trigger the 64-round in-flight retry
        // loop (exactly 1 full pass of 2,048 protection checks, not 65x).
        static FULL_MIN_PROBES: AtomicU64 = AtomicU64::new(0);
        fn check_full_min(cg: u64) -> MemcgProtection {
            if cg == 8199 {
                // lint-fetch-add: allow (test counter)
                FULL_MIN_PROBES.fetch_add(1, Ordering::Relaxed);
                MemcgProtection::Min
            } else {
                MemcgProtection::None
            }
        }
        fn noop_low_cb(_cg: u64) {}

        FULL_MIN_PROBES.store(0, Ordering::Release);
        let cache_full_min = GlobalPageCache::new_with_explicit_cap(2048);
        cache_full_min.register_memcg_protection_hooks(check_full_min, noop_low_cb);
        for i in 0..2048u64 {
            let p = find_or_create_page_in(
                &cache_full_min,
                0x9498,
                i,
                8199,
                |_, _| true,
                noop_uncharge,
                || Some(0xD6_0000 + i),
            )
            .expect("insert full memory.min page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        let denied = find_or_create_page_in(
            &cache_full_min,
            0x9499,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xD7_0000),
        );
        assert!(denied.is_none());
        assert_eq!(FULL_MIN_PROBES.load(Ordering::Acquire), 2048);

        // Two concurrent denied admissions on the same full 2,048-slot
        // `memory.min`-protected cache must bound rescans to at most 1
        // verification pass each (<= 4 * 2,048 total checks, never 65x/CPU).
        FULL_MIN_PROBES.store(0, Ordering::Release);
        let ready = AtomicUsize::new(0);
        let (d1, d2) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                // lint-fetch-add: allow (test barrier)
                ready.fetch_add(1, Ordering::AcqRel);
                while ready.load(Ordering::Acquire) < 2 {
                    std::thread::yield_now();
                }
                find_or_create_page_in(
                    &cache_full_min,
                    0x9499,
                    1,
                    0,
                    |_, _| true,
                    noop_uncharge,
                    || Some(0xD7_0001),
                )
            });
            let h2 = s.spawn(|| {
                // lint-fetch-add: allow (test barrier)
                ready.fetch_add(1, Ordering::AcqRel);
                while ready.load(Ordering::Acquire) < 2 {
                    std::thread::yield_now();
                }
                find_or_create_page_in(
                    &cache_full_min,
                    0x9499,
                    2,
                    0,
                    |_, _| true,
                    noop_uncharge,
                    || Some(0xD7_0002),
                )
            });
            (h1.join().expect("t1 joined"), h2.join().expect("t2 joined"))
        });
        assert!(d1.is_none());
        assert!(d2.is_none());
        let conc_probes = FULL_MIN_PROBES.load(Ordering::Acquire);
        assert!(
            conc_probes <= 4 * 2048,
            "two concurrent denied admissions ran too many protection checks: {conc_probes}"
        );
        cache_full_min.retire_inode(0x9498);
    }

    #[test]
    fn page_cache_unevictable_rescue_reaches_clean_page_past_dirty_inactive_and_dirty_quarantine() {
        // 110-slot full cache: 100 dirty Inactive pages + 10 quarantined
        // Unevictable pages (9 dirty followed by 1 clean in tail-to-head probe
        // order). Once all 10 quarantined pages are unpinned, hard-cap admission
        // MUST reach and evict the clean 10th page without exhausting its 440-scan
        // budget by re-scanning the 100 dirty Inactive pages on each dirty rescue.
        let cache = GlobalPageCache::new_with_explicit_cap(110);
        let mut pinned = alloc::vec::Vec::with_capacity(10);

        // Insert 10 pages first and pin them, then quarantine all 10 onto Unevictable.
        // Push order: 0..9 dirty first (so they sit at unevictable_tail in probe
        // order after quarantine), then index 9 clean (at unevictable_head).
        for i in 0..10u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9501,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xE0_0000 + i),
            )
            .expect("insert quarantined page");
            p.set_state(PageState::Uptodate);
            if i < 9 {
                cache.mark_dirty(&p);
            }
            pinned.push(p);
        }
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 10);

        // Fill the remaining 100 slots with dirty Inactive pages.
        for i in 0..100u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9502,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xE1_0000 + i),
            )
            .expect("insert dirty inactive page");
            p.set_state(PageState::Uptodate);
            cache.mark_dirty(&p);
            drop(p);
        }
        assert_eq!(cache.stats().nr_pages, 110);

        // Unpin all 10 quarantined pages (9 dirty + 1 clean still in Unevictable).
        pinned.clear();
        assert_eq!(cache.unevictable_count(), 10);

        // Hard-cap admission (4 * 110 = 440 scan budget) must find and evict
        // the single clean rescued page `(0x9501, 9)` without failing.
        let new_page = find_or_create_page_in(
            &cache,
            0x9503,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xE2_0000),
        )
        .expect(
            "admission must reach clean quarantined page past dirty Inactive & dirty quarantine",
        );
        new_page.set_state(PageState::Uptodate);
        drop(new_page);
        assert!(cache.find_get_page(0x9501, 9).is_none());
        assert_eq!(cache.stats().nr_pages, 110);

        cache.retire_inode(0x9501);
        cache.retire_inode(0x9502);
        cache.retire_inode(0x9503);
        assert_eq!(cache.stats().nr_pages, 0);

        // Subtree reclaim after quarantine eviction: 10 clean pages quarantined
        // while pinned under cgroup 9504, then 100 dirty Inactive pages added
        // under cgroup 9504 and pins released. `shrink_subtree(&[9504], 10)`
        // must reclaim all 10 clean quarantined pages without restarting the
        // 100-page dirty Inactive scan after every victim.
        let cache_sub = GlobalPageCache::new_with_explicit_cap(128);
        let mut sub_pinned = alloc::vec::Vec::with_capacity(10);
        for i in 0..10u64 {
            let p = find_or_create_page_in(
                &cache_sub,
                0x9504,
                i,
                9504,
                |_, _| true,
                noop_uncharge,
                || Some(0xE3_0000 + i),
            )
            .expect("insert subtree quarantined page");
            p.set_state(PageState::Uptodate);
            sub_pinned.push(p);
        }
        assert_eq!(cache_sub.shrink(1), 0);
        assert_eq!(cache_sub.unevictable_count(), 10);
        for i in 0..100u64 {
            let p = find_or_create_page_in(
                &cache_sub,
                0x9505,
                i,
                9504,
                |_, _| true,
                noop_uncharge,
                || Some(0xE4_0000 + i),
            )
            .expect("insert subtree dirty page");
            p.set_state(PageState::Uptodate);
            cache_sub.mark_dirty(&p);
            drop(p);
        }
        drop(sub_pinned);
        assert_eq!(cache_sub.shrink_subtree(&[9504], 10), 10);
        assert_eq!(cache_sub.unevictable_count(), 0);
        cache_sub.retire_inode(0x9504);
        cache_sub.retire_inode(0x9505);

        // Global batched reclaim preserving quarantine progress across sparse
        // unpinned victims: quarantine 90 pinned clean pages, add 1,024 dirty
        // Inactive pages, then unpin every 9th quarantined page from the tail.
        // `shrink(10)` must reclaim all 10 clean victims without rescanning
        // the 1,024 dirty Inactive pages between batches.
        let cache_batch_q = GlobalPageCache::new_with_explicit_cap(2048);
        let mut q_pins = alloc::vec::Vec::with_capacity(90);
        for i in 0..90u64 {
            let p = find_or_create_page_in(
                &cache_batch_q,
                0x9506,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xE5_0000 + i),
            )
            .expect("insert quarantined page");
            p.set_state(PageState::Uptodate);
            q_pins.push(Some(p));
        }
        assert_eq!(cache_batch_q.shrink(1), 0);
        assert_eq!(cache_batch_q.unevictable_count(), 90);
        for i in 0..1024u64 {
            let p = find_or_create_page_in(
                &cache_batch_q,
                0x9507,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xE6_0000 + i),
            )
            .expect("insert dirty inactive page");
            p.set_state(PageState::Uptodate);
            cache_batch_q.mark_dirty(&p);
            drop(p);
        }
        for i in (0..90).step_by(9) {
            q_pins[i].take();
        }
        assert_eq!(cache_batch_q.shrink(10), 10);
        drop(q_pins);
        cache_batch_q.retire_inode(0x9506);
        cache_batch_q.retire_inode(0x9507);
    }

    #[test]
    fn page_cache_budgeted_reclaim_probes_quarantine_past_memory_min_protected_inactive() {
        // 64 memory.min-protected Inactive pages + 5 still-pinned Unevictable
        // pages ahead of 1 newly unpinned clean Unevictable page. Budgeted
        // kswapd calls (`max_scan_budget = Some(64)`, `nonblocking = true`)
        // MUST reserve a small probe slice so repeated budgeted calls walk
        // Unevictable and evict the clean unpinned page while strictly honoring
        // `out.scanned <= 64` and sparing every memory.min page.
        fn check_min(cg: u64) -> MemcgProtection {
            if cg == 4129 {
                MemcgProtection::Min
            } else {
                MemcgProtection::None
            }
        }
        fn noop_low_breach(_: u64) {}

        let cache = GlobalPageCache::new_with_explicit_cap(128);
        cache.register_memcg_protection_hooks(check_min, noop_low_breach);

        // Quarantine 6 pinned pages onto Unevictable (0..5 stay pinned, 5 will be unpinned).
        let mut pinned = alloc::vec::Vec::with_capacity(6);
        for i in 0..6u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9601,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0xF0_0000 + i),
            )
            .expect("insert quarantine page");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 6);

        // Insert 64 memory.min-protected Inactive pages.
        for i in 0..64u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9602,
                i,
                4129,
                |_, _| true,
                noop_uncharge,
                || Some(0xF1_0000 + i),
            )
            .expect("insert protected page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }

        // Release the pin on the 6th quarantined page (buried behind 5 still-pinned entries).
        let _ = pinned.pop();
        assert_eq!(cache.unevictable_count(), 6);

        // Budgeted 64-scan kswapd calls walk the 6-entry Unevictable ring at
        // 4 entries per call and must evict the newly unpinned clean page by call 2.
        let mut total_reclaimed = 0usize;
        for _ in 0..3 {
            let out = cache.shrink_nonblocking_budgeted_with_low(1, 64, false, false);
            assert!(
                out.scanned <= 64,
                "budgeted reclaim must never exceed max_scan_budget (got {})",
                out.scanned
            );
            total_reclaimed += out.reclaimed;
            if total_reclaimed > 0 {
                break;
            }
        }
        assert_eq!(total_reclaimed, 1);
        assert!(cache.find_get_page(0x9601, 5).is_none());
        for i in 0..64u64 {
            assert!(
                cache.find_get_page(0x9602, i).is_some(),
                "memory.min page {i} must remain protected"
            );
        }

        drop(pinned);
        cache.retire_inode(0x9601);
        cache.retire_inode(0x9602);
        assert_eq!(cache.stats().nr_pages, 0);

        // Part 2: An unfinished buddy allocator `shrink_nonblocking(32)` sweep
        // across 256 memory.min-protected Inactive pages leaves `sweep_phase`
        // non-idle (`SweepPhase::Inactive`). Subsequent 64-scan kswapd pressure
        // rounds MUST still run the reserved quarantine probe and evict a newly
        // unpinned clean page in Unevictable.
        let cache2 = GlobalPageCache::new_with_explicit_cap(300);
        cache2.register_memcg_protection_hooks(check_min, noop_low_breach);

        let p_quar = find_or_create_page_in(
            &cache2,
            0x9603,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0xF2_0000),
        )
        .expect("insert quarantined page");
        p_quar.set_state(PageState::Uptodate);
        assert_eq!(cache2.shrink(1), 0);
        assert_eq!(cache2.unevictable_count(), 1);

        for i in 0..256u64 {
            let p = find_or_create_page_in(
                &cache2,
                0x9604,
                i,
                4129,
                |_, _| true,
                noop_uncharge,
                || Some(0xF3_0000 + i),
            )
            .expect("insert protected page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }

        // Unpin the quarantined page, then run a partial persistent allocator
        // sweep (128 of 256 protected Inactive pages) leaving sweep_phase non-idle.
        drop(p_quar);
        assert_eq!(cache2.shrink_nonblocking(32), (0, true));
        assert!(cache2.lru.lock().sweep_phase == SweepPhase::Inactive);

        // Next 64-scan kswapd round must still probe Unevictable and evict the
        // clean unpinned page while sparing all 256 memory.min pages.
        let kswapd_out = cache2.shrink_nonblocking_budgeted_with_low(1, 64, false, false);
        assert_eq!(kswapd_out.reclaimed, 1);
        assert!(kswapd_out.scanned <= 64);
        assert!(cache2.find_get_page(0x9603, 0).is_none());
        assert_eq!(cache2.stats().nr_pages, 256);

        cache2.retire_inode(0x9603);
        cache2.retire_inode(0x9604);
        assert_eq!(cache2.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_global_admission_periodically_rescues_unpinned_quarantine_to_prevent_thrashing() {
        // 256-slot cache: quarantine 255 pinned clean pages onto Unevictable,
        // drop all pins, then alternate between two ordinary clean pages A and B.
        // Post-eviction quarantine probing must return unpinned pages to normal
        // circulation so A and B both stay resident instead of thrashing on the
        // sole non-quarantined slot.
        let cache = GlobalPageCache::new_with_explicit_cap(256);
        let mut pinned = alloc::vec::Vec::with_capacity(255);
        for i in 0..255u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9701,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x100_0000 + i),
            )
            .expect("insert pinned page");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 255);

        // Drop all pins while the 255 pages remain quarantined in Unevictable.
        pinned.clear();
        assert_eq!(cache.unevictable_count(), 255);

        // Insert page A into the sole remaining free slot (256/256).
        let pa = find_or_create_page_in(
            &cache,
            0x9702,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0x101_0000),
        )
        .expect("insert page A");
        pa.set_state(PageState::Uptodate);
        drop(pa);

        // Miss on page B evicts A and probes Unevictable, rescuing cold unpinned
        // pages into Inactive tail.
        let pb = find_or_create_page_in(
            &cache,
            0x9702,
            1,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0x101_0001),
        )
        .expect("insert page B");
        pb.set_state(PageState::Uptodate);
        drop(pb);
        assert!(cache.unevictable_count() < 255);

        // Reload page A: must evict a rescued cold page rather than page B, so
        // both A and B are now resident simultaneously and subsequent accesses hit.
        let pa2 = find_or_create_page_in(
            &cache,
            0x9702,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0x101_0002),
        )
        .expect("reload page A");
        pa2.set_state(PageState::Uptodate);
        drop(pa2);

        for _ in 0..16 {
            assert!(cache.find_get_page(0x9702, 0).is_some(), "page A must hit");
            assert!(cache.find_get_page(0x9702, 1).is_some(), "page B must hit");
        }

        cache.retire_inode(0x9701);
        cache.retire_inode(0x9702);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_owner_reclaim_does_not_demote_other_tenants_quarantined_pages() {
        // Tenant B (cg=7002) has a page promoted to Active, pinned, quarantined
        // onto Unevictable (with `unevictable_from_active == true`), and then
        // unpinned. An unsuccessful `shrink_owner(7001, 1)` by unrelated Tenant A
        // must rotate Tenant B's page within Unevictable without moving it to
        // Inactive or stripping its Active residency classification.
        let cache = GlobalPageCache::new_with_explicit_cap(32);
        let pb = find_or_create_page_in(
            &cache,
            0x9801,
            0,
            7002,
            |_, _| true,
            noop_uncharge,
            || Some(0x102_0000),
        )
        .expect("insert tenant B page");
        pb.set_state(PageState::Uptodate);
        // Two hits promote Tenant B's page to Active.
        drop(cache.find_get_page(0x9801, 0).expect("hit 1"));
        drop(cache.find_get_page(0x9801, 0).expect("hit 2"));
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Quarantine Tenant B's Active page onto Unevictable while pinned by `pb`.
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 1);
        assert_eq!(cache.active_inactive_counts(), (1, 0));

        // Release Tenant B's pin.
        drop(pb);
        assert_eq!(cache.unevictable_count(), 1);

        // Tenant A (cg=7001) runs an unsuccessful cgroup reclaim.
        assert_eq!(cache.shrink_owner(7001, 1), 0);

        // Tenant B's page must remain in Unevictable with Active classification intact.
        assert_eq!(cache.unevictable_count(), 1);
        assert_eq!(cache.active_inactive_counts(), (1, 0));
        assert_eq!(cache.lru.lock().inactive_count, 0);

        cache.retire_inode(0x9801);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_proactive_trim_probe_rescues_unpinned_quarantine_within_budget() {
        // 2048-slot cache: quarantine 1792 pinned clean pages, drop their pins,
        // then load 128 working-set pages (reaching the 1920 high watermark).
        // Proactive trim rounds probe up to 16 Unevictable entries per 64-page
        // batch, charging the probe to the 256-scan budget so unpinned cold
        // pages re-enter Inactive tail and get evicted ahead of the working set.
        let cache = GlobalPageCache::new_with_explicit_cap(2048);
        let mut pinned = alloc::vec::Vec::with_capacity(1792);
        for i in 0..1792u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9901,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x110_0000 + i),
            )
            .expect("insert cold pinned page");
            p.set_state(PageState::Uptodate);
            pinned.push(p);
        }
        assert_eq!(cache.shrink(1), 0);
        assert_eq!(cache.unevictable_count(), 1792);
        pinned.clear();

        // Load 128 ordinary working-set pages -> hits 1920 high watermark.
        for i in 0..128u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9902,
                i,
                0,
                |_, _| true,
                noop_uncharge,
                || Some(0x111_0000 + i),
            )
            .expect("insert working-set page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert!(cache.needs_proactive_trim());

        // Simulate two 64-page proactive trim rounds (1920 -> 1792).
        for _ in 0..2 {
            let total_budget = 256usize;
            let (probe_scanned, rescued) = cache.probe_unevictable_budgeted(16, true);
            assert_eq!(probe_scanned, 16);
            assert_eq!(rescued, 16);
            let out = cache.shrink_nonblocking_budgeted_with_low(
                64,
                total_budget.saturating_sub(probe_scanned),
                true,
                false,
            );
            assert_eq!(out.reclaimed, 64);
            assert!(probe_scanned + out.scanned <= total_budget);
        }
        assert_eq!(cache.proactive_trim_remaining(), 0);
        assert_eq!(cache.unevictable_count(), 1792 - 32);

        // At least 32 working-set pages were spared because 32 cold unpinned
        // quarantine pages were evicted instead.
        let mut ws_survivors = 0usize;
        for i in 0..128u64 {
            if cache.find_get_page(0x9902, i).is_some() {
                ws_survivors += 1;
            }
        }
        assert_eq!(ws_survivors, 32);

        cache.retire_inode(0x9901);
        cache.retire_inode(0x9902);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_batched_eviction_publishes_workingset_shadow_before_bucket_release_and_retire() {
        // Batched eviction (`shrink(16)`) publishes workingset shadows while
        // still holding each key's index bucket write lock, so immediate
        // refaults activate onto Active and `retire_inode` cleanly erases them.
        let cache = GlobalPageCache::new_with_explicit_cap(32);
        for i in 0..16u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9A01,
                i,
                55,
                |_, _| true,
                noop_uncharge,
                || Some(0x120_0000 + i),
            )
            .expect("insert page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert_eq!(cache.shrink(16), 16);
        assert_eq!(cache.stats().nr_pages, 0);

        // Refaulting key (0x9A01, 15) immediately sees the published shadow
        // and lands on Active (keep 16 resident pages first so ws_limit >= 16).
        for i in 0..16u64 {
            let p = find_or_create_page_in(
                &cache,
                0x9A02,
                i,
                55,
                |_, _| true,
                noop_uncharge,
                || Some(0x121_0000 + i),
            )
            .expect("insert filler page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        let refault = find_or_create_page_in(
            &cache,
            0x9A01,
            15,
            55,
            |_, _| true,
            noop_uncharge,
            || Some(0x122_0000),
        )
        .expect("refault evicted page");
        refault.set_state(PageState::Uptodate);
        drop(refault);
        assert_eq!(cache.active_inactive_counts().0, 1);

        // Retiring inode 0x9A01 erases remaining shadows (e.g. page 14) so a
        // subsequent fresh insertion on (0x9A01, 14) lands on Inactive.
        cache.retire_inode(0x9A01);
        assert_eq!(cache.active_inactive_counts().0, 0);
        let fresh = find_or_create_page_in(
            &cache,
            0x9A01,
            14,
            55,
            |_, _| true,
            noop_uncharge,
            || Some(0x122_0001),
        )
        .expect("fresh insert after retire");
        fresh.set_state(PageState::Uptodate);
        drop(fresh);
        assert_eq!(cache.active_inactive_counts().0, 0);

        cache.retire_inode(0x9A01);
        cache.retire_inode(0x9A02);
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_nonblocking_reclaim_and_aging_report_contention_when_workingset_busy() {
        let cache = GlobalPageCache::new_with_explicit_cap(32);
        let p = find_or_create_page_in(
            &cache,
            0x9B01,
            0,
            0,
            |_, _| true,
            noop_uncharge,
            || Some(0x130_0000),
        )
        .expect("insert page");
        p.set_state(PageState::Uptodate);
        drop(p);

        // Hold `cache.workingset` on the current thread (simulating a racing
        // `retire_inode` scanning the shadow table): every nonblocking aging
        // and reclaim path MUST return contention immediately instead of
        // spinning while holding `lru` / `bucket` locks.
        {
            let _ws_guard = cache.workingset.lock();
            assert_eq!(cache.age_active(4, true), (0, 0));

            let out = cache.shrink_nonblocking_budgeted_with_low(1, 16, false, false);
            assert!(out.contended);
            assert_eq!(out.reclaimed, 0);
            assert_eq!(cache.stats().nr_pages, 1);

            assert_eq!(cache.shrink_nonblocking(1), (0, true));
            assert_eq!(cache.stats().nr_pages, 1);

            assert_eq!(cache.shrink_nonblocking_for_oom(1), (0, true));
            assert_eq!(cache.stats().nr_pages, 1);
        }

        // Once `workingset` is free, nonblocking reclaim immediately evicts it.
        assert_eq!(cache.shrink_nonblocking(1), (1, false));
        assert_eq!(cache.stats().nr_pages, 0);
    }

    #[test]
    fn page_cache_owner_miss_with_zero_cached_pages_is_o1_and_bounded_with_persistent_cursor() {
        const OWNER_A: u64 = 1;
        const OWNER_B: u64 = 2;
        const OWNER_OVERFLOW: u64 = 128;
        const OWNER_A_PAGES: u64 = 50_000;

        // 1) Insert 50,000 resident pages for owner A and 0 for owner B (inline)
        //    and owner 128 (overflow). Make B's cgroup charge fail and verify
        //    reclaim scans O(1) (0 LRU nodes) instead of walking all 50,000 pages.
        let cache = GlobalPageCache::new_with_explicit_cap(OWNER_A_PAGES + 1024);
        for idx in 0..OWNER_A_PAGES {
            let p = find_or_create_page_in(
                &cache,
                0xA100,
                idx,
                OWNER_A,
                |_, _| true,
                noop_uncharge,
                || Some(0x200_0000 + idx),
            )
            .expect("insert owner A page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert_eq!(
            cache.owner_resident_pages(OWNER_A),
            Some(OWNER_A_PAGES as usize)
        );
        assert_eq!(cache.owner_resident_pages(OWNER_B), Some(0));
        assert_eq!(cache.owner_resident_pages(OWNER_OVERFLOW), Some(0));

        let out_b = cache.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(out_b.reclaimed, 0);
        assert_eq!(
            out_b.scanned, 0,
            "owner with zero cached pages must short-circuit in O(1) without scanning foreign LRU"
        );
        let out_overflow = cache.shrink_owner_with_outcome(OWNER_OVERFLOW, 1);
        assert_eq!(out_overflow.reclaimed, 0);
        assert_eq!(out_overflow.scanned, 0);

        // Failed memory.max charge for owner B returns Denied in O(1) and leaves
        // all 50,000 of owner A's pages untouched.
        let denied = find_or_create_page_in(
            &cache,
            0xA200,
            0,
            OWNER_B,
            |_, _| false,
            noop_uncharge,
            || Some(0x300_0000),
        );
        assert!(denied.is_none());
        assert_eq!(
            cache.owner_resident_pages(OWNER_A),
            Some(OWNER_A_PAGES as usize)
        );
        assert_eq!(cache.stats().nr_pages, OWNER_A_PAGES);

        // 2) When owner B owns pages buried behind > 2 * OWNER_SHRINK_SCAN_BUDGET
        //    of owner A's pages from the Inactive tail, each shrink_owner call
        //    is bounded to OWNER_SHRINK_SCAN_BUDGET and advances B's persistent
        //    cursor until B's page is reclaimed (never restarting from tail).
        let foreign_prefix = (OWNER_SHRINK_SCAN_BUDGET as u64) * 2 + 50;
        let cache2 = GlobalPageCache::new_with_explicit_cap(foreign_prefix + 256);
        for idx in 0..foreign_prefix {
            let p = find_or_create_page_in(
                &cache2,
                0xB100,
                idx,
                OWNER_A,
                |_, _| true,
                noop_uncharge,
                || Some(0x400_0000 + idx),
            )
            .expect("insert foreign prefix page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        // Push 2 pages for owner B at MRU head (furthest from Inactive tail).
        for idx in 0..2u64 {
            let p = find_or_create_page_in(
                &cache2,
                0xB200,
                idx,
                OWNER_B,
                |_, _| true,
                noop_uncharge,
                || Some(0x500_0000 + idx),
            )
            .expect("insert owner B page");
            p.set_state(PageState::Uptodate);
            drop(p);
        }
        assert_eq!(cache2.owner_resident_pages(OWNER_B), Some(2));

        let pass1 = cache2.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(pass1.reclaimed, 0);
        assert!(
            pass1.scanned <= OWNER_SHRINK_SCAN_BUDGET,
            "pass 1 must honor OWNER_SHRINK_SCAN_BUDGET (scanned={})",
            pass1.scanned
        );

        let pass2 = cache2.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(pass2.reclaimed, 0);
        assert!(pass2.scanned <= OWNER_SHRINK_SCAN_BUDGET);

        let pass3 = cache2.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(
            pass3.reclaimed, 1,
            "pass 3 must resume from persistent cursor and reclaim owner B's buried page"
        );
        assert!(
            pass3.scanned <= 128,
            "resuming from cursor should reach owner B's buried page in ~50 steps (scanned={})",
            pass3.scanned
        );
        assert_eq!(cache2.owner_resident_pages(OWNER_B), Some(1));

        // 3) Reparenting transfers per-owner resident counts cleanly (including to overflow IDs).
        let reparented = cache2.reparent_cgroup(OWNER_B, OWNER_OVERFLOW, |_, _, _| {});
        assert_eq!(reparented, PAGE_CACHE_CGROUP_CHARGE_BYTES);
        assert_eq!(cache2.owner_resident_pages(OWNER_B), Some(0));
        assert_eq!(cache2.owner_resident_pages(OWNER_OVERFLOW), Some(1));
        assert_eq!(cache2.shrink_owner_with_outcome(OWNER_B, 1).scanned, 0);
        // Overflow owner's reparented page sits behind the same 2,098 foreign
        // pages, so it likewise advances across <= 3 bounded passes via its
        // persistent overflow cursor.
        let mut overflow_reclaimed = 0usize;
        for _ in 0..3 {
            let out = cache2.shrink_owner_with_outcome(OWNER_OVERFLOW, 1);
            assert!(out.scanned <= OWNER_SHRINK_SCAN_BUDGET);
            overflow_reclaimed += out.reclaimed;
            if overflow_reclaimed == 1 {
                break;
            }
        }
        assert_eq!(overflow_reclaimed, 1);
        assert_eq!(cache2.owner_resident_pages(OWNER_OVERFLOW), Some(0));

        // 4) Persistent owner scan must reach Active even when the owner has
        //    > OWNER_SHRINK_SCAN_BUDGET pinned Inactive pages rotating at head.
        let pinned_count = (OWNER_SHRINK_SCAN_BUDGET as u64) + 1;
        let cache3 = GlobalPageCache::new_with_explicit_cap(pinned_count + 64);
        let active_page = find_or_create_page_in(
            &cache3,
            0xC100,
            0,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x600_0000),
        )
        .expect("insert active page");
        active_page.set_state(PageState::Uptodate);
        drop(active_page);
        // Move active_page into Active explicitly so it sits on Active.
        {
            let mut lru = cache3.lru.lock();
            if let Some((idx, page, _)) = lru
                .detach_owner_reclaim_candidate(false, &[OWNER_B], 4, &mut None)
                .0
            {
                lru.restore_detached_to(idx, page, true);
            }
            cache3.sync_lru_counts(&lru);
        }
        assert_eq!(cache3.lru.lock().active_count, 1);

        let mut pinned_guards = Vec::new();
        for idx in 0..pinned_count {
            let p = find_or_create_page_in(
                &cache3,
                0xC200,
                idx,
                OWNER_B,
                |_, _| true,
                noop_uncharge,
                || Some(0x700_0000 + idx),
            )
            .expect("insert pinned inactive page");
            p.set_state(PageState::Uptodate);
            pinned_guards.push(p);
        }
        let s1 = cache3.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(s1.reclaimed, 0);
        assert!(s1.scanned <= OWNER_SHRINK_SCAN_BUDGET);
        let s2 = cache3.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(
            s2.reclaimed, 1,
            "second bounded pass must finish Inactive and reclaim the clean Active page"
        );
        drop(pinned_guards);

        // 5) Evicting an inline owner's sole Inactive page while another owner
        //    holds Active pages must NOT leave `in_active_phase = true` when
        //    a replacement Inactive page is later inserted.
        let cache4 = GlobalPageCache::new_with_explicit_cap(64);
        let foreign_act = find_or_create_page_in(
            &cache4,
            0xD100,
            0,
            OWNER_A,
            |_, _| true,
            noop_uncharge,
            || Some(0x800_0000),
        )
        .expect("insert foreign active");
        foreign_act.set_state(PageState::Uptodate);
        drop(foreign_act);
        {
            let mut lru = cache4.lru.lock();
            if let Some((idx, page, _)) = lru
                .detach_owner_reclaim_candidate(false, &[OWNER_A], 4, &mut None)
                .0
            {
                lru.restore_detached_to(idx, page, true);
            }
            cache4.sync_lru_counts(&lru);
        }
        let sole = find_or_create_page_in(
            &cache4,
            0xD200,
            0,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x800_0001),
        )
        .expect("insert sole inactive");
        sole.set_state(PageState::Uptodate);
        drop(sole);
        assert_eq!(cache4.shrink_owner(OWNER_B, 1), 1);
        assert_eq!(cache4.owner_resident_pages(OWNER_B), Some(0));

        let replacement = find_or_create_page_in(
            &cache4,
            0xD200,
            1,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x800_0002),
        )
        .expect("insert replacement inactive");
        replacement.set_state(PageState::Uptodate);
        drop(replacement);
        assert_eq!(
            cache4.shrink_owner(OWNER_B, 1),
            1,
            "replacement Inactive page must be reclaimed on the very next shrink_owner call"
        );

        // 6) While any OOM-untracked overflow page remains resident, the
        //    affected overflow owner fails open (`None`), unrelated overflow
        //    owners still short-circuit in O(1) (`Some(0)`), and exact tracking
        //    automatically recovers once all untracked pages leave.
        const UNRELATED_OVERFLOW: u64 = OWNER_OVERFLOW + 1;
        let ov_p = find_or_create_page_in(
            &cache4,
            0xD300,
            0,
            OWNER_OVERFLOW,
            |_, _| true,
            noop_uncharge,
            || Some(0x800_0003),
        )
        .expect("insert overflow page");
        ov_p.set_state(PageState::Uptodate);
        let spill_kind = cache4
            .owner_lru
            .record_spilled_overflow_owner(OWNER_OVERFLOW);
        assert_eq!(spill_kind, OwnerTrackKind::OverflowVec);
        assert_eq!(
            cache4.owner_resident_pages(OWNER_OVERFLOW),
            Some(2),
            "existing overflow owner must stay unified in entries without splitting cursors"
        );
        // Previously colliding overflow owners (64 vs 135) must not trigger
        // false positives when spilling into the static exact spill table.
        let spill_64 = cache4.owner_lru.record_spilled_overflow_owner(64);
        assert_eq!(spill_64, OwnerTrackKind::UntrackedExact);
        assert_eq!(cache4.owner_resident_pages(64), Some(1));
        assert_eq!(cache4.owner_resident_pages(135), Some(0));
        assert_eq!(cache4.shrink_owner_with_outcome(135, 1).scanned, 0);
        cache4.owner_lru.on_remove(64, spill_64);
        assert_eq!(cache4.owner_resident_pages(64), Some(0));
        assert_eq!(
            cache4.owner_resident_pages(UNRELATED_OVERFLOW),
            Some(0),
            "unrelated overflow owner must retain O(1) zero-resident fast path"
        );
        assert_eq!(
            cache4
                .shrink_owner_with_outcome(UNRELATED_OVERFLOW, 1)
                .scanned,
            0
        );
        // Evict the tracked page, then simulate the spilled page leaving.
        drop(ov_p);
        assert_eq!(cache4.shrink_owner(OWNER_OVERFLOW, 1), 1);
        cache4.owner_lru.on_remove(OWNER_OVERFLOW, spill_kind);
        assert_eq!(
            cache4.owner_resident_pages(OWNER_OVERFLOW),
            Some(0),
            "exact overflow tracking must recover once all spilled pages leave"
        );

        // 7) Two-page replacement regression: an owner limited to 2 clean
        //    Inactive pages (0 Active) must never fail admission when
        //    `inactive_rem` reaches 0 after evicting A and B and inserting
        //    replacements C and D.
        let cache5 = GlobalPageCache::new_with_explicit_cap(64);
        let p_a = find_or_create_page_in(
            &cache5,
            0xD400,
            0,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x900_0001),
        )
        .expect("insert A");
        p_a.set_state(PageState::Uptodate);
        drop(p_a);
        let p_b = find_or_create_page_in(
            &cache5,
            0xD400,
            1,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x900_0002),
        )
        .expect("insert B");
        p_b.set_state(PageState::Uptodate);
        drop(p_b);

        assert_eq!(cache5.shrink_owner(OWNER_B, 1), 1); // evicts A
        let p_c = find_or_create_page_in(
            &cache5,
            0xD400,
            2,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x900_0003),
        )
        .expect("insert C");
        p_c.set_state(PageState::Uptodate);
        drop(p_c);

        assert_eq!(cache5.shrink_owner(OWNER_B, 1), 1); // evicts B (inactive_rem -> 0)
        let p_d = find_or_create_page_in(
            &cache5,
            0xD400,
            3,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0x900_0004),
        )
        .expect("insert D");
        p_d.set_state(PageState::Uptodate);
        drop(p_d);

        assert_eq!(
            cache5.shrink_owner(OWNER_B, 1),
            1,
            "third reclaim must wrap back to Inactive and evict replacement C instead of returning 0"
        );

        // 8) `charge_owner_or_reclaim` must advance across multiple bounded
        //    1,024-node scans when an owner's reclaimable page sits behind
        //    >2,048 foreign pages without spurious Denial or extra charge polls.
        let cache6 = GlobalPageCache::new_with_explicit_cap(4096);
        let mut owned_bytes = PAGE_CACHE_CGROUP_CHARGE_BYTES;
        for i in 0..2100u64 {
            let fp = find_or_create_page_in(
                &cache6,
                0xD501,
                i,
                OWNER_A,
                |_, _| true,
                noop_uncharge,
                || Some(0xA10_0000 + i),
            )
            .expect("insert foreign page");
            fp.set_state(PageState::Uptodate);
            drop(fp);
        }
        let p_buried = find_or_create_page_in(
            &cache6,
            0xD500,
            0,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0xA00_0001),
        )
        .expect("insert buried owner page");
        p_buried.set_state(PageState::Uptodate);
        drop(p_buried);
        assert_eq!(cache6.owner_resident_pages(OWNER_B), Some(1));
        let mut charge_attempts = 0usize;
        let outcome = cache6.charge_owner_or_reclaim(0xD500, 1, OWNER_B, &mut |_, bytes| {
            charge_attempts += 1;
            // Simulate a 1-page memory.max limit that frees up once buried page
            // is evicted (`owner_resident_pages == 0`).
            if cache6.owner_resident_pages(OWNER_B) == Some(0) {
                owned_bytes = bytes;
                true
            } else {
                let _ = owned_bytes;
                false
            }
        });
        assert!(
            matches!(outcome, CgroupChargeOutcome::Charged),
            "charge_owner_or_reclaim must reclaim buried owner page across bounded passes"
        );
        assert_eq!(
            charge_attempts, 2,
            "must not spam try_charge_cgroup between incomplete 1,024-node passes"
        );

        // 9) Stale owner cursor invalidation must reset `rem` instead of
        //    reporting false exhaustion when the saved cursor node is removed
        //    between bounded 1,024-node passes.
        let cache7 = GlobalPageCache::new_with_explicit_cap(2048);
        for i in 0..1025u64 {
            let fp = find_or_create_page_in(
                &cache7,
                0xD601,
                i,
                OWNER_A,
                |_, _| true,
                noop_uncharge,
                || Some(0xB10_0000 + i),
            )
            .expect("insert foreign page");
            fp.set_state(PageState::Uptodate);
            drop(fp);
        }
        let p_tail = find_or_create_page_in(
            &cache7,
            0xD600,
            0,
            OWNER_B,
            |_, _| true,
            noop_uncharge,
            || Some(0xB00_0001),
        )
        .expect("insert owner page");
        p_tail.set_state(PageState::Uptodate);
        drop(p_tail);
        let pass1 = cache7.shrink_owner_with_outcome(OWNER_B, 1);
        assert_eq!(pass1.reclaimed, 0);
        assert!(!pass1.exhausted);
        // Remove the exact foreign page at index 1024 (where OWNER_B's cursor landed)
        // AND immediately insert a new foreign page at the list head to reuse that
        // exact LRU slot (`slot_gen` must invalidate the stale cursor).
        assert!(cache7.remove_from_cache(0xD601, 1024));
        let reused = find_or_create_page_in(
            &cache7,
            0xD601,
            2000,
            OWNER_A,
            |_, _| true,
            noop_uncharge,
            || Some(0xB20_0001),
        )
        .expect("reuse freed LRU slot at head");
        reused.set_state(PageState::Uptodate);
        drop(reused);
        // Next two bounded passes must restart with full `rem` and reclaim OWNER_B's page.
        let mut reclaimed_after_invalidate = 0usize;
        for _ in 0..3 {
            let out = cache7.shrink_owner_with_outcome(OWNER_B, 1);
            reclaimed_after_invalidate += out.reclaimed;
            if reclaimed_after_invalidate > 0 {
                break;
            }
            assert!(
                !out.exhausted,
                "invalidated cursor must reset remaining count instead of falsely exhausting"
            );
        }
        assert_eq!(reclaimed_after_invalidate, 1);

        // 10) Peak simultaneous overflow growth must remain strictly within the
        //     per-page overflow budget and return `overflow_live_capacity` to 0
        //     once overflow entries drain.
        let cache8 = GlobalPageCache::new_with_explicit_cap(256);
        let budget_bytes = 256 * OWNER_LRU_OVERFLOW_BYTES_PER_PAGE;
        let entry_bytes = core::mem::size_of::<(u64, OwnerLruOverflowEntry)>();
        assert!(
            cache8.owner_lru.max_total_overflow_entries * entry_bytes <= budget_bytes,
            "total overflow cap must fit inside declared PageCacheMeta overflow allowance"
        );
        for i in 0..80u64 {
            let owner = 1000 + i;
            let p = find_or_create_page_in(
                &cache8,
                0xD700,
                i,
                owner,
                |_, _| true,
                noop_uncharge,
                || Some(0xC00_0000 + i),
            )
            .expect("insert overflow owner page");
            p.set_state(PageState::Uptodate);
            drop(p);
            assert!(
                cache8
                    .owner_lru
                    .overflow_live_capacity
                    .load(Ordering::Acquire)
                    <= cache8.owner_lru.max_total_overflow_entries
            );
        }
        for i in 0..80u64 {
            assert!(cache8.remove_from_cache(0xD700, i));
        }
        assert_eq!(
            cache8
                .owner_lru
                .overflow_live_capacity
                .load(Ordering::Acquire),
            0,
            "overflow_live_capacity must return to 0 after draining all overflow owners"
        );
    }
}

#[cfg(test)]
#[path = "regression_tests/page_cache_owner_lru.rs"]
mod owner_lru_regression_tests;
