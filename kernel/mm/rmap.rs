//! Physical Reverse-Mapping (`rmap`) Table
//!
//! Maps physical 4 KiB frame addresses to the set of `(as_id, va, flags)` user
//! mappings currently referencing that frame, enabling `kswapd`/reclaim/compaction
//! to locate all page-table entries referencing a candidate frame without
//! linearly scanning every process's address space.
//!
//! # Locking & Allocation Invariants
//!
//! - Backed entirely by fixed-size `.bss` shards (`RMAP_SHARDS = 32`,
//!   `RMAP_SLOTS_PER_SHARD = 1024`, 32,768 total tracked mappings) — zero heap
//!   allocation inside any `rmap` call.
//! - Each shard is protected by a cache-line-aligned strict leaf spinlock
//!   (acquired with interrupts disabled on bare-metal). Callers NEVER hold an
//!   `rmap` shard lock while acquiring `AS_PT_LOCKS`, `MmState`, or `BuddyAllocator`:
//!   [`rmap_collect_for_frame`] copies out a bounded snapshot and drops the shard
//!   lock before any page-table walk.
//! - On shard saturation, [`rmap_add`] fails closed (increments `overflow_drops`
//!   and returns `false`) without panicking or blocking.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

/// Number of cache-line-isolated `rmap` hash shards (power of two).
pub const RMAP_SHARDS: usize = 32;

/// Fixed slot capacity per shard (total 32,768 live reverse mappings across 32 shards).
pub const RMAP_SLOTS_PER_SHARD: usize = 1024;

/// Hash bucket count per shard (power of two).
const RMAP_BUCKETS_PER_SHARD: usize = 1024;

/// Compact per-shard overflow-identity cache capacity (power of two).
/// Records `(phys_addr, as_id, va, flags)` for mappings dropped due to main
/// shard saturation on managed tables so:
/// 1. Retrying an overflowed `rmap_add` (while still full or after a slot opens)
///    deduplicates idempotently instead of double-counting anonymous residency.
/// 2. `rmap_remove` authoritatively verifies overflowed removals without letting
///    unrelated, duplicate, or file-backed misses debit live anonymous mappings.
const RMAP_OVERFLOW_CACHE_PER_SHARD: usize = 128;
const RMAP_OVERFLOW_BUCKETS_PER_SHARD: usize = 128;

const NONE_SLOT: u16 = u16::MAX;

/// Reverse-mapping entry classification flags.
pub const RMAP_FLAG_ANON: u8 = 1 << 0;
pub const RMAP_FLAG_FILE: u8 = 1 << 1;
pub const RMAP_FLAG_SHARED: u8 = 1 << 2;
pub const RMAP_FLAG_HUGE_2M: u8 = 1 << 3;

/// Internal per-slot bit indicating that this 4 KiB anonymous physical frame is
/// currently individually accounted (+1 base page) in `GLOBAL_LRU`'s exact
/// resident anonymous total (fallback when per-frame `ANON_MAPCOUNT` metadata
/// is absent in hosted unit tests). Never exposed through public APIs.
const RMAP_FLAG_LRU_ACCOUNTED: u8 = 1 << 7;
const RMAP_PUBLIC_FLAG_MASK: u8 = !RMAP_FLAG_LRU_ACCOUNTED;

/// Packed per-frame `ANON_MAPCOUNT` `AtomicU64` layout (updated via atomic RMW
/// under the physical frame's `RmapShard` lock so mapping mutations and
/// exclusive-free overflow resets never drop updates):
/// - bits `0..29`: exact count of live 4 KiB anonymous mappings of this frame
///   (`0..=536,870,911`, eliminating 15-bit counter saturation across arbitrary
///   numbers of heavily shared frames; sticky once saturated at `META_ANON_4K_MASK`)
/// - bits `29..58`: on 2 MiB-aligned head frames, exact count of live 2 MiB huge
///   anonymous mappings (`0..=536,870,911`; sticky once saturated at `META_ANON_2M_MASK`)
/// - bit `58`: `META_FLAG_UNTRACKED_FILE_2M` — sticky on a 2 MiB-aligned head frame
///   whenever a non-anonymous 2 MiB insertion saturated BOTH the main shard and
///   `overflow_cache` (so uncached 2 MiB live-PTE teardowns stay conservative and
///   never debit a surviving anonymous 2 MiB alias)
/// - bit `59`: `META_FLAG_UNTRACKED_FILE_4K` — sticky on this 4 KiB frame whenever
///   a non-anonymous 4 KiB insertion saturated BOTH the main shard and
///   `overflow_cache` (so uncached 4 KiB live-PTE teardowns stay conservative and
///   never debit a surviving anonymous 4 KiB alias)
/// - bit `60`: `META_FLAG_UNTRACKED_ANON` — sticky whenever an anonymous insertion
///   for this frame saturated BOTH the main shard and `overflow_cache`; cleared
///   only when the frame is exclusively freed or all mappings for the frame are
///   authoritatively removed
/// - bit `61`: `META_FLAG_OVERFLOW_2M` — sticky on a 2 MiB-aligned head frame
///   whenever any 2 MiB huge rmap insertion fails (anon or non-anon) or `anon_2m`
///   saturates/underflows; cleared only when the head frame is exclusively freed
///   or all mappings for the frame are authoritatively removed
/// - bit `62`: `META_FLAG_OVERFLOW_4K` — sticky on this 4 KiB frame whenever any
///   4 KiB rmap insertion fails (anon or non-anon) or `anon_4k` saturates/underflows;
///   cleared only when the frame is exclusively freed or all mappings for the
///   frame are authoritatively removed
/// - bit `63`: set iff this 4 KiB frame is currently individually accounted (+1)
///   in `GLOBAL_LRU.total_resident_anon`.
const META_ANON_4K_MASK: u64 = 0x1FFF_FFFF;
const META_ANON_2M_SHIFT: u32 = 29;
const META_ANON_2M_MASK: u64 = 0x1FFF_FFFF;
const META_FLAG_UNTRACKED_FILE_2M: u64 = 1u64 << 58;
const META_FLAG_UNTRACKED_FILE_4K: u64 = 1u64 << 59;
const META_FLAG_UNTRACKED_ANON: u64 = 1u64 << 60;
const META_FLAG_OVERFLOW_2M: u64 = 1u64 << 61;
const META_FLAG_OVERFLOW_4K: u64 = 1u64 << 62;
const META_FLAG_ACCOUNTED_4K: u64 = 1u64 << 63;
const META_OVERFLOW_FLAGS: u64 = META_FLAG_OVERFLOW_4K | META_FLAG_OVERFLOW_2M;
const META_UNTRACKED_FLAGS: u64 =
    META_FLAG_UNTRACKED_ANON | META_FLAG_UNTRACKED_FILE_4K | META_FLAG_UNTRACKED_FILE_2M;
const META_CLEAR_ON_FREE_FLAGS: u64 = META_OVERFLOW_FLAGS | META_UNTRACKED_FLAGS;
const META_FLAGS_MASK: u64 = META_FLAG_ACCOUNTED_4K | META_CLEAR_ON_FREE_FLAGS;

#[inline]
fn meta_anon_4k_count(slot: &AtomicU64) -> usize {
    (slot.load(Ordering::Acquire) & META_ANON_4K_MASK) as usize
}

#[inline]
fn meta_anon_2m_count(slot: &AtomicU64) -> usize {
    ((slot.load(Ordering::Acquire) >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) as usize
}

#[inline]
fn meta_has_anon_4k(slot: &AtomicU64) -> bool {
    meta_anon_4k_count(slot) > 0
}

#[inline]
fn meta_has_anon_2m(slot: &AtomicU64) -> bool {
    meta_anon_2m_count(slot) > 0
}

#[inline]
fn meta_has_overflow_4k(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_OVERFLOW_4K) != 0
}

#[inline]
fn meta_has_overflow_2m(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_OVERFLOW_2M) != 0
}

#[cfg(test)]
#[inline]
fn meta_word_has_lru_state(word: u64) -> bool {
    (word & META_FLAG_ACCOUNTED_4K) != 0 || ((word >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) != 0
}

#[derive(Clone, Copy)]
enum RemoveOutcome {
    RemovedMain(u8),
    RemovedOverflow(u8),
    Missing,
}

impl RemoveOutcome {
    #[inline]
    fn is_removed(self) -> bool {
        !matches!(self, Self::Missing)
    }

    #[inline]
    fn is_main(self) -> bool {
        matches!(self, Self::RemovedMain(_))
    }

    #[inline]
    fn flags(self) -> Option<u8> {
        match self {
            Self::RemovedMain(f) | Self::RemovedOverflow(f) => Some(f),
            Self::Missing => None,
        }
    }
}

#[inline]
fn meta_has_untracked_anon(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_UNTRACKED_ANON) != 0
}

#[inline]
fn meta_has_untracked_file_4k(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_UNTRACKED_FILE_4K) != 0
}

#[inline]
fn meta_has_untracked_file_2m(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_UNTRACKED_FILE_2M) != 0
}

#[inline]
fn record_insert_overflow(phys_aligned: u64, huge_head: u64, pub_flags: u8, slot: &AtomicU64) {
    let flag = if phys_aligned == huge_head && (pub_flags & RMAP_FLAG_HUGE_2M) != 0 {
        META_FLAG_OVERFLOW_2M
    } else {
        META_FLAG_OVERFLOW_4K
    };
    slot.fetch_or(flag, Ordering::AcqRel);
}

#[inline]
fn record_untracked_overflow(phys_aligned: u64, huge_head: u64, pub_flags: u8, slot: &AtomicU64) {
    let flag = if (pub_flags & RMAP_FLAG_ANON) != 0 {
        META_FLAG_UNTRACKED_ANON
    } else if phys_aligned == huge_head && (pub_flags & RMAP_FLAG_HUGE_2M) != 0 {
        META_FLAG_UNTRACKED_FILE_2M
    } else {
        META_FLAG_UNTRACKED_FILE_4K
    };
    slot.fetch_or(flag, Ordering::AcqRel);
}

#[inline]
fn meta_has_accounted_4k(slot: &AtomicU64) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_ACCOUNTED_4K) != 0
}

#[inline]
fn meta_set_accounted_4k(slot: &AtomicU64, accounted: bool) {
    if accounted {
        slot.fetch_or(META_FLAG_ACCOUNTED_4K, Ordering::AcqRel);
    } else {
        slot.fetch_and(!META_FLAG_ACCOUNTED_4K, Ordering::AcqRel);
    }
}

#[inline]
fn meta_adjust_counts(slot: &AtomicU64, delta_4k: i32, delta_2m: i32) {
    if delta_4k == 0 && delta_2m == 0 {
        return;
    }
    let _ = slot.fetch_update(Ordering::AcqRel, Ordering::Acquire, |word| {
        let w4 = (word & META_ANON_4K_MASK) as i64;
        let w2 = ((word >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) as i64;
        let max4 = META_ANON_4K_MASK as i64;
        let max2 = META_ANON_2M_MASK as i64;
        let mut flags = word & META_FLAGS_MASK;

        let n4 = if delta_4k == 0 {
            w4 as u64
        } else if w4 >= max4 {
            // Sticky saturation: once a 29-bit mapcount saturates, excess
            // increments were dropped so normal decrements cannot prove live
            // residency reached zero; remain pinned at `max4` with sticky
            // `OVERFLOW_4K` until authoritative `remove_all` or physical free.
            flags |= META_FLAG_OVERFLOW_4K;
            max4 as u64
        } else {
            let raw_n4 = w4 + delta_4k as i64;
            if raw_n4 >= max4 {
                flags |= META_FLAG_OVERFLOW_4K;
                max4 as u64
            } else if raw_n4 < 0 {
                // Unexpected underflow: clamp to zero while preserving sticky
                // overflow uncertainty rather than silently discarding evidence.
                flags |= META_FLAG_OVERFLOW_4K;
                0
            } else {
                raw_n4 as u64
            }
        };

        let n2 = if delta_2m == 0 {
            w2 as u64
        } else if w2 >= max2 {
            flags |= META_FLAG_OVERFLOW_2M;
            max2 as u64
        } else {
            let raw_n2 = w2 + delta_2m as i64;
            if raw_n2 >= max2 {
                flags |= META_FLAG_OVERFLOW_2M;
                max2 as u64
            } else if raw_n2 < 0 {
                flags |= META_FLAG_OVERFLOW_2M;
                0
            } else {
                raw_n2 as u64
            }
        };

        Some(flags | (n2 << META_ANON_2M_SHIFT) | n4)
    });
}

#[inline]
fn flag_anon_class(phys_aligned: u64, huge_head: u64, pub_flags: u8) -> (i32, i32) {
    if (pub_flags & RMAP_FLAG_ANON) == 0 {
        return (0, 0);
    }
    if phys_aligned == huge_head && (pub_flags & RMAP_FLAG_HUGE_2M) != 0 {
        (0, 1)
    } else {
        (1, 0)
    }
}

/// One `(as_id, va, flags)` mapping referencing a physical frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapEntry {
    pub phys_addr: u64,
    pub as_id: u64,
    pub va: usize,
    pub flags: u8,
}

/// Descriptor for one leaf mapping cloned from a parent address space into a
/// child address space during `fork()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapCloneItem {
    pub phys_addr: u64,
    pub va: usize,
    /// Additional flags OR'd onto the resolved backing classification
    /// (`RMAP_FLAG_SHARED`, `RMAP_FLAG_HUGE_2M`).
    pub extra_flags: u8,
    /// Fallback backing flag (`RMAP_FLAG_ANON` or `RMAP_FLAG_FILE`) used when
    /// the parent mapping is not present in the bounded rmap table.
    pub fallback_backing: u8,
    /// When `true` and the parent rmap lookup misses, inspect per-frame
    /// anonymous mapcount metadata before falling back to `fallback_backing`
    /// (preserving `RMAP_FLAG_ANON` on CoW-privatized `MAP_PRIVATE` file pages).
    pub check_anon_fallback: bool,
}

/// Point-in-time telemetry snapshot of the reverse-mapping table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapStats {
    pub active_entries: usize,
    pub inserts: u64,
    pub removals: u64,
    pub lookups: u64,
    pub overflow_drops: u64,
}

/// Checked reverse-mapping count result exposing per-frame overflow state
/// (or shard saturation fallback when per-frame metadata is absent).
///
/// When `incomplete` is `true`, this frame (or its covering 2 MiB head) may
/// have untracked reverse mappings due to rmap saturation or a concurrent
/// huge-page split; callers requiring completeness MUST fall back to an
/// address-space page-table walk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapCountResult {
    pub count: usize,
    pub incomplete: bool,
}

/// Checked reverse-mapping collection result exposing per-frame overflow state,
/// concurrent split retry exhaustion, or output-buffer truncation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapCollectResult {
    /// Number of entries written into the caller's output slice.
    pub entries: usize,
    /// Total matching entries observed across exact and covering 2 MiB mappings.
    pub total_matching: usize,
    /// `true` if this frame (or covering 2 MiB head) has overflow uncertainty,
    /// a concurrent huge-page split overlapped all retries, OR `total_matching > out.len()`.
    pub incomplete: bool,
}

#[derive(Clone, Copy)]
enum RemoveResult {
    Removed {
        flags: u8,
    },
    Missing {
        tracked_anon_4k: usize,
        tracked_anon_2m: usize,
    },
}

#[derive(Clone, Copy)]
struct RmapSlot {
    phys_addr: u64,
    as_id: u64,
    va: usize,
    flags: u8,
    in_use: bool,
    /// Next slot in the per-bucket hash chain (or `NONE_SLOT`).
    hash_next: u16,
    /// Next free slot when `!in_use` (or `NONE_SLOT`).
    free_next: u16,
}

impl RmapSlot {
    /// Zero-initialized representation so the static global `KERNEL_RMAP` lives
    /// completely in `.bss` (0 bytes in ELF `.data`). `RmapShard::ensure_init()`
    /// initializes sentinel links before the first insertion.
    const fn empty() -> Self {
        Self {
            phys_addr: 0,
            as_id: 0,
            va: 0,
            flags: 0,
            in_use: false,
            hash_next: 0,
            free_next: 0,
        }
    }
}

struct RmapShard {
    initialized: bool,
    count: usize,
    overflow_drops: u64,
    free_head: u16,
    buckets: [u16; RMAP_BUCKETS_PER_SHARD],
    slots: [RmapSlot; RMAP_SLOTS_PER_SHARD],
    overflow_count: usize,
    overflow_free_head: u16,
    overflow_buckets: [u16; RMAP_OVERFLOW_BUCKETS_PER_SHARD],
    overflow_slots: [RmapSlot; RMAP_OVERFLOW_CACHE_PER_SHARD],
}

impl RmapShard {
    const fn new() -> Self {
        Self {
            initialized: false,
            count: 0,
            overflow_drops: 0,
            free_head: 0,
            buckets: [0; RMAP_BUCKETS_PER_SHARD],
            slots: [RmapSlot::empty(); RMAP_SLOTS_PER_SHARD],
            overflow_count: 0,
            overflow_free_head: 0,
            overflow_buckets: [0; RMAP_OVERFLOW_BUCKETS_PER_SHARD],
            overflow_slots: [RmapSlot::empty(); RMAP_OVERFLOW_CACHE_PER_SHARD],
        }
    }

    #[inline]
    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.buckets.fill(NONE_SLOT);
        for i in 0..RMAP_SLOTS_PER_SHARD {
            self.slots[i].hash_next = NONE_SLOT;
            self.slots[i].free_next = if i + 1 < RMAP_SLOTS_PER_SHARD {
                (i + 1) as u16
            } else {
                NONE_SLOT
            };
        }
        self.free_head = 0;
        self.overflow_buckets.fill(NONE_SLOT);
        for i in 0..RMAP_OVERFLOW_CACHE_PER_SHARD {
            self.overflow_slots[i].hash_next = NONE_SLOT;
            self.overflow_slots[i].free_next = if i + 1 < RMAP_OVERFLOW_CACHE_PER_SHARD {
                (i + 1) as u16
            } else {
                NONE_SLOT
            };
        }
        self.overflow_free_head = 0;
        self.initialized = true;
    }

    #[inline]
    fn bucket_idx(phys_addr: u64) -> usize {
        let pfn = phys_addr >> 12;
        // SplitMix64 finalizer step for uniform bucket distribution across PFNs.
        let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 27)) as usize) & (RMAP_BUCKETS_PER_SHARD - 1)
    }

    #[inline]
    fn overflow_bucket_idx(phys_addr: u64) -> usize {
        let pfn = phys_addr >> 12;
        let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 27)) as usize) & (RMAP_OVERFLOW_BUCKETS_PER_SHARD - 1)
    }

    /// Record or idempotently update an overflowed `(phys_addr, as_id, va)`
    /// tuple in this shard's bounded overflow-identity cache.
    /// Returns:
    /// - `Ok(None)` when newly recorded
    /// - `Ok(Some(prev_pub_flags))` when an identical retry updated an existing entry
    /// - `Err(())` when the overflow-identity cache itself is saturated
    fn insert_overflow_entry(
        &mut self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        pub_flags: u8,
    ) -> Result<Option<u8>, ()> {
        self.ensure_init();
        let b = Self::overflow_bucket_idx(phys_addr);
        let mut cur = self.overflow_buckets[b];
        while cur != NONE_SLOT {
            let slot = &mut self.overflow_slots[cur as usize];
            if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
                let prev = slot.flags & RMAP_PUBLIC_FLAG_MASK;
                slot.flags = pub_flags;
                return Ok(Some(prev));
            }
            cur = slot.hash_next;
        }
        let idx = self.overflow_free_head;
        if idx == NONE_SLOT {
            return Err(());
        }
        let slot = &mut self.overflow_slots[idx as usize];
        self.overflow_free_head = slot.free_next;
        slot.phys_addr = phys_addr;
        slot.as_id = as_id;
        slot.va = va;
        slot.flags = pub_flags;
        slot.in_use = true;
        slot.free_next = NONE_SLOT;
        slot.hash_next = self.overflow_buckets[b];
        self.overflow_buckets[b] = idx;
        self.overflow_count += 1;
        Ok(None)
    }

    /// Single-pass removal from this shard's overflow-identity cache.
    ///
    /// On a hit, removes the entry and returns `RemoveResult::Removed { flags }`.
    /// On a miss, returns `RemoveResult::Missing { tracked_anon_4k, tracked_anon_2m }`
    /// with the exact counts of cached anonymous entries still referencing
    /// `phys_addr`, so fallback teardown accounting never debits below the sum
    /// of main-shard + cached anonymous entries.
    fn remove_overflow_entry_checked(
        &mut self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
    ) -> RemoveResult {
        if !self.initialized || self.overflow_count == 0 {
            return RemoveResult::Missing {
                tracked_anon_4k: 0,
                tracked_anon_2m: 0,
            };
        }
        let b = Self::overflow_bucket_idx(phys_addr);
        let mut prev = NONE_SLOT;
        let mut cur = self.overflow_buckets[b];
        let mut cached_anon_4k = 0usize;
        let mut cached_anon_2m = 0usize;
        while cur != NONE_SLOT {
            let next = self.overflow_slots[cur as usize].hash_next;
            let slot = &self.overflow_slots[cur as usize];
            if slot.phys_addr == phys_addr {
                if slot.as_id == as_id && slot.va == va {
                    let removed_flags = slot.flags & RMAP_PUBLIC_FLAG_MASK;
                    if prev == NONE_SLOT {
                        self.overflow_buckets[b] = next;
                    } else {
                        self.overflow_slots[prev as usize].hash_next = next;
                    }
                    let slot_mut = &mut self.overflow_slots[cur as usize];
                    slot_mut.in_use = false;
                    slot_mut.hash_next = NONE_SLOT;
                    slot_mut.free_next = self.overflow_free_head;
                    self.overflow_free_head = cur;
                    self.overflow_count -= 1;
                    return RemoveResult::Removed {
                        flags: removed_flags,
                    };
                }
                if (slot.flags & RMAP_FLAG_ANON) != 0 {
                    if (slot.flags & RMAP_FLAG_HUGE_2M) != 0 {
                        cached_anon_2m += 1;
                    } else {
                        cached_anon_4k += 1;
                    }
                }
            }
            prev = cur;
            cur = next;
        }
        RemoveResult::Missing {
            tracked_anon_4k: cached_anon_4k,
            tracked_anon_2m: cached_anon_2m,
        }
    }

    /// Remove and return the exact public flags of an overflowed `(phys_addr,
    /// as_id, va)` tuple if present in this shard's overflow-identity cache.
    fn remove_overflow_entry(&mut self, phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
        match self.remove_overflow_entry_checked(phys_addr, as_id, va) {
            RemoveResult::Removed { flags } => Some(flags),
            RemoveResult::Missing { .. } => None,
        }
    }

    fn lookup_overflow_flags(&self, phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
        if !self.initialized || self.overflow_count == 0 {
            return None;
        }
        let b = Self::overflow_bucket_idx(phys_addr);
        let mut cur = self.overflow_buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.overflow_slots[cur as usize];
            if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
                return Some(slot.flags & RMAP_PUBLIC_FLAG_MASK);
            }
            cur = slot.hash_next;
        }
        None
    }

    /// Count tracked (main shard) + cached (`overflow_cache`) anonymous 2 MiB
    /// mappings for `phys_addr` in this shard.
    fn count_known_anon_2m(&self, phys_addr: u64) -> usize {
        if !self.initialized {
            return 0;
        }
        let mut known = 0usize;
        if self.count > 0 {
            let b = Self::bucket_idx(phys_addr);
            let mut cur = self.buckets[b];
            while cur != NONE_SLOT {
                let slot = &self.slots[cur as usize];
                if slot.phys_addr == phys_addr
                    && (slot.flags & RMAP_FLAG_ANON) != 0
                    && (slot.flags & RMAP_FLAG_HUGE_2M) != 0
                {
                    known += 1;
                }
                cur = slot.hash_next;
            }
        }
        if self.overflow_count > 0 {
            let b = Self::overflow_bucket_idx(phys_addr);
            let mut cur = self.overflow_buckets[b];
            while cur != NONE_SLOT {
                let slot = &self.overflow_slots[cur as usize];
                if slot.phys_addr == phys_addr
                    && (slot.flags & RMAP_FLAG_ANON) != 0
                    && (slot.flags & RMAP_FLAG_HUGE_2M) != 0
                {
                    known += 1;
                }
                cur = slot.hash_next;
            }
        }
        known
    }

    fn remove_all_overflow_for_frame(&mut self, phys_addr: u64) -> (usize, bool) {
        if !self.initialized || self.overflow_count == 0 {
            return (0, false);
        }
        let b = Self::overflow_bucket_idx(phys_addr);
        let mut removed = 0usize;
        let mut had_anon = false;
        let mut prev = NONE_SLOT;
        let mut cur = self.overflow_buckets[b];
        while cur != NONE_SLOT {
            let next = self.overflow_slots[cur as usize].hash_next;
            if self.overflow_slots[cur as usize].phys_addr == phys_addr {
                had_anon |= (self.overflow_slots[cur as usize].flags & RMAP_FLAG_ANON) != 0;
                if prev == NONE_SLOT {
                    self.overflow_buckets[b] = next;
                } else {
                    self.overflow_slots[prev as usize].hash_next = next;
                }
                let slot_mut = &mut self.overflow_slots[cur as usize];
                slot_mut.in_use = false;
                slot_mut.hash_next = NONE_SLOT;
                slot_mut.free_next = self.overflow_free_head;
                self.overflow_free_head = cur;
                self.overflow_count -= 1;
                removed += 1;
            } else {
                prev = cur;
            }
            cur = next;
        }
        (removed, had_anon)
    }

    /// Insert `(phys_addr, as_id, va)` or update its flags in place.
    /// Returns:
    /// - `Ok(None)` when a new slot was allocated
    /// - `Ok(Some(prev_pub_flags))` when an existing entry was updated idempotently
    /// - `Err(())` on shard saturation
    fn insert_with_prev(
        &mut self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        flags: u8,
    ) -> Result<Option<u8>, ()> {
        self.ensure_init();
        let b = Self::bucket_idx(phys_addr);
        // Check for existing `(phys_addr, as_id, va)` entry (idempotent update).
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &mut self.slots[cur as usize];
            if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
                let prev = slot.flags & RMAP_PUBLIC_FLAG_MASK;
                slot.flags = flags;
                return Ok(Some(prev));
            }
            cur = slot.hash_next;
        }

        let idx = self.free_head;
        if idx == NONE_SLOT {
            self.overflow_drops = self.overflow_drops.saturating_add(1);
            return Err(());
        }
        let slot = &mut self.slots[idx as usize];
        self.free_head = slot.free_next;
        slot.phys_addr = phys_addr;
        slot.as_id = as_id;
        slot.va = va;
        slot.flags = flags;
        slot.in_use = true;
        slot.free_next = NONE_SLOT;
        slot.hash_next = self.buckets[b];
        self.buckets[b] = idx;
        self.count += 1;
        Ok(None)
    }

    /// Single-pass removal of `(phys_addr, as_id, va)`.
    ///
    /// On a hit, removes the slot immediately without a second bucket scan.
    /// On a miss, returns the exact tracked 4 KiB and 2 MiB anonymous entry
    /// counts for `phys_addr` accumulated during the same bucket traversal so
    /// overflow fallback accounting avoids rescanning the bucket under IRQ-off.
    fn remove(&mut self, phys_addr: u64, as_id: u64, va: usize) -> RemoveResult {
        if !self.initialized || self.count == 0 {
            return RemoveResult::Missing {
                tracked_anon_4k: 0,
                tracked_anon_2m: 0,
            };
        }
        let b = Self::bucket_idx(phys_addr);
        let mut prev = NONE_SLOT;
        let mut cur = self.buckets[b];
        let mut tracked_anon_4k = 0usize;
        let mut tracked_anon_2m = 0usize;
        while cur != NONE_SLOT {
            let next = self.slots[cur as usize].hash_next;
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr {
                if slot.as_id == as_id && slot.va == va {
                    let removed_flags = slot.flags;
                    if prev == NONE_SLOT {
                        self.buckets[b] = next;
                    } else {
                        self.slots[prev as usize].hash_next = next;
                    }
                    let slot_mut = &mut self.slots[cur as usize];
                    slot_mut.in_use = false;
                    slot_mut.hash_next = NONE_SLOT;
                    slot_mut.free_next = self.free_head;
                    self.free_head = cur;
                    self.count -= 1;
                    return RemoveResult::Removed {
                        flags: removed_flags,
                    };
                }
                if (slot.flags & RMAP_FLAG_ANON) != 0 {
                    if (slot.flags & RMAP_FLAG_HUGE_2M) != 0 {
                        tracked_anon_2m += 1;
                    } else {
                        tracked_anon_4k += 1;
                    }
                }
            }
            prev = cur;
            cur = next;
        }
        RemoveResult::Missing {
            tracked_anon_4k,
            tracked_anon_2m,
        }
    }

    fn remove_all_for_frame(&mut self, phys_addr: u64) -> (usize, usize, bool) {
        if !self.initialized || (self.count == 0 && self.overflow_count == 0) {
            return (0, 0, false);
        }
        let mut removed_main = 0usize;
        let mut had_anon = false;
        if self.count > 0 {
            let b = Self::bucket_idx(phys_addr);
            let mut prev = NONE_SLOT;
            let mut cur = self.buckets[b];
            while cur != NONE_SLOT {
                let next = self.slots[cur as usize].hash_next;
                if self.slots[cur as usize].phys_addr == phys_addr {
                    had_anon |= (self.slots[cur as usize].flags & RMAP_FLAG_ANON) != 0;
                    if prev == NONE_SLOT {
                        self.buckets[b] = next;
                    } else {
                        self.slots[prev as usize].hash_next = next;
                    }
                    let slot_mut = &mut self.slots[cur as usize];
                    slot_mut.in_use = false;
                    slot_mut.hash_next = NONE_SLOT;
                    slot_mut.free_next = self.free_head;
                    self.free_head = cur;
                    self.count -= 1;
                    removed_main += 1;
                } else {
                    prev = cur;
                }
                cur = next;
            }
        }
        let (removed_overflow, ovf_had_anon) = self.remove_all_overflow_for_frame(phys_addr);
        had_anon |= ovf_had_anon;
        (removed_main, removed_overflow, had_anon)
    }

    fn lookup_flags(&self, phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
        if !self.initialized || (self.count == 0 && self.overflow_count == 0) {
            return None;
        }
        if self.count > 0 {
            let b = Self::bucket_idx(phys_addr);
            let mut cur = self.buckets[b];
            while cur != NONE_SLOT {
                let slot = &self.slots[cur as usize];
                if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
                    return Some(slot.flags & RMAP_PUBLIC_FLAG_MASK);
                }
                cur = slot.hash_next;
            }
        }
        self.lookup_overflow_flags(phys_addr, as_id, va)
    }

    fn has_anon_huge_2m(&self, huge_head: u64) -> bool {
        if !self.initialized || self.count == 0 {
            return false;
        }
        let b = Self::bucket_idx(huge_head);
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == huge_head
                && (slot.flags & (RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M))
                    == (RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M)
            {
                return true;
            }
            cur = slot.hash_next;
        }
        false
    }

    fn has_anon_4k(&self, phys_addr: u64) -> bool {
        if !self.initialized || self.count == 0 {
            return false;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr
                && (slot.flags & RMAP_FLAG_ANON) != 0
                && (slot.flags & RMAP_FLAG_HUGE_2M) == 0
            {
                return true;
            }
            cur = slot.hash_next;
        }
        false
    }

    fn has_accounted_4k(&self, phys_addr: u64) -> bool {
        if !self.initialized || self.count == 0 {
            return false;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr
                && (slot.flags & RMAP_FLAG_ANON) != 0
                && (slot.flags & RMAP_FLAG_HUGE_2M) == 0
                && (slot.flags & RMAP_FLAG_LRU_ACCOUNTED) != 0
            {
                return true;
            }
            cur = slot.hash_next;
        }
        false
    }

    fn set_accounted_4k(&mut self, phys_addr: u64, accounted: bool) {
        if !self.initialized || self.count == 0 {
            return;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &mut self.slots[cur as usize];
            if slot.phys_addr == phys_addr
                && (slot.flags & RMAP_FLAG_ANON) != 0
                && (slot.flags & RMAP_FLAG_HUGE_2M) == 0
            {
                if accounted {
                    slot.flags |= RMAP_FLAG_LRU_ACCOUNTED;
                } else {
                    slot.flags &= !RMAP_FLAG_LRU_ACCOUNTED;
                }
            }
            cur = slot.hash_next;
        }
    }

    fn collect_matching(
        &self,
        key_phys: u64,
        out_phys: u64,
        va_offset: usize,
        require_huge_2m: bool,
        out: &mut [RmapEntry],
        written: &mut usize,
    ) -> (usize, usize, usize, bool) {
        let shard_overflow = self.overflow_drops > 0;
        if !self.initialized || self.count == 0 {
            return (0, 0, 0, shard_overflow);
        }
        let b = Self::bucket_idx(key_phys);
        let mut matched = 0usize;
        let mut anon_4k = 0usize;
        let mut anon_2m = 0usize;
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == key_phys
                && (!require_huge_2m || (slot.flags & RMAP_FLAG_HUGE_2M) != 0)
            {
                matched += 1;
                if (slot.flags & RMAP_FLAG_ANON) != 0 {
                    if (slot.flags & RMAP_FLAG_HUGE_2M) != 0 {
                        anon_2m += 1;
                    } else {
                        anon_4k += 1;
                    }
                }
                if *written < out.len() {
                    out[*written] = RmapEntry {
                        phys_addr: out_phys,
                        as_id: slot.as_id,
                        va: slot.va.wrapping_add(va_offset),
                        flags: slot.flags & RMAP_PUBLIC_FLAG_MASK,
                    };
                    *written += 1;
                }
            }
            cur = slot.hash_next;
        }
        (matched, anon_4k, anon_2m, shard_overflow)
    }

    fn count_matching(&self, key_phys: u64, require_huge_2m: bool) -> (usize, usize, usize, bool) {
        let shard_overflow = self.overflow_drops > 0;
        if !self.initialized || self.count == 0 {
            return (0, 0, 0, shard_overflow);
        }
        let b = Self::bucket_idx(key_phys);
        let mut n = 0usize;
        let mut anon_4k = 0usize;
        let mut anon_2m = 0usize;
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == key_phys
                && (!require_huge_2m || (slot.flags & RMAP_FLAG_HUGE_2M) != 0)
            {
                n += 1;
                if (slot.flags & RMAP_FLAG_ANON) != 0 {
                    if (slot.flags & RMAP_FLAG_HUGE_2M) != 0 {
                        anon_2m += 1;
                    } else {
                        anon_4k += 1;
                    }
                }
            }
            cur = slot.hash_next;
        }
        (n, anon_4k, anon_2m, shard_overflow)
    }
}

#[repr(align(64))]
struct AlignedRmapShard(Mutex<RmapShard>);

impl AlignedRmapShard {
    const fn new() -> Self {
        Self(Mutex::new(RmapShard::new()))
    }
}

#[inline]
fn with_shard_lock<R>(shard: &AlignedRmapShard, f: impl FnOnce(&mut RmapShard) -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        let mut guard = shard.0.lock();
        f(&mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = shard.0.lock();
            f(&mut guard)
        })
    }
}

#[inline]
fn with_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        f()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
}

/// Lock one or two shards in strictly ascending shard-index order (deadlock-free),
/// assuming local interrupts are already disabled by the caller.
#[inline]
fn with_two_shard_locks_irqs_disabled<R>(
    shards: &[AlignedRmapShard; RMAP_SHARDS],
    idx_a: usize,
    idx_b: usize,
    f: impl FnOnce(&mut RmapShard, Option<&mut RmapShard>) -> R,
) -> R {
    if idx_a == idx_b {
        let mut ga = shards[idx_a].0.lock();
        f(&mut ga, None)
    } else if idx_a < idx_b {
        let mut ga = shards[idx_a].0.lock();
        let mut gb = shards[idx_b].0.lock();
        f(&mut ga, Some(&mut gb))
    } else {
        let mut gb = shards[idx_b].0.lock();
        let mut ga = shards[idx_a].0.lock();
        f(&mut ga, Some(&mut gb))
    }
}

/// Lock one or two shards in strictly ascending shard-index order (deadlock-free)
/// with local interrupts disabled, passing `(shard_a, Some(shard_b))` when
/// `idx_a != idx_b` or `(shard_a, None)` when both addresses hash to the same shard.
#[inline]
fn with_two_shard_locks<R>(
    shards: &[AlignedRmapShard; RMAP_SHARDS],
    idx_a: usize,
    idx_b: usize,
    f: impl FnOnce(&mut RmapShard, Option<&mut RmapShard>) -> R,
) -> R {
    with_irqs_disabled(|| with_two_shard_locks_irqs_disabled(shards, idx_a, idx_b, f))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_lru_after_insert_locked(
    phys_aligned: u64,
    huge_head: u64,
    pub_flags: u8,
    had_huge_before: bool,
    had_accounted_4k_before: bool,
    meta_phys: Option<&AtomicU64>,
    meta_head: Option<&AtomicU64>,
    phys_shard: &mut RmapShard,
    head_opt: Option<&mut RmapShard>,
    mark_accessed: bool,
) -> Option<bool> {
    if phys_aligned == huge_head {
        let has_huge_after = match meta_head {
            Some(m) => meta_has_anon_2m(m),
            None => phys_shard.has_anon_huge_2m(huge_head),
        };
        let has_4k_after = match meta_phys {
            Some(m) => meta_has_anon_4k(m),
            None => phys_shard.has_anon_4k(huge_head),
        };
        if !had_huge_before && has_huge_after {
            let credit = if had_accounted_4k_before {
                match meta_phys {
                    Some(m) => meta_set_accounted_4k(m, false),
                    None => phys_shard.set_accounted_4k(huge_head, false),
                }
                511
            } else {
                512
            };
            crate::reclaim::lru_anon_account_add_sync(huge_head, true, false, credit);
            return Some(false);
        } else if had_huge_before && has_huge_after {
            if had_accounted_4k_before {
                match meta_phys {
                    Some(m) => meta_set_accounted_4k(m, false),
                    None => phys_shard.set_accounted_4k(huge_head, false),
                }
                crate::reclaim::lru_anon_account_remove_sync(huge_head, 1);
            }
            if mark_accessed && (pub_flags & RMAP_FLAG_ANON) != 0 {
                let _ = crate::reclaim::lru_mark_accessed_sync(huge_head);
            }
        } else if had_huge_before && !has_huge_after {
            if has_4k_after {
                match meta_phys {
                    Some(m) => meta_set_accounted_4k(m, true),
                    None => phys_shard.set_accounted_4k(huge_head, true),
                }
            }
            let was_active = crate::reclaim::lru_demote_huge_head_sync(huge_head, has_4k_after);
            return Some(was_active);
        } else if !had_accounted_4k_before && has_4k_after {
            match meta_phys {
                Some(m) => meta_set_accounted_4k(m, true),
                None => phys_shard.set_accounted_4k(phys_aligned, true),
            }
            crate::reclaim::lru_anon_account_add_sync(phys_aligned, false, false, 1);
        } else if had_accounted_4k_before && has_4k_after {
            if meta_phys.is_none() {
                phys_shard.set_accounted_4k(phys_aligned, true);
            }
            if mark_accessed {
                let _ = crate::reclaim::lru_mark_accessed_sync(phys_aligned);
            }
        } else if had_accounted_4k_before && !has_4k_after {
            match meta_phys {
                Some(m) => meta_set_accounted_4k(m, false),
                None => phys_shard.set_accounted_4k(phys_aligned, false),
            }
            crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
        }
    } else {
        let huge_covered = match meta_head {
            Some(m) => meta_has_anon_2m(m),
            None => match head_opt {
                Some(head_shard) => head_shard.has_anon_huge_2m(huge_head),
                None => phys_shard.has_anon_huge_2m(huge_head),
            },
        };
        let has_4k_after = match meta_phys {
            Some(m) => meta_has_anon_4k(m),
            None => phys_shard.has_anon_4k(phys_aligned),
        };
        if huge_covered {
            if had_accounted_4k_before {
                match meta_phys {
                    Some(m) => meta_set_accounted_4k(m, false),
                    None => phys_shard.set_accounted_4k(phys_aligned, false),
                }
                crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
            }
            if mark_accessed && (pub_flags & RMAP_FLAG_ANON) != 0 {
                let _ = crate::reclaim::lru_mark_accessed_sync(huge_head);
            }
        } else if !had_accounted_4k_before && has_4k_after {
            match meta_phys {
                Some(m) => meta_set_accounted_4k(m, true),
                None => phys_shard.set_accounted_4k(phys_aligned, true),
            }
            crate::reclaim::lru_anon_account_add_sync(phys_aligned, false, false, 1);
        } else if had_accounted_4k_before && has_4k_after {
            if meta_phys.is_none() {
                phys_shard.set_accounted_4k(phys_aligned, true);
            }
            if mark_accessed {
                let _ = crate::reclaim::lru_mark_accessed_sync(phys_aligned);
            }
        } else if had_accounted_4k_before && !has_4k_after {
            match meta_phys {
                Some(m) => meta_set_accounted_4k(m, false),
                None => phys_shard.set_accounted_4k(phys_aligned, false),
            }
            crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
        }
    }
    None
}

/// Record a reverse-mapping insertion into `phys_shard` and update per-frame
/// `ANON_MAPCOUNT` metadata.
///
/// Contract: production callers install one hardware PTE and call `rmap_add`
/// once (never retrying on `false`). For resilience against explicit retries,
/// `overflow_cache` deduplicates retries idempotently up to
/// `RMAP_OVERFLOW_CACHE_PER_SHARD` entries per shard. Once `overflow_cache`
/// itself saturates (`META_FLAG_UNTRACKED_ANON`, `META_FLAG_UNTRACKED_FILE_4K`,
/// or `META_FLAG_UNTRACKED_FILE_2M`), retrying an uncached tuple conservatively
/// increments the anonymous count until authoritative `rmap_remove_all_for_frame`
/// or physical frame release (`rmap_reconcile_frame_on_free`) clears any
/// residual accounting.
#[allow(clippy::too_many_arguments)]
#[inline]
fn record_insert_into_shard_and_meta(
    phys_shard: &mut RmapShard,
    phys_aligned: u64,
    huge_head: u64,
    as_id: u64,
    va_aligned: usize,
    pub_flags: u8,
    is_split_head: bool,
    meta_phys: Option<&AtomicU64>,
) -> Result<Option<u8>, ()> {
    let insert_res = phys_shard.insert_with_prev(phys_aligned, as_id, va_aligned, pub_flags);
    if let Some(m) = meta_phys {
        let inferred_split_old_2m = |shard: &RmapShard, slot: &AtomicU64| -> i32 {
            // Only infer a 2 MiB -> 4 KiB anonymous transition for an uncached
            // split head when an anonymous mapping previously saturated past
            // `overflow_cache`, NO 2 MiB file-backed mapping on this head ever
            // became uncached (mixed uncached anon+file 2 MiB splits stay
            // conservative), and `anon_2m` stays strictly above all tracked +
            // overflow-cached anonymous 2 MiB aliases.
            if is_split_head
                && (pub_flags & RMAP_FLAG_ANON) != 0
                && meta_has_untracked_anon(slot)
                && !meta_has_untracked_file_2m(slot)
                && meta_anon_2m_count(slot) > shard.count_known_anon_2m(phys_aligned)
            {
                1
            } else {
                0
            }
        };
        let (new_4k, new_2m) = flag_anon_class(phys_aligned, huge_head, pub_flags);
        let (old_4k, old_2m) = match insert_res {
            Ok(Some(prev_flags)) => flag_anon_class(phys_aligned, huge_head, prev_flags),
            Ok(None) => {
                // If this tuple previously overflowed into `overflow_cache`,
                // promote it into the newly allocated main slot without
                // double-counting anonymous residency.
                if let Some(prev_ovf_flags) =
                    phys_shard.remove_overflow_entry(phys_aligned, as_id, va_aligned)
                {
                    flag_anon_class(phys_aligned, huge_head, prev_ovf_flags)
                } else {
                    (0, inferred_split_old_2m(phys_shard, m))
                }
            }
            Err(()) => {
                record_insert_overflow(phys_aligned, huge_head, pub_flags, m);
                match phys_shard.insert_overflow_entry(phys_aligned, as_id, va_aligned, pub_flags) {
                    Ok(Some(prev_ovf_flags)) => {
                        flag_anon_class(phys_aligned, huge_head, prev_ovf_flags)
                    }
                    Ok(None) => (0, inferred_split_old_2m(phys_shard, m)),
                    Err(()) => {
                        // Evaluate pre-existing untracked-anon state BEFORE
                        // recording the new uncached 4 KiB split leaf so an
                        // uncached split cannot satisfy its own precondition.
                        let old_2m = inferred_split_old_2m(phys_shard, m);
                        record_untracked_overflow(phys_aligned, huge_head, pub_flags, m);
                        (0, old_2m)
                    }
                }
            }
        };
        meta_adjust_counts(m, new_4k - old_4k, new_2m - old_2m);
    }
    insert_res
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn remove_one_locked(
    phys_aligned: u64,
    huge_head: u64,
    as_id: u64,
    va_aligned: usize,
    is_huge_hint: bool,
    verified_anon_fallback: bool,
    sync_global_lru: bool,
    meta_phys: Option<&AtomicU64>,
    meta_head: Option<&AtomicU64>,
    phys_shard: &mut RmapShard,
) -> (RemoveOutcome, Option<bool>) {
    let had_huge_before = if phys_aligned == huge_head {
        match meta_head {
            Some(m) => meta_has_anon_2m(m),
            None => phys_shard.has_anon_huge_2m(huge_head),
        }
    } else {
        false
    };
    let had_accounted_4k_before = match meta_phys {
        Some(m) => meta_has_accounted_4k(m),
        None => phys_shard.has_accounted_4k(phys_aligned),
    };
    let mut overflow_anon_debited = false;
    let outcome = match phys_shard.remove(phys_aligned, as_id, va_aligned) {
        RemoveResult::Removed { flags } => {
            if let Some(m) = meta_phys {
                let (d4, d2) =
                    flag_anon_class(phys_aligned, huge_head, flags & RMAP_PUBLIC_FLAG_MASK);
                meta_adjust_counts(m, -d4, -d2);
            }
            RemoveOutcome::RemovedMain(flags)
        }
        RemoveResult::Missing {
            tracked_anon_4k,
            tracked_anon_2m,
        } => {
            if let Some(m) = meta_phys {
                match phys_shard.remove_overflow_entry_checked(phys_aligned, as_id, va_aligned) {
                    RemoveResult::Removed { flags: ovf_flags } => {
                        // Exact match in the shard's overflow-identity cache: debit
                        // strictly according to the recorded mapping class (anon vs
                        // file, 4 KiB vs 2 MiB) while keeping sticky overflow bits
                        // set until exclusive physical frame release.
                        let (d4, d2) = flag_anon_class(phys_aligned, huge_head, ovf_flags);
                        if d4 != 0 || d2 != 0 {
                            meta_adjust_counts(m, -d4, -d2);
                            overflow_anon_debited = true;
                        }
                        RemoveOutcome::RemovedOverflow(ovf_flags)
                    }
                    RemoveResult::Missing {
                        tracked_anon_4k: cached_anon_4k,
                        tracked_anon_2m: cached_anon_2m,
                    } => {
                        let known_anon_4k = tracked_anon_4k.saturating_add(cached_anon_4k);
                        let known_anon_2m = tracked_anon_2m.saturating_add(cached_anon_2m);
                        if verified_anon_fallback && meta_has_untracked_anon(m) {
                            // Debit an uncached live-PTE teardown ONLY when:
                            // 1. An anonymous mapping on this frame actually saturated
                            //    both main slots and `overflow_cache` (`UNTRACKED_ANON`),
                            // 2. NO non-anonymous (file) mapping of the same granularity
                            //    ever became uncached on this frame (proving any uncached
                            //    live PTE of this frame is anonymous; mixed anon+file
                            //    uncached saturation stays conservative until release), and
                            // 3. The count remains strictly above all known tracked +
                            //    overflow-cached anonymous aliases.
                            if is_huge_hint && phys_aligned == huge_head {
                                if !meta_has_untracked_file_2m(m)
                                    && meta_anon_2m_count(m) > known_anon_2m
                                {
                                    meta_adjust_counts(m, 0, -1);
                                    overflow_anon_debited = true;
                                }
                            } else if !meta_has_untracked_file_4k(m)
                                && meta_anon_4k_count(m) > known_anon_4k
                            {
                                meta_adjust_counts(m, -1, 0);
                                overflow_anon_debited = true;
                            }
                        }
                        RemoveOutcome::Missing
                    }
                }
            } else {
                RemoveOutcome::Missing
            }
        }
    };
    let mut reconcile_after: Option<bool> = None;
    if sync_global_lru && (outcome.is_removed() || overflow_anon_debited) {
        if phys_aligned == huge_head {
            let has_huge_after = match meta_head {
                Some(m) => meta_has_anon_2m(m),
                None => phys_shard.has_anon_huge_2m(huge_head),
            };
            let has_4k_after = match meta_phys {
                Some(m) => meta_has_anon_4k(m),
                None => phys_shard.has_anon_4k(huge_head),
            };
            if had_huge_before && !has_huge_after {
                if has_4k_after {
                    match meta_phys {
                        Some(m) => meta_set_accounted_4k(m, true),
                        None => phys_shard.set_accounted_4k(huge_head, true),
                    }
                }
                let was_active = crate::reclaim::lru_demote_huge_head_sync(huge_head, has_4k_after);
                reconcile_after = Some(was_active);
            } else if !has_huge_after && had_accounted_4k_before && !has_4k_after {
                if let Some(m) = meta_phys {
                    meta_set_accounted_4k(m, false);
                }
                crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
            }
        } else {
            let has_4k_after = match meta_phys {
                Some(m) => meta_has_anon_4k(m),
                None => phys_shard.has_anon_4k(phys_aligned),
            };
            if had_accounted_4k_before && !has_4k_after {
                if let Some(m) = meta_phys {
                    meta_set_accounted_4k(m, false);
                }
                crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
            }
        }
    }
    (outcome, reconcile_after)
}

/// Packed `split_state` layout: lower 16 bits hold the count of active
/// concurrent `split_huge_2m` writers, upper 48 bits hold a monotonic split
/// generation incremented on every writer entry and exit. Unlike an odd/even
/// seqlock counter, two overlapping writers keep `active == 2 != 0` so checked
/// readers never mistake an overlapping multi-writer window for a quiescent
/// even sequence.
const SPLIT_ACTIVE_MASK: u64 = 0xffff;
const SPLIT_GEN_INC: u64 = 1u64 << 16;

struct SplitWriterGuard<'a>(&'a AtomicU64);

impl<'a> SplitWriterGuard<'a> {
    #[inline]
    fn enter(state: &'a AtomicU64) -> Self {
        let prev = state.fetch_add(SPLIT_GEN_INC | 1, Ordering::SeqCst);
        debug_assert!((prev & SPLIT_ACTIVE_MASK) < SPLIT_ACTIVE_MASK);
        Self(state)
    }
}

impl Drop for SplitWriterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        // Adding `(SPLIT_GEN_INC - 1)` increments the upper generation by 1 and
        // decrements the active writer count (guaranteed >= 1) by 1 atomically.
        self.0.fetch_add(SPLIT_GEN_INC - 1, Ordering::SeqCst);
    }
}

/// Sharded O(1) physical reverse-mapping table.
pub struct RmapTable {
    shards: [AlignedRmapShard; RMAP_SHARDS],
    /// Packed `(generation << 16) | active_writers` counter updated across
    /// 2 MiB -> 512 × 4 KiB splits so checked interior-frame lookups detect any
    /// overlapping single- or multi-CPU split and retry or report `incomplete`.
    split_state: AtomicU64,
    active_entries: AtomicUsize,
    inserts: AtomicU64,
    removals: AtomicU64,
    lookups: AtomicU64,
    overflow_drops: AtomicU64,
    /// `false` (zero-valued, preserving `.bss` placement) for the global kernel
    /// table (`KERNEL_RMAP`) which owns global `ANON_MAPCOUNT` metadata; `true`
    /// for standalone `RmapTable` instances so they never read or mutate
    /// unrelated global frame metadata.
    standalone: bool,
}

impl RmapTable {
    /// Construct the global kernel `RmapTable` (all-zero representation so
    /// `KERNEL_RMAP` resides completely in `.bss`).
    const fn new_kernel() -> Self {
        Self {
            shards: [const { AlignedRmapShard::new() }; RMAP_SHARDS],
            split_state: AtomicU64::new(0),
            active_entries: AtomicUsize::new(0),
            inserts: AtomicU64::new(0),
            removals: AtomicU64::new(0),
            lookups: AtomicU64::new(0),
            overflow_drops: AtomicU64::new(0),
            standalone: false,
        }
    }

    /// Construct an isolated standalone `RmapTable` that does not read or
    /// mutate global `ANON_MAPCOUNT` metadata or `GLOBAL_LRU`.
    pub const fn new() -> Self {
        Self {
            shards: [const { AlignedRmapShard::new() }; RMAP_SHARDS],
            split_state: AtomicU64::new(0),
            active_entries: AtomicUsize::new(0),
            inserts: AtomicU64::new(0),
            removals: AtomicU64::new(0),
            lookups: AtomicU64::new(0),
            overflow_drops: AtomicU64::new(0),
            standalone: true,
        }
    }

    /// Heap-allocate an isolated standalone `RmapTable` shard-by-shard so
    /// hosted unit test threads (2 MiB default stack) never stage the full
    /// 1 MiB table on their stack.
    #[cfg(test)]
    fn new_boxed() -> alloc::boxed::Box<Self> {
        Self::new_boxed_with_mode(true)
    }

    /// Heap-allocate a test `RmapTable` participating in the active thread-local
    /// `ANON_MAPCOUNT` zone and `GLOBAL_LRU` (matching `KERNEL_RMAP` semantics).
    #[cfg(test)]
    fn new_boxed_with_global_meta() -> alloc::boxed::Box<Self> {
        Self::new_boxed_with_mode(false)
    }

    #[cfg(test)]
    fn new_boxed_with_mode(standalone: bool) -> alloc::boxed::Box<Self> {
        let mut boxed = alloc::boxed::Box::<Self>::new_uninit();
        let ptr = boxed.as_mut_ptr();
        // SAFETY: Every field of `RmapTable` is initialized exactly once before `assume_init`.
        unsafe {
            let shards_ptr = core::ptr::addr_of_mut!((*ptr).shards) as *mut AlignedRmapShard;
            for i in 0..RMAP_SHARDS {
                shards_ptr.add(i).write(AlignedRmapShard::new());
            }
            core::ptr::addr_of_mut!((*ptr).split_state).write(AtomicU64::new(0));
            core::ptr::addr_of_mut!((*ptr).active_entries).write(AtomicUsize::new(0));
            core::ptr::addr_of_mut!((*ptr).inserts).write(AtomicU64::new(0));
            core::ptr::addr_of_mut!((*ptr).removals).write(AtomicU64::new(0));
            core::ptr::addr_of_mut!((*ptr).lookups).write(AtomicU64::new(0));
            core::ptr::addr_of_mut!((*ptr).overflow_drops).write(AtomicU64::new(0));
            core::ptr::addr_of_mut!((*ptr).standalone).write(standalone);
            boxed.assume_init()
        }
    }

    #[inline]
    fn meta_slot_for(
        &self,
        phys_aligned: u64,
        allow_global_meta: bool,
    ) -> Option<&'static AtomicU64> {
        if self.standalone || !allow_global_meta {
            None
        } else {
            crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
        }
    }

    #[inline]
    fn shard_idx(phys_addr: u64) -> usize {
        let pfn = phys_addr >> 12;
        ((pfn ^ (pfn >> 7)) as usize) & (RMAP_SHARDS - 1)
    }

    #[inline]
    fn shard_for(&self, phys_addr: u64) -> &AlignedRmapShard {
        &self.shards[Self::shard_idx(phys_addr)]
    }

    /// Reconcile interior 4 KiB subpages inside 2 MiB block `huge_head` against
    /// `GLOBAL_LRU` batched per `RmapShard` (`RMAP_SHARDS` shard locks instead of
    /// 511 individual double-shard + `GLOBAL_LRU` lock acquisitions).
    fn reconcile_block_subpages_lru(&self, huge_head: u64, active_hint: bool) {
        let base_aligned = huge_head & !0x1f_ffff;
        let idx_head = Self::shard_idx(base_aligned);
        let meta_head = self.meta_slot_for(base_aligned, true);

        // Batch reconciliation per `RmapShard` (`RMAP_SHARDS` shards total instead
        // of 511 separate double-shard + `GLOBAL_LRU` lock acquisitions), calling
        // `lru_anon_account_batch_sync` ONCE per shard while holding the shard
        // lock so `RmapShard -> GLOBAL_LRU` order and linearizability hold.
        for target_shard in 0..RMAP_SHARDS {
            with_two_shard_locks(
                &self.shards,
                target_shard,
                idx_head,
                |sub_shard, head_opt| {
                    let huge_covered = match meta_head {
                        Some(m) => meta_has_anon_2m(m),
                        None => match head_opt.as_deref() {
                            Some(head_shard) => head_shard.has_anon_huge_2m(base_aligned),
                            None => sub_shard.has_anon_huge_2m(base_aligned),
                        },
                    };
                    let mut add_buf = [0u64; crate::reclaim::ANON_BATCH_ADD_MAX];
                    let mut add_len = 0usize;
                    let mut rem_buf = [0u64; 32];
                    let mut rem_len = 0usize;

                    for i in 1..512usize {
                        let sub_phys = base_aligned + (i as u64) * 4096;
                        if Self::shard_idx(sub_phys) != target_shard {
                            continue;
                        }
                        let meta_sub = self.meta_slot_for(sub_phys, true);
                        let has_4k = match meta_sub {
                            Some(m) => meta_has_anon_4k(m),
                            None => sub_shard.has_anon_4k(sub_phys),
                        };
                        let is_accounted = match meta_sub {
                            Some(m) => meta_has_accounted_4k(m),
                            None => sub_shard.has_accounted_4k(sub_phys),
                        };
                        if huge_covered || !has_4k {
                            if is_accounted {
                                match meta_sub {
                                    Some(m) => meta_set_accounted_4k(m, false),
                                    None => sub_shard.set_accounted_4k(sub_phys, false),
                                }
                                if rem_len == rem_buf.len() {
                                    crate::reclaim::lru_anon_account_batch_sync(
                                        &add_buf[..add_len],
                                        &rem_buf[..rem_len],
                                        active_hint,
                                    );
                                    add_len = 0;
                                    rem_len = 0;
                                }
                                rem_buf[rem_len] = sub_phys;
                                rem_len += 1;
                            }
                        } else if !is_accounted {
                            match meta_sub {
                                Some(m) => meta_set_accounted_4k(m, true),
                                None => sub_shard.set_accounted_4k(sub_phys, true),
                            }
                            if add_len == add_buf.len() {
                                crate::reclaim::lru_anon_account_batch_sync(
                                    &add_buf[..add_len],
                                    &rem_buf[..rem_len],
                                    active_hint,
                                );
                                add_len = 0;
                                rem_len = 0;
                            }
                            add_buf[add_len] = sub_phys;
                            add_len += 1;
                        }
                    }

                    if add_len > 0 || rem_len > 0 {
                        crate::reclaim::lru_anon_account_batch_sync(
                            &add_buf[..add_len],
                            &rem_buf[..rem_len],
                            active_hint,
                        );
                    }
                },
            );
        }
    }

    fn add_internal(
        &self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        flags: u8,
        sync_global_lru: bool,
    ) -> Result<bool, ()> {
        self.add_or_split_head_internal(phys_addr, as_id, va, flags, false, sync_global_lru)
    }

    fn add_or_split_head_internal(
        &self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        flags: u8,
        is_split_head: bool,
        sync_global_lru: bool,
    ) -> Result<bool, ()> {
        let phys_aligned = phys_addr & !0xfff;
        let va_aligned = va & !0xfff;
        let pub_flags = flags & RMAP_PUBLIC_FLAG_MASK;
        let huge_head = phys_aligned & !0x1f_ffff;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = self.meta_slot_for(phys_aligned, sync_global_lru);
        let meta_head = self.meta_slot_for(huge_head, sync_global_lru);

        let mut reconcile_after: Option<bool> = None;
        let res = with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, head_opt| {
            let had_huge_before = if phys_aligned == huge_head {
                match meta_head {
                    Some(m) => meta_has_anon_2m(m),
                    None => phys_shard.has_anon_huge_2m(huge_head),
                }
            } else {
                false
            };
            let had_accounted_4k_before = match meta_phys {
                Some(m) => meta_has_accounted_4k(m),
                None => phys_shard.has_accounted_4k(phys_aligned),
            };
            let insert_res = record_insert_into_shard_and_meta(
                phys_shard,
                phys_aligned,
                huge_head,
                as_id,
                va_aligned,
                pub_flags,
                is_split_head,
                meta_phys,
            );
            if sync_global_lru && (insert_res.is_ok() || meta_phys.is_some()) {
                reconcile_after = sync_lru_after_insert_locked(
                    phys_aligned,
                    huge_head,
                    pub_flags,
                    had_huge_before,
                    had_accounted_4k_before,
                    meta_phys,
                    meta_head,
                    phys_shard,
                    head_opt,
                    true,
                );
            }
            insert_res.map(|prev| prev.is_none())
        });
        if let Some(active_hint) = reconcile_after {
            self.reconcile_block_subpages_lru(huge_head, active_hint);
        }
        match res {
            Ok(inserted_new) => {
                if inserted_new {
                    self.active_entries.fetch_add(1, Ordering::Relaxed);
                    self.inserts.fetch_add(1, Ordering::Relaxed);
                }
                Ok(inserted_new)
            }
            Err(()) => {
                self.overflow_drops.fetch_add(1, Ordering::Relaxed);
                Err(())
            }
        }
    }

    /// Batched parent-to-child reverse-mapping clone for `fork()`.
    ///
    /// Resolves parent backing flags (`RMAP_FLAG_ANON` / `RMAP_FLAG_FILE`,
    /// including covering 2 MiB parent entries) and inserts the child mapping
    /// inside a single `with_two_shard_locks_irqs_disabled` critical section per
    /// leaf, amortizes interrupt masking and global counter updates across
    /// 16-entry chunks, and avoids redundant `GLOBAL_LRU` access-promotion locks
    /// for frames that are already tracked in the LRU.
    fn clone_from_parent_batch_internal(
        &self,
        parent_as_id: u64,
        child_as_id: u64,
        items: &[RmapCloneItem],
        sync_global_lru: bool,
    ) {
        const CHUNK: usize = 16;
        for chunk in items.chunks(CHUNK) {
            let mut inserted_new = 0usize;
            let mut overflowed = 0u64;
            let mut reconcile_pending = [(0u64, false); CHUNK];
            let mut reconcile_len = 0usize;

            with_irqs_disabled(|| {
                for item in chunk {
                    let phys_aligned = item.phys_addr & !0xfff;
                    let va_aligned = item.va & !0xfff;
                    let huge_head = phys_aligned & !0x1f_ffff;
                    let idx_phys = Self::shard_idx(phys_aligned);
                    let idx_head = Self::shard_idx(huge_head);
                    let meta_phys = self.meta_slot_for(phys_aligned, sync_global_lru);
                    let meta_head = self.meta_slot_for(huge_head, sync_global_lru);

                    let (res, rec) = with_two_shard_locks_irqs_disabled(
                        &self.shards,
                        idx_phys,
                        idx_head,
                        |phys_shard, head_opt| {
                            let parent_flags = phys_shard
                                .lookup_flags(phys_aligned, parent_as_id, va_aligned)
                                .or_else(|| {
                                    let sub_off = (phys_aligned - huge_head) as usize;
                                    if sub_off != 0 && va_aligned >= sub_off {
                                        let huge_va = va_aligned - sub_off;
                                        if (huge_va & 0x1f_ffff) == 0 {
                                            let huge_flags = match head_opt.as_deref() {
                                                Some(head_shard) => head_shard.lookup_flags(
                                                    huge_head,
                                                    parent_as_id,
                                                    huge_va,
                                                ),
                                                None => phys_shard.lookup_flags(
                                                    huge_head,
                                                    parent_as_id,
                                                    huge_va,
                                                ),
                                            };
                                            return huge_flags
                                                .filter(|&f| (f & RMAP_FLAG_HUGE_2M) != 0);
                                        }
                                    }
                                    None
                                });
                            let backing = parent_flags
                                .map(|pf| pf & (RMAP_FLAG_ANON | RMAP_FLAG_FILE))
                                .filter(|&b| b != 0)
                                .unwrap_or_else(|| {
                                    if item.check_anon_fallback {
                                        let has_anon_4k = match meta_phys {
                                            Some(mp) => meta_has_anon_4k(mp),
                                            None => phys_shard.has_anon_4k(phys_aligned),
                                        };
                                        let has_anon_2m = match meta_head {
                                            Some(mh) => meta_has_anon_2m(mh),
                                            None => match head_opt.as_deref() {
                                                Some(hs) => hs.has_anon_huge_2m(huge_head),
                                                None => phys_shard.has_anon_huge_2m(huge_head),
                                            },
                                        };
                                        if has_anon_4k || has_anon_2m {
                                            return RMAP_FLAG_ANON;
                                        }
                                    }
                                    item.fallback_backing & (RMAP_FLAG_ANON | RMAP_FLAG_FILE)
                                });
                            let pub_flags = (backing | item.extra_flags) & RMAP_PUBLIC_FLAG_MASK;

                            let had_huge_before = if phys_aligned == huge_head {
                                match meta_head {
                                    Some(m) => meta_has_anon_2m(m),
                                    None => phys_shard.has_anon_huge_2m(huge_head),
                                }
                            } else {
                                false
                            };
                            let had_accounted_4k_before = match meta_phys {
                                Some(m) => meta_has_accounted_4k(m),
                                None => phys_shard.has_accounted_4k(phys_aligned),
                            };
                            let insert_res = record_insert_into_shard_and_meta(
                                phys_shard,
                                phys_aligned,
                                huge_head,
                                child_as_id,
                                va_aligned,
                                pub_flags,
                                false,
                                meta_phys,
                            );
                            let rec =
                                if sync_global_lru && (insert_res.is_ok() || meta_phys.is_some()) {
                                    sync_lru_after_insert_locked(
                                        phys_aligned,
                                        huge_head,
                                        pub_flags,
                                        had_huge_before,
                                        had_accounted_4k_before,
                                        meta_phys,
                                        meta_head,
                                        phys_shard,
                                        head_opt,
                                        false,
                                    )
                                } else {
                                    None
                                };
                            (insert_res.map(|prev| prev.is_none()), rec)
                        },
                    );
                    if let Some(active_hint) = rec {
                        reconcile_pending[reconcile_len] = (huge_head, active_hint);
                        reconcile_len += 1;
                    }
                    match res {
                        Ok(true) => inserted_new += 1,
                        Ok(false) => {}
                        Err(()) => overflowed += 1,
                    }
                }
            });

            for &(huge_head, active_hint) in &reconcile_pending[..reconcile_len] {
                self.reconcile_block_subpages_lru(huge_head, active_hint);
            }
            if inserted_new > 0 {
                self.active_entries
                    .fetch_add(inserted_new, Ordering::Relaxed);
                self.inserts
                    .fetch_add(inserted_new as u64, Ordering::Relaxed);
            }
            if overflowed > 0 {
                self.overflow_drops.fetch_add(overflowed, Ordering::Relaxed);
            }
        }
    }

    fn remove_batch_4k_internal(
        &self,
        as_id: u64,
        phys_addrs: &[u64],
        vas: &[usize],
        sync_global_lru: bool,
    ) -> usize {
        self.remove_batch_4k_with_policy_internal(as_id, phys_addrs, vas, false, sync_global_lru)
    }

    fn remove_batch_4k_with_policy_internal(
        &self,
        as_id: u64,
        phys_addrs: &[u64],
        vas: &[usize],
        verified_anon_fallback: bool,
        sync_global_lru: bool,
    ) -> usize {
        const CHUNK: usize = 16;
        let len = phys_addrs.len().min(vas.len());
        let mut total_removed = 0usize;
        let mut offset = 0usize;
        while offset < len {
            let end = (offset + CHUNK).min(len);
            let mut chunk_removed_main = 0usize;
            let mut chunk_removed_total = 0usize;
            let mut reconcile_pending = [(0u64, false); CHUNK];
            let mut reconcile_len = 0usize;

            with_irqs_disabled(|| {
                for i in offset..end {
                    let phys_aligned = phys_addrs[i] & !0xfff;
                    let va_aligned = vas[i] & !0xfff;
                    let huge_head = phys_aligned & !0x1f_ffff;
                    let idx_phys = Self::shard_idx(phys_aligned);
                    let idx_head = Self::shard_idx(huge_head);
                    let meta_phys = self.meta_slot_for(phys_aligned, sync_global_lru);
                    let meta_head = self.meta_slot_for(huge_head, sync_global_lru);

                    let (rem, rec) = with_two_shard_locks_irqs_disabled(
                        &self.shards,
                        idx_phys,
                        idx_head,
                        |phys_shard, _head_opt| {
                            remove_one_locked(
                                phys_aligned,
                                huge_head,
                                as_id,
                                va_aligned,
                                false,
                                verified_anon_fallback,
                                sync_global_lru,
                                meta_phys,
                                meta_head,
                                phys_shard,
                            )
                        },
                    );
                    if let Some(active_hint) = rec {
                        reconcile_pending[reconcile_len] = (huge_head, active_hint);
                        reconcile_len += 1;
                    }
                    if rem.is_removed() {
                        chunk_removed_total += 1;
                        if rem.is_main() {
                            chunk_removed_main += 1;
                        }
                    }
                }
            });

            for &(huge_head, active_hint) in &reconcile_pending[..reconcile_len] {
                self.reconcile_block_subpages_lru(huge_head, active_hint);
            }
            if chunk_removed_main > 0 {
                self.active_entries
                    .fetch_sub(chunk_removed_main, Ordering::Relaxed);
            }
            if chunk_removed_total > 0 {
                self.removals
                    .fetch_add(chunk_removed_total as u64, Ordering::Relaxed);
                total_removed += chunk_removed_total;
            }
            offset = end;
        }
        total_removed
    }

    fn remove_internal(
        &self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        is_huge_hint: bool,
        sync_global_lru: bool,
    ) -> Option<u8> {
        self.remove_with_policy_internal(phys_addr, as_id, va, is_huge_hint, false, sync_global_lru)
    }

    fn remove_with_policy_internal(
        &self,
        phys_addr: u64,
        as_id: u64,
        va: usize,
        is_huge_hint: bool,
        verified_anon_fallback: bool,
        sync_global_lru: bool,
    ) -> Option<u8> {
        let phys_aligned = phys_addr & !0xfff;
        let va_aligned = va & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = self.meta_slot_for(phys_aligned, sync_global_lru);
        let meta_head = self.meta_slot_for(huge_head, sync_global_lru);

        let (outcome, reconcile_after) =
            with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, _head_opt| {
                remove_one_locked(
                    phys_aligned,
                    huge_head,
                    as_id,
                    va_aligned,
                    is_huge_hint,
                    verified_anon_fallback,
                    sync_global_lru,
                    meta_phys,
                    meta_head,
                    phys_shard,
                )
            });
        if let Some(active_hint) = reconcile_after {
            self.reconcile_block_subpages_lru(huge_head, active_hint);
        }
        if outcome.is_main() {
            self.active_entries.fetch_sub(1, Ordering::Relaxed);
        }
        if outcome.is_removed() {
            self.removals.fetch_add(1, Ordering::Relaxed);
        }
        outcome.flags()
    }

    fn remove_all_internal(&self, phys_addr: u64, sync_global_lru: bool) -> (usize, bool) {
        let phys_aligned = phys_addr & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = self.meta_slot_for(phys_aligned, sync_global_lru);
        let meta_head = self.meta_slot_for(huge_head, sync_global_lru);

        let mut reconcile_after: Option<bool> = None;
        let (removed_main, removed_overflow, had_anon) =
            with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, _head_opt| {
                let had_huge_before = if phys_aligned == huge_head {
                    match meta_head {
                        Some(m) => meta_has_anon_2m(m),
                        None => phys_shard.has_anon_huge_2m(huge_head),
                    }
                } else {
                    false
                };
                let had_accounted_4k_before = match meta_phys {
                    Some(m) => meta_has_accounted_4k(m),
                    None => phys_shard.has_accounted_4k(phys_aligned),
                };
                let (removed_main, removed_overflow, had_anon) =
                    phys_shard.remove_all_for_frame(phys_aligned);
                if let Some(m) = meta_phys {
                    m.store(0, Ordering::Release);
                }
                if sync_global_lru {
                    if phys_aligned == huge_head && had_huge_before {
                        let was_active =
                            crate::reclaim::lru_demote_huge_head_sync(huge_head, false);
                        reconcile_after = Some(was_active);
                    } else if had_accounted_4k_before {
                        crate::reclaim::lru_anon_account_remove_sync(phys_aligned, 1);
                    }
                }
                (removed_main, removed_overflow, had_anon)
            });
        if let Some(active_hint) = reconcile_after {
            self.reconcile_block_subpages_lru(huge_head, active_hint);
        }
        let removed_total = removed_main.saturating_add(removed_overflow);
        if removed_main > 0 {
            self.active_entries
                .fetch_sub(removed_main, Ordering::Relaxed);
        }
        if removed_total > 0 {
            self.removals
                .fetch_add(removed_total as u64, Ordering::Relaxed);
        }
        (removed_total, had_anon)
    }

    /// Record that address space `as_id` maps physical frame `phys_addr` at `va`.
    /// Returns `true` on insert or idempotent update, `false` on shard overflow.
    pub fn add(&self, phys_addr: u64, as_id: u64, va: usize, flags: u8) -> bool {
        self.add_internal(phys_addr, as_id, va, flags, false)
            .is_ok()
    }

    /// Remove the reverse mapping `(phys_addr, as_id, va)`.
    pub fn remove(&self, phys_addr: u64, as_id: u64, va: usize) -> bool {
        self.remove_internal(phys_addr, as_id, va, false, false)
            .is_some()
    }

    /// Batched parent-to-child clone helper (local table, without global LRU sync).
    pub fn clone_from_parent_batch(
        &self,
        parent_as_id: u64,
        child_as_id: u64,
        items: &[RmapCloneItem],
    ) {
        self.clone_from_parent_batch_internal(parent_as_id, child_as_id, items, false);
    }

    /// Batched 4 KiB reverse-mapping removal (local table, without global LRU sync).
    pub fn remove_batch_4k(&self, as_id: u64, phys_addrs: &[u64], vas: &[usize]) -> usize {
        self.remove_batch_4k_internal(as_id, phys_addrs, vas, false)
    }

    /// Remove all reverse mappings referencing `phys_addr` (e.g., on final frame free).
    pub fn remove_all_for_frame(&self, phys_addr: u64) -> usize {
        self.remove_all_internal(phys_addr, false).0
    }

    /// Look up the classification flags for a specific `(phys_addr, as_id, va)` mapping
    /// (checking both exact 4 KiB entry and any covering 2 MiB huge entry).
    pub fn lookup_flags(&self, phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
        let phys_aligned = phys_addr & !0xfff;
        let va_aligned = va & !0xfff;
        if let Some(flags) = with_shard_lock(self.shard_for(phys_aligned), |shard| {
            shard.lookup_flags(phys_aligned, as_id, va_aligned)
        }) {
            return Some(flags);
        }
        let huge_head = phys_aligned & !0x1f_ffff;
        let sub_off = (phys_aligned - huge_head) as usize;
        if sub_off != 0 && va_aligned >= sub_off {
            let huge_va = va_aligned - sub_off;
            if (huge_va & 0x1f_ffff) == 0 {
                if let Some(flags) = with_shard_lock(self.shard_for(huge_head), |shard| {
                    shard.lookup_flags(huge_head, as_id, huge_va)
                }) {
                    if (flags & RMAP_FLAG_HUGE_2M) != 0 {
                        return Some(flags);
                    }
                }
            }
        }
        None
    }

    fn split_huge_2m_internal(
        &self,
        base_phys: u64,
        as_id: u64,
        va_2m: usize,
        sub_flags: u8,
        sync_global_lru: bool,
    ) {
        let base_aligned = base_phys & !0x1f_ffff;
        let va_aligned = va_2m & !0x1f_ffff;
        let leaf_flags = sub_flags & !RMAP_FLAG_HUGE_2M;
        let pub_flags = leaf_flags & RMAP_PUBLIC_FLAG_MASK;
        let idx_head = Self::shard_idx(base_aligned);
        let meta_head = self.meta_slot_for(base_aligned, sync_global_lru);

        let _guard = SplitWriterGuard::enter(&self.split_state);
        // Install subpages 1..512 FIRST grouped per `RmapShard` (`RMAP_SHARDS`
        // shard locks instead of 511 individual shard-lock round-trips) while
        // `base_aligned` still holds the covering 2 MiB entry, then atomically
        // update the head entry (page 0) in place from `HUGE_2M` to `leaf_flags`.
        let mut total_inserted = 0usize;
        let mut total_overflow = 0u64;
        for target_shard in 0..RMAP_SHARDS {
            with_two_shard_locks(
                &self.shards,
                target_shard,
                idx_head,
                |phys_shard, mut head_opt| {
                    for i in 1..512usize {
                        let sub_phys = base_aligned + (i as u64) * 4096;
                        if Self::shard_idx(sub_phys) != target_shard {
                            continue;
                        }
                        let sub_va = va_aligned + i * 4096;
                        let meta_phys = self.meta_slot_for(sub_phys, sync_global_lru);
                        let had_accounted_4k_before = match meta_phys {
                            Some(m) => meta_has_accounted_4k(m),
                            None => phys_shard.has_accounted_4k(sub_phys),
                        };
                        let insert_res = record_insert_into_shard_and_meta(
                            phys_shard,
                            sub_phys,
                            base_aligned,
                            as_id,
                            sub_va,
                            pub_flags,
                            false,
                            meta_phys,
                        );
                        if sync_global_lru && (insert_res.is_ok() || meta_phys.is_some()) {
                            let _ = sync_lru_after_insert_locked(
                                sub_phys,
                                base_aligned,
                                pub_flags,
                                false,
                                had_accounted_4k_before,
                                meta_phys,
                                meta_head,
                                phys_shard,
                                head_opt.as_deref_mut(),
                                true,
                            );
                        }
                        match insert_res {
                            Ok(None) => total_inserted += 1,
                            Ok(Some(_)) => {}
                            Err(()) => total_overflow += 1,
                        }
                    }
                },
            );
        }
        if total_inserted > 0 {
            self.active_entries
                .fetch_add(total_inserted, Ordering::Relaxed);
            self.inserts
                .fetch_add(total_inserted as u64, Ordering::Relaxed);
        }
        if total_overflow > 0 {
            self.overflow_drops
                .fetch_add(total_overflow, Ordering::Relaxed);
        }
        let _ = self.add_or_split_head_internal(
            base_aligned,
            as_id,
            va_aligned,
            leaf_flags,
            true,
            sync_global_lru,
        );
    }

    /// Atomically replace a single 2 MiB huge reverse-mapping entry with 512
    /// equivalent 4 KiB entries under `split_state` protection: inserts the 512
    /// subpage entries before clearing `RMAP_FLAG_HUGE_2M` on the head entry,
    /// while tracking both active split writers and generation transitions so
    /// concurrent checked interior-frame lookups either retry cleanly or
    /// observe `incomplete = true` even when multiple CPUs split huge pages
    /// simultaneously.
    pub fn split_huge_2m(&self, base_phys: u64, as_id: u64, va_2m: usize, sub_flags: u8) {
        self.split_huge_2m_internal(base_phys, as_id, va_2m, sub_flags, false);
    }

    /// Evaluate exact-frame completeness from per-frame `ANON_MAPCOUNT` metadata
    /// when available, falling back to shard-level `shard_overflow` when
    /// per-frame metadata is absent (standalone tables or unmanaged PFNs).
    #[inline]
    fn exact_incomplete_from_meta(
        _phys_aligned: u64,
        phys_meta: Option<&AtomicU64>,
        is_huge_head: bool,
        found_anon_4k: usize,
        found_anon_2m: usize,
        shard_overflow: bool,
    ) -> bool {
        let Some(meta) = phys_meta else {
            return shard_overflow;
        };
        if meta_has_overflow_4k(meta) || found_anon_4k != meta_anon_4k_count(meta) {
            return true;
        }
        if is_huge_head && (meta_has_overflow_2m(meta) || found_anon_2m != meta_anon_2m_count(meta))
        {
            return true;
        }
        false
    }

    /// Evaluate covering 2 MiB head completeness for an interior frame (`sub_offset != 0`).
    /// Consults ONLY the head's 2 MiB overflow bit (`META_FLAG_OVERFLOW_2M`) and 2 MiB
    /// anon count so a 4 KiB overflow on the 2 MiB-aligned head never contaminates
    /// the other 511 frames.
    #[inline]
    fn covering_huge_incomplete_from_meta(
        _huge_head: u64,
        head_meta: Option<&AtomicU64>,
        found_anon_2m: usize,
        shard_overflow: bool,
    ) -> bool {
        match head_meta {
            Some(mh) => meta_has_overflow_2m(mh) || found_anon_2m != meta_anon_2m_count(mh),
            None => shard_overflow,
        }
    }

    /// Copy up to `out.len()` reverse mappings for `phys_addr` (including any
    /// covering 2 MiB huge-page mapping whose interior contains `phys_addr`) into
    /// `out`, dropping leaf shard locks before returning.
    ///
    /// For interior frames (`sub_offset != 0`), acquires both the exact-frame
    /// shard and the 2 MiB head shard together in ascending lock order so the
    /// returned snapshot and completeness verdict reflect a single consistent
    /// point in time.
    pub fn collect_for_frame_checked(
        &self,
        phys_addr: u64,
        out: &mut [RmapEntry],
    ) -> RmapCollectResult {
        let phys_aligned = phys_addr & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let sub_offset = (phys_aligned - huge_head) as usize;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = self.meta_slot_for(phys_aligned, true);
        let meta_head = if sub_offset != 0 {
            self.meta_slot_for(huge_head, true)
        } else {
            meta_phys
        };
        self.lookups.fetch_add(1, Ordering::Relaxed);

        const MAX_SPLIT_RETRIES: usize = 4;
        for _ in 0..MAX_SPLIT_RETRIES {
            let s1 = self.split_state.load(Ordering::SeqCst);
            if (s1 & SPLIT_ACTIVE_MASK) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let mut written = 0usize;
            let (total_matching, mut incomplete) = if sub_offset == 0 {
                with_shard_lock(&self.shards[idx_phys], |shard| {
                    let (matched, anon_4k, anon_2m, shard_ovf) = shard.collect_matching(
                        phys_aligned,
                        phys_aligned,
                        0,
                        false,
                        out,
                        &mut written,
                    );
                    let inc = Self::exact_incomplete_from_meta(
                        phys_aligned,
                        meta_phys,
                        true,
                        anon_4k,
                        anon_2m,
                        shard_ovf,
                    );
                    (matched, inc)
                })
            } else {
                with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, head_opt| {
                    let (exact_matched, anon_4k, anon_2m, exact_ovf) = phys_shard.collect_matching(
                        phys_aligned,
                        phys_aligned,
                        0,
                        false,
                        out,
                        &mut written,
                    );
                    let exact_inc = Self::exact_incomplete_from_meta(
                        phys_aligned,
                        meta_phys,
                        false,
                        anon_4k,
                        anon_2m,
                        exact_ovf,
                    );
                    let head_shard: &RmapShard = match head_opt.as_deref() {
                        Some(hs) => hs,
                        None => phys_shard,
                    };
                    let (huge_matched, _head_4k, head_anon_2m, head_ovf) = head_shard
                        .collect_matching(
                            huge_head,
                            phys_aligned,
                            sub_offset,
                            true,
                            out,
                            &mut written,
                        );
                    let huge_inc = Self::covering_huge_incomplete_from_meta(
                        huge_head,
                        meta_head,
                        head_anon_2m,
                        head_ovf,
                    );
                    (exact_matched + huge_matched, exact_inc || huge_inc)
                })
            };
            let s2 = self.split_state.load(Ordering::SeqCst);
            if s1 == s2 {
                if total_matching > out.len() {
                    incomplete = true;
                }
                return RmapCollectResult {
                    entries: written,
                    total_matching,
                    incomplete,
                };
            }
            core::hint::spin_loop();
        }

        // Concurrent huge-page split remained active across retries: surface an
        // incomplete snapshot so callers can fall back to a page-table walk.
        let mut written = 0usize;
        let total_matching = if sub_offset == 0 {
            with_shard_lock(&self.shards[idx_phys], |shard| {
                shard
                    .collect_matching(phys_aligned, phys_aligned, 0, false, out, &mut written)
                    .0
            })
        } else {
            with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, head_opt| {
                let exact_matched = phys_shard
                    .collect_matching(phys_aligned, phys_aligned, 0, false, out, &mut written)
                    .0;
                let head_shard: &RmapShard = match head_opt.as_deref() {
                    Some(hs) => hs,
                    None => phys_shard,
                };
                let huge_matched = head_shard
                    .collect_matching(huge_head, phys_aligned, sub_offset, true, out, &mut written)
                    .0;
                exact_matched + huge_matched
            })
        };
        RmapCollectResult {
            entries: written,
            total_matching,
            incomplete: true,
        }
    }

    /// Copy up to `out.len()` reverse mappings for `phys_addr` into `out` and
    /// drop leaf shard locks before returning.
    pub fn collect_for_frame(&self, phys_addr: u64, out: &mut [RmapEntry]) -> usize {
        self.collect_for_frame_checked(phys_addr, out).entries
    }

    /// Return the count of tracked mappings referencing `phys_addr` (including
    /// any covering 2 MiB huge-page entry) along with an `incomplete` flag when
    /// this frame has an untracked overflowed mapping or a concurrent huge-page
    /// split overlapped retries.
    pub fn mapping_count_checked(&self, phys_addr: u64) -> RmapCountResult {
        let phys_aligned = phys_addr & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let sub_offset = (phys_aligned - huge_head) as usize;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = self.meta_slot_for(phys_aligned, true);
        let meta_head = if sub_offset != 0 {
            self.meta_slot_for(huge_head, true)
        } else {
            meta_phys
        };
        self.lookups.fetch_add(1, Ordering::Relaxed);

        const MAX_SPLIT_RETRIES: usize = 4;
        for _ in 0..MAX_SPLIT_RETRIES {
            let s1 = self.split_state.load(Ordering::SeqCst);
            if (s1 & SPLIT_ACTIVE_MASK) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let (count, incomplete) = if sub_offset == 0 {
                with_shard_lock(&self.shards[idx_phys], |shard| {
                    let (matched, anon_4k, anon_2m, shard_ovf) =
                        shard.count_matching(phys_aligned, false);
                    let inc = Self::exact_incomplete_from_meta(
                        phys_aligned,
                        meta_phys,
                        true,
                        anon_4k,
                        anon_2m,
                        shard_ovf,
                    );
                    (matched, inc)
                })
            } else {
                with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, head_opt| {
                    let (exact_count, anon_4k, anon_2m, exact_ovf) =
                        phys_shard.count_matching(phys_aligned, false);
                    let exact_inc = Self::exact_incomplete_from_meta(
                        phys_aligned,
                        meta_phys,
                        false,
                        anon_4k,
                        anon_2m,
                        exact_ovf,
                    );
                    let head_shard: &RmapShard = match head_opt.as_deref() {
                        Some(hs) => hs,
                        None => phys_shard,
                    };
                    let (huge_count, _head_4k, head_anon_2m, head_ovf) =
                        head_shard.count_matching(huge_head, true);
                    let huge_inc = Self::covering_huge_incomplete_from_meta(
                        huge_head,
                        meta_head,
                        head_anon_2m,
                        head_ovf,
                    );
                    (exact_count + huge_count, exact_inc || huge_inc)
                })
            };
            let s2 = self.split_state.load(Ordering::SeqCst);
            if s1 == s2 {
                return RmapCountResult { count, incomplete };
            }
            core::hint::spin_loop();
        }

        let count = if sub_offset == 0 {
            with_shard_lock(&self.shards[idx_phys], |shard| {
                shard.count_matching(phys_aligned, false).0
            })
        } else {
            with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, head_opt| {
                let exact_count = phys_shard.count_matching(phys_aligned, false).0;
                let head_shard: &RmapShard = match head_opt.as_deref() {
                    Some(hs) => hs,
                    None => phys_shard,
                };
                let huge_count = head_shard.count_matching(huge_head, true).0;
                exact_count + huge_count
            })
        };
        RmapCountResult {
            count,
            incomplete: true,
        }
    }

    /// Return the count of tracked mappings referencing `phys_addr`.
    pub fn mapping_count(&self, phys_addr: u64) -> usize {
        self.mapping_count_checked(phys_addr).count
    }

    pub fn stats(&self) -> RmapStats {
        RmapStats {
            active_entries: self.active_entries.load(Ordering::Acquire),
            inserts: self.inserts.load(Ordering::Relaxed),
            removals: self.removals.load(Ordering::Relaxed),
            lookups: self.lookups.load(Ordering::Relaxed),
            overflow_drops: self.overflow_drops.load(Ordering::Relaxed),
        }
    }
}

/// Global kernel physical reverse-mapping table (`.bss`, zero heap).
static KERNEL_RMAP: RmapTable = RmapTable::new_kernel();

/// Register a reverse mapping `(phys_addr, as_id, va, flags)` in `KERNEL_RMAP`.
///
/// Contract: callers install one hardware PTE and register it once (never
/// retrying `rmap_add` when it returns `false` on shard saturation; anonymous
/// residency is still accounted in per-frame `ANON_MAPCOUNT` + `GLOBAL_LRU`,
/// and `overflow_cache` deduplicates up to `RMAP_OVERFLOW_CACHE_PER_SHARD`
/// overflowed identities per shard).
#[inline]
pub fn rmap_add(phys_addr: u64, as_id: u64, va: usize, flags: u8) -> bool {
    KERNEL_RMAP
        .add_internal(phys_addr, as_id, va, flags, true)
        .is_ok()
}

/// Conservative reverse-mapping removal for `(phys_addr, as_id, va)`.
/// Removes exact hits in the main shard or `overflow_cache` and returns `true`;
/// never debits live anonymous residency on an uncached miss.
#[inline]
pub fn rmap_remove(phys_addr: u64, as_id: u64, va: usize) -> bool {
    KERNEL_RMAP
        .remove_internal(phys_addr, as_id, va, false, true)
        .is_some()
}

/// Authoritative PTE-teardown reverse-mapping removal for a 4 KiB mapping
/// `(phys_addr, as_id, va)`.
///
/// Precondition: MUST ONLY be called immediately after atomically clearing or
/// replacing a verified live user PTE referencing `phys_addr` at `(as_id, va)`
/// (never speculatively or twice for the same PTE).
///
/// Return value: returns `true` only when a tracked main-shard or
/// `overflow_cache` identity was removed (and only such identity removals
/// increment `RmapStats.removals`). When a frame previously saturated both the
/// main shard and `overflow_cache` (`META_FLAG_UNTRACKED_ANON`), this call can
/// still debit per-frame anonymous mapcount and `GLOBAL_LRU` while returning
/// `false` — callers MUST NOT interpret `false` as permission to retry. If
/// mixed anonymous and uncached file mappings (`META_FLAG_UNTRACKED_FILE_4K`)
/// coexist on the same frame, or a 29-bit mapcount previously saturated,
/// accounting stays conservative until authoritative `rmap_remove_all_for_frame`
/// or physical frame release (`rmap_reconcile_frame_on_free`).
#[inline]
pub fn rmap_remove_pte(phys_addr: u64, as_id: u64, va: usize) -> bool {
    KERNEL_RMAP
        .remove_with_policy_internal(phys_addr, as_id, va, false, true, true)
        .is_some()
}

/// Batched parent-to-child reverse-mapping clone for `fork()` against `KERNEL_RMAP`.
#[inline]
pub fn rmap_clone_from_parent_batch(parent_as_id: u64, child_as_id: u64, items: &[RmapCloneItem]) {
    KERNEL_RMAP.clone_from_parent_batch_internal(parent_as_id, child_as_id, items, true);
}

/// Conservative batched 4 KiB reverse-mapping removal against `KERNEL_RMAP`.
#[inline]
pub fn rmap_remove_batch_4k(as_id: u64, phys_addrs: &[u64], vas: &[usize]) -> usize {
    KERNEL_RMAP.remove_batch_4k_internal(as_id, phys_addrs, vas, true)
}

/// Authoritative batched 4 KiB reverse-mapping removal for verified live-PTE
/// address-space teardown against `KERNEL_RMAP` (see [`rmap_remove_pte`]).
///
/// Return value counts removed main-shard and `overflow_cache` identities only;
/// uncached anonymous debits still update mapcount and `GLOBAL_LRU` without
/// incrementing the returned count or `RmapStats.removals`.
#[inline]
pub fn rmap_remove_pte_batch_4k(as_id: u64, phys_addrs: &[u64], vas: &[usize]) -> usize {
    KERNEL_RMAP.remove_batch_4k_with_policy_internal(as_id, phys_addrs, vas, true, true)
}

/// Conservative 2 MiB huge-page reverse-mapping removal `(base_phys, as_id, va_2m)`.
#[inline]
pub fn rmap_remove_huge_2m(base_phys: u64, as_id: u64, va_2m: usize) -> bool {
    KERNEL_RMAP
        .remove_internal(base_phys, as_id, va_2m, true, true)
        .is_some()
}

/// Authoritative PTE-teardown removal for a verified live 2 MiB huge PDE
/// `(base_phys, as_id, va_2m)` (see [`rmap_remove_pte`]; mixed uncached file
/// aliases guarded by `META_FLAG_UNTRACKED_FILE_2M` remain conservative until
/// authoritative cleanup).
#[inline]
pub fn rmap_remove_pte_huge_2m(base_phys: u64, as_id: u64, va_2m: usize) -> bool {
    KERNEL_RMAP
        .remove_with_policy_internal(base_phys, as_id, va_2m, true, true, true)
        .is_some()
}

#[inline]
pub fn rmap_split_huge_2m(base_phys: u64, as_id: u64, va_2m: usize, sub_flags: u8) {
    KERNEL_RMAP.split_huge_2m_internal(base_phys, as_id, va_2m, sub_flags, true);
}

#[inline]
pub fn rmap_remove_all_for_frame(phys_addr: u64) -> usize {
    KERNEL_RMAP.remove_all_internal(phys_addr, true).0
}

#[inline]
pub fn rmap_lookup_flags(phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
    KERNEL_RMAP.lookup_flags(phys_addr, as_id, va)
}

/// Return `true` if per-frame anonymous mapcount metadata records at least one
/// live (or conservatively retained after mixed uncached saturation / 29-bit
/// counter saturation) anonymous mapping (4 KiB or 2 MiB) for `phys_addr`, even
/// when the bounded rmap table has overflowed.
#[inline]
pub fn rmap_frame_has_anon_mapping(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    let huge_head = phys_aligned & !0x1f_ffff;
    if phys_aligned == huge_head {
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys_aligned) {
            let word = slot.load(Ordering::Acquire);
            return (word & META_ANON_4K_MASK) != 0
                || ((word >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) != 0;
        }
        return false;
    }
    let idx_phys = RmapTable::shard_idx(phys_aligned);
    let idx_head = RmapTable::shard_idx(huge_head);
    with_two_shard_locks(&KERNEL_RMAP.shards, idx_phys, idx_head, |_, _| {
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys_aligned) {
            if meta_has_anon_4k(slot) {
                return true;
            }
        }
        if let Some(head_slot) = crate::memory::anon_mapcount_slot_for_phys(huge_head) {
            if meta_has_anon_2m(head_slot) {
                return true;
            }
        }
        false
    })
}

#[inline]
pub fn rmap_collect_for_frame(phys_addr: u64, out: &mut [RmapEntry]) -> usize {
    KERNEL_RMAP.collect_for_frame(phys_addr, out)
}

#[inline]
pub fn rmap_collect_for_frame_checked(phys_addr: u64, out: &mut [RmapEntry]) -> RmapCollectResult {
    KERNEL_RMAP.collect_for_frame_checked(phys_addr, out)
}

#[inline]
pub fn rmap_mapping_count(phys_addr: u64) -> usize {
    KERNEL_RMAP.mapping_count(phys_addr)
}

#[inline]
pub fn rmap_mapping_count_checked(phys_addr: u64) -> RmapCountResult {
    KERNEL_RMAP.mapping_count_checked(phys_addr)
}

/// Return `true` if any page in `[base_phys, base_phys + pages * 4096)` has
/// non-zero per-frame `ANON_MAPCOUNT` metadata requiring shard/LRU
/// reconciliation before re-exposure. Lock-free and safe under `GLOBAL_BUDDY`.
#[inline]
pub(crate) fn rmap_frame_range_needs_reconcile(base_phys: u64, pages: usize) -> bool {
    if (base_phys & 0xfff) != 0 || pages == 0 {
        return false;
    }
    for i in 0..pages {
        let Some(offset) = (i as u64).checked_mul(4096) else {
            break;
        };
        let Some(phys) = base_phys.checked_add(offset) else {
            break;
        };
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys) {
            if slot.load(Ordering::Acquire) != 0 {
                return true;
            }
        }
    }
    false
}

/// Lock-free cleanup of sticky per-frame rmap overflow bits
/// (`META_FLAG_OVERFLOW_4K`, `META_FLAG_OVERFLOW_2M`, and untracked flags) for
/// unit tests exercising non-LRU metadata resets.
#[cfg(test)]
#[inline]
pub(crate) fn rmap_clear_frame_overflow_on_free(base_phys: u64, pages: usize) {
    if (base_phys & 0xfff) != 0 || pages == 0 {
        return;
    }
    for i in 0..pages {
        let Some(offset) = (i as u64).checked_mul(4096) else {
            break;
        };
        let Some(phys) = base_phys.checked_add(offset) else {
            break;
        };
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys) {
            let word = slot.load(Ordering::Acquire);
            if word == 0 {
                continue;
            }
            let _ = slot.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let cleared_flags = cur & !META_CLEAR_ON_FREE_FLAGS;
                let next = if meta_word_has_lru_state(cleared_flags) {
                    cleared_flags
                } else {
                    0
                };
                (next != cur).then_some(next)
            });
        }
    }
}

/// Authoritative physical-frame rmap metadata cleanup for exclusive-ownership
/// free/recycling paths that do NOT hold `GLOBAL_BUDDY` (order-0 PCP frees,
/// batch order-0 PCP frees, and HugeTLB 2 MiB recycling).
///
/// Rejects misaligned `base_phys` and `pages == 0`. On the common clean-frame
/// path (`slot == 0`), performs a single lock-free Acquire load. Whenever a
/// freed frame still carries overflow flags, overflow-cache entries, or
/// conservatively retained anonymous residency, reconciles `KERNEL_RMAP`,
/// `GLOBAL_LRU`, and `ANON_MAPCOUNT` cleanly back to zero before the frame is
/// scrubbed and re-exposed for reallocation.
#[inline]
pub(crate) fn rmap_reconcile_frame_on_free(base_phys: u64, pages: usize) {
    if (base_phys & 0xfff) != 0 || pages == 0 {
        return;
    }
    for i in 0..pages {
        let Some(offset) = (i as u64).checked_mul(4096) else {
            break;
        };
        let Some(phys) = base_phys.checked_add(offset) else {
            break;
        };
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys) {
            if slot.load(Ordering::Acquire) == 0 {
                continue;
            }
            // `remove_all_internal(phys, true)` purges tracked & overflow-cache
            // entries, zeroes `slot`, and only touches `GLOBAL_LRU` when
            // `had_huge_before || had_accounted_4k_before` is true.
            let _ = KERNEL_RMAP.remove_all_internal(phys, true);
        }
    }
}

#[inline]
pub fn rmap_stats() -> RmapStats {
    KERNEL_RMAP.stats()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Thread-local test mapcount zones still publish anonymous residency into
    // `GLOBAL_LRU`. Centralize every `rmap.rs` synthetic zone base/size and
    // assert pairwise interval disjointness at compile time so parallel tests
    // never count or evict each other's entries. (Buddy allocator tests use
    // private pools/allocators, and the HugeTLB hosted test dynamically
    // allocates synthetic 2 MiB spans serialized under `GLOBAL_LRU_TEST_LOCK`.)
    const OVERFLOW_ZONE_BASE: u64 = 0x1000_0000;
    const OVERFLOW_ZONE_PAGES: usize = 40_000;
    const BATCH_ZONE_BASE: u64 = 0x1A00_0000;
    const BATCH_ZONE_PAGES: usize = 32;
    const RECOVERY_ZONE_BASE: u64 = 0x2000_0000;
    const RECOVERY_ZONE_PAGES: usize = 40_000;
    const STICKY_ZONE_BASE: u64 = 0x4000_0000;
    const STICKY_ZONE_PAGES: usize = 40_000;
    const HUGE_SPLIT_ZONE_BASE: u64 = 0x5000_0000;
    const HUGE_SPLIT_ZONE_PAGES: usize = 40_000;
    const STANDALONE_ZONE_BASE: u64 = 0x6000_0000;
    const STANDALONE_ZONE_PAGES: usize = 40_000;
    const SATURATION_ZONE_BASE: u64 = 0x90E0_0000;
    const SATURATION_ZONE_PAGES: usize = 1536;
    const RETRY_ZONE_BASE: u64 = 0xA000_0000;
    const RETRY_ZONE_PAGES: usize = 40_000;
    const MIXED_BOUNDARY_ZONE_BASE: u64 = 0xB000_0000;
    const MIXED_BOUNDARY_ZONE_PAGES: usize = 1024;
    const GUARD_ZONE_BASE: u64 = 0xB100_0000;
    const GUARD_ZONE_PAGES: usize = 4;
    const MIXED_SPLIT_ZONE_BASE: u64 = 0xB200_0000;
    const MIXED_SPLIT_ZONE_PAGES: usize = 40_000;
    const _: () = {
        assert!(OVERFLOW_ZONE_BASE + OVERFLOW_ZONE_PAGES as u64 * 4096 <= BATCH_ZONE_BASE);
        assert!(BATCH_ZONE_BASE + BATCH_ZONE_PAGES as u64 * 4096 <= RECOVERY_ZONE_BASE);
        assert!(RECOVERY_ZONE_BASE + RECOVERY_ZONE_PAGES as u64 * 4096 <= STICKY_ZONE_BASE);
        assert!(STICKY_ZONE_BASE + STICKY_ZONE_PAGES as u64 * 4096 <= HUGE_SPLIT_ZONE_BASE);
        assert!(HUGE_SPLIT_ZONE_BASE + HUGE_SPLIT_ZONE_PAGES as u64 * 4096 <= STANDALONE_ZONE_BASE);
        assert!(STANDALONE_ZONE_BASE + STANDALONE_ZONE_PAGES as u64 * 4096 <= SATURATION_ZONE_BASE);
        assert!(SATURATION_ZONE_BASE + SATURATION_ZONE_PAGES as u64 * 4096 <= RETRY_ZONE_BASE);
        assert!(RETRY_ZONE_BASE + RETRY_ZONE_PAGES as u64 * 4096 <= MIXED_BOUNDARY_ZONE_BASE);
        assert!(
            MIXED_BOUNDARY_ZONE_BASE + MIXED_BOUNDARY_ZONE_PAGES as u64 * 4096 <= GUARD_ZONE_BASE
        );
        assert!(GUARD_ZONE_BASE + GUARD_ZONE_PAGES as u64 * 4096 <= MIXED_SPLIT_ZONE_BASE);
        assert!(MIXED_SPLIT_ZONE_BASE & 0x1f_ffff == 0);
    };

    #[test]
    fn rmap_add_dedup_collect_and_remove_multi_as_mappings() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        let table = RmapTable::new_boxed();
        let frame = 0x0020_0000u64;

        assert!(table.add(frame, 10, 0x4000_0000, RMAP_FLAG_ANON));
        assert!(table.add(frame, 20, 0x5000_0000, RMAP_FLAG_ANON | RMAP_FLAG_SHARED));
        // Duplicate `(frame, as_id, va)` updates flags idempotently without growing count.
        assert!(table.add(frame, 10, 0x4000_0000, RMAP_FLAG_ANON | RMAP_FLAG_SHARED));
        assert_eq!(table.mapping_count(frame), 2);
        assert_eq!(table.stats().active_entries, 2);

        let mut out = [RmapEntry::default(); 4];
        let n = table.collect_for_frame(frame, &mut out);
        assert_eq!(n, 2);
        assert!(out[..n].iter().any(|e| e.as_id == 10
            && e.va == 0x4000_0000
            && e.flags == (RMAP_FLAG_ANON | RMAP_FLAG_SHARED)));
        assert!(out[..n]
            .iter()
            .any(|e| e.as_id == 20 && e.va == 0x5000_0000));

        assert!(table.remove(frame, 10, 0x4000_0000));
        assert!(!table.remove(frame, 10, 0x4000_0000));
        assert_eq!(table.mapping_count(frame), 1);

        assert_eq!(table.remove_all_for_frame(frame), 1);
        assert_eq!(table.mapping_count(frame), 0);
        assert_eq!(table.stats().active_entries, 0);

        // Verify global rmap helpers synchronize anonymous residency with
        // `GLOBAL_LRU` (once per frame across shared mappings, promoted on
        // second access, and untracked only when the final anon mapping drops).
        let gframe = 0x01A0_0000u64;
        assert!(!crate::reclaim::lru_mark_accessed_sync(gframe));
        assert!(rmap_add(gframe, 1001, 0x6000_0000, RMAP_FLAG_ANON));
        assert!(crate::reclaim::lru_mark_accessed_sync(gframe));
        assert!(rmap_add(
            gframe,
            1002,
            0x6000_0000,
            RMAP_FLAG_ANON | RMAP_FLAG_SHARED
        ));
        assert!(rmap_remove(gframe, 1001, 0x6000_0000));
        // Second mapping still holds the anon frame -> stays tracked in GLOBAL_LRU.
        assert!(crate::reclaim::lru_mark_accessed_sync(gframe));
        assert!(rmap_remove(gframe, 1002, 0x6000_0000));
        // Final anon mapping removed -> untracked from GLOBAL_LRU.
        assert!(!crate::reclaim::lru_mark_accessed_sync(gframe));

        // Verify 2 MiB anonymous huge-page LRU accounting in base-page units
        // (512 pages) across fork alias, partial split, CoW replacement, and
        // huge-alias unmap without jumping or leaking counts.
        let hbase = 0x0200_0000u64;
        let cow_frame = 0x0240_0000u64;
        let count_range = || {
            let (ha, hi) = crate::reclaim::lru_anon_pages_in_range(hbase, 512);
            let (ca, ci) = crate::reclaim::lru_anon_pages_in_range(cow_frame, 1);
            (ha + ca, hi + ci)
        };
        assert_eq!(count_range(), (0, 0));

        // 1. Install one 2 MiB anonymous mapping -> 512 inactive base pages.
        assert!(rmap_add(
            hbase,
            2001,
            0x7000_0000,
            RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
        ));
        assert_eq!(count_range(), (0, 512));

        // 2. Fork alias of the same 2 MiB mapping -> still 512 (no double count).
        assert!(rmap_add(
            hbase,
            2002,
            0x7000_0000,
            RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M | RMAP_FLAG_SHARED
        ));
        let (a2, i2) = count_range();
        assert_eq!(a2 + i2, 512);

        // 3. Parent splits its 2 MiB mapping while child still maps 2 MiB -> still 512.
        rmap_split_huge_2m(hbase, 2001, 0x7000_0000, RMAP_FLAG_ANON);
        let (a3, i3) = count_range();
        assert_eq!(a3 + i3, 512);

        // 4. Parent CoW-replaces subpage #5 with a fresh 4 KiB frame -> 513.
        assert!(rmap_remove(hbase + 5 * 4096, 2001, 0x7000_0000 + 5 * 4096));
        assert!(rmap_add(
            cow_frame,
            2001,
            0x7000_0000 + 5 * 4096,
            RMAP_FLAG_ANON
        ));
        let (a4, i4) = count_range();
        assert_eq!(a4 + i4, 513);

        // 5. Child unmaps its 2 MiB alias -> subpage #5 now unmapped, 511 original
        //    subpages + 1 CoW frame remain -> 512 exact!
        assert!(rmap_remove(hbase, 2002, 0x7000_0000));
        let (a5, i5) = count_range();
        assert_eq!(a5 + i5, 512);

        // 6. Clean up all remaining parent mappings -> back to 0!
        for i in 0..512usize {
            if i != 5 {
                assert!(rmap_remove(
                    hbase + (i as u64) * 4096,
                    2001,
                    0x7000_0000 + i * 4096
                ));
            }
        }
        assert!(rmap_remove(cow_frame, 2001, 0x7000_0000 + 5 * 4096));
        assert_eq!(count_range(), (0, 0));

        // 7. Single-owner Active 2 MiB huge page split preserves exact 512 Active pages.
        assert!(rmap_add(
            hbase,
            2003,
            0x7200_0000,
            RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
        ));
        assert!(crate::reclaim::lru_mark_accessed_sync(hbase));
        assert!(crate::reclaim::lru_mark_accessed_sync(hbase));
        assert_eq!(count_range(), (512, 0));
        rmap_split_huge_2m(hbase, 2003, 0x7200_0000, RMAP_FLAG_ANON);
        assert_eq!(count_range(), (512, 0));
        for i in 0..512usize {
            assert!(rmap_remove(
                hbase + (i as u64) * 4096,
                2003,
                0x7200_0000 + i * 4096
            ));
        }
        assert_eq!(count_range(), (0, 0));
    }

    #[test]
    fn rmap_shard_overflow_fails_closed_and_reclaims_slots() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        let table = RmapTable::new_boxed();
        let frame = 0x0040_0000u64;
        for i in 0..RMAP_SLOTS_PER_SHARD {
            assert!(table.add(frame, 1, 0x1000_0000 + i * 0x1000, RMAP_FLAG_ANON));
        }
        // Shard is now saturated: next insert fails closed without panicking.
        assert!(!table.add(frame, 2, 0x9000_0000, RMAP_FLAG_ANON));
        assert_eq!(table.stats().overflow_drops, 1);
        assert_eq!(table.mapping_count(frame), RMAP_SLOTS_PER_SHARD);

        // Removing one entry frees a slot for immediate reuse.
        assert!(table.remove(frame, 1, 0x1000_0000));
        assert!(table.add(frame, 2, 0x9000_0000, RMAP_FLAG_ANON));
        assert_eq!(table.mapping_count(frame), RMAP_SLOTS_PER_SHARD);

        assert_eq!(table.remove_all_for_frame(frame), RMAP_SLOTS_PER_SHARD);
        assert_eq!(table.stats().active_entries, 0);
        // Any frame hashing to the saturated shard continues reporting `incomplete = true`
        // so callers know a registration in that shard was previously dropped.
        let chk = table.mapping_count_checked(frame);
        assert_eq!(chk.count, 0);
        assert!(chk.incomplete);
        // Interior frame sharing the saturated 2 MiB head shard also reports `incomplete = true`.
        assert!(table.mapping_count_checked(frame + 0x1000).incomplete);
        // A 2 MiB-aligned frame hashing to an untouched shard still reports `incomplete = false`.
        let untouched = 0x0060_0000u64;
        assert!(!table.mapping_count_checked(untouched).incomplete);

        // Verify per-frame anonymous mapcount metadata preserves exact anonymous
        // residency even when a shard saturates and drops rmap entries.
        const TEST_BASE: u64 = OVERFLOW_ZONE_BASE;
        const BACKING_PAGES: usize = OVERFLOW_ZONE_PAGES;
        let mut shard0_frames = alloc::vec::Vec::new();
        for p in 0..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == 0 {
                shard0_frames.push(phys);
                if shard0_frames.len() == RMAP_SLOTS_PER_SHARD + 16 {
                    break;
                }
            }
        }
        assert_eq!(shard0_frames.len(), RMAP_SLOTS_PER_SHARD + 16);

        let sat_table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |backing| {
            for (i, &phys) in shard0_frames.iter().enumerate() {
                let ok = sat_table
                    .add_internal(phys, 77, 0x3000_0000 + i * 4096, RMAP_FLAG_ANON, true)
                    .is_ok();
                if i < RMAP_SLOTS_PER_SHARD {
                    assert!(ok);
                } else {
                    assert!(!ok, "expected shard overflow past RMAP_SLOTS_PER_SHARD");
                }
            }
            assert_eq!(sat_table.stats().overflow_drops, 16);
            let (act, inact) = crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES);
            assert_eq!(act + inact, RMAP_SLOTS_PER_SHARD + 16);

            // Removing all mappings — including the 16 overflowed entries — debits
            // every frame's anon counts and GLOBAL_LRU cleanly back to zero while
            // preserving sticky `META_FLAG_OVERFLOW_4K` on the 16 overflowed frames
            // until physical frame free.
            for (i, &phys) in shard0_frames.iter().enumerate() {
                let _ = sat_table.remove_internal(phys, 77, 0x3000_0000 + i * 4096, false, true);
            }
            let (act_end, inact_end) =
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES);
            assert_eq!(act_end + inact_end, 0);
            for (i, &phys) in shard0_frames.iter().enumerate() {
                let slot = crate::memory::anon_mapcount_slot_for_phys(phys).unwrap();
                assert_eq!(meta_anon_4k_count(slot), 0);
                assert!(!meta_has_accounted_4k(slot));
                assert_eq!(meta_has_overflow_4k(slot), i >= RMAP_SLOTS_PER_SHARD);
                if i >= RMAP_SLOTS_PER_SHARD {
                    rmap_clear_frame_overflow_on_free(phys, 1);
                }
            }
            assert!(backing.iter().all(|s| s.load(Ordering::Relaxed) == 0));
        });
    }

    #[test]
    fn rmap_per_frame_completeness_recovers_after_shard_overflow() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const TEST_BASE: u64 = RECOVERY_ZONE_BASE;
        const BACKING_PAGES: usize = RECOVERY_ZONE_PAGES;
        let mut shard0_frames = alloc::vec::Vec::new();
        for p in 0..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == 0 {
                shard0_frames.push(phys);
                if shard0_frames.len() == RMAP_SLOTS_PER_SHARD + 18 {
                    break;
                }
            }
        }
        assert_eq!(shard0_frames.len(), RMAP_SLOTS_PER_SHARD + 18);

        let table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |_| {
            // 1. Saturate shard 0 past RMAP_SLOTS_PER_SHARD with 1040 anon frames.
            for (i, &phys) in shard0_frames[..RMAP_SLOTS_PER_SHARD + 16]
                .iter()
                .enumerate()
            {
                let ok = table
                    .add_internal(phys, 88, 0x4000_0000 + i * 4096, RMAP_FLAG_ANON, true)
                    .is_ok();
                assert_eq!(ok, i < RMAP_SLOTS_PER_SHARD);
            }
            assert_eq!(table.stats().overflow_drops, 16);

            // An overflowed anon frame has sticky OVERFLOW_4K + meta_anon_4k=1 > tracked=0.
            let mut out = [RmapEntry::default(); 4];
            let ovf_phys = shard0_frames[RMAP_SLOTS_PER_SHARD];
            assert!(
                table
                    .collect_for_frame_checked(ovf_phys, &mut out)
                    .incomplete
            );
            assert!(table.mapping_count_checked(ovf_phys).incomplete);

            // A tracked frame in the SAME saturated shard has tracked=1 == meta_anon_4k=1
            // and no sticky overflow -> incomplete=false (reclaim & compaction keep working).
            let tracked_phys = shard0_frames[0];
            let tracked_res = table.collect_for_frame_checked(tracked_phys, &mut out);
            assert!(!tracked_res.incomplete);
            assert_eq!(tracked_res.total_matching, 1);

            // A non-anon (file) overflow flags ONLY that frame until freed.
            let file_phys = shard0_frames[RMAP_SLOTS_PER_SHARD + 16];
            assert!(table
                .add_internal(file_phys, 88, 0x6000_0000, RMAP_FLAG_FILE, true)
                .is_err());
            assert!(
                table
                    .collect_for_frame_checked(file_phys, &mut out)
                    .incomplete
            );

            // 2. Remove every mapping in shard 0 (including the overflowed file
            //    mapping cached in `overflow_cache`). Sticky OVERFLOW_4K stays set
            //    on the overflowed frames until physical release clears it.
            for (i, &phys) in shard0_frames[..RMAP_SLOTS_PER_SHARD + 16]
                .iter()
                .enumerate()
            {
                assert!(table
                    .remove_internal(phys, 88, 0x4000_0000 + i * 4096, false, true)
                    .is_some());
            }
            assert_eq!(
                table.lookup_flags(file_phys, 88, 0x6000_0000),
                Some(RMAP_FLAG_FILE)
            );
            assert!(table
                .remove_internal(file_phys, 88, 0x6000_0000, false, true)
                .is_some());
            assert_eq!(table.lookup_flags(file_phys, 88, 0x6000_0000), None);
            assert!(
                table
                    .collect_for_frame_checked(ovf_phys, &mut out)
                    .incomplete,
                "sticky OVERFLOW_4K must remain until frame free"
            );
            for &phys in &shard0_frames[RMAP_SLOTS_PER_SHARD..RMAP_SLOTS_PER_SHARD + 17] {
                rmap_clear_frame_overflow_on_free(phys, 1);
            }
            assert!(
                !table
                    .collect_for_frame_checked(ovf_phys, &mut out)
                    .incomplete
            );
            assert!(
                !table
                    .collect_for_frame_checked(file_phys, &mut out)
                    .incomplete
            );
            assert_eq!(table.lookup_flags(file_phys, 88, 0x6000_0000), None);

            // 3. Lifetime overflow_drops stat remains > 0, yet a brand-new mapping
            // in shard 0 reports incomplete=false so reclaim & compaction recover.
            assert!(table.stats().overflow_drops >= 17);
            let fresh_phys = shard0_frames[RMAP_SLOTS_PER_SHARD + 17];
            assert!(table
                .add_internal(fresh_phys, 99, 0x7000_0000, RMAP_FLAG_ANON, true)
                .is_ok());
            let fresh_res = table.collect_for_frame_checked(fresh_phys, &mut out);
            assert!(!fresh_res.incomplete);
            assert_eq!(fresh_res.total_matching, 1);
            let fresh_cnt = table.mapping_count_checked(fresh_phys);
            assert!(!fresh_cnt.incomplete);
            assert_eq!(fresh_cnt.count, 1);

            // Clean up fresh mapping so global LRU stays balanced.
            assert!(table
                .remove_internal(fresh_phys, 99, 0x7000_0000, false, true)
                .is_some());
        });
    }

    #[test]
    fn rmap_sticky_overflow_survives_unrelated_and_duplicate_removal_misses() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const TEST_BASE: u64 = STICKY_ZONE_BASE;
        const BACKING_PAGES: usize = STICKY_ZONE_PAGES;
        let mut shard0_frames = alloc::vec::Vec::new();
        for p in 0..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == 0 {
                shard0_frames.push(phys);
                if shard0_frames.len() == RMAP_SLOTS_PER_SHARD {
                    break;
                }
            }
        }
        assert_eq!(shard0_frames.len(), RMAP_SLOTS_PER_SHARD);

        let table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |_| {
            // Fill shard 0 completely; target frame is slot 0 (tracked anon A).
            for (i, &phys) in shard0_frames.iter().enumerate() {
                assert!(table
                    .add_internal(phys, 10, 0x1000_0000 + i * 4096, RMAP_FLAG_ANON, true)
                    .is_ok());
            }
            let target = shard0_frames[0];
            // Add second anon alias B on `target` -> overflows shard 0 into overflow_cache.
            assert!(table
                .add_internal(target, 11, 0x2000_0000, RMAP_FLAG_ANON, true)
                .is_err());

            let target_slot = crate::memory::anon_mapcount_slot_for_phys(target).unwrap();
            assert_eq!(meta_anon_4k_count(target_slot), 2);
            let mut out = [RmapEntry::default(); 4];
            assert!(table.collect_for_frame_checked(target, &mut out).incomplete);

            // Repeated unrelated removal misses (nonexistent mapping C) MUST NOT
            // debit `target`'s live anonymous count or residency.
            assert!(table
                .remove_internal(target, 99, 0x9000_0000, false, true)
                .is_none());
            assert!(table
                .remove_internal(target, 99, 0x9000_0000, false, true)
                .is_none());
            assert_eq!(
                table.remove_batch_4k_internal(
                    99,
                    &[target, target],
                    &[0x9000_0000, 0x9000_1000],
                    true
                ),
                0
            );
            assert_eq!(meta_anon_4k_count(target_slot), 2);
            assert!(table.collect_for_frame_checked(target, &mut out).incomplete);
            assert!(table.mapping_count_checked(target).incomplete);

            // Remove tracked alias A once (count 2 -> 1), then repeat removal of A
            // (duplicate miss): B is still live, so count MUST stay 1, LRU residency
            // MUST remain intact, `rmap_frame_has_anon_mapping` MUST stay true, and
            // `check_anon_fallback` during fork MUST still classify `target` as ANON!
            assert!(table
                .remove_internal(target, 10, 0x1000_0000, false, true)
                .is_some());
            assert!(table
                .remove_internal(target, 10, 0x1000_0000, false, true)
                .is_none());
            assert_eq!(meta_anon_4k_count(target_slot), 1);
            assert!(meta_has_accounted_4k(target_slot));
            assert!(rmap_frame_has_anon_mapping(target));
            let (act_mid, inact_mid) =
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES);
            assert_eq!(act_mid + inact_mid, RMAP_SLOTS_PER_SHARD);
            assert!(table.collect_for_frame_checked(target, &mut out).incomplete);
            assert!(table.mapping_count_checked(target).incomplete);

            // Fork clone from an untracked parent onto `target` with `check_anon_fallback`
            // must resolve RMAP_FLAG_ANON while overflowed alias B is live.
            let clone_item = [RmapCloneItem {
                phys_addr: target,
                va: 0x7700_0000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: true,
            }];
            table.clone_from_parent_batch_internal(777, 12, &clone_item, true);
            assert_eq!(
                table.lookup_flags(target, 12, 0x7700_0000),
                Some(RMAP_FLAG_ANON)
            );
            assert_eq!(meta_anon_4k_count(target_slot), 2);
            assert!(table
                .remove_internal(target, 12, 0x7700_0000, false, true)
                .is_some());
            assert_eq!(meta_anon_4k_count(target_slot), 1);

            // Now remove the real overflowed alias B (hits overflow_cache -> returns
            // `Some`, count 1 -> 0), and repeat removal of B (duplicate miss ->
            // returns `None`, no underflow, count stays 0).
            assert_eq!(
                table.remove_internal(target, 11, 0x2000_0000, false, true),
                Some(RMAP_FLAG_ANON)
            );
            assert_eq!(meta_anon_4k_count(target_slot), 0);
            assert!(!meta_has_accounted_4k(target_slot));
            assert!(table
                .remove_internal(target, 11, 0x2000_0000, false, true)
                .is_none());
            assert_eq!(meta_anon_4k_count(target_slot), 0);
            // Sticky OVERFLOW_4K must remain until physical free.
            assert!(table.collect_for_frame_checked(target, &mut out).incomplete);

            // Clean up remaining tracked entries and clear sticky bit on simulated free.
            for (i, &phys) in shard0_frames[1..].iter().enumerate() {
                let _ = table.remove_internal(phys, 10, 0x1000_0000 + (i + 1) * 4096, false, true);
            }
            rmap_clear_frame_overflow_on_free(target, 1);
            assert!(!table.collect_for_frame_checked(target, &mut out).incomplete);
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES),
                (0, 0)
            );
        });
    }

    #[test]
    fn rmap_head_4k_overflow_isolated_from_interior_and_2m_overflow_persists_across_split() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const TEST_BASE: u64 = HUGE_SPLIT_ZONE_BASE; // 2 MiB aligned
        const BACKING_PAGES: usize = HUGE_SPLIT_ZONE_PAGES;
        let head = TEST_BASE;
        let interior = head + 4096;
        let head_shard = RmapTable::shard_idx(head);

        let mut fillers = alloc::vec::Vec::new();
        for p in 512..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == head_shard {
                fillers.push(phys);
                if fillers.len() == RMAP_SLOTS_PER_SHARD {
                    break;
                }
            }
        }
        assert_eq!(fillers.len(), RMAP_SLOTS_PER_SHARD);

        let table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |_| {
            // Map interior page cleanly first (different shard from head).
            assert!(table
                .add_internal(interior, 30, 0x3000_0000, RMAP_FLAG_ANON, true)
                .is_ok());
            // Saturate head's shard.
            for (i, &phys) in fillers.iter().enumerate() {
                assert!(table
                    .add_internal(phys, 31, 0x4000_0000 + i * 4096, RMAP_FLAG_ANON, true)
                    .is_ok());
            }
            // 1. A 4 KiB file overflow on the 2 MiB-aligned head sets ONLY OVERFLOW_4K,
            //    so `head` is incomplete while `interior` remains complete.
            assert!(table
                .add_internal(head, 32, 0x5000_0000, RMAP_FLAG_FILE, true)
                .is_err());
            let mut out = [RmapEntry::default(); 4];
            assert!(table.collect_for_frame_checked(head, &mut out).incomplete);
            assert!(
                !table
                    .collect_for_frame_checked(interior, &mut out)
                    .incomplete
            );
            assert!(!table.mapping_count_checked(interior).incomplete);

            // 2. A 2 MiB huge overflow on `head` sets OVERFLOW_2M, so `interior`
            //    becomes incomplete and stays incomplete even after one huge alias
            //    splits, until the head frame is released.
            assert!(table
                .add_internal(
                    head,
                    33,
                    0x6000_0000,
                    RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M,
                    true,
                )
                .is_err());
            assert!(
                table
                    .collect_for_frame_checked(interior, &mut out)
                    .incomplete
            );
            assert!(table.mapping_count_checked(interior).incomplete);

            // Free 1 slot in head_shard and split a huge mapping; OVERFLOW_2M remains sticky.
            assert!(table
                .remove_internal(fillers[0], 31, 0x4000_0000, false, true)
                .is_some());
            table.split_huge_2m_internal(head, 33, 0x6000_0000, RMAP_FLAG_ANON, true);
            assert!(table.mapping_count_checked(interior).incomplete);

            // Clean up all mappings (including the cached 4 KiB file mapping on `head`)
            // and verify LRU and lookup state drain cleanly.
            for i in 0..512usize {
                let _ = table.remove_internal(
                    head + (i as u64) * 4096,
                    33,
                    0x6000_0000 + i * 4096,
                    false,
                    true,
                );
            }
            assert_eq!(
                table.remove_internal(head, 32, 0x5000_0000, false, true),
                Some(RMAP_FLAG_FILE)
            );
            assert_eq!(table.lookup_flags(head, 32, 0x5000_0000), None);
            let _ = table.remove_internal(interior, 30, 0x3000_0000, false, true);
            for (i, &phys) in fillers[1..].iter().enumerate() {
                let _ = table.remove_internal(phys, 31, 0x4000_0000 + (i + 1) * 4096, false, true);
            }
            rmap_clear_frame_overflow_on_free(head, 512);
            assert!(!table.mapping_count_checked(head).incomplete);
            assert!(!table.mapping_count_checked(interior).incomplete);
            assert_eq!(table.lookup_flags(head, 32, 0x5000_0000), None);
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES),
                (0, 0)
            );
        });
    }

    #[test]
    fn rmap_standalone_table_ignores_global_metadata_zone() {
        const TEST_BASE: u64 = STANDALONE_ZONE_BASE;
        const BACKING_PAGES: usize = STANDALONE_ZONE_PAGES;
        let mut shard0_frames = alloc::vec::Vec::new();
        for p in 0..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == 0 {
                shard0_frames.push(phys);
                if shard0_frames.len() == RMAP_SLOTS_PER_SHARD + 1 {
                    break;
                }
            }
        }
        assert_eq!(shard0_frames.len(), RMAP_SLOTS_PER_SHARD + 1);

        let standalone = RmapTable::new_boxed();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |backing| {
            for (i, &phys) in shard0_frames.iter().enumerate() {
                let ok = standalone.add(phys, 1, 0x1000_0000 + i * 4096, RMAP_FLAG_ANON);
                assert_eq!(ok, i < RMAP_SLOTS_PER_SHARD);
            }
            // Global metadata remained untouched (all zero), yet standalone checked
            // queries MUST still report `incomplete = true` via shard-level fallback.
            assert!(backing.iter().all(|s| s.load(Ordering::Relaxed) == 0));
            let mut out = [RmapEntry::default(); 4];
            assert!(
                standalone
                    .collect_for_frame_checked(shard0_frames[RMAP_SLOTS_PER_SHARD], &mut out)
                    .incomplete
            );
            assert!(
                standalone
                    .mapping_count_checked(shard0_frames[RMAP_SLOTS_PER_SHARD])
                    .incomplete
            );
        });
    }

    #[test]
    fn rmap_interior_2m_lookup_resolves_subpage_va_and_truncation() {
        let table = RmapTable::new_boxed();
        let huge_phys = 0x0080_0000u64;
        let huge_va = 0x4000_0000usize;
        assert!(table.add(huge_phys, 7, huge_va, RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M));
        assert!(table.add(
            huge_phys,
            9,
            huge_va + 0x20_0000,
            RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M | RMAP_FLAG_SHARED
        ));

        // Interior subpage (page #5 inside the 2 MiB huge leaf) must resolve both
        // covering huge mappings with exact adjusted virtual addresses.
        let sub_phys = huge_phys + 5 * 0x1000;
        let cnt = table.mapping_count_checked(sub_phys);
        assert_eq!(cnt.count, 2);
        assert!(!cnt.incomplete);

        let mut one = [RmapEntry::default(); 1];
        let truncated = table.collect_for_frame_checked(sub_phys, &mut one);
        assert_eq!(truncated.entries, 1);
        assert_eq!(truncated.total_matching, 2);
        assert!(truncated.incomplete);

        let mut two = [RmapEntry::default(); 2];
        let full = table.collect_for_frame_checked(sub_phys, &mut two);
        assert_eq!(full.entries, 2);
        assert_eq!(full.total_matching, 2);
        assert!(!full.incomplete);
        assert!(two
            .iter()
            .any(|e| e.phys_addr == sub_phys && e.as_id == 7 && e.va == huge_va + 5 * 0x1000));
        assert!(two.iter().any(|e| e.phys_addr == sub_phys
            && e.as_id == 9
            && e.va == huge_va + 0x20_0000 + 5 * 0x1000));

        // Splitting AS 7's 2 MiB huge entry keeps interior lookup count == 2
        // (1 exact 4K entry for AS 7 + 1 covering huge entry for AS 9).
        table.split_huge_2m(huge_phys, 7, huge_va, RMAP_FLAG_ANON);
        let after_split = table.mapping_count_checked(sub_phys);
        assert_eq!(after_split.count, 2);
        assert!(!after_split.incomplete);

        // Single AND two overlapping in-progress split writers (where an even/odd
        // counter would have wrapped back to even) MUST both surface
        // `incomplete = true` on both checked lookup APIs, then clear once all
        // writers finish.
        {
            let _w1 = SplitWriterGuard::enter(&table.split_state);
            assert!(table.mapping_count_checked(sub_phys).incomplete);
            assert!(
                table
                    .collect_for_frame_checked(sub_phys, &mut two)
                    .incomplete
            );
            {
                let _w2 = SplitWriterGuard::enter(&table.split_state);
                assert_eq!(
                    table.split_state.load(Ordering::SeqCst) & SPLIT_ACTIVE_MASK,
                    2
                );
                assert!(table.mapping_count_checked(sub_phys).incomplete);
                assert!(
                    table
                        .collect_for_frame_checked(sub_phys, &mut two)
                        .incomplete
                );
            }
            assert_eq!(
                table.split_state.load(Ordering::SeqCst) & SPLIT_ACTIVE_MASK,
                1
            );
            assert!(table.mapping_count_checked(sub_phys).incomplete);
        }
        assert_eq!(
            table.split_state.load(Ordering::SeqCst) & SPLIT_ACTIVE_MASK,
            0
        );
        assert!(!table.mapping_count_checked(sub_phys).incomplete);
        assert!(
            !table
                .collect_for_frame_checked(sub_phys, &mut two)
                .incomplete
        );
    }

    #[test]
    fn rmap_batch_clone_and_remove_4k_preserve_flags_and_lru_accounting() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        // 1. Local table: parent lookup (exact 4K anon, exact 4K file, covering 2M
        //    huge entry -> subpage, and miss fallback) + batched 4K removal.
        let table = RmapTable::new_boxed();
        let p_anon = 0x0300_0000u64;
        let p_file = 0x0300_1000u64;
        let p_huge = 0x0320_0000u64;
        let p_huge_sub = p_huge + 7 * 4096;
        let p_miss = 0x0300_2000u64;

        assert!(table.add(p_anon, 100, 0x1000_0000, RMAP_FLAG_ANON));
        assert!(table.add(p_file, 100, 0x1000_1000, RMAP_FLAG_FILE));
        assert!(table.add(p_huge, 100, 0x2000_0000, RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M));

        let items = [
            RmapCloneItem {
                phys_addr: p_anon,
                va: 0x1000_0000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: false,
            },
            RmapCloneItem {
                phys_addr: p_file,
                va: 0x1000_1000,
                extra_flags: RMAP_FLAG_SHARED,
                fallback_backing: RMAP_FLAG_ANON,
                check_anon_fallback: false,
            },
            RmapCloneItem {
                phys_addr: p_huge_sub,
                va: 0x2000_0000 + 7 * 4096,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: false,
            },
            RmapCloneItem {
                phys_addr: p_miss,
                va: 0x1000_2000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: false,
            },
        ];
        table.clone_from_parent_batch(100, 200, &items);

        assert_eq!(
            table.lookup_flags(p_anon, 200, 0x1000_0000),
            Some(RMAP_FLAG_ANON)
        );
        assert_eq!(
            table.lookup_flags(p_file, 200, 0x1000_1000),
            Some(RMAP_FLAG_FILE | RMAP_FLAG_SHARED)
        );
        assert_eq!(
            table.lookup_flags(p_huge_sub, 200, 0x2000_0000 + 7 * 4096),
            Some(RMAP_FLAG_ANON)
        );
        assert_eq!(
            table.lookup_flags(p_miss, 200, 0x1000_2000),
            Some(RMAP_FLAG_FILE)
        );
        assert_eq!(table.stats().active_entries, 7);

        let removed = table.remove_batch_4k(
            200,
            &[p_anon, p_file, p_huge_sub, p_miss],
            &[
                0x1000_0000,
                0x1000_1000,
                0x2000_0000 + 7 * 4096,
                0x1000_2000,
            ],
        );
        assert_eq!(removed, 4);
        assert_eq!(table.stats().active_entries, 3);
        assert_eq!(table.lookup_flags(p_anon, 200, 0x1000_0000), None);
        assert_eq!(
            table.lookup_flags(p_anon, 100, 0x1000_0000),
            Some(RMAP_FLAG_ANON)
        );

        // 2. Global table + ANON_MAPCOUNT zone: verify LRU accounting stays exact
        //    across batch clone (without spurious active promotion) and batch 4K removal,
        //    plus `check_anon_fallback` for a CoW-privatized MAP_PRIVATE file page.
        const BASE: u64 = BATCH_ZONE_BASE;
        const PAGES: usize = BATCH_ZONE_PAGES;
        let gtable = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(BASE, PAGES, |backing| {
            let mut phys_list = [0u64; 20];
            let mut va_list = [0usize; 20];
            let mut clone_items = [RmapCloneItem::default(); 20];
            for i in 0..20usize {
                let p = BASE + (i as u64) * 4096;
                let va = 0x5000_0000 + i * 4096;
                phys_list[i] = p;
                va_list[i] = va;
                assert!(gtable
                    .add_internal(p, 501, va, RMAP_FLAG_ANON, true)
                    .is_ok());
                clone_items[i] = RmapCloneItem {
                    phys_addr: p,
                    va,
                    extra_flags: 0,
                    fallback_backing: RMAP_FLAG_FILE,
                    check_anon_fallback: true,
                };
            }
            // All 20 pages start inactive in GLOBAL_LRU.
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(BASE, PAGES),
                (0, 20)
            );

            // Fork-cloning into child AS 502 keeps exact count (20) and does NOT
            // spuriously promote inactive pages to active.
            gtable.clone_from_parent_batch_internal(501, 502, &clone_items, true);
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(BASE, PAGES),
                (0, 20)
            );

            // Removing child's 20 mappings leaves parent's 20 intact in GLOBAL_LRU.
            assert_eq!(
                gtable.remove_batch_4k_internal(502, &phys_list, &va_list, true),
                20
            );
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(BASE, PAGES),
                (0, 20)
            );

            // Verify `check_anon_fallback`: clone from an AS with no parent rmap entry
            // onto frame 0 (which still has live anon mapcount from AS 501) resolves ANON.
            let priv_item = [RmapCloneItem {
                phys_addr: phys_list[0],
                va: 0x6000_0000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: true,
            }];
            gtable.clone_from_parent_batch_internal(999, 503, &priv_item, true);
            assert_eq!(
                gtable.lookup_flags(phys_list[0], 503, 0x6000_0000),
                Some(RMAP_FLAG_ANON)
            );
            assert_eq!(
                gtable.remove_batch_4k_internal(503, &[phys_list[0]], &[0x6000_0000], true),
                1
            );

            // Removing parent's 20 mappings drains GLOBAL_LRU and ANON_MAPCOUNT to 0.
            assert_eq!(
                gtable.remove_batch_4k_internal(501, &phys_list, &va_list, true),
                20
            );
            assert_eq!(crate::reclaim::lru_anon_pages_in_range(BASE, PAGES), (0, 0));
            assert!(backing.iter().all(|s| s.load(Ordering::Relaxed) == 0));
        });
    }

    #[test]
    fn rmap_counter_saturation_past_15bit_preserves_exact_lru_residency() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        // 2 MiB aligned, compile-time disjoint from all other rmap GLOBAL_LRU zones.
        const TEST_BASE: u64 = SATURATION_ZONE_BASE;
        const PAGES: usize = SATURATION_ZONE_PAGES;
        const FRAMES: usize = 9; // verifies arbitrary numbers of >32,767-alias frames in one shard
        const TOTAL_ALIASES: usize = 32_769; // past old 15-bit 32,767 limit

        // Serialized against `page_table` / `rmap` global tests via
        // `GLOBAL_LRU_TEST_LOCK`; target shard 28 (`shard_idx(0x90E0_0000) == 28`).
        const TARGET_SHARD: usize = 28;

        // Keep `shard_frames` in pages `512..PAGES` (disjoint from the 2 MiB
        // block `[TEST_BASE, TEST_BASE + 512 * 4096)` used for the untracked
        // 2 MiB huge-alias demotion subtest).
        let mut shard_frames = [0u64; FRAMES];
        let mut found = 0usize;
        for p in 512..PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == TARGET_SHARD {
                shard_frames[found] = phys;
                found += 1;
                if found == FRAMES {
                    break;
                }
            }
        }
        assert_eq!(found, FRAMES);

        // Exercise the exact production `KERNEL_RMAP` public entry points
        // (`rmap_add`, conservative `rmap_remove`, and authoritative live-PTE
        // teardown `rmap_remove_pte` / `rmap_remove_pte_batch_4k` /
        // `rmap_remove_pte_huge_2m`).
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, PAGES, |_| {
            // 1. Register 32,769 distinct 4 KiB anon aliases on EACH of 9 frames in `TARGET_SHARD`.
            for &phys in &shard_frames {
                for i in 0..TOTAL_ALIASES {
                    let _ = rmap_add(phys, (i as u64) + 1, 0x1000_0000, RMAP_FLAG_ANON);
                }
            }
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, PAGES),
                (FRAMES, 0)
            );
            for &phys in &shard_frames {
                assert!(rmap_mapping_count_checked(phys).incomplete);
                let slot = crate::memory::anon_mapcount_slot_for_phys(phys).unwrap();
                assert_eq!(meta_anon_4k_count(slot), TOTAL_ALIASES);
                assert!(meta_has_untracked_anon(slot));
                // Conservative unverified `rmap_remove` miss on an UNTRACKED_ANON
                // frame MUST NOT debit live anonymous residency.
                assert!(!rmap_remove(phys, 999_999, 0x9000_0000));
                assert_eq!(meta_anon_4k_count(slot), TOTAL_ALIASES);
            }

            // 2. Also register an untracked 2 MiB huge anon alias on TEST_BASE (head)
            //    while `TARGET_SHARD` is completely saturated (both main slots and
            //    `overflow_cache`), plus a surviving 4 KiB mapping on head + 4096, and
            //    verify production `rmap_remove_pte_huge_2m` demotes the untracked
            //    2 MiB coverage cleanly back to the surviving 4 KiB subpage!
            let huge_head = TEST_BASE;
            assert_eq!(RmapTable::shard_idx(huge_head), TARGET_SHARD);
            let huge_sub = huge_head + 4096;
            assert!(!rmap_add(
                huge_head,
                800_001,
                0x4000_0000,
                RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
            ));
            let head_slot = crate::memory::anon_mapcount_slot_for_phys(huge_head).unwrap();
            assert_eq!(meta_anon_2m_count(head_slot), 1);
            assert!(meta_has_untracked_anon(head_slot));
            assert!(rmap_add(huge_sub, 800_002, 0x5000_1000, RMAP_FLAG_ANON));
            // Conservative unverified `rmap_remove_huge_2m` miss MUST NOT demote.
            assert!(!rmap_remove_huge_2m(huge_head, 999_998, 0x8000_0000));
            assert_eq!(meta_anon_2m_count(head_slot), 1);
            // Authoritative live-PDE teardown `rmap_remove_pte_huge_2m` debits 2M -> 0
            // and demotes GLOBAL_LRU to the surviving 4 KiB subpage (`huge_sub`) + `FRAMES`.
            let _ = rmap_remove_pte_huge_2m(huge_head, 800_001, 0x4000_0000);
            assert_eq!(meta_anon_2m_count(head_slot), 0);
            let (act_after_demote, inact_after_demote) =
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, PAGES);
            assert_eq!(act_after_demote + inact_after_demote, FRAMES + 1);
            assert!(rmap_remove_pte(huge_sub, 800_002, 0x5000_1000));
            rmap_reconcile_frame_on_free(huge_head, 512);

            // 3. Authoritatively remove the first 32,768 4 KiB aliases via production
            //    `rmap_remove_pte` and `rmap_remove_pte_batch_4k`: every frame MUST
            //    retain count == 1 and LRU residency == FRAMES.
            for &phys in &shard_frames {
                for i in 0..(TOTAL_ALIASES - 2) {
                    let _ = rmap_remove_pte(phys, (i as u64) + 1, 0x1000_0000);
                }
                let _ =
                    rmap_remove_pte_batch_4k((TOTAL_ALIASES - 1) as u64, &[phys], &[0x1000_0000]);
                let slot = crate::memory::anon_mapcount_slot_for_phys(phys).unwrap();
                assert_eq!(meta_anon_4k_count(slot), 1);
                assert!(meta_has_accounted_4k(slot));
            }
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, PAGES),
                (FRAMES, 0)
            );

            // 4. Remove the final alias via `rmap_remove_pte` -> drains all 9 counts
            //    and LRU to 0, while sticky OVERFLOW_4K remains until physical free.
            for &phys in &shard_frames {
                let _ = rmap_remove_pte(phys, TOTAL_ALIASES as u64, 0x1000_0000);
                let slot = crate::memory::anon_mapcount_slot_for_phys(phys).unwrap();
                assert_eq!(meta_anon_4k_count(slot), 0);
                assert!(!meta_has_accounted_4k(slot));
                assert!(meta_has_overflow_4k(slot));
                rmap_reconcile_frame_on_free(phys, 1);
                assert_eq!(slot.load(Ordering::Acquire), 0);
                assert!(!rmap_mapping_count_checked(phys).incomplete);
            }
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, PAGES),
                (0, 0)
            );
        });
    }

    #[test]
    fn rmap_overflow_retry_dedup_and_authoritative_free_reconcile_prevent_reuse_leak() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const TEST_BASE: u64 = RETRY_ZONE_BASE;
        const BACKING_PAGES: usize = RETRY_ZONE_PAGES;
        const TARGET_SHARD: usize = 28;
        let needed = RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 8;
        let mut shard_frames = alloc::vec::Vec::new();
        for p in 0..BACKING_PAGES {
            let phys = TEST_BASE + (p as u64) * 4096;
            if RmapTable::shard_idx(phys) == TARGET_SHARD {
                shard_frames.push(phys);
                if shard_frames.len() == needed {
                    break;
                }
            }
        }
        assert_eq!(shard_frames.len(), needed);

        let table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, BACKING_PAGES, |_| {
            for (i, &phys) in shard_frames[..RMAP_SLOTS_PER_SHARD].iter().enumerate() {
                assert!(table
                    .add_internal(phys, 200, 0x1000_0000 + i * 4096, RMAP_FLAG_ANON, true)
                    .is_ok());
            }

            // 1. Add anon mapping A to a full shard -> overflows into overflow_cache (meta == 1).
            let frame_a = shard_frames[RMAP_SLOTS_PER_SHARD];
            assert!(table
                .add_internal(frame_a, 201, 0x2000_0000, RMAP_FLAG_ANON, true)
                .is_err());
            let slot_a = crate::memory::anon_mapcount_slot_for_phys(frame_a).unwrap();
            assert_eq!(meta_anon_4k_count(slot_a), 1);
            assert!(meta_has_overflow_4k(slot_a));

            // 2. Retry A while shard is STILL full -> deduplicated in overflow_cache (meta stays 1).
            assert!(table
                .add_internal(frame_a, 201, 0x2000_0000, RMAP_FLAG_ANON, true)
                .is_err());
            assert_eq!(meta_anon_4k_count(slot_a), 1);

            // 3. Free an unrelated slot and retry A -> promoted into main shard WITHOUT double-count.
            assert!(table
                .remove_internal(shard_frames[0], 200, 0x1000_0000, false, true)
                .is_some());
            assert!(table
                .add_internal(frame_a, 201, 0x2000_0000, RMAP_FLAG_ANON, true)
                .is_ok());
            assert_eq!(meta_anon_4k_count(slot_a), 1);

            // 4. Remove A -> drains count and LRU cleanly to 0; free clears sticky overflow,
            //    and reallocating frame_a reports `incomplete == false`.
            assert!(table
                .remove_internal(frame_a, 201, 0x2000_0000, false, true)
                .is_some());
            assert_eq!(meta_anon_4k_count(slot_a), 0);
            assert!(!meta_has_accounted_4k(slot_a));
            rmap_clear_frame_overflow_on_free(frame_a, 1);
            assert_eq!(slot_a.load(Ordering::Acquire), 0);
            assert!(table
                .add_internal(frame_a, 202, 0x3000_0000, RMAP_FLAG_ANON, true)
                .is_ok());
            let mut out = [RmapEntry::default(); 2];
            let reused = table.collect_for_frame_checked(frame_a, &mut out);
            assert!(!reused.incomplete);
            assert_eq!(reused.total_matching, 1);
            assert!(table
                .remove_internal(frame_a, 202, 0x3000_0000, false, true)
                .is_some());

            // Clean up local table fillers before exercising `KERNEL_RMAP`.
            for (i, &phys) in shard_frames[1..RMAP_SLOTS_PER_SHARD].iter().enumerate() {
                let _ = table.remove_internal(phys, 200, 0x1000_0000 + (i + 1) * 4096, false, true);
            }

            // 5. Saturate `KERNEL_RMAP` `TARGET_SHARD` main slots AND `overflow_cache`
            //    (serialized under `GLOBAL_LRU_TEST_LOCK`), and verify:
            //    (a) cached overflowed FILE tuple purge & overflow-cache slot reuse,
            //    (b) post-exhaustion uncached retry recovery via `rmap_reconcile_frame_on_free`,
            //    (c) mixed ANON + FILE aliases after both tiers saturate (both cached
            //        anon + uncached file AND uncached anon + uncached file) never lose
            //        live anonymous residency, `rmap_frame_has_anon_mapping`, or fork
            //        `check_anon_fallback` across scalar and batch `rmap_remove_pte*`, and
            //    (d) bulk `rmap_remove_all_for_frame` reports accurate cached-only and
            //        mixed main+cached removal counts and `RmapStats.removals`.
            let mut main_fillers = alloc::vec::Vec::new();
            for (i, &phys) in shard_frames[..RMAP_SLOTS_PER_SHARD].iter().enumerate() {
                let va = 0x1000_0000 + i * 4096;
                if rmap_add(phys, 300, va, RMAP_FLAG_ANON) {
                    main_fillers.push((phys, va));
                } else {
                    assert!(rmap_remove(phys, 300, va));
                    rmap_reconcile_frame_on_free(phys, 1);
                    break;
                }
            }
            // Fill `overflow_cache`: slot 0 is a cached FILE mapping, slot 1 is a cached
            // ANON mapping for mixed-backing testing, remaining slots are anon fillers.
            let cached_file = shard_frames[RMAP_SLOTS_PER_SHARD];
            let mixed_cached_frame = shard_frames[RMAP_SLOTS_PER_SHARD + 1];
            assert!(!rmap_add(cached_file, 301, 0x6000_0000, RMAP_FLAG_FILE));
            let cached_file_slot = crate::memory::anon_mapcount_slot_for_phys(cached_file).unwrap();
            assert!(!meta_has_untracked_file_4k(cached_file_slot));
            assert_eq!(
                rmap_lookup_flags(cached_file, 301, 0x6000_0000),
                Some(RMAP_FLAG_FILE)
            );
            assert!(!rmap_add(
                mixed_cached_frame,
                301,
                0x6000_1000,
                RMAP_FLAG_ANON
            ));
            let mixed_cached_slot =
                crate::memory::anon_mapcount_slot_for_phys(mixed_cached_frame).unwrap();
            assert_eq!(meta_anon_4k_count(mixed_cached_slot), 1);
            assert!(!meta_has_untracked_anon(mixed_cached_slot));
            let mut ovf_fillers = alloc::vec::Vec::new();
            for j in 2..RMAP_OVERFLOW_CACHE_PER_SHARD {
                let p = shard_frames[RMAP_SLOTS_PER_SHARD + j];
                let va = 0x6000_0000 + j * 4096;
                assert!(!rmap_add(p, 301, va, RMAP_FLAG_ANON));
                let s = crate::memory::anon_mapcount_slot_for_phys(p).unwrap();
                if meta_has_untracked_anon(s) {
                    rmap_reconcile_frame_on_free(p, 1);
                    break;
                }
                ovf_fillers.push((p, va));
            }

            // (c1) Mixed cached ANON (A in `overflow_cache`) + two distinct uncached
            //      FILE aliases (B1, B2 overflow both tiers): independent scalar and
            //      batch authoritative `rmap_remove_pte*` teardowns MUST preserve A!
            assert!(!rmap_add(
                mixed_cached_frame,
                304,
                0x7100_0000,
                RMAP_FLAG_FILE
            ));
            assert!(!rmap_add(
                mixed_cached_frame,
                304,
                0x7101_0000,
                RMAP_FLAG_FILE
            ));
            assert!(meta_has_untracked_file_4k(mixed_cached_slot));
            assert!(!rmap_remove_pte(mixed_cached_frame, 304, 0x7100_0000));
            assert_eq!(meta_anon_4k_count(mixed_cached_slot), 1);
            assert!(meta_has_accounted_4k(mixed_cached_slot));
            assert!(rmap_frame_has_anon_mapping(mixed_cached_frame));
            assert_eq!(
                rmap_lookup_flags(mixed_cached_frame, 301, 0x6000_1000),
                Some(RMAP_FLAG_ANON)
            );
            let (act_c1, inact_c1) = crate::reclaim::lru_anon_pages_in_range(mixed_cached_frame, 1);
            assert_eq!(act_c1 + inact_c1, 1);
            assert_eq!(
                rmap_remove_pte_batch_4k(304, &[mixed_cached_frame], &[0x7101_0000]),
                0
            );
            assert_eq!(meta_anon_4k_count(mixed_cached_slot), 1);
            assert!(meta_has_accounted_4k(mixed_cached_slot));
            assert!(rmap_frame_has_anon_mapping(mixed_cached_frame));
            assert_eq!(
                rmap_lookup_flags(mixed_cached_frame, 301, 0x6000_1000),
                Some(RMAP_FLAG_ANON)
            );
            let (act_c1b, inact_c1b) =
                crate::reclaim::lru_anon_pages_in_range(mixed_cached_frame, 1);
            assert_eq!(act_c1b + inact_c1b, 1);

            // (c2) Mixed uncached ANON (A) + two distinct uncached FILE aliases (B1, B2)
            //      on the SAME frame after both tiers saturate: independent scalar and
            //      batch `rmap_remove_pte*` teardowns MUST stay conservative and preserve
            //      A's residency and fork fallback!
            let mixed_uncached_frame =
                shard_frames[RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 2];
            assert!(!rmap_add(
                mixed_uncached_frame,
                305,
                0x7200_0000,
                RMAP_FLAG_ANON
            ));
            assert!(!rmap_add(
                mixed_uncached_frame,
                306,
                0x7300_0000,
                RMAP_FLAG_FILE
            ));
            assert!(!rmap_add(
                mixed_uncached_frame,
                306,
                0x7301_0000,
                RMAP_FLAG_FILE
            ));
            let mixed_uncached_slot =
                crate::memory::anon_mapcount_slot_for_phys(mixed_uncached_frame).unwrap();
            assert!(meta_has_untracked_anon(mixed_uncached_slot));
            assert!(meta_has_untracked_file_4k(mixed_uncached_slot));
            assert!(!rmap_remove_pte(mixed_uncached_frame, 306, 0x7300_0000));
            assert_eq!(meta_anon_4k_count(mixed_uncached_slot), 1);
            assert!(meta_has_accounted_4k(mixed_uncached_slot));
            assert!(rmap_frame_has_anon_mapping(mixed_uncached_frame));
            let (act_c2, inact_c2) =
                crate::reclaim::lru_anon_pages_in_range(mixed_uncached_frame, 1);
            assert_eq!(act_c2 + inact_c2, 1);
            assert_eq!(
                rmap_remove_pte_batch_4k(306, &[mixed_uncached_frame], &[0x7301_0000]),
                0
            );
            assert_eq!(meta_anon_4k_count(mixed_uncached_slot), 1);
            assert!(meta_has_accounted_4k(mixed_uncached_slot));
            assert!(rmap_frame_has_anon_mapping(mixed_uncached_frame));
            let (act_c2b, inact_c2b) =
                crate::reclaim::lru_anon_pages_in_range(mixed_uncached_frame, 1);
            assert_eq!(act_c2b + inact_c2b, 1);
            let cow_clone = [RmapCloneItem {
                phys_addr: mixed_uncached_frame,
                va: 0x7400_0000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: true,
            }];
            rmap_clone_from_parent_batch(999, 307, &cow_clone);
            assert_eq!(meta_anon_4k_count(mixed_uncached_slot), 2);
            rmap_reconcile_frame_on_free(mixed_uncached_frame, 1);
            assert_eq!(mixed_uncached_slot.load(Ordering::Acquire), 0);
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(mixed_uncached_frame, 1),
                (0, 0)
            );

            // (b) Next insert saturates even `overflow_cache` -> sets UNTRACKED_ANON.
            let uncached_frame = shard_frames[RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD];
            assert!(!rmap_add(uncached_frame, 302, 0x7000_0000, RMAP_FLAG_ANON));
            let uncached_slot = crate::memory::anon_mapcount_slot_for_phys(uncached_frame).unwrap();
            assert!(meta_has_untracked_anon(uncached_slot));
            assert_eq!(meta_anon_4k_count(uncached_slot), 1);
            // Retry of uncached tuple conservatively increments to 2.
            assert!(!rmap_add(uncached_frame, 302, 0x7000_0000, RMAP_FLAG_ANON));
            assert_eq!(meta_anon_4k_count(uncached_slot), 2);
            // Authoritative free reconciles `uncached_frame` metadata + GLOBAL_LRU to 0.
            rmap_reconcile_frame_on_free(uncached_frame, 1);
            assert_eq!(uncached_slot.load(Ordering::Acquire), 0);
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(uncached_frame, 1),
                (0, 0)
            );
            assert!(!rmap_mapping_count_checked(uncached_frame).incomplete);

            // (d1) Cached-only bulk `rmap_remove_all_for_frame` on `cached_file` must
            //      return 1, increment `removals` by 1 without decrementing `active_entries`,
            //      clear `lookup_flags`, and free the `overflow_cache` slot for reuse!
            let stats_before_cached = rmap_stats();
            assert_eq!(rmap_remove_all_for_frame(cached_file), 1);
            let stats_after_cached = rmap_stats();
            assert_eq!(
                stats_after_cached.active_entries,
                stats_before_cached.active_entries
            );
            assert_eq!(
                stats_after_cached.removals,
                stats_before_cached.removals + 1
            );
            assert_eq!(rmap_lookup_flags(cached_file, 301, 0x6000_0000), None);
            assert!(!rmap_mapping_count_checked(cached_file).incomplete);

            // (a) Prove the overflow-cache slot was reclaimed: inserting a new overflowed
            //     frame now succeeds in caching WITHOUT setting `UNTRACKED_FILE_4K`,
            //     and `rmap_reconcile_frame_on_free` purges it cleanly.
            let reused_cache_frame =
                shard_frames[RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 1];
            assert!(!rmap_add(
                reused_cache_frame,
                303,
                0x8000_0000,
                RMAP_FLAG_FILE
            ));
            let reused_slot =
                crate::memory::anon_mapcount_slot_for_phys(reused_cache_frame).unwrap();
            assert!(!meta_has_untracked_file_4k(reused_slot));
            assert_eq!(
                rmap_lookup_flags(reused_cache_frame, 303, 0x8000_0000),
                Some(RMAP_FLAG_FILE)
            );
            rmap_reconcile_frame_on_free(reused_cache_frame, 1);
            assert_eq!(
                rmap_lookup_flags(reused_cache_frame, 303, 0x8000_0000),
                None
            );

            // (d2) Mixed main + cached bulk `rmap_remove_all_for_frame`: free 1 main slot,
            //      add a main mapping onto `mixed_cached_frame` (which still has its cached
            //      anon mapping), then call `rmap_remove_all_for_frame`: must return 2,
            //      decrement `active_entries` by 1, and increment `removals` by 2!
            let (freed_main_phys, freed_main_va) = main_fillers.pop().unwrap();
            assert!(rmap_remove(freed_main_phys, 300, freed_main_va));
            assert!(rmap_add(
                mixed_cached_frame,
                308,
                0x7500_0000,
                RMAP_FLAG_ANON
            ));
            let stats_before_mixed = rmap_stats();
            assert_eq!(rmap_remove_all_for_frame(mixed_cached_frame), 2);
            let stats_after_mixed = rmap_stats();
            assert_eq!(
                stats_after_mixed.active_entries,
                stats_before_mixed.active_entries - 1
            );
            assert_eq!(stats_after_mixed.removals, stats_before_mixed.removals + 2);
            assert_eq!(
                rmap_lookup_flags(mixed_cached_frame, 301, 0x6000_1000),
                None
            );
            assert_eq!(
                rmap_lookup_flags(mixed_cached_frame, 308, 0x7500_0000),
                None
            );

            // Clean up all `KERNEL_RMAP` entries used by this test.
            for (p, va) in ovf_fillers {
                assert!(rmap_remove(p, 301, va));
                rmap_reconcile_frame_on_free(p, 1);
            }
            for (phys, va) in main_fillers {
                assert!(rmap_remove(phys, 300, va));
            }
            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES),
                (0, 0)
            );
        });
    }

    #[test]
    fn rmap_clone_fallback_handles_mixed_managed_unmanaged_boundaries() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        // Register a test zone covering ONLY `[head + 4096, head + 512 * 4096)` so
        // `head` is unmanaged (`meta_head == None`) while interior `sub` is managed
        // (`meta_phys == Some`), and also test a second 2 MiB block where `head2`
        // is managed (`meta_head == Some`) while `sub2` is unmanaged (`meta_phys == None`).
        const BLOCK1_HEAD: u64 = MIXED_BOUNDARY_ZONE_BASE; // 2 MiB aligned
        const BLOCK1_SUB: u64 = BLOCK1_HEAD + 4096;
        const ZONE_START: u64 = BLOCK1_SUB;
        const BLOCK2_HEAD: u64 = BLOCK1_HEAD + 0x0020_0000;
        const BLOCK2_SUB: u64 = BLOCK2_HEAD + 4096;
        // Zone ends immediately after BLOCK2_HEAD (covers BLOCK1_SUB..=BLOCK2_HEAD,
        // excluding BLOCK1_HEAD before it and BLOCK2_SUB after it).
        const ZONE_PAGES: usize = ((BLOCK2_HEAD + 4096 - ZONE_START) / 4096) as usize;
        const _: () = assert!(ZONE_PAGES <= MIXED_BOUNDARY_ZONE_PAGES);

        let table = RmapTable::new_boxed_with_global_meta();
        crate::memory::with_test_anon_mapcount_zone(ZONE_START, ZONE_PAGES, |_| {
            assert!(crate::memory::anon_mapcount_slot_for_phys(BLOCK1_HEAD).is_none());
            assert!(crate::memory::anon_mapcount_slot_for_phys(BLOCK1_SUB).is_some());
            assert!(crate::memory::anon_mapcount_slot_for_phys(BLOCK2_HEAD).is_some());
            assert!(crate::memory::anon_mapcount_slot_for_phys(BLOCK2_SUB).is_none());

            // Case 1: `(Some(meta_phys), None)` — unmanaged 2 MiB huge anon mapping at
            // BLOCK1_HEAD must still be seen via shard fallback when cloning BLOCK1_SUB.
            assert!(table
                .add_internal(
                    BLOCK1_HEAD,
                    401,
                    0x2000_0000,
                    RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M,
                    true,
                )
                .is_ok());
            let item1 = [RmapCloneItem {
                phys_addr: BLOCK1_SUB,
                va: 0x3000_1000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: true,
            }];
            table.clone_from_parent_batch_internal(999, 402, &item1, true);
            assert_eq!(
                table.lookup_flags(BLOCK1_SUB, 402, 0x3000_1000),
                Some(RMAP_FLAG_ANON)
            );
            assert!(table
                .remove_internal(BLOCK1_SUB, 402, 0x3000_1000, false, true)
                .is_some());
            assert!(table
                .remove_internal(BLOCK1_HEAD, 401, 0x2000_0000, true, true)
                .is_some());

            // Case 2: `(None, Some(meta_head))` — unmanaged exact 4 KiB anon mapping at
            // BLOCK2_SUB must still be seen via shard fallback when cloning BLOCK2_SUB.
            assert!(table
                .add_internal(BLOCK2_SUB, 403, 0x4000_1000, RMAP_FLAG_ANON, true)
                .is_ok());
            let item2 = [RmapCloneItem {
                phys_addr: BLOCK2_SUB,
                va: 0x5000_1000,
                extra_flags: 0,
                fallback_backing: RMAP_FLAG_FILE,
                check_anon_fallback: true,
            }];
            table.clone_from_parent_batch_internal(999, 404, &item2, true);
            assert_eq!(
                table.lookup_flags(BLOCK2_SUB, 404, 0x5000_1000),
                Some(RMAP_FLAG_ANON)
            );
            assert!(table
                .remove_internal(BLOCK2_SUB, 404, 0x5000_1000, false, true)
                .is_some());
            assert!(table
                .remove_internal(BLOCK2_SUB, 403, 0x4000_1000, false, true)
                .is_some());

            assert_eq!(
                crate::reclaim::lru_anon_pages_in_range(BLOCK1_HEAD, 1024),
                (0, 0)
            );
        });
    }

    #[test]
    fn rmap_meta_counter_sticky_saturation_underflow_and_cleanup_alignment_guards() {
        // 1. 4 KiB counter boundary: MAX - 1 -> MAX sets sticky OVERFLOW_4K and pins
        //    at MAX across both subsequent increments and decrements so live aliases
        //    can never discharge residency prematurely.
        let slot = AtomicU64::new(META_ANON_4K_MASK - 1);
        meta_adjust_counts(&slot, 1, 0);
        assert_eq!(meta_anon_4k_count(&slot), META_ANON_4K_MASK as usize);
        assert!(meta_has_overflow_4k(&slot));
        meta_adjust_counts(&slot, 1, 0);
        assert_eq!(meta_anon_4k_count(&slot), META_ANON_4K_MASK as usize);
        meta_adjust_counts(&slot, -1, 0);
        assert_eq!(
            meta_anon_4k_count(&slot),
            META_ANON_4K_MASK as usize,
            "saturated 4 KiB mapcount must stay pinned until authoritative reset"
        );
        assert!(meta_has_overflow_4k(&slot));

        // 2. 2 MiB counter boundary: same sticky saturation guarantee.
        let slot2m = AtomicU64::new((META_ANON_2M_MASK - 1) << META_ANON_2M_SHIFT);
        meta_adjust_counts(&slot2m, 0, 1);
        assert_eq!(meta_anon_2m_count(&slot2m), META_ANON_2M_MASK as usize);
        assert!(meta_has_overflow_2m(&slot2m));
        meta_adjust_counts(&slot2m, 0, -1);
        assert_eq!(meta_anon_2m_count(&slot2m), META_ANON_2M_MASK as usize);
        assert!(meta_has_overflow_2m(&slot2m));

        // 3. Explicit underflow detection (0 + -1) clamps to 0 AND sets sticky overflow.
        let underflow_4k = AtomicU64::new(0);
        meta_adjust_counts(&underflow_4k, -1, 0);
        assert_eq!(meta_anon_4k_count(&underflow_4k), 0);
        assert!(meta_has_overflow_4k(&underflow_4k));
        let underflow_2m = AtomicU64::new(0);
        meta_adjust_counts(&underflow_2m, 0, -1);
        assert_eq!(meta_anon_2m_count(&underflow_2m), 0);
        assert!(meta_has_overflow_2m(&underflow_2m));

        // 4. Cleanup alignment, zero-pages, and arithmetic-overflow guards.
        const GUARD_BASE: u64 = GUARD_ZONE_BASE;
        crate::memory::with_test_anon_mapcount_zone(GUARD_BASE, GUARD_ZONE_PAGES, |_| {
            let s0 = crate::memory::anon_mapcount_slot_for_phys(GUARD_BASE).unwrap();
            s0.store(META_OVERFLOW_FLAGS, Ordering::Release);

            // Misaligned address inside frame 0 MUST be rejected without clearing frame 0.
            rmap_clear_frame_overflow_on_free(GUARD_BASE + 123, 1);
            assert_eq!(s0.load(Ordering::Acquire), META_OVERFLOW_FLAGS);
            rmap_reconcile_frame_on_free(GUARD_BASE + 4095, 1);
            assert_eq!(s0.load(Ordering::Acquire), META_OVERFLOW_FLAGS);

            // `pages == 0` MUST be a no-op.
            rmap_clear_frame_overflow_on_free(GUARD_BASE, 0);
            rmap_reconcile_frame_on_free(GUARD_BASE, 0);
            assert_eq!(s0.load(Ordering::Acquire), META_OVERFLOW_FLAGS);

            // Arithmetic overflow near `u64::MAX` MUST stop cleanly without wraparound.
            rmap_clear_frame_overflow_on_free(u64::MAX & !0xfff, 16);
            rmap_reconcile_frame_on_free(u64::MAX & !0xfff, 16);
            assert_eq!(s0.load(Ordering::Acquire), META_OVERFLOW_FLAGS);

            // Exact aligned release clears frame 0 cleanly.
            rmap_clear_frame_overflow_on_free(GUARD_BASE, 1);
            assert_eq!(s0.load(Ordering::Acquire), 0);
        });
    }

    #[test]
    fn rmap_mixed_backing_saturated_2m_split_preserves_surviving_anon_alias() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        const HEAD: u64 = MIXED_SPLIT_ZONE_BASE;
        const INTERIOR: u64 = HEAD + 17 * 4096;
        let head_shard = RmapTable::shard_idx(HEAD);

        // Gather enough frames in `head_shard` outside the 2 MiB `HEAD` span to
        // saturate both the main shard and `overflow_cache`.
        let mut shard_frames = alloc::vec::Vec::new();
        for i in 512..MIXED_SPLIT_ZONE_PAGES {
            let phys = MIXED_SPLIT_ZONE_BASE + (i as u64) * 4096;
            if RmapTable::shard_idx(phys) == head_shard {
                shard_frames.push(phys);
                if shard_frames.len() >= RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 8 {
                    break;
                }
            }
        }
        assert!(shard_frames.len() >= RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 8);

        crate::memory::with_test_anon_mapcount_zone(
            MIXED_SPLIT_ZONE_BASE,
            MIXED_SPLIT_ZONE_PAGES,
            |_| {
                let head_slot = crate::memory::anon_mapcount_slot_for_phys(HEAD).unwrap();

                // Saturate `head_shard` main slots dynamically.
                let mut main_fillers = alloc::vec::Vec::new();
                for (i, &phys) in shard_frames.iter().enumerate() {
                    let va = 0x2000_0000 + i * 4096;
                    if rmap_add(phys, 600, va, RMAP_FLAG_FILE) {
                        main_fillers.push((phys, va));
                    } else {
                        rmap_reconcile_frame_on_free(phys, 1);
                        break;
                    }
                }
                assert!(!main_fillers.is_empty());

                // Scenario 1: cached anonymous 2 MiB alias A (in `overflow_cache`) +
                // uncached file-backed 2 MiB alias B (sets `META_FLAG_UNTRACKED_FILE_2M`).
                // Splitting B with the page_table `unwrap_or(RMAP_FLAG_ANON)` fallback
                // MUST NOT debit A's `anon_2m` count!
                assert!(!rmap_add(
                    HEAD,
                    601,
                    0x4000_0000,
                    RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
                ));
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert!(!meta_has_untracked_anon(head_slot));
                assert_eq!(
                    rmap_lookup_flags(HEAD, 601, 0x4000_0000),
                    Some(RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M)
                );
                assert_eq!(crate::reclaim::lru_anon_pages_in_range(HEAD, 512), (0, 512));

                // Fill the rest of `head_shard`'s `overflow_cache`.
                let mut ovf_fillers = alloc::vec::Vec::new();
                for j in 0..RMAP_OVERFLOW_CACHE_PER_SHARD + 4 {
                    let p = shard_frames[RMAP_SLOTS_PER_SHARD + j];
                    let va = 0x3000_0000 + j * 4096;
                    assert!(!rmap_add(p, 602, va, RMAP_FLAG_FILE));
                    let s = crate::memory::anon_mapcount_slot_for_phys(p).unwrap();
                    if meta_has_untracked_file_4k(s) {
                        rmap_reconcile_frame_on_free(p, 1);
                        break;
                    }
                    ovf_fillers.push((p, va));
                }

                // Install uncached file-backed 2 MiB alias B on HEAD.
                assert!(!rmap_add(
                    HEAD,
                    603,
                    0x4200_0000,
                    RMAP_FLAG_FILE | RMAP_FLAG_HUGE_2M
                ));
                assert!(meta_has_untracked_file_2m(head_slot));
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert_eq!(rmap_lookup_flags(HEAD, 603, 0x4200_0000), None);

                // Split B using the exact `page_table.rs` lookup-miss fallback.
                let sub_flags = rmap_lookup_flags(HEAD, 603, 0x4200_0000).unwrap_or(RMAP_FLAG_ANON)
                    & !RMAP_FLAG_HUGE_2M;
                rmap_split_huge_2m(HEAD, 603, 0x4200_0000, sub_flags);
                assert_eq!(
                    meta_anon_2m_count(head_slot),
                    1,
                    "splitting uncached file 2M alias must not debit cached anon 2M alias"
                );
                let (act1, inact1) = crate::reclaim::lru_anon_pages_in_range(HEAD, 512);
                assert_eq!(act1 + inact1, 512);

                // Tear down all 512 split leaves of B: every split leaf's `anon_4k`
                // count must drain to 0 while surviving anon 2M alias A keeps head +
                // interior anonymous residency, fork fallback, and LRU intact.
                let mut phys_batch = alloc::vec::Vec::with_capacity(512);
                let mut va_batch = alloc::vec::Vec::with_capacity(512);
                for i in 0..512usize {
                    phys_batch.push(HEAD + (i as u64) * 4096);
                    va_batch.push(0x4200_0000 + i * 4096);
                }
                let expected_tracked = (1..512usize)
                    .filter(|&i| RmapTable::shard_idx(HEAD + (i as u64) * 4096) != head_shard)
                    .count();
                assert_eq!(
                    rmap_remove_pte_batch_4k(603, &phys_batch, &va_batch),
                    expected_tracked,
                    "tracked split leaves outside saturated head_shard must be removed"
                );
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(
                        meta_anon_4k_count(s),
                        0,
                        "all 512 split-leaf 4K counts must drain to 0 before fork fallback"
                    );
                }
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert!(rmap_frame_has_anon_mapping(HEAD));
                assert!(rmap_frame_has_anon_mapping(INTERIOR));
                let (act1b, inact1b) = crate::reclaim::lru_anon_pages_in_range(HEAD, 512);
                assert_eq!(act1b + inact1b, 512);
                let fork_item = [RmapCloneItem {
                    phys_addr: INTERIOR,
                    va: 0x4401_1000,
                    extra_flags: 0,
                    fallback_backing: RMAP_FLAG_FILE,
                    check_anon_fallback: true,
                }];
                rmap_clone_from_parent_batch(999, 604, &fork_item);
                assert_eq!(
                    rmap_lookup_flags(INTERIOR, 604, 0x4401_1000),
                    Some(RMAP_FLAG_ANON)
                );
                assert!(rmap_remove_pte(INTERIOR, 604, 0x4401_1000));

                // Reconcile HEAD span cleanly back to zero before Scenario 2.
                rmap_reconcile_frame_on_free(HEAD, 512);
                assert_eq!(head_slot.load(Ordering::Acquire), 0);
                assert_eq!(crate::reclaim::lru_anon_pages_in_range(HEAD, 512), (0, 0));

                // Re-fill the single `overflow_cache` slot freed when cached A was purged.
                let extra_ovf =
                    shard_frames[RMAP_SLOTS_PER_SHARD + RMAP_OVERFLOW_CACHE_PER_SHARD + 5];
                assert!(!rmap_add(extra_ovf, 602, 0x3F00_0000, RMAP_FLAG_FILE));
                let extra_ovf_slot = crate::memory::anon_mapcount_slot_for_phys(extra_ovf).unwrap();
                assert!(!meta_has_untracked_file_4k(extra_ovf_slot));
                ovf_fillers.push((extra_ovf, 0x3F00_0000));

                // Scenario 2: uncached anonymous 2 MiB alias A (`UNTRACKED_ANON`) +
                // uncached file-backed 2 MiB alias B (`UNTRACKED_FILE_2M`).
                // Splitting B MUST still suppress the inferred 2M anon debit!
                assert!(!rmap_add(
                    HEAD,
                    611,
                    0x5000_0000,
                    RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
                ));
                assert!(meta_has_untracked_anon(head_slot));
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert!(!rmap_add(
                    HEAD,
                    612,
                    0x5200_0000,
                    RMAP_FLAG_FILE | RMAP_FLAG_HUGE_2M
                ));
                assert!(meta_has_untracked_file_2m(head_slot));

                let sub_flags2 = rmap_lookup_flags(HEAD, 612, 0x5200_0000)
                    .unwrap_or(RMAP_FLAG_ANON)
                    & !RMAP_FLAG_HUGE_2M;
                rmap_split_huge_2m(HEAD, 612, 0x5200_0000, sub_flags2);
                assert_eq!(
                    meta_anon_2m_count(head_slot),
                    1,
                    "splitting uncached file 2M alias must not debit uncached anon 2M alias"
                );
                let mut va_batch2 = alloc::vec::Vec::with_capacity(512);
                for i in 0..512usize {
                    va_batch2.push(0x5200_0000 + i * 4096);
                }
                assert_eq!(
                    rmap_remove_pte_batch_4k(612, &phys_batch, &va_batch2),
                    expected_tracked
                );
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(
                        meta_anon_4k_count(s),
                        0,
                        "all 512 split-leaf 4K counts must drain to 0 in Scenario 2"
                    );
                }
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert!(rmap_frame_has_anon_mapping(HEAD));
                assert!(rmap_frame_has_anon_mapping(INTERIOR));
                let (act2, inact2) = crate::reclaim::lru_anon_pages_in_range(HEAD, 512);
                assert_eq!(act2 + inact2, 512);

                // Authoritative physical release cleans up Scenario 2 cleanly.
                rmap_reconcile_frame_on_free(HEAD, 512);
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(s.load(Ordering::Acquire), 0);
                }
                assert_eq!(crate::reclaim::lru_anon_pages_in_range(HEAD, 512), (0, 0));

                // Scenario 3: anonymous-only uncached 2 MiB split with BOTH main shard
                // and `overflow_cache` exhausted exercises the successful
                // `inferred_split_old_2m == 1` branch: splitting transitions `anon_2m`
                // 1 -> 0, sets all 512 `anon_4k` counts to 1, and tearing down the 512
                // leaves drains all counts and `GLOBAL_LRU` to `(0, 0)` BEFORE any
                // physical-release reconciliation!
                assert!(!rmap_add(
                    HEAD,
                    621,
                    0x6000_0000,
                    RMAP_FLAG_ANON | RMAP_FLAG_HUGE_2M
                ));
                assert!(meta_has_untracked_anon(head_slot));
                assert!(!meta_has_untracked_file_2m(head_slot));
                assert_eq!(meta_anon_2m_count(head_slot), 1);
                assert_eq!(rmap_lookup_flags(HEAD, 621, 0x6000_0000), None);
                assert_eq!(crate::reclaim::lru_anon_pages_in_range(HEAD, 512), (0, 512));

                let sub_flags3 = rmap_lookup_flags(HEAD, 621, 0x6000_0000)
                    .unwrap_or(RMAP_FLAG_ANON)
                    & !RMAP_FLAG_HUGE_2M;
                rmap_split_huge_2m(HEAD, 621, 0x6000_0000, sub_flags3);
                assert_eq!(
                    meta_anon_2m_count(head_slot),
                    0,
                    "anonymous-only uncached 2M split must transition anon_2m 1 -> 0"
                );
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(
                        meta_anon_4k_count(s),
                        1,
                        "each split leaf must carry exact anon_4k == 1"
                    );
                }
                let (act3, inact3) = crate::reclaim::lru_anon_pages_in_range(HEAD, 512);
                assert_eq!(act3 + inact3, 512);

                let mut va_batch3 = alloc::vec::Vec::with_capacity(512);
                for i in 0..512usize {
                    va_batch3.push(0x6000_0000 + i * 4096);
                }
                assert_eq!(
                    rmap_remove_pte_batch_4k(621, &phys_batch, &va_batch3),
                    expected_tracked
                );
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(meta_anon_4k_count(s), 0);
                }
                assert_eq!(meta_anon_2m_count(head_slot), 0);
                assert!(!rmap_frame_has_anon_mapping(HEAD));
                assert!(!rmap_frame_has_anon_mapping(INTERIOR));
                assert_eq!(
                    crate::reclaim::lru_anon_pages_in_range(HEAD, 512),
                    (0, 0),
                    "anonymous-only uncached split teardown must drain GLOBAL_LRU before frame free"
                );

                // Final physical-release reconciliation clears sticky overflow bits.
                rmap_reconcile_frame_on_free(HEAD, 512);
                for i in 0..512u64 {
                    let s = crate::memory::anon_mapcount_slot_for_phys(HEAD + i * 4096).unwrap();
                    assert_eq!(s.load(Ordering::Acquire), 0);
                }

                // Clean up all shard fillers.
                for (p, va) in ovf_fillers {
                    assert!(rmap_remove(p, 602, va));
                    rmap_reconcile_frame_on_free(p, 1);
                }
                for (phys, va) in main_fillers {
                    assert!(rmap_remove(phys, 600, va));
                }
                assert_eq!(
                    crate::reclaim::lru_anon_pages_in_range(
                        MIXED_SPLIT_ZONE_BASE,
                        MIXED_SPLIT_ZONE_PAGES
                    ),
                    (0, 0)
                );
            },
        );
    }
}
