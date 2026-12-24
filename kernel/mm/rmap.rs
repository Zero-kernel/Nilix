//! Physical Reverse-Mapping (`rmap`) Table
//!
//! Maps physical 4 KiB frame addresses to the set of `(as_id, va, flags)` user
//! mappings currently referencing that frame, enabling `kswapd`/reclaim/compaction
//! to locate all page-table entries referencing a candidate frame without
//! linearly scanning every process's address space.
//!
//! # Locking & Allocation Invariants
//!
//! - Backed entirely by fixed-size `.bss` shards (`RMAP_SHARDS = 16`,
//!   `RMAP_SLOTS_PER_SHARD = 256`, 4096 total tracked mappings) — zero heap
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

/// Packed per-frame `ANON_MAPCOUNT` `AtomicU32` layout (serialized under the
/// frame's `RmapShard` lock so counts stay exact even if the bounded rmap table
/// saturates and drops entries):
/// - bits `0..15`: count of live 4 KiB anonymous mappings of this frame
/// - bits `15..30`: on 2 MiB-aligned head frames, count of live 2 MiB huge anon mappings
/// - bit `30`: set iff a non-anonymous mapping of this frame (or saturated anon
///   count) overflowed the bounded rmap table; cleared when the frame is freed
/// - bit `31`: set iff this 4 KiB frame is currently individually accounted (+1)
///   in `GLOBAL_LRU.total_resident_anon`.
const META_ANON_4K_MASK: u32 = 0x7FFF;
const META_ANON_2M_SHIFT: u32 = 15;
const META_ANON_2M_MASK: u32 = 0x7FFF;
const META_FLAG_NON_ANON_OVERFLOW: u32 = 1 << 30;
const META_FLAG_ACCOUNTED_4K: u32 = 1 << 31;
const META_FLAGS_MASK: u32 = META_FLAG_ACCOUNTED_4K | META_FLAG_NON_ANON_OVERFLOW;

#[inline]
fn meta_anon_4k_count(slot: &core::sync::atomic::AtomicU32) -> usize {
    (slot.load(Ordering::Relaxed) & META_ANON_4K_MASK) as usize
}

#[inline]
fn meta_anon_2m_count(slot: &core::sync::atomic::AtomicU32) -> usize {
    ((slot.load(Ordering::Relaxed) >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) as usize
}

#[inline]
fn meta_has_anon_4k(slot: &core::sync::atomic::AtomicU32) -> bool {
    meta_anon_4k_count(slot) > 0
}

#[inline]
fn meta_has_anon_2m(slot: &core::sync::atomic::AtomicU32) -> bool {
    meta_anon_2m_count(slot) > 0
}

#[inline]
fn meta_has_non_anon_overflow(slot: &core::sync::atomic::AtomicU32) -> bool {
    (slot.load(Ordering::Acquire) & META_FLAG_NON_ANON_OVERFLOW) != 0
}

#[inline]
fn meta_set_non_anon_overflow(slot: &core::sync::atomic::AtomicU32) {
    slot.fetch_or(META_FLAG_NON_ANON_OVERFLOW, Ordering::Release);
}

#[inline]
fn meta_has_accounted_4k(slot: &core::sync::atomic::AtomicU32) -> bool {
    (slot.load(Ordering::Relaxed) & META_FLAG_ACCOUNTED_4K) != 0
}

#[inline]
fn meta_set_accounted_4k(slot: &core::sync::atomic::AtomicU32, accounted: bool) {
    let cur = slot.load(Ordering::Relaxed);
    let next = if accounted {
        cur | META_FLAG_ACCOUNTED_4K
    } else {
        cur & !META_FLAG_ACCOUNTED_4K
    };
    slot.store(next, Ordering::Relaxed);
}

#[inline]
fn meta_adjust_counts(slot: &core::sync::atomic::AtomicU32, delta_4k: i32, delta_2m: i32) {
    let cur = slot.load(Ordering::Relaxed);
    let c4 = (cur & META_ANON_4K_MASK) as i32;
    let c2 = ((cur >> META_ANON_2M_SHIFT) & META_ANON_2M_MASK) as i32;
    let raw_n4 = c4 + delta_4k;
    let raw_n2 = c2 + delta_2m;
    let saturated = raw_n4 > META_ANON_4K_MASK as i32 || raw_n2 > META_ANON_2M_MASK as i32;
    let n4 = raw_n4.clamp(0, META_ANON_4K_MASK as i32) as u32;
    let n2 = raw_n2.clamp(0, META_ANON_2M_MASK as i32) as u32;
    let mut flags = cur & META_FLAGS_MASK;
    if saturated {
        flags |= META_FLAG_NON_ANON_OVERFLOW;
    }
    slot.store(flags | (n2 << META_ANON_2M_SHIFT) | n4, Ordering::Relaxed);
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

/// Checked reverse-mapping count result exposing shard saturation.
///
/// When `incomplete` is `true`, at least one registration hashing to the
/// queried frame's shard (or its covering 2 MiB head shard) was previously
/// dropped due to saturation; callers requiring completeness MUST fall back to
/// an address-space page-table walk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapCountResult {
    pub count: usize,
    pub incomplete: bool,
}

/// Checked reverse-mapping collection result exposing shard saturation or
/// output-buffer truncation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RmapCollectResult {
    /// Number of entries written into the caller's output slice.
    pub entries: usize,
    /// Total matching entries observed across exact and covering 2 MiB mappings.
    pub total_matching: usize,
    /// `true` if shard overflow occurred on an affected shard OR `total_matching > out.len()`.
    pub incomplete: bool,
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
        self.initialized = true;
    }

    #[inline]
    fn bucket_idx(phys_addr: u64) -> usize {
        let pfn = phys_addr >> 12;
        // SplitMix64 finalizer step for uniform bucket distribution across PFNs.
        let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 27)) as usize) & (RMAP_BUCKETS_PER_SHARD - 1)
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

    fn remove(&mut self, phys_addr: u64, as_id: u64, va: usize) -> Option<(u8, bool)> {
        if !self.initialized || self.count == 0 {
            return None;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut prev = NONE_SLOT;
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let next = self.slots[cur as usize].hash_next;
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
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

                let mut has_remaining_anon = false;
                if (removed_flags & RMAP_FLAG_ANON) != 0 {
                    let mut scan = self.buckets[b];
                    while scan != NONE_SLOT {
                        let s = &self.slots[scan as usize];
                        if s.phys_addr == phys_addr && (s.flags & RMAP_FLAG_ANON) != 0 {
                            has_remaining_anon = true;
                            break;
                        }
                        scan = s.hash_next;
                    }
                }
                return Some((removed_flags, has_remaining_anon));
            }
            prev = cur;
            cur = next;
        }
        None
    }

    fn remove_all_for_frame(&mut self, phys_addr: u64) -> (usize, bool) {
        if !self.initialized || self.count == 0 {
            return (0, false);
        }
        let b = Self::bucket_idx(phys_addr);
        let mut removed = 0usize;
        let mut had_anon = false;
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
                removed += 1;
            } else {
                prev = cur;
            }
            cur = next;
        }
        (removed, had_anon)
    }

    fn lookup_flags(&self, phys_addr: u64, as_id: u64, va: usize) -> Option<u8> {
        if !self.initialized || self.count == 0 {
            return None;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr && slot.as_id == as_id && slot.va == va {
                return Some(slot.flags & RMAP_PUBLIC_FLAG_MASK);
            }
            cur = slot.hash_next;
        }
        None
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

    fn count_tracked_anon(&self, phys_addr: u64, huge_2m: bool) -> usize {
        if !self.initialized || self.count == 0 {
            return 0;
        }
        let b = Self::bucket_idx(phys_addr);
        let mut n = 0usize;
        let mut cur = self.buckets[b];
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            if slot.phys_addr == phys_addr
                && (slot.flags & RMAP_FLAG_ANON) != 0
                && (((slot.flags & RMAP_FLAG_HUGE_2M) != 0) == huge_2m)
            {
                n += 1;
            }
            cur = slot.hash_next;
        }
        n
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
    meta_phys: Option<&core::sync::atomic::AtomicU32>,
    meta_head: Option<&core::sync::atomic::AtomicU32>,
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn remove_one_locked(
    phys_aligned: u64,
    huge_head: u64,
    as_id: u64,
    va_aligned: usize,
    is_huge_hint: bool,
    sync_global_lru: bool,
    meta_phys: Option<&core::sync::atomic::AtomicU32>,
    meta_head: Option<&core::sync::atomic::AtomicU32>,
    phys_shard: &mut RmapShard,
) -> (Option<(u8, bool)>, Option<bool>) {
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
    let rem = phys_shard.remove(phys_aligned, as_id, va_aligned);
    let mut overflow_anon_debited = false;
    if let Some(m) = meta_phys {
        if let Some((removed_flags, _)) = rem {
            let (d4, d2) = flag_anon_class(
                phys_aligned,
                huge_head,
                removed_flags & RMAP_PUBLIC_FLAG_MASK,
            );
            meta_adjust_counts(m, -d4, -d2);
        } else if phys_shard.overflow_drops > 0 {
            // Only debit per-frame anonymous mapcount on a removal miss when
            // this frame actually has an overflowed (untracked) anonymous
            // mapping (`meta_count > tracked_count`), so unmapped `rmap_flags == 0`
            // or non-anonymous misses never under-count live tracked anon entries.
            if is_huge_hint && phys_aligned == huge_head {
                if meta_anon_2m_count(m) > phys_shard.count_tracked_anon(phys_aligned, true) {
                    meta_adjust_counts(m, 0, -1);
                    overflow_anon_debited = true;
                }
            } else if meta_anon_4k_count(m) > phys_shard.count_tracked_anon(phys_aligned, false) {
                meta_adjust_counts(m, -1, 0);
                overflow_anon_debited = true;
            }
        }
    }
    let mut reconcile_after: Option<bool> = None;
    if sync_global_lru && (rem.is_some() || overflow_anon_debited) {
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
    (rem, reconcile_after)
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
}

impl RmapTable {
    pub const fn new() -> Self {
        Self {
            shards: [const { AlignedRmapShard::new() }; RMAP_SHARDS],
            split_state: AtomicU64::new(0),
            active_entries: AtomicUsize::new(0),
            inserts: AtomicU64::new(0),
            removals: AtomicU64::new(0),
            lookups: AtomicU64::new(0),
            overflow_drops: AtomicU64::new(0),
        }
    }

    /// Heap-allocate an `RmapTable` shard-by-shard so hosted unit test threads
    /// (2 MiB default stack) never stage the full 1 MiB table on their stack.
    #[cfg(test)]
    fn new_boxed() -> alloc::boxed::Box<Self> {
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
            boxed.assume_init()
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
    /// `GLOBAL_LRU` batched per `RmapShard` (16 shard locks instead of 511
    /// individual double-shard + `GLOBAL_LRU` lock acquisitions).
    fn reconcile_block_subpages_lru(&self, huge_head: u64, active_hint: bool) {
        let base_aligned = huge_head & !0x1f_ffff;
        let idx_head = Self::shard_idx(base_aligned);
        let meta_head = crate::memory::anon_mapcount_slot_for_phys(base_aligned);

        // Batch reconciliation per `RmapShard` (16 shards total instead of 511
        // separate double-shard + `GLOBAL_LRU` lock acquisitions), calling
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
                    let mut add_buf = [0u64; 32];
                    let mut add_len = 0usize;
                    let mut rem_buf = [0u64; 32];
                    let mut rem_len = 0usize;

                    for i in 1..512usize {
                        let sub_phys = base_aligned + (i as u64) * 4096;
                        if Self::shard_idx(sub_phys) != target_shard {
                            continue;
                        }
                        let meta_sub = crate::memory::anon_mapcount_slot_for_phys(sub_phys);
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
        let meta_phys = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
        } else {
            None
        };
        let meta_head = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(huge_head)
        } else {
            None
        };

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
            let insert_res =
                phys_shard.insert_with_prev(phys_aligned, as_id, va_aligned, pub_flags);
            if let Some(m) = meta_phys {
                if insert_res.is_err() && (pub_flags & RMAP_FLAG_ANON) == 0 {
                    meta_set_non_anon_overflow(m);
                }
                let (new_4k, new_2m) = flag_anon_class(phys_aligned, huge_head, pub_flags);
                let (old_4k, old_2m) = match insert_res {
                    Ok(Some(prev_flags)) => flag_anon_class(phys_aligned, huge_head, prev_flags),
                    Ok(None) | Err(()) => {
                        if is_split_head && (pub_flags & RMAP_FLAG_ANON) != 0 {
                            // Splitting an overflowed 2 MiB head entry transitions
                            // one 2 MiB mapping into one 4 KiB mapping on page 0.
                            (0, 1)
                        } else {
                            (0, 0)
                        }
                    }
                };
                meta_adjust_counts(m, new_4k - old_4k, new_2m - old_2m);
            }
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
                    let meta_phys = if sync_global_lru {
                        crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
                    } else {
                        None
                    };
                    let meta_head = if sync_global_lru {
                        crate::memory::anon_mapcount_slot_for_phys(huge_head)
                    } else {
                        None
                    };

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
                                        let has_anon = match meta_phys {
                                            Some(m) => meta_has_anon_4k(m) || meta_has_anon_2m(m),
                                            None => {
                                                if sync_global_lru {
                                                    false
                                                } else {
                                                    rmap_frame_has_anon_mapping(phys_aligned)
                                                }
                                            }
                                        };
                                        if has_anon {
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
                            let insert_res = phys_shard.insert_with_prev(
                                phys_aligned,
                                child_as_id,
                                va_aligned,
                                pub_flags,
                            );
                            if let Some(m) = meta_phys {
                                if insert_res.is_err() && (pub_flags & RMAP_FLAG_ANON) == 0 {
                                    meta_set_non_anon_overflow(m);
                                }
                                let (new_4k, new_2m) =
                                    flag_anon_class(phys_aligned, huge_head, pub_flags);
                                let (old_4k, old_2m) = match insert_res {
                                    Ok(Some(prev_flags)) => {
                                        flag_anon_class(phys_aligned, huge_head, prev_flags)
                                    }
                                    Ok(None) | Err(()) => (0, 0),
                                };
                                meta_adjust_counts(m, new_4k - old_4k, new_2m - old_2m);
                            }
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
        const CHUNK: usize = 16;
        let len = phys_addrs.len().min(vas.len());
        let mut total_removed = 0usize;
        let mut offset = 0usize;
        while offset < len {
            let end = (offset + CHUNK).min(len);
            let mut chunk_removed = 0usize;
            let mut reconcile_pending = [(0u64, false); CHUNK];
            let mut reconcile_len = 0usize;

            with_irqs_disabled(|| {
                for i in offset..end {
                    let phys_aligned = phys_addrs[i] & !0xfff;
                    let va_aligned = vas[i] & !0xfff;
                    let huge_head = phys_aligned & !0x1f_ffff;
                    let idx_phys = Self::shard_idx(phys_aligned);
                    let idx_head = Self::shard_idx(huge_head);
                    let meta_phys = if sync_global_lru {
                        crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
                    } else {
                        None
                    };
                    let meta_head = if sync_global_lru {
                        crate::memory::anon_mapcount_slot_for_phys(huge_head)
                    } else {
                        None
                    };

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
                    if rem.is_some() {
                        chunk_removed += 1;
                    }
                }
            });

            for &(huge_head, active_hint) in &reconcile_pending[..reconcile_len] {
                self.reconcile_block_subpages_lru(huge_head, active_hint);
            }
            if chunk_removed > 0 {
                self.active_entries
                    .fetch_sub(chunk_removed, Ordering::Relaxed);
                self.removals
                    .fetch_add(chunk_removed as u64, Ordering::Relaxed);
                total_removed += chunk_removed;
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
    ) -> Option<(u8, bool)> {
        let phys_aligned = phys_addr & !0xfff;
        let va_aligned = va & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
        } else {
            None
        };
        let meta_head = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(huge_head)
        } else {
            None
        };

        let (removed, reconcile_after) =
            with_two_shard_locks(&self.shards, idx_phys, idx_head, |phys_shard, _head_opt| {
                remove_one_locked(
                    phys_aligned,
                    huge_head,
                    as_id,
                    va_aligned,
                    is_huge_hint,
                    sync_global_lru,
                    meta_phys,
                    meta_head,
                    phys_shard,
                )
            });
        if let Some(active_hint) = reconcile_after {
            self.reconcile_block_subpages_lru(huge_head, active_hint);
        }
        if removed.is_some() {
            self.active_entries.fetch_sub(1, Ordering::Relaxed);
            self.removals.fetch_add(1, Ordering::Relaxed);
        }
        removed
    }

    fn remove_all_internal(&self, phys_addr: u64, sync_global_lru: bool) -> (usize, bool) {
        let phys_aligned = phys_addr & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let idx_phys = Self::shard_idx(phys_aligned);
        let idx_head = Self::shard_idx(huge_head);
        let meta_phys = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(phys_aligned)
        } else {
            None
        };
        let meta_head = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(huge_head)
        } else {
            None
        };

        let mut reconcile_after: Option<bool> = None;
        let (removed, had_anon) =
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
                let (removed, had_anon) = phys_shard.remove_all_for_frame(phys_aligned);
                if let Some(m) = meta_phys {
                    m.store(0, Ordering::Relaxed);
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
                (removed, had_anon)
            });
        if let Some(active_hint) = reconcile_after {
            self.reconcile_block_subpages_lru(huge_head, active_hint);
        }
        if removed > 0 {
            self.active_entries.fetch_sub(removed, Ordering::Relaxed);
            self.removals.fetch_add(removed as u64, Ordering::Relaxed);
        }
        (removed, had_anon)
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
        let meta_head = if sync_global_lru {
            crate::memory::anon_mapcount_slot_for_phys(base_aligned)
        } else {
            None
        };

        let _guard = SplitWriterGuard::enter(&self.split_state);
        // Install subpages 1..512 FIRST grouped per `RmapShard` (16 shard locks
        // instead of 511 individual shard-lock round-trips) while `base_aligned`
        // still holds the covering 2 MiB entry, then atomically update the head
        // entry (page 0) in place from `HUGE_2M` to `leaf_flags`.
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
                        let meta_phys = if sync_global_lru {
                            crate::memory::anon_mapcount_slot_for_phys(sub_phys)
                        } else {
                            None
                        };
                        let had_accounted_4k_before = match meta_phys {
                            Some(m) => meta_has_accounted_4k(m),
                            None => phys_shard.has_accounted_4k(sub_phys),
                        };
                        let insert_res =
                            phys_shard.insert_with_prev(sub_phys, as_id, sub_va, pub_flags);
                        if let Some(m) = meta_phys {
                            if insert_res.is_err() && (pub_flags & RMAP_FLAG_ANON) == 0 {
                                meta_set_non_anon_overflow(m);
                            }
                            let (new_4k, new_2m) =
                                flag_anon_class(sub_phys, base_aligned, pub_flags);
                            let (old_4k, old_2m) = match insert_res {
                                Ok(Some(prev_flags)) => {
                                    flag_anon_class(sub_phys, base_aligned, prev_flags)
                                }
                                Ok(None) | Err(()) => (0, 0),
                            };
                            meta_adjust_counts(m, new_4k - old_4k, new_2m - old_2m);
                        }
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

    /// Evaluate per-frame completeness from per-frame `ANON_MAPCOUNT` metadata
    /// when available, falling back to shard-level `shard_overflow` only when
    /// per-frame metadata is absent (e.g. standalone unit-test tables).
    ///
    /// Separating lifetime `overflow_drops` statistics from per-frame state
    /// ensures a transient shard overflow never permanently disables reclaim or
    /// compaction for unaffected frames or after overflowed mappings are freed.
    #[inline]
    fn frame_incomplete_from_meta(
        phys_meta: Option<&core::sync::atomic::AtomicU32>,
        is_huge_head: bool,
        found_anon_4k: usize,
        found_anon_2m: usize,
        shard_overflow: bool,
    ) -> bool {
        let Some(meta) = phys_meta else {
            return shard_overflow;
        };
        if meta_has_non_anon_overflow(meta) {
            return true;
        }
        if found_anon_4k < meta_anon_4k_count(meta) {
            return true;
        }
        if is_huge_head && found_anon_2m < meta_anon_2m_count(meta) {
            return true;
        }
        false
    }

    /// Copy up to `out.len()` reverse mappings for `phys_addr` (including any
    /// covering 2 MiB huge-page mapping whose interior contains `phys_addr`) into
    /// `out`, dropping leaf shard locks before returning.
    ///
    /// Reports `incomplete = true` if this frame (or its covering 2 MiB head)
    /// has an untracked overflowed mapping, if a concurrent 2 MiB huge-page
    /// split overlapped all retry attempts, OR if `total_matching > out.len()`.
    pub fn collect_for_frame_checked(
        &self,
        phys_addr: u64,
        out: &mut [RmapEntry],
    ) -> RmapCollectResult {
        let phys_aligned = phys_addr & !0xfff;
        let huge_head = phys_aligned & !0x1f_ffff;
        let sub_offset = (phys_aligned - huge_head) as usize;
        let meta_phys = crate::memory::anon_mapcount_slot_for_phys(phys_aligned);
        let meta_head = if sub_offset != 0 {
            crate::memory::anon_mapcount_slot_for_phys(huge_head)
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
            let (mut total_matching, mut incomplete) =
                with_shard_lock(self.shard_for(phys_aligned), |shard| {
                    let (matched, anon_4k, anon_2m, shard_ovf) = shard.collect_matching(
                        phys_aligned,
                        phys_aligned,
                        0,
                        false,
                        out,
                        &mut written,
                    );
                    let inc = Self::frame_incomplete_from_meta(
                        meta_phys,
                        sub_offset == 0,
                        anon_4k,
                        anon_2m,
                        shard_ovf,
                    );
                    (matched, inc)
                });

            if sub_offset != 0 {
                let (huge_matched, huge_incomplete) =
                    with_shard_lock(self.shard_for(huge_head), |shard| {
                        let (matched, _anon_4k, anon_2m, shard_ovf) = shard.collect_matching(
                            huge_head,
                            phys_aligned,
                            sub_offset,
                            true,
                            out,
                            &mut written,
                        );
                        let inc = match meta_head {
                            Some(mh) => {
                                meta_has_non_anon_overflow(mh) || anon_2m < meta_anon_2m_count(mh)
                            }
                            None => shard_ovf,
                        };
                        (matched, inc)
                    });
                total_matching += huge_matched;
                incomplete |= huge_incomplete;
            }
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
        let (mut total_matching, _, _, _) =
            with_shard_lock(self.shard_for(phys_aligned), |shard| {
                shard.collect_matching(phys_aligned, phys_aligned, 0, false, out, &mut written)
            });
        if sub_offset != 0 {
            let (huge_matched, _, _, _) = with_shard_lock(self.shard_for(huge_head), |shard| {
                shard.collect_matching(huge_head, phys_aligned, sub_offset, true, out, &mut written)
            });
            total_matching += huge_matched;
        }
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
        let meta_phys = crate::memory::anon_mapcount_slot_for_phys(phys_aligned);
        let meta_head = if sub_offset != 0 {
            crate::memory::anon_mapcount_slot_for_phys(huge_head)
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
            let (mut count, mut incomplete) =
                with_shard_lock(self.shard_for(phys_aligned), |shard| {
                    let (matched, anon_4k, anon_2m, shard_ovf) =
                        shard.count_matching(phys_aligned, false);
                    let inc = Self::frame_incomplete_from_meta(
                        meta_phys,
                        sub_offset == 0,
                        anon_4k,
                        anon_2m,
                        shard_ovf,
                    );
                    (matched, inc)
                });
            if sub_offset != 0 {
                let (huge_count, huge_incomplete) =
                    with_shard_lock(self.shard_for(huge_head), |shard| {
                        let (matched, _anon_4k, anon_2m, shard_ovf) =
                            shard.count_matching(huge_head, true);
                        let inc = match meta_head {
                            Some(mh) => {
                                meta_has_non_anon_overflow(mh) || anon_2m < meta_anon_2m_count(mh)
                            }
                            None => shard_ovf,
                        };
                        (matched, inc)
                    });
                count += huge_count;
                incomplete |= huge_incomplete;
            }
            let s2 = self.split_state.load(Ordering::SeqCst);
            if s1 == s2 {
                return RmapCountResult { count, incomplete };
            }
            core::hint::spin_loop();
        }

        let (mut count, _, _, _) = with_shard_lock(self.shard_for(phys_aligned), |shard| {
            shard.count_matching(phys_aligned, false)
        });
        if sub_offset != 0 {
            let (huge_count, _, _, _) = with_shard_lock(self.shard_for(huge_head), |shard| {
                shard.count_matching(huge_head, true)
            });
            count += huge_count;
        }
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
static KERNEL_RMAP: RmapTable = RmapTable::new();

#[inline]
pub fn rmap_add(phys_addr: u64, as_id: u64, va: usize, flags: u8) -> bool {
    KERNEL_RMAP
        .add_internal(phys_addr, as_id, va, flags, true)
        .is_ok()
}

#[inline]
pub fn rmap_remove(phys_addr: u64, as_id: u64, va: usize) -> bool {
    KERNEL_RMAP
        .remove_internal(phys_addr, as_id, va, false, true)
        .is_some()
}

/// Batched parent-to-child reverse-mapping clone for `fork()` against `KERNEL_RMAP`.
#[inline]
pub fn rmap_clone_from_parent_batch(parent_as_id: u64, child_as_id: u64, items: &[RmapCloneItem]) {
    KERNEL_RMAP.clone_from_parent_batch_internal(parent_as_id, child_as_id, items, true);
}

/// Batched 4 KiB reverse-mapping removal for address-space teardown against `KERNEL_RMAP`.
#[inline]
pub fn rmap_remove_batch_4k(as_id: u64, phys_addrs: &[u64], vas: &[usize]) -> usize {
    KERNEL_RMAP.remove_batch_4k_internal(as_id, phys_addrs, vas, true)
}

/// Remove a 2 MiB huge-page reverse mapping `(base_phys, as_id, va_2m)`.
/// Passing the huge-page hint lets per-frame anonymous mapcount accounting
/// debit the 2 MiB refcount cleanly even if the rmap shard previously overflowed.
#[inline]
pub fn rmap_remove_huge_2m(base_phys: u64, as_id: u64, va_2m: usize) -> bool {
    KERNEL_RMAP
        .remove_internal(base_phys, as_id, va_2m, true, true)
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
/// live anonymous mapping (4 KiB or 2 MiB) for `phys_addr`, even when the
/// bounded rmap table has overflowed.
#[inline]
pub fn rmap_frame_has_anon_mapping(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys_aligned) {
        return meta_has_anon_4k(slot) || meta_has_anon_2m(slot);
    }
    false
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

/// Clear per-frame non-anonymous rmap overflow state when physical frames are
/// freed back to the buddy allocator so recycled frames never stay marked
/// `incomplete = true`.
#[inline]
pub fn rmap_clear_frame_overflow_on_free(base_phys: u64, pages: usize) {
    let base_aligned = base_phys & !0xfff;
    for i in 0..pages {
        let phys = base_aligned.saturating_add((i as u64) * 4096);
        if let Some(slot) = crate::memory::anon_mapcount_slot_for_phys(phys) {
            if (slot.load(Ordering::Acquire) & META_FLAG_NON_ANON_OVERFLOW) != 0 {
                slot.fetch_and(!META_FLAG_NON_ANON_OVERFLOW, Ordering::Release);
            }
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

    #[test]
    fn rmap_add_dedup_collect_and_remove_multi_as_mappings() {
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
        const TEST_BASE: u64 = 0x1000_0000;
        const BACKING_PAGES: usize = 40_000;
        let backing: alloc::vec::Vec<core::sync::atomic::AtomicU32> = (0..BACKING_PAGES)
            .map(|_| core::sync::atomic::AtomicU32::new(0))
            .collect();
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

        let sat_table = RmapTable::new_boxed();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, &backing, || {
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
            // every frame cleanly back to zero.
            for (i, &phys) in shard0_frames.iter().enumerate() {
                let _ = sat_table.remove_internal(phys, 77, 0x3000_0000 + i * 4096, false, true);
            }
            let (act_end, inact_end) =
                crate::reclaim::lru_anon_pages_in_range(TEST_BASE, BACKING_PAGES);
            assert_eq!(act_end + inact_end, 0);
            assert!(backing.iter().all(|s| s.load(Ordering::Relaxed) == 0));
        });
    }

    #[test]
    fn rmap_per_frame_completeness_recovers_after_shard_overflow() {
        const TEST_BASE: u64 = 0x2000_0000;
        const BACKING_PAGES: usize = 40_000;
        let backing: alloc::vec::Vec<core::sync::atomic::AtomicU32> = (0..BACKING_PAGES)
            .map(|_| core::sync::atomic::AtomicU32::new(0))
            .collect();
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

        let table = RmapTable::new_boxed();
        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, &backing, || {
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

            // An overflowed anon frame has tracked=0 < meta_anon_4k=1 -> incomplete=true.
            let mut out = [RmapEntry::default(); 4];
            let ovf_phys = shard0_frames[RMAP_SLOTS_PER_SHARD];
            assert!(
                table
                    .collect_for_frame_checked(ovf_phys, &mut out)
                    .incomplete
            );
            assert!(table.mapping_count_checked(ovf_phys).incomplete);

            // A tracked frame in the SAME saturated shard has tracked=1 == meta_anon_4k=1
            // -> incomplete=false (reclaim & compaction keep working for unaffected frames).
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

            // 2. Remove every mapping in shard 0 and free the file frame.
            for (i, &phys) in shard0_frames[..RMAP_SLOTS_PER_SHARD + 16]
                .iter()
                .enumerate()
            {
                let _ = table.remove_internal(phys, 88, 0x4000_0000 + i * 4096, false, true);
            }
            rmap_clear_frame_overflow_on_free(file_phys, 1);
            assert!(
                !table
                    .collect_for_frame_checked(file_phys, &mut out)
                    .incomplete
            );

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
        const BASE: u64 = 0x1400_0000;
        const PAGES: usize = 32;
        let backing: alloc::vec::Vec<core::sync::atomic::AtomicU32> = (0..PAGES)
            .map(|_| core::sync::atomic::AtomicU32::new(0))
            .collect();
        let gtable = RmapTable::new_boxed();
        crate::memory::with_test_anon_mapcount_zone(BASE, &backing, || {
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
}
