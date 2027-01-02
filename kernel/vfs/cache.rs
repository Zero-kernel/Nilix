//! VFS Directory Entry Cache (`dcache`) and Inode Cache (`icache`)
//!
//! Provides Linux-style bounded, sharded O(1) path-component and inode caching:
//! - **`dcache`**: 16 shards x 64 entries (1,024 dentries) keyed by
//!   `(fs_id, parent_ino, name)` (inline names up to 64 bytes), supporting both
//!   positive `(child_ino)` and negative (`ENOENT`) entries with dual intrusive
//!   LRU lists so a negative-lookup flood can never evict hot positive dentries.
//! - **`icache`**: 16 shards x 64 entries (1,024 live `Arc<dyn Inode>` handles)
//!   keyed by `(fs_id, ino)` with O(1) intrusive hash chains and O(1) LRU
//!   eviction. Only `icache` holds strong `Arc<dyn Inode>` references, keeping
//!   inode ownership centralized and making `dcache` eviction/invalidation pure
//!   POD work.
//! - **Zero dynamic heap allocation**: Fixed `.bss` pools avoid OOM paths,
//!   satisfy `lint-fallible`, and never perturb `HeapClass::Vfs` budgets.
//! - **Strict lock ordering**: Every shard mutex is a strict leaf lock — never
//!   held across `FileSystem::lookup`, `TOPOLOGY`, `MountTable`, or dropping an
//!   evicted/invalidated `Arc<dyn Inode>`.
//! - **Exact coherence**:
//!   - Dynamic/virtual/case-insensitive/stacked/userspace filesystems
//!     (`procfs`, `sysfs`, `devfs`, `devpts`, `cgroup2`, `tracefs`, `bpffs`,
//!     `fuse`, `virtiofs`, `overlay`, `vfat`, `hugetlbfs`) bypass caching.
//!   - Disk-backed filesystems with an I/O fault latch (`Ext2Fs`) bypass cache
//!     hits when `!fs.is_cache_healthy()` so `FsError::Io` is always reported.
//!   - Targeted VFS mutations (`create`, `mkdir`, `mknod`, `symlink`, `link`,
//!     `unlink`, `rmdir`, `rename`) invalidate only the affected entries under
//!     `topology::write_targeted()` strictly BEFORE `Arc::strong_count` checks
//!     and `fs.*` calls, keeping unrelated hot entries warm.
//!   - Untargeted writes (`mount`, `umount`, `pivot_root`, `setup()`, OverlayFS
//!     mutations) flush the caches cleanly, and `MountNamespace` destruction
//!     evicts every filesystem in the destroyed namespace before dropping mounts.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};
use spin::Mutex;

use crate::traits::{DacMeta, FileSystem, Inode, VfsCacheMode};
use crate::types::FsError;

/// Number of independent hash shards in `dcache`.
pub const DCACHE_SHARDS: usize = 16;
/// Maximum dentries per shard (`16 * 128 = 2,048` total).
pub const DCACHE_ENTRIES_PER_SHARD: usize = 128;
/// Hash buckets per `dcache` shard (power of two).
const DCACHE_BUCKETS_PER_SHARD: usize = 128;
/// Maximum negative dentries per shard (half of shard capacity so negative
/// lookup floods can never evict the hot positive working set).
pub const DCACHE_MAX_NEGATIVE_PER_SHARD: usize = 64;
/// Maximum inline component name length cached in `dcache` (Linux `NAME_MAX`).
pub const DCACHE_MAX_NAME_LEN: usize = 255;

/// Number of independent hash shards in `icache`.
pub const ICACHE_SHARDS: usize = 16;
/// Maximum cached inodes per shard (`16 * 128 = 2,048` total).
pub const ICACHE_ENTRIES_PER_SHARD: usize = 128;
/// Hash buckets per `icache` shard (power of two).
const ICACHE_BUCKETS_PER_SHARD: usize = 128;
/// Bounded stack batch size for draining `icache` entries outside shard locks.
const ICACHE_DRAIN_BATCH: usize = 32;

/// Zero-encoded null link so all static `dcache`/`icache` tables and RCU
/// mirrors stay all-zero in ELF `.bss` (0 bytes on disk). Valid slot `idx`
/// is encoded as `idx + 1` (`1..=ENTRIES_PER_SHARD`).
const LINK_NONE: u16 = 0;

#[inline]
const fn link_of(idx: usize) -> u16 {
    (idx + 1) as u16
}

#[inline]
const fn slot_idx(link: u16) -> usize {
    (link - 1) as usize
}

/// Point-in-time diagnostic counters for the VFS `dcache` and `icache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VfsCacheStats {
    pub dcache_hits: u64,
    pub dcache_neg_hits: u64,
    pub dcache_misses: u64,
    pub dcache_evictions: u64,
    pub dcache_entries: usize,
    pub dcache_neg_entries: usize,
    pub icache_hits: u64,
    pub icache_misses: u64,
    pub icache_evictions: u64,
    pub icache_entries: usize,
    pub rcu_walk_hits: u64,
    pub rcu_walk_neg_hits: u64,
    pub rcu_walk_fallbacks: u64,
}

static DCACHE_HITS: AtomicU64 = AtomicU64::new(0);
static DCACHE_NEG_HITS: AtomicU64 = AtomicU64::new(0);
static DCACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static DCACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

static ICACHE_HITS: AtomicU64 = AtomicU64::new(0);
static ICACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static ICACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

static RCU_WALK_HITS: AtomicU64 = AtomicU64::new(0);
static RCU_WALK_NEG_HITS: AtomicU64 = AtomicU64::new(0);
static RCU_WALK_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn record_rcu_walk_hit() {
    // lint-fetch-add: allow (statistics counter)
    RCU_WALK_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_rcu_walk_neg_hit() {
    // lint-fetch-add: allow (statistics counter)
    RCU_WALK_NEG_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_rcu_walk_fallback() {
    // lint-fetch-add: allow (statistics counter)
    RCU_WALK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Exact bitmask of non-empty `dcache` shards (bit `s` set iff shard `s` has >= 1
/// entry; updated strictly while holding `DCACHE_SHARDS_ARR[s]`).
static DCACHE_NONEMPTY_MASK: AtomicU16 = AtomicU16::new(0);
/// Exact bitmask of non-empty `icache` shards (bit `s` set iff shard `s` has >= 1
/// entry; updated strictly while holding `ICACHE_SHARDS_ARR[s]`).
static ICACHE_NONEMPTY_MASK: AtomicU16 = AtomicU16::new(0);
/// Monotonic global `icache` invalidation epoch (zero-initialized in `.bss`).
/// Bumped lock-free on `topology::write()` entry and exit so pre-existing
/// `icache` entries become immediately unreachable under `topology::write()`
/// while their strong `Arc<dyn Inode>` retirement runs strictly outside
/// `topology` via [`invalidate_icache_before`].
static ICACHE_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Round-robin starting shard cursors so repeated memory-pressure shrinks evict
/// cold entries evenly across all active shards instead of thrashing shard 0.
static DCACHE_SHRINK_CURSOR: AtomicU64 = AtomicU64::new(0);
static ICACHE_SHRINK_CURSOR: AtomicU64 = AtomicU64::new(0);

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_dentry_key(fs_id: u64, parent_ino: u64, name: &[u8]) -> u64 {
    let mut h: u64 =
        0xcbf2_9ce4_8422_2325 ^ splitmix64(fs_id) ^ splitmix64(parent_ino.rotate_left(17));
    for &b in name {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h)
}

#[inline]
fn hash_inode_key(fs_id: u64, ino: u64) -> u64 {
    splitmix64(fs_id ^ splitmix64(ino))
}

#[inline]
fn dcache_shard_and_bucket(hash: u64) -> (usize, usize) {
    let shard = (hash as usize) & (DCACHE_SHARDS - 1);
    let bucket = ((hash >> 8) as usize) & (DCACHE_BUCKETS_PER_SHARD - 1);
    (shard, bucket)
}

#[inline]
fn icache_shard_and_bucket(hash: u64) -> (usize, usize) {
    let shard = (hash as usize) & (ICACHE_SHARDS - 1);
    let bucket = ((hash >> 8) as usize) & (ICACHE_BUCKETS_PER_SHARD - 1);
    (shard, bucket)
}

// ============================================================================
// Directory Entry Cache (`Dcache`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum DentryState {
    Free = 0,
    Positive = 1,
    Negative = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DcacheValue {
    Positive(u64),
    Negative,
}

#[derive(Clone, Copy)]
struct DentrySlot {
    fs_id: u64,
    parent_ino: u64,
    child_ino: u64,
    hash: u64,
    name: [u8; DCACHE_MAX_NAME_LEN],
    name_len: u8,
    state: DentryState,
    bucket: u8,
    hash_prev: u16,
    hash_next: u16,
    lru_prev: u16,
    lru_next: u16,
}

impl DentrySlot {
    const fn empty() -> Self {
        Self {
            fs_id: 0,
            parent_ino: 0,
            child_ino: 0,
            hash: 0,
            name: [0u8; DCACHE_MAX_NAME_LEN],
            name_len: 0,
            state: DentryState::Free,
            bucket: 0,
            hash_prev: LINK_NONE,
            hash_next: LINK_NONE,
            lru_prev: LINK_NONE,
            lru_next: LINK_NONE,
        }
    }

    #[inline]
    fn matches(&self, fs_id: u64, parent_ino: u64, name: &[u8], hash: u64) -> bool {
        self.state != DentryState::Free
            && self.hash == hash
            && self.fs_id == fs_id
            && self.parent_ino == parent_ino
            && usize::from(self.name_len) == name.len()
            && &self.name[..name.len()] == name
    }
}

struct DcacheShard {
    initialized: bool,
    slots: [DentrySlot; DCACHE_ENTRIES_PER_SHARD],
    buckets: [u16; DCACHE_BUCKETS_PER_SHARD],
    free_head: u16,
    pos_lru_head: u16,
    pos_lru_tail: u16,
    neg_lru_head: u16,
    neg_lru_tail: u16,
    pos_count: u16,
    neg_count: u16,
}

#[derive(Clone, Copy)]
struct RcuShardDelta {
    buckets: [u8; 4],
    bucket_len: u8,
    slots: [u16; 4],
    slot_len: u8,
}

impl RcuShardDelta {
    const fn empty() -> Self {
        Self {
            buckets: [0; 4],
            bucket_len: 0,
            slots: [0; 4],
            slot_len: 0,
        }
    }

    #[inline]
    fn push_bucket(&mut self, bucket: u8) {
        let len = usize::from(self.bucket_len);
        for i in 0..len {
            if self.buckets[i] == bucket {
                return;
            }
        }
        if len < self.buckets.len() {
            self.buckets[len] = bucket;
            self.bucket_len += 1;
        }
    }

    #[inline]
    fn push_slot(&mut self, slot: u16) {
        let len = usize::from(self.slot_len);
        for i in 0..len {
            if self.slots[i] == slot {
                return;
            }
        }
        if len < self.slots.len() {
            self.slots[len] = slot;
            self.slot_len += 1;
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.bucket_len == 0 && self.slot_len == 0
    }
}

impl DcacheShard {
    const fn new() -> Self {
        Self {
            initialized: false,
            slots: [DentrySlot::empty(); DCACHE_ENTRIES_PER_SHARD],
            buckets: [LINK_NONE; DCACHE_BUCKETS_PER_SHARD],
            free_head: LINK_NONE,
            pos_lru_head: LINK_NONE,
            pos_lru_tail: LINK_NONE,
            neg_lru_head: LINK_NONE,
            neg_lru_tail: LINK_NONE,
            pos_count: 0,
            neg_count: 0,
        }
    }

    #[inline]
    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.reset_all();
        self.initialized = true;
    }

    fn reset_all(&mut self) {
        self.buckets = [LINK_NONE; DCACHE_BUCKETS_PER_SHARD];
        for i in 0..DCACHE_ENTRIES_PER_SHARD {
            self.slots[i] = DentrySlot::empty();
            self.slots[i].lru_next = if i + 1 < DCACHE_ENTRIES_PER_SHARD {
                link_of(i + 1)
            } else {
                LINK_NONE
            };
        }
        self.free_head = link_of(0);
        self.pos_lru_head = LINK_NONE;
        self.pos_lru_tail = LINK_NONE;
        self.neg_lru_head = LINK_NONE;
        self.neg_lru_tail = LINK_NONE;
        self.pos_count = 0;
        self.neg_count = 0;
    }

    #[inline]
    fn total_count(&self) -> usize {
        usize::from(self.pos_count) + usize::from(self.neg_count)
    }

    fn unlink_hash(&mut self, idx: usize) {
        let s = self.slots[idx];
        let prev = s.hash_prev;
        let next = s.hash_next;
        let bucket = usize::from(s.bucket);
        if prev != LINK_NONE {
            self.slots[slot_idx(prev)].hash_next = next;
        } else {
            self.buckets[bucket] = next;
        }
        if next != LINK_NONE {
            self.slots[slot_idx(next)].hash_prev = prev;
        }
        self.slots[idx].hash_prev = LINK_NONE;
        self.slots[idx].hash_next = LINK_NONE;
    }

    fn link_hash_head(&mut self, idx: usize, bucket: usize) {
        let link = link_of(idx);
        let old_head = self.buckets[bucket];
        self.slots[idx].bucket = bucket as u8;
        self.slots[idx].hash_prev = LINK_NONE;
        self.slots[idx].hash_next = old_head;
        if old_head != LINK_NONE {
            self.slots[slot_idx(old_head)].hash_prev = link;
        }
        self.buckets[bucket] = link;
    }

    fn unlink_lru(&mut self, idx: usize) {
        let s = self.slots[idx];
        let prev = s.lru_prev;
        let next = s.lru_next;
        let (head, tail, count) = match s.state {
            DentryState::Positive => (
                &mut self.pos_lru_head,
                &mut self.pos_lru_tail,
                &mut self.pos_count,
            ),
            DentryState::Negative => (
                &mut self.neg_lru_head,
                &mut self.neg_lru_tail,
                &mut self.neg_count,
            ),
            DentryState::Free => return,
        };
        if prev != LINK_NONE {
            self.slots[slot_idx(prev)].lru_next = next;
        } else {
            *head = next;
        }
        if next != LINK_NONE {
            self.slots[slot_idx(next)].lru_prev = prev;
        } else {
            *tail = prev;
        }
        *count = count.saturating_sub(1);
        self.slots[idx].lru_prev = LINK_NONE;
        self.slots[idx].lru_next = LINK_NONE;
    }

    fn link_lru_head(&mut self, idx: usize, state: DentryState) {
        let (head, tail, count) = match state {
            DentryState::Positive => (
                &mut self.pos_lru_head,
                &mut self.pos_lru_tail,
                &mut self.pos_count,
            ),
            DentryState::Negative => (
                &mut self.neg_lru_head,
                &mut self.neg_lru_tail,
                &mut self.neg_count,
            ),
            DentryState::Free => return,
        };
        let link = link_of(idx);
        let old_head = *head;
        self.slots[idx].lru_prev = LINK_NONE;
        self.slots[idx].lru_next = old_head;
        if old_head != LINK_NONE {
            self.slots[slot_idx(old_head)].lru_prev = link;
        } else {
            *tail = link;
        }
        *head = link;
        *count = count.saturating_add(1);
    }

    fn release_slot(&mut self, idx: usize) {
        self.unlink_hash(idx);
        self.unlink_lru(idx);
        self.slots[idx].state = DentryState::Free;
        self.slots[idx].fs_id = 0;
        self.slots[idx].parent_ino = 0;
        self.slots[idx].child_ino = 0;
        self.slots[idx].name_len = 0;
        self.slots[idx].lru_next = self.free_head;
        self.free_head = link_of(idx);
    }

    fn release_slot_tracked(&mut self, idx: usize, delta: &mut RcuShardDelta) {
        let prev = self.slots[idx].hash_prev;
        let bucket = self.slots[idx].bucket;
        if prev != LINK_NONE {
            delta.push_slot(slot_idx(prev) as u16);
        } else {
            delta.push_bucket(bucket);
        }
        delta.push_slot(idx as u16);
        self.release_slot(idx);
    }

    fn pop_free(&mut self) -> Option<usize> {
        let link = self.free_head;
        if link == LINK_NONE {
            return None;
        }
        let idx = slot_idx(link);
        self.free_head = self.slots[idx].lru_next;
        self.slots[idx].lru_next = LINK_NONE;
        Some(idx)
    }

    fn find_slot(
        &self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
    ) -> Option<usize> {
        let mut cur = self.buckets[bucket];
        while cur != LINK_NONE {
            let idx = slot_idx(cur);
            let slot = &self.slots[idx];
            if slot.matches(fs_id, parent_ino, name, hash) {
                return Some(idx);
            }
            cur = slot.hash_next;
        }
        None
    }

    fn lookup(
        &mut self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
    ) -> Option<DcacheValue> {
        if !self.initialized || self.total_count() == 0 {
            return None;
        }
        let idx = self.find_slot(fs_id, parent_ino, name, hash, bucket)?;
        let state = self.slots[idx].state;
        let child_ino = self.slots[idx].child_ino;
        // Promote to LRU head in O(1).
        self.unlink_lru(idx);
        self.link_lru_head(idx, state);
        match state {
            DentryState::Positive => Some(DcacheValue::Positive(child_ino)),
            DentryState::Negative => Some(DcacheValue::Negative),
            DentryState::Free => None,
        }
    }

    #[cfg(test)]
    fn put(
        &mut self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
        value: DcacheValue,
    ) -> bool {
        let mut delta = RcuShardDelta::empty();
        self.put_tracked(fs_id, parent_ino, name, hash, bucket, value, &mut delta)
    }

    #[allow(clippy::too_many_arguments)]
    fn put_tracked(
        &mut self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
        value: DcacheValue,
        delta: &mut RcuShardDelta,
    ) -> bool {
        self.ensure_init();
        let new_state = match value {
            DcacheValue::Positive(_) => DentryState::Positive,
            DcacheValue::Negative => DentryState::Negative,
        };
        let new_child_ino = match value {
            DcacheValue::Positive(ino) => ino,
            DcacheValue::Negative => 0,
        };

        if let Some(idx) = self.find_slot(fs_id, parent_ino, name, hash, bucket) {
            let old_state = self.slots[idx].state;
            self.unlink_lru(idx);
            if new_state == DentryState::Negative
                && old_state != DentryState::Negative
                && usize::from(self.neg_count) >= DCACHE_MAX_NEGATIVE_PER_SHARD
                && self.neg_lru_tail != LINK_NONE
            {
                let victim = slot_idx(self.neg_lru_tail);
                self.release_slot_tracked(victim, delta);
                // lint-fetch-add: allow
                DCACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
            }
            self.slots[idx].state = new_state;
            self.slots[idx].child_ino = new_child_ino;
            self.link_lru_head(idx, new_state);
            delta.push_slot(idx as u16);
            return false;
        }

        let mut evicted = false;
        let idx = match new_state {
            DentryState::Negative => {
                if usize::from(self.neg_count) >= DCACHE_MAX_NEGATIVE_PER_SHARD
                    && self.neg_lru_tail != LINK_NONE
                {
                    let victim = slot_idx(self.neg_lru_tail);
                    self.release_slot_tracked(victim, delta);
                    evicted = true;
                    self.pop_free().expect("just released dcache victim")
                } else if let Some(free) = self.pop_free() {
                    free
                } else if self.neg_lru_tail != LINK_NONE {
                    let victim = slot_idx(self.neg_lru_tail);
                    self.release_slot_tracked(victim, delta);
                    evicted = true;
                    self.pop_free().expect("just released dcache victim")
                } else {
                    // Shard is completely occupied by positive dentries: skip
                    // caching this negative entry rather than evicting the
                    // active positive working set.
                    return false;
                }
            }
            DentryState::Positive => {
                if let Some(free) = self.pop_free() {
                    free
                } else {
                    // Always reclaim an idle negative entry before evicting any
                    // positive entry so a full positive working set stays
                    // resident across repeated passes.
                    let victim = if self.neg_lru_tail != LINK_NONE {
                        slot_idx(self.neg_lru_tail)
                    } else {
                        slot_idx(self.pos_lru_tail)
                    };
                    self.release_slot_tracked(victim, delta);
                    evicted = true;
                    self.pop_free().expect("just released dcache victim")
                }
            }
            DentryState::Free => return false,
        };

        let slot = &mut self.slots[idx];
        slot.fs_id = fs_id;
        slot.parent_ino = parent_ino;
        slot.child_ino = new_child_ino;
        slot.hash = hash;
        slot.name[..name.len()].copy_from_slice(name);
        slot.name_len = name.len() as u8;
        slot.state = new_state;
        self.link_hash_head(idx, bucket);
        self.link_lru_head(idx, new_state);
        delta.push_bucket(bucket as u8);
        delta.push_slot(idx as u16);
        evicted
    }

    #[cfg(test)]
    fn remove_one(
        &mut self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
    ) -> bool {
        let mut delta = RcuShardDelta::empty();
        self.remove_one_tracked(fs_id, parent_ino, name, hash, bucket, &mut delta)
    }

    #[allow(clippy::too_many_arguments)]
    fn remove_one_tracked(
        &mut self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
        delta: &mut RcuShardDelta,
    ) -> bool {
        if !self.initialized || self.total_count() == 0 {
            return false;
        }
        let Some(idx) = self.find_slot(fs_id, parent_ino, name, hash, bucket) else {
            return false;
        };
        self.release_slot_tracked(idx, delta);
        true
    }

    fn remove_by_parent(&mut self, fs_id: u64, parent_ino: u64) -> usize {
        if !self.initialized || self.total_count() == 0 {
            return 0;
        }
        let mut removed = 0usize;
        for i in 0..DCACHE_ENTRIES_PER_SHARD {
            if self.slots[i].state != DentryState::Free
                && self.slots[i].fs_id == fs_id
                && self.slots[i].parent_ino == parent_ino
            {
                self.release_slot(i);
                removed += 1;
            }
        }
        removed
    }

    fn remove_by_fs(&mut self, fs_id: u64) -> usize {
        if !self.initialized || self.total_count() == 0 {
            return 0;
        }
        let mut removed = 0usize;
        for i in 0..DCACHE_ENTRIES_PER_SHARD {
            if self.slots[i].state != DentryState::Free && self.slots[i].fs_id == fs_id {
                self.release_slot(i);
                removed += 1;
            }
        }
        removed
    }

    fn clear(&mut self) -> usize {
        if !self.initialized {
            return 0;
        }
        let prev = self.total_count();
        if prev > 0 {
            self.reset_all();
        }
        prev
    }

    fn shrink(&mut self, max_evict: usize) -> usize {
        if !self.initialized || self.total_count() == 0 || max_evict == 0 {
            return 0;
        }
        let mut evicted = 0usize;
        while evicted < max_evict && self.neg_lru_tail != LINK_NONE {
            let victim = slot_idx(self.neg_lru_tail);
            self.release_slot(victim);
            evicted += 1;
        }
        while evicted < max_evict && self.pos_lru_tail != LINK_NONE {
            let victim = slot_idx(self.pos_lru_tail);
            self.release_slot(victim);
            evicted += 1;
        }
        evicted
    }
}

// ============================================================================
// Inode Cache (`Icache`)
// ============================================================================

enum CachedInode {
    Strong(Arc<dyn Inode>),
    Weak(Weak<dyn Inode>),
}

impl CachedInode {
    #[inline]
    fn from_mode(inode: Arc<dyn Inode>, mode: VfsCacheMode) -> Self {
        match mode {
            VfsCacheMode::StrongInode => Self::Strong(inode),
            VfsCacheMode::WeakInode | VfsCacheMode::Disabled => Self::Weak(Arc::downgrade(&inode)),
        }
    }

    #[inline]
    fn upgrade(&self) -> Option<Arc<dyn Inode>> {
        match self {
            Self::Strong(arc) => Some(Arc::clone(arc)),
            Self::Weak(weak) => weak.upgrade(),
        }
    }
}

/// Zero-discriminant slot storage for `InodeSlot` so static `ICACHE` is all-zero
/// and lives in ELF `.bss` instead of `.data`.
#[repr(u8)]
enum InodeSlotRef {
    Empty = 0,
    Strong(Arc<dyn Inode>) = 1,
    Weak(Weak<dyn Inode>) = 2,
}

impl InodeSlotRef {
    #[inline]
    fn from_cached(cached: CachedInode) -> Self {
        match cached {
            CachedInode::Strong(arc) => Self::Strong(arc),
            CachedInode::Weak(weak) => Self::Weak(weak),
        }
    }

    #[inline]
    fn into_cached(self) -> Option<CachedInode> {
        match self {
            Self::Empty => None,
            Self::Strong(arc) => Some(CachedInode::Strong(arc)),
            Self::Weak(weak) => Some(CachedInode::Weak(weak)),
        }
    }

    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::Empty)
    }

    #[inline]
    fn upgrade(&self) -> Option<Arc<dyn Inode>> {
        match self {
            Self::Empty => None,
            Self::Strong(arc) => Some(Arc::clone(arc)),
            Self::Weak(weak) => weak.upgrade(),
        }
    }

    #[inline]
    fn take(&mut self) -> Option<CachedInode> {
        core::mem::replace(self, Self::Empty).into_cached()
    }

    #[inline]
    fn replace(&mut self, cached: CachedInode) -> Option<CachedInode> {
        core::mem::replace(self, Self::from_cached(cached)).into_cached()
    }
}

struct InodeSlot {
    fs_id: u64,
    ino: u64,
    epoch: u64,
    inode: InodeSlotRef,
    meta: RcuInodeMeta,
    has_meta: bool,
    bucket: u8,
    hash_prev: u16,
    hash_next: u16,
    lru_prev: u16,
    lru_next: u16,
}

impl InodeSlot {
    const fn empty() -> Self {
        Self {
            fs_id: 0,
            ino: 0,
            epoch: 0,
            inode: InodeSlotRef::Empty,
            meta: RcuInodeMeta::EMPTY,
            has_meta: false,
            bucket: 0,
            hash_prev: LINK_NONE,
            hash_next: LINK_NONE,
            lru_prev: LINK_NONE,
            lru_next: LINK_NONE,
        }
    }
}

struct IcacheShard {
    initialized: bool,
    slots: [InodeSlot; ICACHE_ENTRIES_PER_SHARD],
    buckets: [u16; ICACHE_BUCKETS_PER_SHARD],
    free_head: u16,
    lru_head: u16,
    lru_tail: u16,
    count: u16,
}

impl IcacheShard {
    const fn new() -> Self {
        Self {
            initialized: false,
            slots: [const { InodeSlot::empty() }; ICACHE_ENTRIES_PER_SHARD],
            buckets: [LINK_NONE; ICACHE_BUCKETS_PER_SHARD],
            free_head: LINK_NONE,
            lru_head: LINK_NONE,
            lru_tail: LINK_NONE,
            count: 0,
        }
    }

    #[inline]
    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.buckets = [LINK_NONE; ICACHE_BUCKETS_PER_SHARD];
        for i in 0..ICACHE_ENTRIES_PER_SHARD {
            self.slots[i].lru_next = if i + 1 < ICACHE_ENTRIES_PER_SHARD {
                link_of(i + 1)
            } else {
                LINK_NONE
            };
        }
        self.free_head = link_of(0);
        self.lru_head = LINK_NONE;
        self.lru_tail = LINK_NONE;
        self.count = 0;
        self.initialized = true;
    }

    fn unlink_hash(&mut self, idx: usize) {
        let prev = self.slots[idx].hash_prev;
        let next = self.slots[idx].hash_next;
        let bucket = usize::from(self.slots[idx].bucket);
        if prev != LINK_NONE {
            self.slots[slot_idx(prev)].hash_next = next;
        } else {
            self.buckets[bucket] = next;
        }
        if next != LINK_NONE {
            self.slots[slot_idx(next)].hash_prev = prev;
        }
        self.slots[idx].hash_prev = LINK_NONE;
        self.slots[idx].hash_next = LINK_NONE;
    }

    fn link_hash_head(&mut self, idx: usize, bucket: usize) {
        let link = link_of(idx);
        let old_head = self.buckets[bucket];
        self.slots[idx].bucket = bucket as u8;
        self.slots[idx].hash_prev = LINK_NONE;
        self.slots[idx].hash_next = old_head;
        if old_head != LINK_NONE {
            self.slots[slot_idx(old_head)].hash_prev = link;
        }
        self.buckets[bucket] = link;
    }

    fn unlink_lru(&mut self, idx: usize) {
        let prev = self.slots[idx].lru_prev;
        let next = self.slots[idx].lru_next;
        if prev != LINK_NONE {
            self.slots[slot_idx(prev)].lru_next = next;
        } else {
            self.lru_head = next;
        }
        if next != LINK_NONE {
            self.slots[slot_idx(next)].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.count = self.count.saturating_sub(1);
        self.slots[idx].lru_prev = LINK_NONE;
        self.slots[idx].lru_next = LINK_NONE;
    }

    fn link_lru_head(&mut self, idx: usize) {
        let link = link_of(idx);
        let old_head = self.lru_head;
        self.slots[idx].lru_prev = LINK_NONE;
        self.slots[idx].lru_next = old_head;
        if old_head != LINK_NONE {
            self.slots[slot_idx(old_head)].lru_prev = link;
        } else {
            self.lru_tail = link;
        }
        self.lru_head = link;
        self.count = self.count.saturating_add(1);
    }

    fn release_slot(&mut self, idx: usize) -> Option<CachedInode> {
        self.unlink_hash(idx);
        self.unlink_lru(idx);
        let removed = self.slots[idx].inode.take();
        self.slots[idx].meta = RcuInodeMeta::EMPTY;
        self.slots[idx].has_meta = false;
        self.slots[idx].fs_id = 0;
        self.slots[idx].ino = 0;
        self.slots[idx].lru_next = self.free_head;
        self.free_head = link_of(idx);
        removed
    }

    fn release_slot_tracked(
        &mut self,
        idx: usize,
        delta: &mut RcuShardDelta,
    ) -> Option<CachedInode> {
        let prev = self.slots[idx].hash_prev;
        let bucket = self.slots[idx].bucket;
        if prev != LINK_NONE {
            delta.push_slot(slot_idx(prev) as u16);
        } else {
            delta.push_bucket(bucket);
        }
        delta.push_slot(idx as u16);
        self.release_slot(idx)
    }

    fn pop_free(&mut self) -> Option<usize> {
        let link = self.free_head;
        if link == LINK_NONE {
            return None;
        }
        let idx = slot_idx(link);
        self.free_head = self.slots[idx].lru_next;
        self.slots[idx].lru_next = LINK_NONE;
        Some(idx)
    }

    fn find_slot(&self, fs_id: u64, ino: u64, bucket: usize) -> Option<usize> {
        let mut cur = self.buckets[bucket];
        while cur != LINK_NONE {
            let idx = slot_idx(cur);
            let slot = &self.slots[idx];
            if slot.inode.is_some() && slot.fs_id == fs_id && slot.ino == ino {
                return Some(idx);
            }
            cur = slot.hash_next;
        }
        None
    }

    #[cfg(test)]
    fn lookup(&mut self, fs_id: u64, ino: u64, bucket: usize) -> Option<Arc<dyn Inode>> {
        let mut delta = RcuShardDelta::empty();
        self.lookup_tracked(fs_id, ino, bucket, &mut delta)
    }

    fn lookup_tracked(
        &mut self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        delta: &mut RcuShardDelta,
    ) -> Option<Arc<dyn Inode>> {
        if !self.initialized || self.count == 0 {
            return None;
        }
        let idx = self.find_slot(fs_id, ino, bucket)?;
        let min_epoch = ICACHE_EPOCH.load(Ordering::Acquire);
        if self.slots[idx].epoch < min_epoch {
            return None;
        }
        let upgraded = self.slots[idx].inode.upgrade();
        if let Some(arc) = upgraded {
            self.unlink_lru(idx);
            self.link_lru_head(idx);
            Some(arc)
        } else {
            // Weak entry expired: prune dead slot immediately (drops only Weak).
            let _ = self.release_slot_tracked(idx, delta);
            None
        }
    }

    #[cfg(test)]
    fn put(
        &mut self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        inode: CachedInode,
        meta: Option<RcuInodeMeta>,
    ) -> (Option<CachedInode>, bool) {
        let mut delta = RcuShardDelta::empty();
        self.put_tracked(fs_id, ino, bucket, inode, meta, &mut delta)
    }

    fn put_tracked(
        &mut self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        inode: CachedInode,
        meta: Option<RcuInodeMeta>,
        delta: &mut RcuShardDelta,
    ) -> (Option<CachedInode>, bool) {
        self.ensure_init();
        let epoch = ICACHE_EPOCH.load(Ordering::Acquire);
        if let Some(idx) = self.find_slot(fs_id, ino, bucket) {
            let old = self.slots[idx].inode.replace(inode);
            self.slots[idx].epoch = epoch;
            match meta {
                Some(m) => {
                    self.slots[idx].meta = m;
                    self.slots[idx].has_meta = true;
                }
                None => {
                    self.slots[idx].meta = RcuInodeMeta::EMPTY;
                    self.slots[idx].has_meta = false;
                }
            }
            self.unlink_lru(idx);
            self.link_lru_head(idx);
            delta.push_slot(idx as u16);
            return (old, false);
        }

        let mut evicted_arc = None;
        let mut evicted = false;
        let idx = if let Some(free) = self.pop_free() {
            free
        } else {
            let victim = slot_idx(self.lru_tail);
            evicted_arc = self.release_slot_tracked(victim, delta);
            evicted = true;
            self.pop_free().expect("just released icache victim")
        };

        let slot = &mut self.slots[idx];
        slot.fs_id = fs_id;
        slot.ino = ino;
        slot.epoch = epoch;
        slot.inode = InodeSlotRef::from_cached(inode);
        match meta {
            Some(m) => {
                slot.meta = m;
                slot.has_meta = true;
            }
            None => {
                slot.meta = RcuInodeMeta::EMPTY;
                slot.has_meta = false;
            }
        }
        self.link_hash_head(idx, bucket);
        self.link_lru_head(idx);
        delta.push_bucket(bucket as u8);
        delta.push_slot(idx as u16);
        (evicted_arc, evicted)
    }

    fn update_meta_tracked(
        &mut self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        meta: RcuInodeMeta,
        delta: &mut RcuShardDelta,
    ) -> bool {
        if !self.initialized || self.count == 0 {
            return false;
        }
        let Some(idx) = self.find_slot(fs_id, ino, bucket) else {
            return false;
        };
        self.slots[idx].meta = meta;
        self.slots[idx].has_meta = true;
        delta.push_slot(idx as u16);
        true
    }

    fn remove_one_tracked(
        &mut self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        delta: &mut RcuShardDelta,
    ) -> Option<CachedInode> {
        if !self.initialized || self.count == 0 {
            return None;
        }
        let idx = self.find_slot(fs_id, ino, bucket)?;
        self.release_slot_tracked(idx, delta)
    }

    fn remove_by_fs(
        &mut self,
        fs_id: u64,
        cursor: &mut usize,
        out: &mut [Option<CachedInode>],
    ) -> usize {
        if !self.initialized || self.count == 0 {
            *cursor = ICACHE_ENTRIES_PER_SHARD;
            return 0;
        }
        let mut written = 0usize;
        while *cursor < ICACHE_ENTRIES_PER_SHARD && written < out.len() {
            let i = *cursor;
            *cursor += 1;
            if self.slots[i].inode.is_some() && self.slots[i].fs_id == fs_id {
                if let Some(entry) = self.release_slot(i) {
                    out[written] = Some(entry);
                    written += 1;
                }
            }
        }
        written
    }

    fn remove_before_epoch(
        &mut self,
        min_epoch: u64,
        cursor: &mut usize,
        out: &mut [Option<CachedInode>],
    ) -> usize {
        if !self.initialized || self.count == 0 {
            *cursor = ICACHE_ENTRIES_PER_SHARD;
            return 0;
        }
        let mut written = 0usize;
        while *cursor < ICACHE_ENTRIES_PER_SHARD && written < out.len() {
            let i = *cursor;
            *cursor += 1;
            if self.slots[i].inode.is_some() && self.slots[i].epoch < min_epoch {
                if let Some(entry) = self.release_slot(i) {
                    out[written] = Some(entry);
                    written += 1;
                }
            }
        }
        written
    }

    fn clear(&mut self, out: &mut [Option<CachedInode>]) -> usize {
        if !self.initialized || self.count == 0 {
            return 0;
        }
        let mut written = 0usize;
        while written < out.len() && self.lru_tail != LINK_NONE {
            let victim = slot_idx(self.lru_tail);
            if let Some(entry) = self.release_slot(victim) {
                out[written] = Some(entry);
                written += 1;
            }
        }
        written
    }

    fn shrink(&mut self, max_evict: usize, out: &mut [Option<CachedInode>]) -> usize {
        if !self.initialized || self.count == 0 || max_evict == 0 {
            return 0;
        }
        let mut written = 0usize;
        while written < max_evict && written < out.len() && self.lru_tail != LINK_NONE {
            let victim = slot_idx(self.lru_tail);
            if let Some(entry) = self.release_slot(victim) {
                out[written] = Some(entry);
                written += 1;
            }
        }
        written
    }
}

static DCACHE: [Mutex<DcacheShard>; DCACHE_SHARDS] =
    [const { Mutex::new(DcacheShard::new()) }; DCACHE_SHARDS];
static ICACHE: [Mutex<IcacheShard>; ICACHE_SHARDS] =
    [const { Mutex::new(IcacheShard::new()) }; ICACHE_SHARDS];

// ============================================================================
// Lockless Seqlock-Protected RCU Read Mirrors for Dcache & Icache Metadata
// ============================================================================

/// Encoded inode kind stored in [`RcuInodeMeta`].
pub(crate) const RCU_FT_NONE: u8 = 0;
pub(crate) const RCU_FT_DIR: u8 = 1;
pub(crate) const RCU_FT_SYMLINK: u8 = 2;
pub(crate) const RCU_FT_OTHER: u8 = 3;

/// Cached DAC and type metadata used by lockless RCU-walk intermediate hops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RcuInodeMeta {
    pub uid: u32,
    pub gid: u32,
    pub perm: u16,
    pub file_type: u8,
    pub dir_meta_gen: u64,
}

impl RcuInodeMeta {
    const EMPTY: Self = Self {
        uid: 0,
        gid: 0,
        perm: 0,
        file_type: RCU_FT_NONE,
        dir_meta_gen: 0,
    };

    #[inline]
    pub(crate) fn dac(self) -> DacMeta {
        DacMeta {
            uid: self.uid,
            gid: self.gid,
            perm: self.perm,
        }
    }

    #[inline]
    pub(crate) fn is_dir(self) -> bool {
        self.file_type == RCU_FT_DIR
    }

    #[inline]
    pub(crate) fn is_symlink(self) -> bool {
        self.file_type == RCU_FT_SYMLINK
    }
}

/// Outcome of a lockless seqlock `dcache` lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RcuDcacheResult {
    Positive(u64),
    Negative,
    Miss,
    Contended,
}

/// Outcome of a lockless seqlock `icache` metadata lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RcuIcacheMetaResult {
    Found(RcuInodeMeta),
    Miss,
    Contended,
}

/// RAII seqlock writer guard for a single RCU mirror shard.
///
/// Writers always hold the corresponding shard mutex, guaranteeing single-writer
/// exclusion. Entry marks `seq` odd with a `Release` barrier before any atomic
/// mirror writes; `Drop` issues a `Release` fence and marks `seq` even.
struct SeqlockWriteGuard<'a>(&'a AtomicU64);

impl<'a> SeqlockWriteGuard<'a> {
    #[inline]
    fn begin(seq: &'a AtomicU64) -> Self {
        let cur = seq.load(Ordering::Relaxed);
        seq.store(cur.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        Self(seq)
    }
}

impl Drop for SeqlockWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        core::sync::atomic::fence(Ordering::Release);
        let cur = self.0.load(Ordering::Relaxed);
        self.0.store(cur.wrapping_add(1), Ordering::Release);
    }
}

const NAME_WORDS: usize = DCACHE_MAX_NAME_LEN.div_ceil(8);

#[inline]
fn pack_name_words(name: &[u8]) -> [u64; NAME_WORDS] {
    let mut words = [0u64; NAME_WORDS];
    for (i, chunk) in name.chunks(8).enumerate().take(NAME_WORDS) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        words[i] = u64::from_ne_bytes(buf);
    }
    words
}

struct AtomicDentrySlot {
    fs_id: AtomicU64,
    parent_ino: AtomicU64,
    child_ino: AtomicU64,
    hash: AtomicU64,
    name_words: [AtomicU64; NAME_WORDS],
    name_len: AtomicU8,
    state: AtomicU8,
    hash_next: AtomicU16,
}

impl AtomicDentrySlot {
    const fn empty() -> Self {
        Self {
            fs_id: AtomicU64::new(0),
            parent_ino: AtomicU64::new(0),
            child_ino: AtomicU64::new(0),
            hash: AtomicU64::new(0),
            name_words: [const { AtomicU64::new(0) }; NAME_WORDS],
            name_len: AtomicU8::new(0),
            state: AtomicU8::new(DentryState::Free as u8),
            hash_next: AtomicU16::new(LINK_NONE),
        }
    }

    #[inline]
    fn store_from(&self, src: &DentrySlot) {
        self.state.store(src.state as u8, Ordering::Relaxed);
        self.hash_next.store(src.hash_next, Ordering::Relaxed);
        if src.state == DentryState::Free {
            self.fs_id.store(0, Ordering::Relaxed);
            self.parent_ino.store(0, Ordering::Relaxed);
            self.child_ino.store(0, Ordering::Relaxed);
            self.hash.store(0, Ordering::Relaxed);
            self.name_len.store(0, Ordering::Relaxed);
            return;
        }
        self.fs_id.store(src.fs_id, Ordering::Relaxed);
        self.parent_ino.store(src.parent_ino, Ordering::Relaxed);
        self.child_ino.store(src.child_ino, Ordering::Relaxed);
        self.hash.store(src.hash, Ordering::Relaxed);
        self.name_len.store(src.name_len, Ordering::Relaxed);
        let len = usize::from(src.name_len).min(DCACHE_MAX_NAME_LEN);
        let words = pack_name_words(&src.name[..len]);
        let needed = len.div_ceil(8);
        for i in 0..needed {
            self.name_words[i].store(words[i], Ordering::Relaxed);
        }
    }
}

struct RcuDcacheShard {
    seq: AtomicU64,
    buckets: [AtomicU16; DCACHE_BUCKETS_PER_SHARD],
    slots: [AtomicDentrySlot; DCACHE_ENTRIES_PER_SHARD],
}

impl RcuDcacheShard {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            buckets: [const { AtomicU16::new(LINK_NONE) }; DCACHE_BUCKETS_PER_SHARD],
            slots: [const { AtomicDentrySlot::empty() }; DCACHE_ENTRIES_PER_SHARD],
        }
    }

    /// Incrementally publish only the slots and bucket heads touched by an
    /// ordinary insert, overwrite, eviction, or single-entry removal.
    /// Caller MUST hold `DCACHE[shard_idx].lock()`.
    #[inline]
    fn apply_delta(&self, src: &DcacheShard, delta: &RcuShardDelta) {
        if delta.is_empty() {
            return;
        }
        let _guard = SeqlockWriteGuard::begin(&self.seq);
        for i in 0..usize::from(delta.slot_len) {
            let s = usize::from(delta.slots[i]);
            self.slots[s].store_from(&src.slots[s]);
        }
        for i in 0..usize::from(delta.bucket_len) {
            let b = usize::from(delta.buckets[i]);
            self.buckets[b].store(src.buckets[b], Ordering::Relaxed);
        }
    }

    /// Synchronize the entire shard's hash buckets and slots under the seqlock
    /// (used only by bulk resets such as `invalidate_parent`/`invalidate_fs`/`shrink`).
    /// Caller MUST hold `DCACHE[shard_idx].lock()`.
    fn sync_from(&self, src: &DcacheShard) {
        let _guard = SeqlockWriteGuard::begin(&self.seq);
        for i in 0..DCACHE_BUCKETS_PER_SHARD {
            self.buckets[i].store(src.buckets[i], Ordering::Relaxed);
        }
        for i in 0..DCACHE_ENTRIES_PER_SHARD {
            self.slots[i].store_from(&src.slots[i]);
        }
    }

    /// Locklessly probe `(fs_id, parent_ino, name)` using atomic loads validated
    /// by the per-shard seqlock. Performs zero writes and zero locking.
    #[inline]
    fn probe_rcu(
        &self,
        fs_id: u64,
        parent_ino: u64,
        name: &[u8],
        hash: u64,
        bucket: usize,
    ) -> RcuDcacheResult {
        let want_len = name.len();
        if want_len == 0 || want_len > DCACHE_MAX_NAME_LEN {
            return RcuDcacheResult::Miss;
        }
        let want_words = pack_name_words(name);
        let needed_words = want_len.div_ceil(8);

        for _attempt in 0..2 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                return RcuDcacheResult::Contended;
            }
            let mut cur = self.buckets[bucket].load(Ordering::Relaxed);
            let mut result = RcuDcacheResult::Miss;
            let mut hops = 0usize;
            let mut chain_corrupt = false;
            while cur != LINK_NONE {
                let idx = slot_idx(cur);
                if hops >= DCACHE_ENTRIES_PER_SHARD || idx >= DCACHE_ENTRIES_PER_SHARD {
                    chain_corrupt = true;
                    break;
                }
                hops += 1;
                let slot = &self.slots[idx];
                let st = slot.state.load(Ordering::Relaxed);
                let next = slot.hash_next.load(Ordering::Relaxed);
                if st != DentryState::Free as u8
                    && slot.hash.load(Ordering::Relaxed) == hash
                    && slot.fs_id.load(Ordering::Relaxed) == fs_id
                    && slot.parent_ino.load(Ordering::Relaxed) == parent_ino
                    && usize::from(slot.name_len.load(Ordering::Relaxed)) == want_len
                {
                    let mut name_eq = true;
                    for i in 0..needed_words {
                        if slot.name_words[i].load(Ordering::Relaxed) != want_words[i] {
                            name_eq = false;
                            break;
                        }
                    }
                    if name_eq {
                        result = if st == DentryState::Positive as u8 {
                            RcuDcacheResult::Positive(slot.child_ino.load(Ordering::Relaxed))
                        } else if st == DentryState::Negative as u8 {
                            RcuDcacheResult::Negative
                        } else {
                            RcuDcacheResult::Miss
                        };
                        break;
                    }
                }
                cur = next;
            }
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 && !chain_corrupt {
                return result;
            }
        }
        RcuDcacheResult::Contended
    }
}

struct AtomicIcacheMetaSlot {
    fs_id: AtomicU64,
    ino: AtomicU64,
    epoch: AtomicU64,
    dir_meta_gen: AtomicU64,
    uid: AtomicU32,
    gid: AtomicU32,
    perm: AtomicU16,
    file_type: AtomicU8,
    hash_next: AtomicU16,
}

impl AtomicIcacheMetaSlot {
    const fn empty() -> Self {
        Self {
            fs_id: AtomicU64::new(0),
            ino: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            dir_meta_gen: AtomicU64::new(0),
            uid: AtomicU32::new(0),
            gid: AtomicU32::new(0),
            perm: AtomicU16::new(0),
            file_type: AtomicU8::new(RCU_FT_NONE),
            hash_next: AtomicU16::new(LINK_NONE),
        }
    }

    #[inline]
    fn store_from(&self, src: &InodeSlot) {
        self.hash_next.store(src.hash_next, Ordering::Relaxed);
        if src.inode.is_some() && src.has_meta {
            let meta = src.meta;
            self.fs_id.store(src.fs_id, Ordering::Relaxed);
            self.ino.store(src.ino, Ordering::Relaxed);
            self.epoch.store(src.epoch, Ordering::Relaxed);
            self.dir_meta_gen
                .store(meta.dir_meta_gen, Ordering::Relaxed);
            self.uid.store(meta.uid, Ordering::Relaxed);
            self.gid.store(meta.gid, Ordering::Relaxed);
            self.perm.store(meta.perm, Ordering::Relaxed);
            self.file_type.store(meta.file_type, Ordering::Relaxed);
        } else {
            self.file_type.store(RCU_FT_NONE, Ordering::Relaxed);
            self.fs_id.store(0, Ordering::Relaxed);
            self.ino.store(0, Ordering::Relaxed);
        }
    }
}

struct RcuIcacheMetaShard {
    seq: AtomicU64,
    buckets: [AtomicU16; ICACHE_BUCKETS_PER_SHARD],
    slots: [AtomicIcacheMetaSlot; ICACHE_ENTRIES_PER_SHARD],
}

impl RcuIcacheMetaShard {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            buckets: [const { AtomicU16::new(LINK_NONE) }; ICACHE_BUCKETS_PER_SHARD],
            slots: [const { AtomicIcacheMetaSlot::empty() }; ICACHE_ENTRIES_PER_SHARD],
        }
    }

    /// Incrementally publish only the slots and bucket heads touched by an
    /// ordinary inode insert, metadata refresh, eviction, or single removal.
    /// Caller MUST hold `ICACHE[shard_idx].lock()`.
    #[inline]
    fn apply_delta(&self, src: &IcacheShard, delta: &RcuShardDelta) {
        if delta.is_empty() {
            return;
        }
        let _guard = SeqlockWriteGuard::begin(&self.seq);
        for i in 0..usize::from(delta.slot_len) {
            let s = usize::from(delta.slots[i]);
            self.slots[s].store_from(&src.slots[s]);
        }
        for i in 0..usize::from(delta.bucket_len) {
            let b = usize::from(delta.buckets[i]);
            self.buckets[b].store(src.buckets[b], Ordering::Relaxed);
        }
    }

    /// Synchronize the entire shard's inode metadata mirror under the seqlock
    /// (used only by bulk resets such as `invalidate_fs`/`invalidate_all`/`shrink`).
    /// Caller MUST hold `ICACHE[shard_idx].lock()`.
    fn sync_from(&self, src: &IcacheShard) {
        let _guard = SeqlockWriteGuard::begin(&self.seq);
        for i in 0..ICACHE_BUCKETS_PER_SHARD {
            self.buckets[i].store(src.buckets[i], Ordering::Relaxed);
        }
        for i in 0..ICACHE_ENTRIES_PER_SHARD {
            self.slots[i].store_from(&src.slots[i]);
        }
    }

    #[inline]
    fn probe_meta_rcu(
        &self,
        fs_id: u64,
        ino: u64,
        bucket: usize,
        expected_dir_meta_gen: u64,
    ) -> RcuIcacheMetaResult {
        for _attempt in 0..2 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                return RcuIcacheMetaResult::Contended;
            }
            let mut cur = self.buckets[bucket].load(Ordering::Relaxed);
            let mut result = RcuIcacheMetaResult::Miss;
            let mut hops = 0usize;
            let mut chain_corrupt = false;
            while cur != LINK_NONE {
                let idx = slot_idx(cur);
                if hops >= ICACHE_ENTRIES_PER_SHARD || idx >= ICACHE_ENTRIES_PER_SHARD {
                    chain_corrupt = true;
                    break;
                }
                hops += 1;
                let slot = &self.slots[idx];
                let ft = slot.file_type.load(Ordering::Relaxed);
                let next = slot.hash_next.load(Ordering::Relaxed);
                if ft != RCU_FT_NONE
                    && slot.fs_id.load(Ordering::Relaxed) == fs_id
                    && slot.ino.load(Ordering::Relaxed) == ino
                {
                    let min_epoch = ICACHE_EPOCH.load(Ordering::Acquire);
                    let entry_epoch = slot.epoch.load(Ordering::Relaxed);
                    let gen = slot.dir_meta_gen.load(Ordering::Relaxed);
                    if entry_epoch < min_epoch || (ft == RCU_FT_DIR && gen != expected_dir_meta_gen)
                    {
                        result = RcuIcacheMetaResult::Miss;
                    } else {
                        result = RcuIcacheMetaResult::Found(RcuInodeMeta {
                            uid: slot.uid.load(Ordering::Relaxed),
                            gid: slot.gid.load(Ordering::Relaxed),
                            perm: slot.perm.load(Ordering::Relaxed),
                            file_type: ft,
                            dir_meta_gen: gen,
                        });
                    }
                    break;
                }
                cur = next;
            }
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 && !chain_corrupt {
                return result;
            }
        }
        RcuIcacheMetaResult::Contended
    }
}

static DCACHE_RCU: [RcuDcacheShard; DCACHE_SHARDS] =
    [const { RcuDcacheShard::new() }; DCACHE_SHARDS];
static ICACHE_META_RCU: [RcuIcacheMetaShard; ICACHE_SHARDS] =
    [const { RcuIcacheMetaShard::new() }; ICACHE_SHARDS];

#[inline]
fn extract_rcu_inode_meta(inode: &Arc<dyn Inode>) -> Option<RcuInodeMeta> {
    let file_type = if inode.is_dir() {
        RCU_FT_DIR
    } else if inode.is_symlink() {
        RCU_FT_SYMLINK
    } else {
        RCU_FT_OTHER
    };
    let dac = inode.dac_meta().ok()?;
    Some(RcuInodeMeta {
        uid: dac.uid,
        gid: dac.gid,
        perm: dac.perm,
        file_type,
        dir_meta_gen: crate::topology::dir_meta_gen(),
    })
}

#[inline]
fn sync_dcache_bit(shard_idx: usize, count: usize) {
    let bit = 1u16 << shard_idx;
    if count == 0 {
        DCACHE_NONEMPTY_MASK.fetch_and(!bit, Ordering::Release);
    } else if (DCACHE_NONEMPTY_MASK.load(Ordering::Relaxed) & bit) == 0 {
        DCACHE_NONEMPTY_MASK.fetch_or(bit, Ordering::Release);
    }
}

#[inline]
fn sync_icache_bit(shard_idx: usize, count: usize) {
    let bit = 1u16 << shard_idx;
    if count == 0 {
        ICACHE_NONEMPTY_MASK.fetch_and(!bit, Ordering::Release);
    } else if (ICACHE_NONEMPTY_MASK.load(Ordering::Relaxed) & bit) == 0 {
        ICACHE_NONEMPTY_MASK.fetch_or(bit, Ordering::Release);
    }
}

// ============================================================================
// Core Cache Operations
// ============================================================================

/// Lockless seqlock-protected `dcache` probe for RCU-walk path lookup.
#[inline]
pub(crate) fn probe_dcache_rcu(fs_id: u64, parent_ino: u64, name: &[u8]) -> RcuDcacheResult {
    let hash = hash_dentry_key(fs_id, parent_ino, name);
    let (shard_idx, bucket) = dcache_shard_and_bucket(hash);
    if (DCACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return RcuDcacheResult::Miss;
    }
    DCACHE_RCU[shard_idx].probe_rcu(fs_id, parent_ino, name, hash, bucket)
}

/// Lockless seqlock-protected `icache` metadata probe for intermediate RCU-walk hops.
#[inline]
pub(crate) fn probe_icache_meta_rcu(
    fs_id: u64,
    ino: u64,
    expected_dir_meta_gen: u64,
) -> RcuIcacheMetaResult {
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    if (ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return RcuIcacheMetaResult::Miss;
    }
    ICACHE_META_RCU[shard_idx].probe_meta_rcu(fs_id, ino, bucket, expected_dir_meta_gen)
}

/// Non-blocking `icache` lookup used to materialize ONLY the final target inode
/// at the end of a lockless RCU-walk (`try_to_unlazy`). Returns `None` on miss
/// or shard lock contention so the caller falls back cleanly to REF-walk.
#[inline]
pub(crate) fn probe_icache_try(fs_id: u64, ino: u64) -> Option<Arc<dyn Inode>> {
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    if (ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return None;
    }
    let mut shard = ICACHE[shard_idx].try_lock()?;
    let mut delta = RcuShardDelta::empty();
    let res = shard.lookup_tracked(fs_id, ino, bucket, &mut delta);
    if !delta.is_empty() {
        ICACHE_META_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_icache_bit(shard_idx, usize::from(shard.count));
    }
    res
}

#[inline]
fn probe_dcache(fs_id: u64, parent_ino: u64, name: &[u8]) -> Option<DcacheValue> {
    let hash = hash_dentry_key(fs_id, parent_ino, name);
    let (shard_idx, bucket) = dcache_shard_and_bucket(hash);
    if (DCACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return None;
    }
    // Fast lockless read avoids bouncing the dcache shard mutex across CPUs.
    match DCACHE_RCU[shard_idx].probe_rcu(fs_id, parent_ino, name, hash, bucket) {
        RcuDcacheResult::Positive(ino) => return Some(DcacheValue::Positive(ino)),
        RcuDcacheResult::Negative => return Some(DcacheValue::Negative),
        RcuDcacheResult::Miss => return None,
        RcuDcacheResult::Contended => {}
    }
    DCACHE[shard_idx]
        .lock()
        .lookup(fs_id, parent_ino, name, hash, bucket)
}

#[inline]
fn insert_dcache(fs_id: u64, parent_ino: u64, name: &[u8], value: DcacheValue) {
    if name.is_empty() || name == b"." || name == b".." || name.len() > DCACHE_MAX_NAME_LEN {
        return;
    }
    let hash = hash_dentry_key(fs_id, parent_ino, name);
    let (shard_idx, bucket) = dcache_shard_and_bucket(hash);
    let evicted = {
        let mut shard = DCACHE[shard_idx].lock();
        let mut delta = RcuShardDelta::empty();
        let ev = shard.put_tracked(fs_id, parent_ino, name, hash, bucket, value, &mut delta);
        DCACHE_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_dcache_bit(shard_idx, shard.total_count());
        ev
    };
    if evicted {
        // lint-fetch-add: allow
        DCACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn probe_icache(fs_id: u64, ino: u64) -> Option<Arc<dyn Inode>> {
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    if (ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return None;
    }
    let mut shard = ICACHE[shard_idx].lock();
    let mut delta = RcuShardDelta::empty();
    let res = shard.lookup_tracked(fs_id, ino, bucket, &mut delta);
    if !delta.is_empty() {
        ICACHE_META_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_icache_bit(shard_idx, usize::from(shard.count));
    }
    res
}

#[inline]
fn refresh_icache_meta_if_stale(fs_id: u64, ino: u64, inode: &Arc<dyn Inode>) {
    if !inode.is_dir() {
        return;
    }
    let cur_gen = crate::topology::dir_meta_gen();
    if matches!(
        probe_icache_meta_rcu(fs_id, ino, cur_gen),
        RcuIcacheMetaResult::Found(_)
    ) {
        return;
    }
    let Some(meta) = extract_rcu_inode_meta(inode) else {
        return;
    };
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    let mut shard = ICACHE[shard_idx].lock();
    let mut delta = RcuShardDelta::empty();
    if shard.update_meta_tracked(fs_id, ino, bucket, meta, &mut delta) {
        ICACHE_META_RCU[shard_idx].apply_delta(&shard, &delta);
    }
}

#[inline]
pub(crate) fn insert_icache(fs_id: u64, ino: u64, inode: Arc<dyn Inode>, mode: VfsCacheMode) {
    // Capture DAC metadata strictly outside `ICACHE[shard]` lock (leaf-lock order).
    let meta = extract_rcu_inode_meta(&inode);
    let entry = CachedInode::from_mode(inode, mode);
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    let (evicted_arc, evicted) = {
        let mut shard = ICACHE[shard_idx].lock();
        let mut delta = RcuShardDelta::empty();
        let res = shard.put_tracked(fs_id, ino, bucket, entry, meta, &mut delta);
        ICACHE_META_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_icache_bit(shard_idx, usize::from(shard.count));
        res
    };
    // Drop any evicted/replaced entry strictly outside the shard lock.
    drop(evicted_arc);
    if evicted {
        // lint-fetch-add: allow
        ICACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Resolve one directory component `(fs, parent, name)` through `dcache` and
/// `icache`, falling back to `fs.lookup(parent, name)` on miss or bypass.
///
/// Safety invariants:
/// - Caller holds `topology::read()` (or `topology::write()`) for every
///   cache-eligible filesystem (`!fs.is_userspace_blocking()`).
/// - Dynamic/virtual/stacked/case-insensitive filesystems bypass both caches.
/// - Unhealthy filesystems (`!fs.is_cache_healthy()`, e.g. faulted `Ext2Fs`)
///   bypass cache hits so `FsError::Io` is always observed.
/// - During untargeted `topology::write()` transactions (e.g. `umount` path
///   resolution), lookups never populate the caches.
pub(crate) fn lookup_cached(
    fs: &Arc<dyn FileSystem>,
    parent: &Arc<dyn Inode>,
    name: &str,
) -> Result<Arc<dyn Inode>, FsError> {
    let mode = fs.vfs_cache_mode();
    if mode == VfsCacheMode::Disabled || !fs.is_cache_healthy() {
        return fs.lookup(parent, name);
    }
    let fs_id = fs.fs_id();
    if !parent.is_dir() || parent.fs_id() != fs_id {
        return fs.lookup(parent, name);
    }
    let name_bytes = name.as_bytes();
    if name_bytes.is_empty()
        || name_bytes == b"."
        || name_bytes == b".."
        || name_bytes.len() > DCACHE_MAX_NAME_LEN
    {
        return fs.lookup(parent, name);
    }
    let parent_ino = parent.ino();

    match probe_dcache(fs_id, parent_ino, name_bytes) {
        Some(DcacheValue::Negative) => {
            // lint-fetch-add: allow
            DCACHE_NEG_HITS.fetch_add(1, Ordering::Relaxed);
            return Err(FsError::NotFound);
        }
        Some(DcacheValue::Positive(child_ino)) => {
            if let Some(inode) = probe_icache(fs_id, child_ino) {
                if inode.fs_id() == fs_id && inode.ino() == child_ino {
                    refresh_icache_meta_if_stale(fs_id, child_ino, &inode);
                    // lint-fetch-add: allow
                    DCACHE_HITS.fetch_add(1, Ordering::Relaxed);
                    // lint-fetch-add: allow
                    ICACHE_HITS.fetch_add(1, Ordering::Relaxed);
                    return Ok(inode);
                }
            }
            // lint-fetch-add: allow
            ICACHE_MISSES.fetch_add(1, Ordering::Relaxed);
        }
        None => {
            // lint-fetch-add: allow
            DCACHE_MISSES.fetch_add(1, Ordering::Relaxed);
        }
    }

    let allow_populate = !crate::topology::is_untargeted_write_active();
    match fs.lookup(parent, name) {
        Ok(inode) => {
            if allow_populate && fs.is_cache_healthy() && inode.fs_id() == fs_id {
                let child_ino = inode.ino();
                insert_icache(fs_id, child_ino, Arc::clone(&inode), mode);
                insert_dcache(
                    fs_id,
                    parent_ino,
                    name_bytes,
                    DcacheValue::Positive(child_ino),
                );
            }
            Ok(inode)
        }
        Err(FsError::NotFound) => {
            if allow_populate && fs.is_cache_healthy() {
                insert_dcache(fs_id, parent_ino, name_bytes, DcacheValue::Negative);
            }
            Err(FsError::NotFound)
        }
        Err(err) => {
            invalidate_dentry_raw(fs_id, parent_ino, name_bytes);
            Err(err)
        }
    }
}

// ============================================================================
// Targeted & Global Invalidation
// ============================================================================

#[inline]
fn invalidate_dentry_raw(fs_id: u64, parent_ino: u64, name: &[u8]) {
    if name.is_empty() || name.len() > DCACHE_MAX_NAME_LEN {
        return;
    }
    let hash = hash_dentry_key(fs_id, parent_ino, name);
    let (shard_idx, bucket) = dcache_shard_and_bucket(hash);
    if (DCACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return;
    }
    let mut shard = DCACHE[shard_idx].lock();
    let mut delta = RcuShardDelta::empty();
    if shard.remove_one_tracked(fs_id, parent_ino, name, hash, bucket, &mut delta) {
        DCACHE_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_dcache_bit(shard_idx, shard.total_count());
    }
}

#[inline]
fn take_inode_raw(fs_id: u64, ino: u64) -> Option<Arc<dyn Inode>> {
    let hash = hash_inode_key(fs_id, ino);
    let (shard_idx, bucket) = icache_shard_and_bucket(hash);
    if (ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & (1u16 << shard_idx)) == 0 {
        return None;
    }
    let mut shard = ICACHE[shard_idx].lock();
    let mut delta = RcuShardDelta::empty();
    let r = shard.remove_one_tracked(fs_id, ino, bucket, &mut delta);
    if r.is_some() {
        ICACHE_META_RCU[shard_idx].apply_delta(&shard, &delta);
        sync_icache_bit(shard_idx, usize::from(shard.count));
    }
    match r {
        Some(CachedInode::Strong(arc)) => Some(arc),
        _ => None,
    }
}

#[inline]
fn invalidate_inode_raw(fs_id: u64, ino: u64) {
    let removed = take_inode_raw(fs_id, ino);
    drop(removed);
}

fn invalidate_parent_raw(fs_id: u64, parent_ino: u64) {
    let mut mask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while mask != 0 {
        let shard_idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if shard_idx >= DCACHE_SHARDS {
            break;
        }
        let mut shard = DCACHE[shard_idx].lock();
        if shard.remove_by_parent(fs_id, parent_ino) > 0 {
            DCACHE_RCU[shard_idx].sync_from(&shard);
            sync_dcache_bit(shard_idx, shard.total_count());
        }
    }
}

/// Invalidate a single `(fs, parent_ino, name)` entry before `create`, `mkdir`,
/// `mknod`, `symlink`, or `link`. If `fs` is an OverlayFS (which mutates
/// underlying upperdir/workdir filesystems with distinct `fs_id`s), performs a
/// full cache invalidation so underlying mounts never observe stale entries.
pub(crate) fn invalidate_for_create(fs: &Arc<dyn FileSystem>, parent_ino: u64, name: &str) {
    if fs.overlay_stack_depth() > 0 {
        invalidate_all_deferred_under_topology();
        return;
    }
    if !fs.supports_vfs_cache() {
        return;
    }
    invalidate_dentry_raw(fs.fs_id(), parent_ino, name.as_bytes());
}

/// Clear any leftover `icache` or child-dentry state for a newly allocated inode
/// number (guards against on-disk inode number reuse after `unlink`/`rmdir`).
pub(crate) fn on_inode_created(fs: &Arc<dyn FileSystem>, child_ino: u64, is_dir: bool) {
    let retired = on_inode_created_returning(fs, child_ino, is_dir);
    drop(retired);
}

/// Like [`on_inode_created`], returning any evicted `icache` strong reference
/// so callers holding `topology::write_targeted()` can drop disk inodes
/// strictly after releasing `TOPOLOGY`.
pub(crate) fn on_inode_created_returning(
    fs: &Arc<dyn FileSystem>,
    child_ino: u64,
    is_dir: bool,
) -> Option<Arc<dyn Inode>> {
    if !fs.supports_vfs_cache() {
        return None;
    }
    let fs_id = fs.fs_id();
    let retired = take_inode_raw(fs_id, child_ino);
    if is_dir {
        invalidate_parent_raw(fs_id, child_ino);
    }
    retired
}

/// Invalidate affected `dcache` and `icache` entries strictly BEFORE calling
/// `fs.unlink(...)` and BEFORE checking `Arc::strong_count(&victim) == 1`.
pub(crate) fn invalidate_for_unlink(
    fs: &Arc<dyn FileSystem>,
    parent_ino: u64,
    name: &str,
    victim_ino: u64,
    victim_is_dir: bool,
) {
    let retired = invalidate_for_unlink_returning(fs, parent_ino, name, victim_ino, victim_is_dir);
    drop(retired);
}

/// Like [`invalidate_for_unlink`], returning any evicted `icache` strong
/// reference for out-of-lock drop after `topology::write_targeted()`.
pub(crate) fn invalidate_for_unlink_returning(
    fs: &Arc<dyn FileSystem>,
    parent_ino: u64,
    name: &str,
    victim_ino: u64,
    victim_is_dir: bool,
) -> Option<Arc<dyn Inode>> {
    if fs.overlay_stack_depth() > 0 {
        invalidate_all_deferred_under_topology();
        return None;
    }
    if !fs.supports_vfs_cache() {
        return None;
    }
    let fs_id = fs.fs_id();
    invalidate_dentry_raw(fs_id, parent_ino, name.as_bytes());
    let retired = take_inode_raw(fs_id, victim_ino);
    if victim_is_dir {
        invalidate_parent_raw(fs_id, victim_ino);
    }
    retired
}

/// Invalidate affected `dcache` and `icache` entries strictly BEFORE calling
/// `fs.rename(...)`.
pub(crate) fn invalidate_for_rename(
    fs: &Arc<dyn FileSystem>,
    old_parent_ino: u64,
    old_name: &str,
    new_parent_ino: u64,
    new_name: &str,
    overwritten_dest: Option<(u64, bool)>,
) {
    let retired = invalidate_for_rename_returning(
        fs,
        old_parent_ino,
        old_name,
        new_parent_ino,
        new_name,
        overwritten_dest,
    );
    drop(retired);
}

/// Like [`invalidate_for_rename`], returning any evicted `icache` strong
/// reference for out-of-lock drop after `topology::write_targeted()`.
pub(crate) fn invalidate_for_rename_returning(
    fs: &Arc<dyn FileSystem>,
    old_parent_ino: u64,
    old_name: &str,
    new_parent_ino: u64,
    new_name: &str,
    overwritten_dest: Option<(u64, bool)>,
) -> Option<Arc<dyn Inode>> {
    if fs.overlay_stack_depth() > 0 {
        invalidate_all_deferred_under_topology();
        return None;
    }
    if !fs.supports_vfs_cache() {
        return None;
    }
    let fs_id = fs.fs_id();
    invalidate_dentry_raw(fs_id, old_parent_ino, old_name.as_bytes());
    invalidate_dentry_raw(fs_id, new_parent_ino, new_name.as_bytes());
    if let Some((dest_ino, dest_is_dir)) = overwritten_dest {
        let retired = take_inode_raw(fs_id, dest_ino);
        if dest_is_dir {
            invalidate_parent_raw(fs_id, dest_ino);
        }
        return retired;
    }
    None
}

pub(crate) fn invalidate_for_rename_exchange(
    fs: &Arc<dyn FileSystem>,
    old_parent_ino: u64,
    old_name: &str,
    new_parent_ino: u64,
    new_name: &str,
    src_dir_ino: Option<u64>,
    dest_dir_ino: Option<u64>,
) {
    if fs.overlay_stack_depth() > 0 {
        invalidate_all_deferred_under_topology();
        return;
    }
    if !fs.supports_vfs_cache() {
        return;
    }
    let fs_id = fs.fs_id();
    invalidate_dentry_raw(fs_id, old_parent_ino, old_name.as_bytes());
    invalidate_dentry_raw(fs_id, new_parent_ino, new_name.as_bytes());
    if let Some(ino) = src_dir_ino {
        invalidate_parent_raw(fs_id, ino);
    }
    if let Some(ino) = dest_dir_ino {
        invalidate_parent_raw(fs_id, ino);
    }
}

/// Evict every `dcache` and `icache` entry belonging to `fs_id` (used on
/// unmount and `MountNamespace` destruction before dropping mounts).
pub(crate) fn invalidate_fs(fs_id: u64) {
    let mut dmask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while dmask != 0 {
        let shard_idx = dmask.trailing_zeros() as usize;
        dmask &= dmask - 1;
        if shard_idx >= DCACHE_SHARDS {
            break;
        }
        let mut shard = DCACHE[shard_idx].lock();
        if shard.remove_by_fs(fs_id) > 0 {
            DCACHE_RCU[shard_idx].sync_from(&shard);
            sync_dcache_bit(shard_idx, shard.total_count());
        }
    }

    let mut imask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while imask != 0 {
        let shard_idx = imask.trailing_zeros() as usize;
        imask &= imask - 1;
        if shard_idx >= ICACHE_SHARDS {
            break;
        }
        let mut cursor = 0usize;
        while cursor < ICACHE_ENTRIES_PER_SHARD {
            let mut drained: [Option<CachedInode>; ICACHE_DRAIN_BATCH] =
                [const { None }; ICACHE_DRAIN_BATCH];
            let count = {
                let mut shard = ICACHE[shard_idx].lock();
                let n = shard.remove_by_fs(fs_id, &mut cursor, &mut drained);
                if n > 0 {
                    ICACHE_META_RCU[shard_idx].sync_from(&shard);
                    sync_icache_bit(shard_idx, usize::from(shard.count));
                }
                n
            };
            for slot in drained.iter_mut().take(count) {
                drop(slot.take());
            }
        }
    }
}

/// Flush all entries from `dcache` (drops zero `Arc<dyn Inode>` references,
/// safe while holding `topology::write()`).
pub(crate) fn invalidate_dcache_all() {
    let mut dmask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while dmask != 0 {
        let shard_idx = dmask.trailing_zeros() as usize;
        dmask &= dmask - 1;
        if shard_idx >= DCACHE_SHARDS {
            break;
        }
        let mut shard = DCACHE[shard_idx].lock();
        if shard.clear() > 0 {
            DCACHE_RCU[shard_idx].sync_from(&shard);
            sync_dcache_bit(shard_idx, 0);
        }
    }
}

/// Lock-free `icache` epoch bump (zero inode drops under `topology::write()`).
/// All entries cached before this bump immediately miss in both locked and
/// lockless RCU probes until drained outside `topology` by
/// [`invalidate_icache_before`].
#[inline]
pub(crate) fn bump_icache_epoch() -> u64 {
    // Monotonic cache invalidation epoch, never an identity. lint-fetch-add: allow
    ICACHE_EPOCH.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
}

/// Drain and drop all `icache` entries with `epoch < min_epoch` strictly
/// outside shard locks (and outside `topology`), leaving freshly populated
/// entries at `epoch >= min_epoch` untouched.
pub(crate) fn invalidate_icache_before(min_epoch: u64) {
    let mut imask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while imask != 0 {
        let shard_idx = imask.trailing_zeros() as usize;
        imask &= imask - 1;
        if shard_idx >= ICACHE_SHARDS {
            break;
        }
        let mut cursor = 0usize;
        while cursor < ICACHE_ENTRIES_PER_SHARD {
            let mut drained: [Option<CachedInode>; ICACHE_DRAIN_BATCH] =
                [const { None }; ICACHE_DRAIN_BATCH];
            let count = {
                let mut shard = ICACHE[shard_idx].lock();
                let n = shard.remove_before_epoch(min_epoch, &mut cursor, &mut drained);
                if n > 0 {
                    ICACHE_META_RCU[shard_idx].sync_from(&shard);
                    sync_icache_bit(shard_idx, usize::from(shard.count));
                }
                n
            };
            for slot in drained.iter_mut().take(count) {
                drop(slot.take());
            }
        }
    }
}

/// Flush all entries from `icache`, dropping cached `Arc<dyn Inode>` values
/// strictly outside shard locks (call outside `topology` whenever cached
/// inodes may hold the final filesystem/mount reference).
pub(crate) fn invalidate_icache_all() {
    let mut imask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while imask != 0 {
        let shard_idx = imask.trailing_zeros() as usize;
        imask &= imask - 1;
        if shard_idx >= ICACHE_SHARDS {
            break;
        }
        let mut drained_total = 0usize;
        while drained_total < ICACHE_ENTRIES_PER_SHARD {
            let mut drained: [Option<CachedInode>; ICACHE_DRAIN_BATCH] =
                [const { None }; ICACHE_DRAIN_BATCH];
            let count = {
                let mut shard = ICACHE[shard_idx].lock();
                let n = shard.clear(&mut drained);
                if n > 0 {
                    ICACHE_META_RCU[shard_idx].sync_from(&shard);
                    sync_icache_bit(shard_idx, usize::from(shard.count));
                }
                n
            };
            for slot in drained.iter_mut().take(count) {
                drop(slot.take());
            }
            drained_total += count;
            if count < ICACHE_DRAIN_BATCH {
                break;
            }
        }
    }
}

/// Flush `dcache` immediately and bump `ICACHE_EPOCH` so stale cached inodes
/// become unreachable immediately while their strong `Arc<dyn Inode>` drops
/// are deferred to `topology::WriteGuard::drop` strictly outside `TOPOLOGY`.
pub(crate) fn invalidate_all_deferred_under_topology() {
    invalidate_dcache_all();
    let epoch = bump_icache_epoch();
    crate::topology::record_deferred_icache_epoch(epoch);
}

/// Flush all entries from both `dcache` and `icache`.
///
/// Drops every cached `Arc<dyn Inode>` strictly outside all shard locks.
pub(crate) fn invalidate_all() {
    invalidate_dcache_all();
    invalidate_icache_all();
}

// ============================================================================
// Public Shrinker & Introspection API
// ============================================================================

/// Evict up to `target` least-recently-used dentries (preferring negative
/// dentries first) round-robin across non-empty shards. Returns the number of
/// dentries actually evicted.
pub fn shrink_dcache(target: usize) -> usize {
    if target == 0 {
        return 0;
    }
    let valid_mask = (1u16.checked_shl(DCACHE_SHARDS as u32).unwrap_or(0)).wrapping_sub(1);
    let initial_mask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire) & valid_mask;
    if initial_mask == 0 {
        return 0;
    }
    // lint-fetch-add: allow (round-robin shrink cursor)
    let start = (DCACHE_SHRINK_CURSOR.fetch_add(1, Ordering::Relaxed) as usize) % DCACHE_SHARDS;
    let mut evicted = 0usize;

    // Pass 1: fair per-shard share across active shards; Pass 2: collect any
    // remaining deficit from shards that still hold cold entries.
    for pass in 0..2 {
        if evicted >= target {
            break;
        }
        let dmask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire) & valid_mask;
        let active_shards = dmask.count_ones() as usize;
        if active_shards == 0 {
            break;
        }
        let fair_quota = if pass == 0 {
            (target - evicted).div_ceil(active_shards).max(1)
        } else {
            target - evicted
        };
        for offset in 0..DCACHE_SHARDS {
            if evicted >= target {
                break;
            }
            let shard_idx = (start + offset) % DCACHE_SHARDS;
            if (dmask & (1u16 << shard_idx)) == 0 {
                continue;
            }
            let want = fair_quota.min(target - evicted);
            let mut shard = DCACHE[shard_idx].lock();
            let n = shard.shrink(want);
            if n > 0 {
                DCACHE_RCU[shard_idx].sync_from(&shard);
                sync_dcache_bit(shard_idx, shard.total_count());
                evicted += n;
            }
        }
    }
    if evicted > 0 {
        // lint-fetch-add: allow
        DCACHE_EVICTIONS.fetch_add(evicted as u64, Ordering::Relaxed);
    }
    evicted
}

/// Evict up to `target` least-recently-used cached inodes round-robin across
/// non-empty shards, dropping their `Arc<dyn Inode>` handles strictly outside
/// all shard locks.
pub fn shrink_icache(target: usize) -> usize {
    if target == 0 {
        return 0;
    }
    let valid_mask = (1u16.checked_shl(ICACHE_SHARDS as u32).unwrap_or(0)).wrapping_sub(1);
    let initial_mask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & valid_mask;
    if initial_mask == 0 {
        return 0;
    }
    // lint-fetch-add: allow (round-robin shrink cursor)
    let start = (ICACHE_SHRINK_CURSOR.fetch_add(1, Ordering::Relaxed) as usize) % ICACHE_SHARDS;
    let mut evicted = 0usize;

    for pass in 0..2 {
        if evicted >= target {
            break;
        }
        let imask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire) & valid_mask;
        let active_shards = imask.count_ones() as usize;
        if active_shards == 0 {
            break;
        }
        let fair_quota = if pass == 0 {
            (target - evicted).div_ceil(active_shards).max(1)
        } else {
            target - evicted
        };
        for offset in 0..ICACHE_SHARDS {
            if evicted >= target {
                break;
            }
            let shard_idx = (start + offset) % ICACHE_SHARDS;
            if (imask & (1u16 << shard_idx)) == 0 {
                continue;
            }
            let shard_target = fair_quota.min(target - evicted);
            let mut shard_evicted = 0usize;
            while shard_evicted < shard_target && shard_evicted < ICACHE_ENTRIES_PER_SHARD {
                let mut drained: [Option<CachedInode>; ICACHE_DRAIN_BATCH] =
                    [const { None }; ICACHE_DRAIN_BATCH];
                let want = (shard_target - shard_evicted).min(ICACHE_DRAIN_BATCH);
                let count = {
                    let mut shard = ICACHE[shard_idx].lock();
                    let n = shard.shrink(want, &mut drained);
                    if n > 0 {
                        ICACHE_META_RCU[shard_idx].sync_from(&shard);
                        sync_icache_bit(shard_idx, usize::from(shard.count));
                    }
                    n
                };
                for slot in drained.iter_mut().take(count) {
                    drop(slot.take());
                }
                evicted += count;
                shard_evicted += count;
                if count < want {
                    break;
                }
            }
        }
    }
    if evicted > 0 {
        // lint-fetch-add: allow
        ICACHE_EVICTIONS.fetch_add(evicted as u64, Ordering::Relaxed);
    }
    evicted
}

/// Drop cached dentries, inodes, and SquashFS and ISO 9660 blocks (Linux
/// `/proc/sys/vm/drop_caches` analog).
pub fn drop_caches() {
    invalidate_all();
    let _ = crate::squashfs::shrink_squashfs_caches(usize::MAX);
    crate::iso9660::shrink_iso9660_caches();
}

/// Capture a point-in-time snapshot of VFS `dcache` and `icache` statistics.
pub fn cache_stats() -> VfsCacheStats {
    let mut dcache_entries = 0usize;
    let mut dcache_neg_entries = 0usize;
    let mut dmask = DCACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while dmask != 0 {
        let shard_idx = dmask.trailing_zeros() as usize;
        dmask &= dmask - 1;
        if shard_idx >= DCACHE_SHARDS {
            break;
        }
        let shard = DCACHE[shard_idx].lock();
        dcache_entries += shard.total_count();
        dcache_neg_entries += usize::from(shard.neg_count);
    }

    let mut icache_entries = 0usize;
    let mut imask = ICACHE_NONEMPTY_MASK.load(Ordering::Acquire);
    while imask != 0 {
        let shard_idx = imask.trailing_zeros() as usize;
        imask &= imask - 1;
        if shard_idx >= ICACHE_SHARDS {
            break;
        }
        let shard = ICACHE[shard_idx].lock();
        icache_entries += usize::from(shard.count);
    }

    VfsCacheStats {
        dcache_hits: DCACHE_HITS.load(Ordering::Relaxed),
        dcache_neg_hits: DCACHE_NEG_HITS.load(Ordering::Relaxed),
        dcache_misses: DCACHE_MISSES.load(Ordering::Relaxed),
        dcache_evictions: DCACHE_EVICTIONS.load(Ordering::Relaxed),
        dcache_entries,
        dcache_neg_entries,
        icache_hits: ICACHE_HITS.load(Ordering::Relaxed),
        icache_misses: ICACHE_MISSES.load(Ordering::Relaxed),
        icache_evictions: ICACHE_EVICTIONS.load(Ordering::Relaxed),
        icache_entries,
        rcu_walk_hits: RCU_WALK_HITS.load(Ordering::Relaxed),
        rcu_walk_neg_hits: RCU_WALK_NEG_HITS.load(Ordering::Relaxed),
        rcu_walk_fallbacks: RCU_WALK_FALLBACKS.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ramfs::RamFs;
    use crate::topology;
    use crate::types::FileMode;
    use alloc::format;
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicUsize};

    struct CountingCacheFs {
        inner: Arc<RamFs>,
        lookups: AtomicUsize,
        healthy: AtomicBool,
        mode: VfsCacheMode,
    }

    impl CountingCacheFs {
        fn new(cacheable: bool) -> Arc<Self> {
            Self::with_mode(if cacheable {
                VfsCacheMode::WeakInode
            } else {
                VfsCacheMode::Disabled
            })
        }

        fn with_mode(mode: VfsCacheMode) -> Arc<Self> {
            // lint-fallible: INFALLIBLE-OK(unit-test fixture only)
            Arc::new(Self {
                inner: RamFs::try_new().expect("ramfs"),
                lookups: AtomicUsize::new(0),
                healthy: AtomicBool::new(true),
                mode,
            })
        }
    }

    impl FileSystem for CountingCacheFs {
        fn fs_id(&self) -> u64 {
            self.inner.fs_id()
        }
        fn fs_type(&self) -> &'static str {
            self.inner.fs_type()
        }
        fn vfs_cache_mode(&self) -> VfsCacheMode {
            self.mode
        }
        fn is_cache_healthy(&self) -> bool {
            self.healthy.load(Ordering::Acquire)
        }
        fn root_inode(&self) -> Arc<dyn Inode> {
            self.inner.root_inode()
        }
        fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
            // lint-fetch-add: allow
            self.lookups.fetch_add(1, Ordering::SeqCst);
            if !self.healthy.load(Ordering::Acquire) {
                return Err(FsError::Io);
            }
            self.inner.lookup(parent, name)
        }
        fn create(
            &self,
            parent: &Arc<dyn Inode>,
            name: &str,
            mode: FileMode,
            context: &crate::topology::MutationContext<'_>,
        ) -> Result<Arc<dyn Inode>, FsError> {
            self.inner.create(parent, name, mode, context)
        }
        fn unlink(
            &self,
            parent: &Arc<dyn Inode>,
            name: &str,
            expected_ino: u64,
            must_be_dir: Option<bool>,
            context: &crate::topology::MutationContext<'_>,
        ) -> Result<(), FsError> {
            self.inner
                .unlink(parent, name, expected_ino, must_be_dir, context)
        }
    }

    #[test]
    fn dcache_and_icache_serve_positive_and_negative_hits_without_backend_lookup() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let cfs = CountingCacheFs::new(true);
        let fs: Arc<dyn FileSystem> = cfs.clone();
        let root = fs.root_inode();

        let created = {
            let guard = topology::write();
            fs.create(&root, "alpha", FileMode::regular(0o644), &guard.setup(0, 0))
                .expect("create alpha")
        };

        // First positive lookup misses cache and calls backend once.
        let hit1 = lookup_cached(&fs, &root, "alpha").expect("lookup alpha 1");
        assert_eq!(hit1.ino(), created.ino());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 1);

        // Subsequent positive lookups are served completely from dcache+icache.
        let hit2 = lookup_cached(&fs, &root, "alpha").expect("lookup alpha 2");
        assert_eq!(hit2.ino(), created.ino());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 1);

        // First negative lookup misses cache and calls backend once.
        assert_eq!(
            lookup_cached(&fs, &root, "missing").err(),
            Some(FsError::NotFound)
        );
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 2);

        // Repeated negative lookup hits negative dcache without calling backend.
        assert_eq!(
            lookup_cached(&fs, &root, "missing").err(),
            Some(FsError::NotFound)
        );
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 2);

        invalidate_fs(fs.fs_id());
    }

    #[test]
    fn dcache_negative_flood_never_evicts_hot_positive_entries() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut shard = DcacheShard::new();
        let fs_id = 0x1001;
        let parent_ino = 1;

        // Populate 16 hot positive entries into this single shard.
        for i in 0..16u64 {
            let name = format!("pos_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            shard.put(
                fs_id,
                parent_ino,
                name.as_bytes(),
                h,
                b,
                DcacheValue::Positive(100 + i),
            );
        }
        assert_eq!(shard.pos_count, 16);

        // Flood distinct negative lookups past the shard negative cap.
        for i in 0..(DCACHE_MAX_NEGATIVE_PER_SHARD as u64 + 64) {
            let name = format!("neg_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            shard.put(
                fs_id,
                parent_ino,
                name.as_bytes(),
                h,
                b,
                DcacheValue::Negative,
            );
        }

        assert_eq!(usize::from(shard.neg_count), DCACHE_MAX_NEGATIVE_PER_SHARD);
        assert_eq!(shard.pos_count, 16);
        // Every single hot positive entry must still be present!
        for i in 0..16u64 {
            let name = format!("pos_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            assert_eq!(
                shard.lookup(fs_id, parent_ino, name.as_bytes(), h, b),
                Some(DcacheValue::Positive(100 + i))
            );
        }
    }

    #[test]
    fn dcache_targeted_invalidation_preserves_unrelated_hot_entries() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let cfs = CountingCacheFs::new(true);
        let fs: Arc<dyn FileSystem> = cfs.clone();
        let root = fs.root_inode();

        let (keep, victim) = {
            let guard = topology::write();
            let a = fs
                .create(&root, "keep", FileMode::regular(0o644), &guard.setup(0, 0))
                .expect("create keep");
            let b = fs
                .create(
                    &root,
                    "victim",
                    FileMode::regular(0o644),
                    &guard.setup(0, 0),
                )
                .expect("create victim");
            (a, b)
        };

        assert_eq!(lookup_cached(&fs, &root, "keep").unwrap().ino(), keep.ino());
        assert_eq!(
            lookup_cached(&fs, &root, "victim").unwrap().ino(),
            victim.ino()
        );
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 2);

        // Targeted unlink invalidates ONLY `victim` (releasing its icache ref
        // before `fs.unlink`), while `keep` stays hot in dcache + icache!
        {
            let guard = topology::write_targeted();
            invalidate_for_unlink(&fs, root.ino(), "victim", victim.ino(), false);
            assert!(probe_icache(fs.fs_id(), victim.ino()).is_none());
            let victim_ino = victim.ino();
            drop(victim);
            fs.unlink(&root, "victim", victim_ino, Some(false), &guard.setup(0, 0))
                .expect("unlink victim");
        }

        // `keep` is still a cache hit (backend lookup counter unchanged)!
        assert_eq!(lookup_cached(&fs, &root, "keep").unwrap().ino(), keep.ino());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 2);

        // `victim` misses cache and reports NotFound.
        assert_eq!(
            lookup_cached(&fs, &root, "victim").err(),
            Some(FsError::NotFound)
        );
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 3);

        invalidate_fs(fs.fs_id());
    }

    #[test]
    fn dcache_bypasses_unhealthy_and_non_cacheable_filesystems() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let cfs = CountingCacheFs::new(true);
        let fs: Arc<dyn FileSystem> = cfs.clone();
        let root = fs.root_inode();

        {
            let guard = topology::write();
            let _ = fs
                .create(
                    &root,
                    "iofile",
                    FileMode::regular(0o644),
                    &guard.setup(0, 0),
                )
                .expect("create iofile");
        }
        assert!(lookup_cached(&fs, &root, "iofile").is_ok());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 1);

        // Simulate Ext2Fs I/O fault latch: cache must NOT serve stale hit!
        cfs.healthy.store(false, Ordering::Release);
        assert_eq!(lookup_cached(&fs, &root, "iofile").err(), Some(FsError::Io));
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 2);
        cfs.healthy.store(true, Ordering::Release);
        invalidate_fs(fs.fs_id());

        // Non-cacheable dynamic filesystem must always call backend.
        let dyn_cfs = CountingCacheFs::new(false);
        let dyn_fs: Arc<dyn FileSystem> = dyn_cfs.clone();
        let dyn_root = dyn_fs.root_inode();
        {
            let guard = topology::write();
            let _ = dyn_fs
                .create(
                    &dyn_root,
                    "proc_entry",
                    FileMode::regular(0o444),
                    &guard.setup(0, 0),
                )
                .expect("create proc_entry");
        }
        assert!(lookup_cached(&dyn_fs, &dyn_root, "proc_entry").is_ok());
        assert!(lookup_cached(&dyn_fs, &dyn_root, "proc_entry").is_ok());
        assert_eq!(dyn_cfs.lookups.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn dcache_and_icache_shrink_and_invalidate_fs_release_entries() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let cfs = CountingCacheFs::new(true);
        let fs: Arc<dyn FileSystem> = cfs.clone();
        let root = fs.root_inode();
        let fs_id = fs.fs_id();

        let mut inodes = alloc::vec::Vec::new();
        {
            let guard = topology::write();
            for i in 0..8 {
                let name = format!("f_{}", i);
                let node = fs
                    .create(&root, &name, FileMode::regular(0o644), &guard.setup(0, 0))
                    .expect("create");
                inodes.push(node);
            }
        }

        // Exercise shard-local shrink deterministically (independent of parallel tests).
        let mut dshard = DcacheShard::new();
        let mut ishard = IcacheShard::new();
        for (i, node) in inodes.iter().enumerate() {
            let name = format!("f_{}", i);
            let dh = hash_dentry_key(fs_id, root.ino(), name.as_bytes());
            let (_, db) = dcache_shard_and_bucket(dh);
            dshard.put(
                fs_id,
                root.ino(),
                name.as_bytes(),
                dh,
                db,
                DcacheValue::Positive(node.ino()),
            );
            let ih = hash_inode_key(fs_id, node.ino());
            let (_, ib) = icache_shard_and_bucket(ih);
            let (ev, _) = ishard.put(
                fs_id,
                node.ino(),
                ib,
                CachedInode::Strong(Arc::clone(node)),
                None,
            );
            assert!(ev.is_none());
        }
        // Add 2 negative dentries: shrink must evict negatives first before positives.
        for i in 0..2 {
            let name = format!("neg_{}", i);
            let dh = hash_dentry_key(fs_id, root.ino(), name.as_bytes());
            let (_, db) = dcache_shard_and_bucket(dh);
            dshard.put(
                fs_id,
                root.ino(),
                name.as_bytes(),
                dh,
                db,
                DcacheValue::Negative,
            );
        }
        assert_eq!(dshard.total_count(), 10);
        assert_eq!(dshard.neg_count, 2);
        assert_eq!(dshard.shrink(3), 3);
        assert_eq!(dshard.neg_count, 0);
        assert_eq!(dshard.pos_count, 7);

        let mut drained: [Option<CachedInode>; ICACHE_ENTRIES_PER_SHARD] =
            [const { None }; ICACHE_ENTRIES_PER_SHARD];
        assert_eq!(ishard.shrink(3, &mut drained), 3);
        assert_eq!(ishard.count, 5);
        drop(drained);

        // Verify global `invalidate_fs` drops every reference for `fs_id`.
        for i in 0..8 {
            let name = format!("f_{}", i);
            assert!(lookup_cached(&fs, &root, &name).is_ok());
        }
        assert!(probe_icache(fs_id, inodes[0].ino()).is_some());
        invalidate_fs(fs_id);
        for node in &inodes {
            assert!(probe_icache(fs_id, node.ino()).is_none());
        }
    }

    #[test]
    fn dcache_rename_invalidation_clears_old_new_and_overwritten_dest() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let cfs = CountingCacheFs::new(true);
        let fs: Arc<dyn FileSystem> = cfs.clone();
        let root = fs.root_inode();

        let (src, dst, keep) = {
            let guard = topology::write();
            let s = fs
                .create(&root, "src", FileMode::regular(0o644), &guard.setup(0, 0))
                .expect("create src");
            let d = fs
                .create(&root, "dst", FileMode::regular(0o644), &guard.setup(0, 0))
                .expect("create dst");
            let k = fs
                .create(&root, "keep", FileMode::regular(0o644), &guard.setup(0, 0))
                .expect("create keep");
            (s, d, k)
        };

        assert_eq!(lookup_cached(&fs, &root, "src").unwrap().ino(), src.ino());
        assert_eq!(lookup_cached(&fs, &root, "dst").unwrap().ino(), dst.ino());
        assert_eq!(lookup_cached(&fs, &root, "keep").unwrap().ino(), keep.ino());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 3);

        invalidate_for_rename(
            &fs,
            root.ino(),
            "src",
            root.ino(),
            "dst",
            Some((dst.ino(), false)),
        );
        assert!(probe_dcache(fs.fs_id(), root.ino(), b"src").is_none());
        assert!(probe_dcache(fs.fs_id(), root.ino(), b"dst").is_none());
        assert!(probe_icache(fs.fs_id(), dst.ino()).is_none());
        // Source inode and unrelated `keep` stay warm!
        assert!(probe_icache(fs.fs_id(), src.ino()).is_some());
        assert_eq!(lookup_cached(&fs, &root, "keep").unwrap().ino(), keep.ino());
        assert_eq!(cfs.lookups.load(Ordering::SeqCst), 3);

        invalidate_fs(fs.fs_id());
    }

    #[test]
    fn icache_lru_evicts_oldest_and_drops_outside_shard_lock() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let ram = RamFs::try_new().expect("ramfs");
        let fs: Arc<dyn FileSystem> = ram.clone();
        let root = fs.root_inode();
        let mut shard = IcacheShard::new();
        let fs_id = fs.fs_id();

        let mut inodes = alloc::vec::Vec::new();
        {
            let guard = topology::write();
            for i in 0..(ICACHE_ENTRIES_PER_SHARD + 2) {
                let name = format!("ino_{}", i);
                let node = fs
                    .create(&root, &name, FileMode::regular(0o644), &guard.setup(0, 0))
                    .expect("create");
                inodes.push(node);
            }
        }

        // Fill shard to exact capacity (64 entries).
        for node in inodes.iter().take(ICACHE_ENTRIES_PER_SHARD) {
            let h = hash_inode_key(fs_id, node.ino());
            let (_, b) = icache_shard_and_bucket(h);
            let (evicted, did_evict) = shard.put(
                fs_id,
                node.ino(),
                b,
                CachedInode::Strong(Arc::clone(node)),
                None,
            );
            assert!(evicted.is_none());
            assert!(!did_evict);
        }
        assert_eq!(usize::from(shard.count), ICACHE_ENTRIES_PER_SHARD);

        // Touch slot 0 so slot 1 becomes the LRU tail!
        let h0 = hash_inode_key(fs_id, inodes[0].ino());
        let (_, b0) = icache_shard_and_bucket(h0);
        assert!(shard.lookup(fs_id, inodes[0].ino(), b0).is_some());

        // Inserting entry 64 must evict slot 1 (NOT slot 0)!
        let n64 = &inodes[ICACHE_ENTRIES_PER_SHARD];
        let h64 = hash_inode_key(fs_id, n64.ino());
        let (_, b64) = icache_shard_and_bucket(h64);
        let (evicted, did_evict) = shard.put(
            fs_id,
            n64.ino(),
            b64,
            CachedInode::Strong(Arc::clone(n64)),
            None,
        );
        assert!(did_evict);
        assert_eq!(
            evicted
                .expect("evicted entry")
                .upgrade()
                .expect("live")
                .ino(),
            inodes[1].ino()
        );
        assert!(shard.lookup(fs_id, inodes[0].ino(), b0).is_some());

        let mut drained: [Option<CachedInode>; ICACHE_ENTRIES_PER_SHARD] =
            [const { None }; ICACHE_ENTRIES_PER_SHARD];
        let n = shard.clear(&mut drained);
        assert_eq!(n, ICACHE_ENTRIES_PER_SHARD);
        drop(drained);
    }

    #[test]
    fn icache_weak_mode_does_not_inflate_strong_count_and_strong_mode_retains_inode() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();

        // WeakInode mode (RamFs/Initramfs): icache never adds a strong Arc ref.
        let weak_cfs = CountingCacheFs::with_mode(VfsCacheMode::WeakInode);
        let weak_fs: Arc<dyn FileSystem> = weak_cfs.clone();
        let weak_root = weak_fs.root_inode();
        let weak_file = {
            let guard = topology::write();
            weak_fs
                .create(
                    &weak_root,
                    "w",
                    FileMode::regular(0o644),
                    &guard.setup(0, 0),
                )
                .expect("create w")
        };
        let base_strong = Arc::strong_count(&weak_file);
        let found = lookup_cached(&weak_fs, &weak_root, "w").expect("lookup w");
        drop(found);
        assert_eq!(
            Arc::strong_count(&weak_file),
            base_strong,
            "WeakInode mode must not inflate strong_count"
        );
        assert!(probe_icache(weak_fs.fs_id(), weak_file.ino()).is_some());
        invalidate_fs(weak_fs.fs_id());

        // StrongInode mode (Ext2Fs/SquashFs): icache holds a strong ref until invalidated.
        let strong_cfs = CountingCacheFs::with_mode(VfsCacheMode::StrongInode);
        let strong_fs: Arc<dyn FileSystem> = strong_cfs.clone();
        let strong_root = strong_fs.root_inode();
        let strong_file = {
            let guard = topology::write();
            strong_fs
                .create(
                    &strong_root,
                    "s",
                    FileMode::regular(0o644),
                    &guard.setup(0, 0),
                )
                .expect("create s")
        };
        let base_strong = Arc::strong_count(&strong_file);
        let found = lookup_cached(&strong_fs, &strong_root, "s").expect("lookup s");
        drop(found);
        assert_eq!(
            Arc::strong_count(&strong_file),
            base_strong + 1,
            "StrongInode mode must keep disk inode resident in icache"
        );
        invalidate_fs(strong_fs.fs_id());
        assert_eq!(Arc::strong_count(&strong_file), base_strong);
    }

    #[test]
    fn non_unique_ino_archive_filesystems_stay_disabled_for_vfs_cache() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        // Minimal valid newc CPIO archive with only the TRAILER!!! sentinel.
        let mut cpio = alloc::vec::Vec::new();
        cpio.extend_from_slice(
            b"07070100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000b00000000TRAILER!!!\0\0\0\0",
        );
        let initramfs = crate::initramfs::Initramfs::from_cpio(&cpio).expect("initramfs");
        assert_eq!(initramfs.vfs_cache_mode(), VfsCacheMode::Disabled);
        assert!(!initramfs.supports_vfs_cache());
    }

    #[test]
    fn overlay_setattr_copy_up_invalidates_cached_negative_upper_dentry() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let lower_ram = RamFs::try_new().expect("lower ramfs");
        let upper_ram = RamFs::try_new().expect("upper ramfs");
        let lower_fs: Arc<dyn FileSystem> = lower_ram.clone();
        let upper_fs: Arc<dyn FileSystem> = upper_ram.clone();

        let (upper_dir, work_dir) = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let _ = lower_fs
                .create(
                    &lower_fs.root_inode(),
                    "file",
                    FileMode::regular(0o644),
                    &ctx,
                )
                .expect("create lower file");
            let u = upper_fs
                .create(
                    &upper_fs.root_inode(),
                    "upper",
                    FileMode::directory(0o755),
                    &ctx,
                )
                .expect("create upperdir");
            let w = upper_fs
                .create(
                    &upper_fs.root_inode(),
                    "work",
                    FileMode::directory(0o755),
                    &ctx,
                )
                .expect("create workdir");
            (u, w)
        };

        let mut lowers = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        lowers
            .try_push(crate::overlayfs::OverlayLayer::standalone(
                lower_fs.clone(),
                lower_fs.root_inode(),
            ))
            .ok()
            .expect("push lower");
        let ovl = crate::overlayfs::OverlayFs::try_new(
            lowers,
            Some(crate::overlayfs::OverlayLayer::standalone(
                upper_fs.clone(),
                upper_dir.clone(),
            )),
            Some(crate::overlayfs::OverlayLayer::standalone(
                upper_fs.clone(),
                work_dir,
            )),
        )
        .expect("overlay mount");

        // Cache a negative dentry `ENOENT` for `/upper/file` directly on the backing upper fs.
        assert_eq!(
            lookup_cached(&upper_fs, &upper_dir, "file").err(),
            Some(FsError::NotFound)
        );
        assert_eq!(
            probe_dcache(upper_fs.fs_id(), upper_dir.ino(), b"file"),
            Some(DcacheValue::Negative)
        );

        // Perform a metadata-only `setattr` (`chmod`) through OverlayFS under
        // `topology::write_inode_metadata()`, which copies up `/upper/file`.
        let merged_file = ovl
            .lookup(&ovl.root_inode(), "file")
            .expect("lookup merged file");
        {
            let guard = topology::write_inode_metadata();
            let attr = crate::types::SetAttr {
                mode: Some(0o600),
                ..Default::default()
            };
            merged_file
                .setattr(&attr, &guard.setup(0, 0))
                .expect("overlay setattr copy-up");
        }

        // Backing upper dcache must NOT return the stale negative `ENOENT`!
        let copied_up = lookup_cached(&upper_fs, &upper_dir, "file")
            .expect("upper file must be visible immediately after overlay setattr copy-up");
        assert_eq!(copied_up.stat().expect("upper stat").mode.perm, 0o600);

        invalidate_fs(upper_fs.fs_id());
        invalidate_fs(lower_fs.fs_id());
    }

    #[test]
    fn dcache_full_positive_working_set_is_preserved_against_negative_probes() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut shard = DcacheShard::new();
        let fs_id = 0x2002;
        let parent_ino = 7;

        // Fill all 64 slots of the shard with positive entries.
        for i in 0..DCACHE_ENTRIES_PER_SHARD as u64 {
            let name = format!("hot_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            shard.put(
                fs_id,
                parent_ino,
                name.as_bytes(),
                h,
                b,
                DcacheValue::Positive(1000 + i),
            );
        }
        assert_eq!(usize::from(shard.pos_count), DCACHE_ENTRIES_PER_SHARD);
        assert_eq!(shard.neg_count, 0);

        // Probing missing names into a 100%-positive shard must NOT evict any positive entry!
        for i in 0..16u64 {
            let name = format!("miss_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            assert!(!shard.put(
                fs_id,
                parent_ino,
                name.as_bytes(),
                h,
                b,
                DcacheValue::Negative,
            ));
        }
        assert_eq!(usize::from(shard.pos_count), DCACHE_ENTRIES_PER_SHARD);
        assert_eq!(shard.neg_count, 0);
        for i in 0..DCACHE_ENTRIES_PER_SHARD as u64 {
            let name = format!("hot_{}", i);
            let h = hash_dentry_key(fs_id, parent_ino, name.as_bytes());
            let (_, b) = dcache_shard_and_bucket(h);
            assert_eq!(
                shard.lookup(fs_id, parent_ino, name.as_bytes(), h, b),
                Some(DcacheValue::Positive(1000 + i))
            );
        }

        // Remove 1 positive, insert 1 negative, then re-insert the 64th positive:
        // positive pressure must reclaim the single idle negative entry!
        let h0 = hash_dentry_key(fs_id, parent_ino, b"hot_0");
        let (_, b0) = dcache_shard_and_bucket(h0);
        assert!(shard.remove_one(fs_id, parent_ino, b"hot_0", h0, b0));
        let hm = hash_dentry_key(fs_id, parent_ino, b"idle_neg");
        let (_, bm) = dcache_shard_and_bucket(hm);
        shard.put(
            fs_id,
            parent_ino,
            b"idle_neg",
            hm,
            bm,
            DcacheValue::Negative,
        );
        assert_eq!(shard.neg_count, 1);
        assert_eq!(usize::from(shard.pos_count), DCACHE_ENTRIES_PER_SHARD - 1);

        assert!(shard.put(
            fs_id,
            parent_ino,
            b"hot_0",
            h0,
            b0,
            DcacheValue::Positive(1000),
        ));
        assert_eq!(shard.neg_count, 0);
        assert_eq!(usize::from(shard.pos_count), DCACHE_ENTRIES_PER_SHARD);
        assert!(shard
            .lookup(fs_id, parent_ino, b"idle_neg", hm, bm)
            .is_none());
    }

    #[test]
    fn rcu_dcache_and_icache_meta_seqlock_probe_and_contention_fallback() {
        // Even this local mirror checks ICACHE_EPOCH. A concurrent topology
        // write would turn a valid hit into a correctly invalidated miss.
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut shard = DcacheShard::new();
        let mirror = RcuDcacheShard::new();
        let fs_id = 0x55aa_1100;
        let parent_ino = 1;
        let h_pos = hash_dentry_key(fs_id, parent_ino, b"hello");
        let (_, b_pos) = dcache_shard_and_bucket(h_pos);
        let h_neg = hash_dentry_key(fs_id, parent_ino, b"missing");
        let (_, b_neg) = dcache_shard_and_bucket(h_neg);

        let mut delta = RcuShardDelta::empty();
        shard.put_tracked(
            fs_id,
            parent_ino,
            b"hello",
            h_pos,
            b_pos,
            DcacheValue::Positive(42),
            &mut delta,
        );
        mirror.apply_delta(&shard, &delta);
        let mut delta2 = RcuShardDelta::empty();
        shard.put_tracked(
            fs_id,
            parent_ino,
            b"missing",
            h_neg,
            b_neg,
            DcacheValue::Negative,
            &mut delta2,
        );
        mirror.apply_delta(&shard, &delta2);

        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"hello", h_pos, b_pos),
            RcuDcacheResult::Positive(42)
        );
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"missing", h_neg, b_neg),
            RcuDcacheResult::Negative
        );

        // Incremental single-entry removal must immediately clear the entry in the mirror.
        let mut delta_rm = RcuShardDelta::empty();
        assert!(shard.remove_one_tracked(
            fs_id,
            parent_ino,
            b"missing",
            h_neg,
            b_neg,
            &mut delta_rm
        ));
        mirror.apply_delta(&shard, &delta_rm);
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"missing", h_neg, b_neg),
            RcuDcacheResult::Miss
        );
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"hello", h_pos, b_pos),
            RcuDcacheResult::Positive(42)
        );

        // Simulated active writer (odd seqlock) must return Contended without spinning.
        let active_writer = SeqlockWriteGuard::begin(&mirror.seq);
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"hello", h_pos, b_pos),
            RcuDcacheResult::Contended
        );
        drop(active_writer);
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, b"hello", h_pos, b_pos),
            RcuDcacheResult::Positive(42)
        );

        // IcacheMeta seqlock checks dir_meta_gen staleness for directories and incremental update_meta.
        let mut ishard = IcacheShard::new();
        let imirror = RcuIcacheMetaShard::new();
        let ramfs = RamFs::try_new().expect("ramfs");
        let root = ramfs.root_inode();
        let ih = hash_inode_key(fs_id, 7);
        let (_, ib) = icache_shard_and_bucket(ih);
        let meta = RcuInodeMeta {
            uid: 1000,
            gid: 1000,
            perm: 0o755,
            file_type: RCU_FT_DIR,
            dir_meta_gen: 10,
        };
        let mut idelta = RcuShardDelta::empty();
        ishard.put_tracked(
            fs_id,
            7,
            ib,
            CachedInode::Weak(Arc::downgrade(&root)),
            Some(meta),
            &mut idelta,
        );
        imirror.apply_delta(&ishard, &idelta);

        assert_eq!(
            imirror.probe_meta_rcu(fs_id, 7, ib, 10),
            RcuIcacheMetaResult::Found(meta)
        );
        // After a directory chmod/chown advances dir_meta_gen -> 11, stale dir meta misses.
        assert_eq!(
            imirror.probe_meta_rcu(fs_id, 7, ib, 11),
            RcuIcacheMetaResult::Miss
        );
        let meta_refreshed = RcuInodeMeta {
            perm: 0o700,
            dir_meta_gen: 11,
            ..meta
        };
        let mut imeta_delta = RcuShardDelta::empty();
        assert!(ishard.update_meta_tracked(fs_id, 7, ib, meta_refreshed, &mut imeta_delta));
        imirror.apply_delta(&ishard, &imeta_delta);
        assert_eq!(
            imirror.probe_meta_rcu(fs_id, 7, ib, 11),
            RcuIcacheMetaResult::Found(meta_refreshed)
        );
        // Active writer contention returns Contended.
        let active_iwriter = SeqlockWriteGuard::begin(&imirror.seq);
        assert_eq!(
            imirror.probe_meta_rcu(fs_id, 7, ib, 11),
            RcuIcacheMetaResult::Contended
        );
        drop(active_iwriter);
    }

    #[test]
    fn dcache_caches_full_name_max_255_bytes_and_rcu_mirror_matches() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut shard = DcacheShard::new();
        let mirror = RcuDcacheShard::new();
        let fs_id = 0x7777;
        let parent_ino = 9;
        let name = [b'x'; DCACHE_MAX_NAME_LEN];
        assert_eq!(name.len(), 255);
        let hash = hash_dentry_key(fs_id, parent_ino, &name);
        let (_, bucket) = dcache_shard_and_bucket(hash);
        let mut delta = RcuShardDelta::empty();
        shard.put_tracked(
            fs_id,
            parent_ino,
            &name,
            hash,
            bucket,
            DcacheValue::Positive(999),
            &mut delta,
        );
        mirror.apply_delta(&shard, &delta);
        assert_eq!(
            shard.lookup(fs_id, parent_ino, &name, hash, bucket),
            Some(DcacheValue::Positive(999))
        );
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, &name, hash, bucket),
            RcuDcacheResult::Positive(999)
        );
        // Differing only in the final 255th byte must miss both shard and RCU mirror.
        let mut other = name;
        other[DCACHE_MAX_NAME_LEN - 1] = b'y';
        let other_hash = hash_dentry_key(fs_id, parent_ino, &other);
        let (_, other_bucket) = dcache_shard_and_bucket(other_hash);
        assert_eq!(
            shard.lookup(fs_id, parent_ino, &other, other_hash, other_bucket),
            None
        );
        assert_eq!(
            mirror.probe_rcu(fs_id, parent_ino, &other, other_hash, other_bucket),
            RcuDcacheResult::Miss
        );
    }

    #[test]
    fn shrink_dcache_distributes_evictions_round_robin_across_shards() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        invalidate_all();

        let fs_id = 0x8888;
        let parent_ino = 1;
        // Insert 4 distinct positive entries into each of 4 distinct shards (16 total).
        let mut per_shard_counts = [0usize; DCACHE_SHARDS];
        let mut target_shards = [usize::MAX; 4];
        let mut chosen = 0usize;
        let mut seq = 0u64;
        while chosen < 4 || target_shards.iter().any(|&s| per_shard_counts[s] < 4) {
            let mut buf = [0u8; 16];
            let name = alloc::format!("rr_{}", seq);
            seq += 1;
            let bytes = name.as_bytes();
            buf[..bytes.len()].copy_from_slice(bytes);
            let hash = hash_dentry_key(fs_id, parent_ino, &buf[..bytes.len()]);
            let (shard_idx, _) = dcache_shard_and_bucket(hash);
            if !target_shards[..chosen].contains(&shard_idx) {
                if chosen < 4 {
                    target_shards[chosen] = shard_idx;
                    chosen += 1;
                } else {
                    continue;
                }
            }
            if per_shard_counts[shard_idx] >= 4 {
                continue;
            }
            insert_dcache(
                fs_id,
                parent_ino,
                &buf[..bytes.len()],
                DcacheValue::Positive(1000 + seq),
            );
            per_shard_counts[shard_idx] += 1;
        }

        // Evicting 8 of 16 entries must take a fair share (2 each) from all 4
        // populated shards instead of draining 4 from shard 0 + 4 from shard 1.
        assert_eq!(shrink_dcache(8), 8);
        for &s in &target_shards {
            let remaining = DCACHE[s].lock().total_count();
            assert_eq!(
                remaining, 2,
                "shard {} should retain 2 entries under fair round-robin shrink, got {}",
                s, remaining
            );
        }

        invalidate_all();
    }
}
