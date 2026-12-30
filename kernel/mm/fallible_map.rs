//! `FallibleOrderedMap` — a small, allocation-fallible ordered map for no_std
//! kernel metadata (next-phase #11 / R165-14, R162-7).
//!
//! # Why this exists
//!
//! Stable `no_std` `alloc::collections::BTreeMap` has **no** allocation-fallible
//! insertion or construction API: its `try_insert` only reports *key collisions*,
//! never allocation failure, and it has no `try_reserve`. Every `BTreeMap::insert`
//! / `FromIterator` therefore routes through the global allocator and, on OOM,
//! invokes `handle_alloc_error` — an **abort/panic**, not a recoverable error.
//!
//! `MmState.mmap_regions` is user-influenced (a process can create up to
//! `MAX_MAP_COUNT` ≈ 65536 regions via `mmap`), and `fork_inner` rebuilds the
//! child's map by collecting that snapshot into a fresh `BTreeMap`. Under memory
//! pressure that collect — and every per-region `insert` in mmap/munmap/mprotect
//! — was an infallible allocation that could abort the kernel (AD-02 tech debt).
//!
//! # Design
//!
//! This map stores its entries in a single `Vec<(K, V)>` kept **sorted by key**.
//! `Vec::try_reserve` / `try_reserve_exact` are the *only* stable, fallible
//! allocation primitives in `no_std`, so backing the map with a `Vec` makes every
//! growth path recoverable:
//!
//! * `try_insert` binary-searches; an in-place replacement of an existing key
//!   never allocates, and a new key calls `Vec::try_reserve(1)` **before** the
//!   `Vec::insert`, which (with capacity guaranteed) cannot then reallocate.
//! * `try_reserve(n)` lets a caller pre-reserve capacity so a *sequence* of
//!   inserts (e.g. an mprotect region split) is transactional — none can fail
//!   mid-way and leave a partially-mutated map.
//! * `from_sorted_vec` adopts an already-sorted, already-fallibly-allocated `Vec`
//!   in O(1) with **zero** allocation — used by `fork` to clone the parent's map.
//! * `try_clone` reserves exact capacity up front, then clones entries.
//!
//! The deliberate trade-off (Safety > Efficiency > Speed): point lookup / range
//! bounds are O(log n) via binary search, but `try_insert` / `remove` are O(n)
//! because of the `Vec` shift. The map is bounded by `MAX_MAP_COUNT` and the
//! common case is a handful of regions, so the cost is acceptable — and a
//! recoverable O(n) insert is strictly preferable to an O(log n) insert that
//! aborts the kernel under OOM.
//!
//! The read API is intentionally method-name-compatible with the `BTreeMap`
//! subset the kernel uses (`get`, `get_mut`, `remove`, `iter`, `values`, `keys`,
//! `range`, `range_mut`, `len`, `clear`), so migrating a field only changes the
//! *fallible* sites (`insert` → `try_insert`, construction → `from_sorted_vec`).

use alloc::collections::TryReserveError;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::ops::{Bound, RangeBounds};

/// An ordered map backed by a key-sorted `Vec`, with allocation-fallible growth.
///
/// `K: Ord` keys are unique; iteration and ranges yield entries in ascending key
/// order. The type deliberately does **not** implement `Clone` — an infallible
/// clone would reintroduce the OOM-abort class this map exists to remove. Use
/// [`FallibleOrderedMap::try_clone`] instead.
#[derive(Debug)]
pub struct FallibleOrderedMap<K: Ord, V> {
    /// Entries sorted strictly-ascending by key. Invariant maintained by every
    /// mutator: `entries[i].0 < entries[i + 1].0` for all valid `i`.
    entries: Vec<(K, V)>,
}

/// Detached backing storage prepared for an allocation-free map-capacity
/// replacement.
///
/// The allocation happens while the live map is untouched.  Callers that
/// account heap capacity can therefore reconcile the allocator's actual
/// capacity before publishing it, then install it with
/// [`FallibleOrderedMap::replace_backing`] without another allocation.
pub struct PreparedOrderedMapBacking<K: Ord, V> {
    entries: Vec<(K, V)>,
}

impl<K: Ord, V> PreparedOrderedMapBacking<K, V> {
    /// Empty detached backing. This is allocation-free and is used to retire a
    /// live map's final backing without freeing it under the caller's lock.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Actual allocator capacity of the detached backing vector.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }
}

impl<K: Ord, V> FallibleOrderedMap<K, V> {
    /// Create an empty map. Const so it can initialize statics if ever needed.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Number of entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Allocated entry capacity retained by the backing vector.
    ///
    /// Exposing this lets bounded users verify that churn cannot accumulate
    /// hidden high-water storage after entries are removed.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Release retained backing storage when the map is empty without allocating.
    #[inline]
    pub fn release_empty_capacity(&mut self) {
        if self.entries.is_empty() && self.entries.capacity() > 0 {
            self.entries = Vec::new();
        }
    }

    /// Whether the map holds no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Locate `key`: `Ok(idx)` if present at `idx`, else `Err(idx)` where `idx`
    /// is the sorted insertion position.
    ///
    /// `Borrow`-generic (like `BTreeMap`): a `FallibleOrderedMap<String, _>` can be
    /// probed with a `&str`, a `<usize, _>` with a `&usize`, etc., so this is a true
    /// drop-in for the `BTreeMap` lookup subset.
    #[inline]
    pub(super) fn find<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.entries
            .binary_search_by(|(probe, _)| probe.borrow().cmp(key))
    }

    /// Shared reference to the value for `key`, if present. O(log n).
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        match self.find(key) {
            Ok(idx) => Some(&self.entries[idx].1),
            Err(_) => None,
        }
    }

    /// Mutable reference to the value for `key`, if present. O(log n).
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        match self.find(key) {
            Ok(idx) => Some(&mut self.entries[idx].1),
            Err(_) => None,
        }
    }

    /// Whether `key` is present. O(log n).
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.find(key).is_ok()
    }

    /// Reserve capacity for at least `additional` more entries, fallibly.
    ///
    /// Pre-reserving makes a *sequence* of subsequent `try_insert` calls
    /// transactional: once capacity exists, the `Vec::insert` inside each
    /// `try_insert` cannot reallocate, so none of the inserts can fail and the
    /// caller never observes a partially-mutated map (e.g. mprotect's region
    /// split, which adds up to two new keys).
    #[inline]
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.entries.try_reserve(additional)
    }

    /// Reserve capacity for at least `additional` more entries using the
    /// allocator's exact-growth request, fallibly.
    #[inline]
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.entries.try_reserve_exact(additional)
    }

    /// Allocate detached backing storage for `required_capacity` entries.
    ///
    /// The live map is not modified on either success or failure.  This is the
    /// prepare half of a transactional capacity replacement used by retained
    /// metadata owners that must reserve aggregate heap bytes before the new
    /// capacity becomes reachable.
    pub fn try_prepare_backing_exact(
        required_capacity: usize,
    ) -> Result<PreparedOrderedMapBacking<K, V>, TryReserveError> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(required_capacity)?;
        Ok(PreparedOrderedMapBacking { entries })
    }

    /// Replace this map's backing allocation with a previously prepared one.
    ///
    /// Existing entries are moved (never cloned) in sorted order.  The old
    /// backing allocation is deallocated before this function returns, and the
    /// returned value is its former capacity.  Failure is allocation-free and
    /// leaves both the map and prepared backing unchanged.
    pub fn replace_backing(
        &mut self,
        prepared: PreparedOrderedMapBacking<K, V>,
    ) -> Result<usize, PreparedOrderedMapBacking<K, V>> {
        let retired = self.replace_backing_deferred(prepared)?;
        let old_capacity = retired.capacity();
        drop(retired);
        Ok(old_capacity)
    }

    /// Replace backing without destroying the obsolete allocation.
    ///
    /// The returned detached owner contains no entries but retains the old
    /// allocation. Callers can therefore swap backing while holding a metadata
    /// lock, release that lock, and only then perform the physical deallocation.
    pub fn replace_backing_deferred(
        &mut self,
        mut prepared: PreparedOrderedMapBacking<K, V>,
    ) -> Result<PreparedOrderedMapBacking<K, V>, PreparedOrderedMapBacking<K, V>> {
        if prepared.entries.capacity() < self.entries.len() {
            return Err(prepared);
        }

        let mut old = core::mem::take(&mut self.entries);
        for entry in old.drain(..) {
            // Capacity was validated above, so push cannot allocate.
            prepared.entries.push(entry);
        }
        self.entries = prepared.entries;
        Ok(PreparedOrderedMapBacking { entries: old })
    }

    /// Insert `value` for `key`, fallibly.
    ///
    /// Returns `Ok(Some(old))` if `key` was already present (replaced in place —
    /// **no allocation**), `Ok(None)` if it was newly inserted, or
    /// `Err(TryReserveError)` if reserving room for the new entry failed (the map
    /// is then left **unchanged**). Mirrors `BTreeMap::insert`'s return value.
    pub fn try_insert(&mut self, key: K, value: V) -> Result<Option<V>, TryReserveError> {
        match self.find(&key) {
            Ok(idx) => Ok(Some(core::mem::replace(&mut self.entries[idx].1, value))),
            Err(idx) => {
                // Reserve BEFORE mutating: on failure the map is untouched.
                self.entries.try_reserve(1)?;
                // Capacity is now guaranteed, so `insert` will not reallocate.
                self.entries.insert(idx, (key, value));
                Ok(None)
            }
        }
    }

    /// Insert a key known to be absent using already-reserved backing capacity.
    ///
    /// This function never allocates.  On a duplicate key or insufficient
    /// capacity it returns ownership of `(key, value)` and leaves the map
    /// unchanged.  It is the publication half paired with detached key/backing
    /// preparation in aggregate-admitted users such as RAMFS.
    #[inline]
    pub fn insert_unique_reserved(&mut self, key: K, value: V) -> Result<(), (K, V)> {
        if self.entries.len() == self.entries.capacity() {
            return Err((key, value));
        }
        if self
            .entries
            .last()
            .map_or(true, |(last_k, _)| key > *last_k)
        {
            self.entries.push((key, value));
            return Ok(());
        }
        let idx = match self.find(&key) {
            Ok(_) => return Err((key, value)),
            Err(idx) => idx,
        };
        self.entries.insert(idx, (key, value));
        Ok(())
    }

    /// Remove and return the value for `key`, if present. O(1) at tail, O(n) otherwise.
    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        if self
            .entries
            .last()
            .is_some_and(|(last_k, _)| last_k.borrow() == key)
        {
            return self.entries.pop().map(|(_, v)| v);
        }
        match self.find(key) {
            Ok(idx) => Some(self.entries.remove(idx).1),
            Err(_) => None,
        }
    }

    /// Remove and return both the owned key and value. O(n) (Vec shift).
    ///
    /// Returning the key lets retained-metadata users deallocate and uncharge
    /// key-owned buffers exactly on unlink/rename instead of losing their
    /// allocation capacity behind a value-only removal API.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        match self.find(key) {
            Ok(idx) => Some(self.entries.remove(idx)),
            Err(_) => None,
        }
    }

    /// Remove all entries (retains capacity).
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Retain only entries for which `keep` returns true.
    ///
    /// `Vec::retain` compacts in place and never grows the allocation, so this
    /// is suitable for pruning stale `Weak` cache entries under memory pressure.
    pub fn retain<F>(&mut self, mut keep: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        self.entries.retain(|(key, value)| keep(key, value));
    }

    /// Single-pass O(n) allocation-free in-place extraction: removes every
    /// entry for which `remove(&k, &v)` returns `true`, passes each removed
    /// `(K, V)` to `on_removed` (in unspecified order), and compacts all
    /// retained entries in place preserving strict ascending key order.
    pub fn extract_where<F, G>(&mut self, mut remove: F, mut on_removed: G)
    where
        F: FnMut(&K, &V) -> bool,
        G: FnMut(K, V),
    {
        let len = self.entries.len();
        let mut write = 0usize;
        for read in 0..len {
            let should_remove = {
                let (k, v) = &self.entries[read];
                remove(k, v)
            };
            if !should_remove {
                if write != read {
                    self.entries.swap(write, read);
                }
                write += 1;
            }
        }
        while self.entries.len() > write {
            if let Some((k, v)) = self.entries.pop() {
                on_removed(k, v);
            }
        }
    }

    /// Close a known nonempty gap in the current backing, moving exactly the
    /// suffix after it. The admitted batch wrapper owns the index invariant.
    pub(super) fn compact_gap(&mut self, gap: core::ops::Range<usize>) -> usize {
        let shifted = self.entries.len() - gap.end;
        self.entries.drain(gap);
        shifted
    }

    /// Remove all entries whose keys lie within `range`, returning the count
    /// removed. Uses O(log n) binary search on the ordered backing and never
    /// scans keys outside the matching range.
    pub fn remove_range<R: RangeBounds<K>>(&mut self, range: R) -> usize {
        let (lo, hi) = self.bounds_to_indices(&range);
        if lo >= hi {
            return 0;
        }
        let removed = hi - lo;
        self.entries.drain(lo..hi);
        removed
    }

    /// Retain only entries in `range` for which `keep` returns true, returning
    /// the count removed. Preserves strict ascending order and never scans
    /// entries outside `[lo, hi)`.
    pub fn retain_range<R, F>(&mut self, range: R, mut keep: F) -> usize
    where
        R: RangeBounds<K>,
        F: FnMut(&K, &V) -> bool,
    {
        let (lo, hi) = self.bounds_to_indices(&range);
        if lo >= hi {
            return 0;
        }
        let mut write = lo;
        for read in lo..hi {
            let keep_entry = {
                let (k, v) = &self.entries[read];
                keep(k, v)
            };
            if keep_entry {
                if write != read {
                    self.entries.swap(write, read);
                }
                write += 1;
            }
        }
        let removed = hi - write;
        if removed > 0 {
            self.entries.drain(write..hi);
        }
        removed
    }

    /// Return the underlying sorted key-value slice in ascending key order.
    #[inline]
    pub fn as_slice(&self) -> &[(K, V)] {
        &self.entries
    }

    /// Iterate `(&K, &V)` in ascending key order.
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Iterate `(&K, &mut V)` in ascending key order (keys are immutable).
    #[inline]
    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.entries.iter_mut().map(|(k, v)| (&*k, v))
    }

    /// Iterate values in ascending key order.
    #[inline]
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Iterate values mutably in ascending key order.
    #[inline]
    pub fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut V> {
        self.entries.iter_mut().map(|(_, v)| v)
    }

    /// Iterate keys in ascending order.
    #[inline]
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &K> {
        self.entries.iter().map(|(k, _)| k)
    }

    /// First index whose key is `>= key` (lower bound).
    #[inline]
    fn lower_bound(&self, key: &K) -> usize {
        self.entries.partition_point(|(probe, _)| probe < key)
    }

    /// First index whose key is `> key` (upper bound).
    #[inline]
    fn upper_bound(&self, key: &K) -> usize {
        self.entries.partition_point(|(probe, _)| probe <= key)
    }

    /// Resolve a key range to a `[lo, hi)` slice index range, honoring all
    /// `RangeBounds` forms. Always returns `lo <= hi` (an out-of-order or empty
    /// range collapses to an empty slice), so the returned slice is valid.
    pub(super) fn bounds_to_indices<R: RangeBounds<K>>(&self, range: &R) -> (usize, usize) {
        let lo = match range.start_bound() {
            Bound::Unbounded => 0,
            Bound::Included(k) => self.lower_bound(k),
            Bound::Excluded(k) => self.upper_bound(k),
        };
        let hi = match range.end_bound() {
            Bound::Unbounded => self.entries.len(),
            Bound::Included(k) => self.upper_bound(k),
            Bound::Excluded(k) => self.lower_bound(k),
        };
        // Clamp: a caller-supplied inverted range (e.g. `30..10`) must yield an
        // empty iterator, never a panicking out-of-order slice index.
        if hi < lo {
            (lo, lo)
        } else {
            (lo, hi)
        }
    }

    /// Iterate `(&K, &V)` whose keys fall within `range`, in ascending order.
    /// Returns a `DoubleEndedIterator` so callers may use `.next_back()`.
    #[inline]
    pub fn range<R: RangeBounds<K>>(&self, range: R) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        let (lo, hi) = self.bounds_to_indices(&range);
        self.entries[lo..hi].iter().map(|(k, v)| (k, v))
    }

    /// Iterate `(&K, &mut V)` whose keys fall within `range`, in ascending order.
    #[inline]
    pub fn range_mut<R: RangeBounds<K>>(
        &mut self,
        range: R,
    ) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        let (lo, hi) = self.bounds_to_indices(&range);
        self.entries[lo..hi].iter_mut().map(|(k, v)| (&*k, v))
    }

    /// Fallibly clone the map. Reserves exact capacity for the backing `Vec` up
    /// front so the clone either fully succeeds or leaves nothing behind (no
    /// partial allocation aborts).
    ///
    /// CAVEAT: only the *backing `Vec`* allocation is fallible. If `K::clone` or
    /// `V::clone` themselves allocate (e.g. `String`, `Vec`), those inner
    /// allocations remain infallible and could still abort under OOM. This is
    /// fully OOM-safe only for non-allocating `K`/`V` — which is the case for the
    /// kernel's use (`K = usize`, `V = MmapEntry`, both `Copy`).
    pub fn try_clone(&self) -> Result<Self, TryReserveError>
    where
        K: Clone,
        V: Clone,
    {
        let mut entries: Vec<(K, V)> = Vec::new();
        entries.try_reserve_exact(self.entries.len())?;
        for (k, v) in self.entries.iter() {
            // Capacity is guaranteed by the reserve above, so push cannot
            // reallocate (and thus cannot abort).
            entries.push((k.clone(), v.clone()));
        }
        Ok(Self { entries })
    }

    /// Adopt an already key-sorted `Vec` as the map's backing store in O(1) with
    /// **no allocation**. The caller must guarantee strictly-ascending unique
    /// keys (debug-asserted). Used by `fork`, whose snapshot `Vec` is built —
    /// fallibly — from the parent's already-sorted map.
    pub fn from_sorted_vec(entries: Vec<(K, V)>) -> Self {
        debug_assert!(
            entries.windows(2).all(|w| w[0].0 < w[1].0),
            "FallibleOrderedMap::from_sorted_vec requires strictly-ascending unique keys"
        );
        Self { entries }
    }
}

impl<K: Ord, V> Default for FallibleOrderedMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// In-kernel self-test (mirrors the `mm::buddy_allocator::run_self_test` style).
/// Wired into the boot-time integration suite; any `assert!` failure panics the
/// kernel, which `make test` / `make boot-check` detect via the serial log.
#[allow(clippy::reversed_empty_ranges)] // self-test deliberately exercises reversed/empty ranges
pub fn run_fallible_ordered_map_self_test() {
    let mut map: FallibleOrderedMap<usize, usize> = FallibleOrderedMap::new();
    assert!(map.is_empty(), "fresh map must be empty");
    assert_eq!(map.len(), 0);

    // Out-of-order inserts must produce sorted storage.
    assert_eq!(map.try_insert(20, 2).expect("insert 20"), None);
    assert_eq!(map.try_insert(10, 1).expect("insert 10"), None);
    assert_eq!(map.try_insert(30, 3).expect("insert 30"), None);
    assert_eq!(map.len(), 3);

    // Lookups.
    assert_eq!(map.get(&10), Some(&1));
    assert_eq!(map.get(&25), None);
    assert!(map.contains_key(&30) && !map.contains_key(&31));

    // In-place replacement returns the old value and does not grow.
    assert_eq!(map.try_insert(20, 22).expect("replace 20"), Some(2));
    assert_eq!(map.get(&20), Some(&22));
    assert_eq!(map.len(), 3);

    // Ordered key iteration.
    let keys: Vec<usize> = map.keys().copied().collect();
    assert_eq!(keys, alloc::vec![10usize, 20, 30]);

    // Half-open range semantics + DoubleEnded `.next_back()`.
    assert_eq!(
        map.range(..20).next_back().map(|(&k, &v)| (k, v)),
        Some((10, 1))
    );
    assert_eq!(
        map.range(10..30).next_back().map(|(&k, &v)| (k, v)),
        Some((20, 22))
    );
    assert_eq!(map.range(10..30).count(), 2); // 10 and 20, not 30 (exclusive end)
    assert_eq!(map.range(..=30).count(), 3); // inclusive end covers 30
                                             // Inverted range must be empty, never panic.
    assert_eq!(map.range(30..10).count(), 0);

    // range_mut mutates only in-range values.
    for (_, v) in map.range_mut(10..30) {
        *v += 100;
    }
    assert_eq!(map.get(&10), Some(&101));
    assert_eq!(map.get(&20), Some(&122));
    assert_eq!(map.get(&30), Some(&3)); // 30 untouched (exclusive)

    // try_reserve makes a following insert allocation-free (smoke check it works).
    map.try_reserve(4).expect("reserve");
    assert_eq!(map.try_insert(40, 4).expect("insert 40"), None);

    // Exact reservation is observable by bounded metadata users and makes the
    // requested insert sequence allocation-free.
    let mut exact: FallibleOrderedMap<usize, usize> = FallibleOrderedMap::new();
    assert_eq!(exact.capacity(), 0);
    exact.try_reserve_exact(3).expect("reserve exact");
    let exact_capacity = exact.capacity();
    assert!(exact_capacity >= 3);
    for key in 0..3 {
        assert_eq!(exact.try_insert(key, key).expect("exact insert"), None);
    }
    assert_eq!(exact.capacity(), exact_capacity);
    for key in 0..3 {
        assert_eq!(exact.remove(&key), Some(key));
    }
    assert_eq!(
        exact.capacity(),
        exact_capacity,
        "removal retains one bounded high-water allocation"
    );

    // R180-13 detached prepare/install: the live map is untouched until the
    // prepared backing is installed, and reserved insertion/removal transfers
    // owned keys without any allocation.
    let mut transactional: FallibleOrderedMap<usize, usize> = FallibleOrderedMap::new();
    let prepared =
        FallibleOrderedMap::try_prepare_backing_exact(2).expect("prepare detached backing");
    assert!(prepared.capacity() >= 2);
    assert_eq!(transactional.len(), 0);
    match transactional.replace_backing(prepared) {
        Ok(old_capacity) => assert_eq!(old_capacity, 0),
        Err(_) => panic!("prepared backing unexpectedly too small"),
    }
    assert_eq!(transactional.insert_unique_reserved(2, 20), Ok(()));
    assert_eq!(transactional.insert_unique_reserved(1, 10), Ok(()));
    assert_eq!(transactional.keys().copied().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(transactional.remove_entry(&1), Some((1, 10)));
    assert_eq!(transactional.get(&1), None);

    // try_clone is independent of the source.
    let mut cloned = map.try_clone().expect("clone");
    assert_eq!(cloned.len(), map.len());
    assert_eq!(cloned.get(&20), Some(&122));
    cloned.try_insert(20, 999).expect("mutate clone");
    assert_eq!(map.get(&20), Some(&122), "clone must not alias source");

    // Allocation-free retain preserves ordering and backing capacity.
    let mut retained = map.try_clone().expect("retain fixture clone");
    let retained_capacity = retained.capacity();
    retained.retain(|key, _| *key != 20 && *key != 30);
    let retained_keys: Vec<usize> = retained.keys().copied().collect();
    assert_eq!(retained_keys, alloc::vec![10usize, 40]);
    assert_eq!(
        retained.capacity(),
        retained_capacity,
        "retain must compact without reallocating"
    );
    assert_eq!(
        map.get(&20),
        Some(&122),
        "retain fixture must not alias source"
    );

    // remove returns the value and shifts the rest.
    assert_eq!(map.remove(&20), Some(122));
    assert_eq!(map.get(&20), None);
    assert_eq!(map.remove(&20), None); // idempotent

    // from_sorted_vec adopts a pre-sorted Vec with no allocation.
    let mut raw: Vec<(usize, usize)> = Vec::new();
    raw.try_reserve_exact(3).expect("reserve raw");
    raw.push((1, 10));
    raw.push((2, 20));
    raw.push((3, 30));
    let adopted = FallibleOrderedMap::from_sorted_vec(raw);
    assert_eq!(adopted.len(), 3);
    assert_eq!(adopted.range(2..=3).count(), 2);
    assert_eq!(adopted.get(&1), Some(&10));

    // String-keyed coverage — the exact instantiation ramfs migrated to. The
    // usize-keyed cases above cannot witness the `K = String` + Borrow-generic `&str`
    // lookups (get/contains_key/remove with `&str`) the ramfs rename/add_child paths rely
    // on; this block does (the one migration mis-wire a green boot alone can't catch).
    {
        use alloc::string::{String, ToString};
        let mut sm: FallibleOrderedMap<String, usize> = FallibleOrderedMap::new();
        assert_eq!(
            sm.try_insert("banana".to_string(), 2)
                .expect("insert banana"),
            None
        );
        assert_eq!(
            sm.try_insert("apple".to_string(), 1).expect("insert apple"),
            None
        );
        assert_eq!(
            sm.try_insert("cherry".to_string(), 3)
                .expect("insert cherry"),
            None
        );
        // Borrow-generic &str probes (the BTreeMap-compatible lookup ramfs relies on).
        assert_eq!(sm.get("apple"), Some(&1));
        assert!(sm.contains_key("banana") && !sm.contains_key("durian"));
        assert_eq!(sm.get("durian"), None);
        // dest-exists insert is an in-place replace returning the old value, no grow.
        assert_eq!(
            sm.try_insert("banana".to_string(), 22)
                .expect("replace banana"),
            Some(2)
        );
        assert_eq!(sm.get("banana"), Some(&22));
        // sorted iteration over String keys.
        let keys: Vec<&str> = sm.keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, alloc::vec!["apple", "banana", "cherry"]);
        // remove via &str + length bookkeeping.
        assert_eq!(sm.remove("banana"), Some(22));
        assert_eq!(sm.get("banana"), None);
        assert_eq!(sm.len(), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::FallibleOrderedMap;
    use alloc::vec::Vec;

    #[test]
    fn ordered_map_transaction_primitives() {
        super::run_fallible_ordered_map_self_test();
    }

    #[test]
    fn extract_where_compacts_in_place_without_reallocating() {
        let mut map: FallibleOrderedMap<usize, usize> = FallibleOrderedMap::new();
        map.try_reserve_exact(12).expect("reserve exact");
        for i in 0..12 {
            assert_eq!(map.try_insert(i, i * 10).expect("insert"), None);
        }
        let cap_before = map.capacity();
        let ptr_before = map.entries.as_ptr();

        // Remove none: order, length, capacity, and backing pointer unchanged.
        let mut extracted: Vec<(usize, usize)> = Vec::new();
        map.extract_where(|_, _| false, |k, v| extracted.push((k, v)));
        assert!(extracted.is_empty());
        assert_eq!(map.len(), 12);
        assert_eq!(map.capacity(), cap_before);
        assert_eq!(map.entries.as_ptr(), ptr_before);

        // Alternating removals (even keys): every even key extracted once (order
        // unspecified by contract), odd keys retained in strict ascending order.
        map.extract_where(|k, _| k % 2 == 0, |k, v| extracted.push((k, v)));
        extracted.sort_unstable();
        assert_eq!(
            extracted,
            alloc::vec![(0, 0), (2, 20), (4, 40), (6, 60), (8, 80), (10, 100)]
        );
        let remaining: Vec<(usize, usize)> = map.iter().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(
            remaining,
            alloc::vec![(1, 10), (3, 30), (5, 50), (7, 70), (9, 90), (11, 110)]
        );
        for i in 0..12 {
            if i % 2 == 0 {
                assert_eq!(map.get(&i), None);
            } else {
                assert_eq!(map.get(&i), Some(&(i * 10)));
            }
        }
        assert_eq!(map.capacity(), cap_before);
        assert_eq!(map.entries.as_ptr(), ptr_before);

        // Remove all remaining: map empty, every key extracted once, capacity & backing unchanged.
        extracted.clear();
        map.extract_where(|_, _| true, |k, v| extracted.push((k, v)));
        extracted.sort_unstable();
        assert_eq!(
            extracted,
            alloc::vec![(1, 10), (3, 30), (5, 50), (7, 70), (9, 90), (11, 110)]
        );
        assert!(map.is_empty());
        assert_eq!(map.capacity(), cap_before);
        assert_eq!(map.entries.as_ptr(), ptr_before);
    }
}
