//! Buddy内存分配器实现
//!
//! Buddy分配器是一种高效的内存管理算法，通过将内存分割成2的幂次大小的块来管理。
//! 当需要分配内存时，找到最小的能满足需求的块；释放时尝试与相邻的块合并。

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use spin::Mutex;
use x86_64::{structures::paging::PhysFrame, PhysAddr};

use crate::oom_killer;

/// Orders 0..=11. The top order accommodates a 4 MiB heap layout plus
/// alignment padding even in a zone whose base is only page-aligned.
const ORDER_COUNT: usize = 12;
/// Maximum disjoint physical RAM zones managed concurrently
/// (e.g., low RAM `< 3 GiB` + high RAM `>= 4 GiB` across the PCI MMIO hole).
pub const MAX_BUDDY_ZONES: usize = 8;
/// 页面大小（4KB）
const PAGE_SIZE: usize = 4096;
/// Buddy order for a 2 MiB huge page (2^9 * 4 KiB = 2 MiB).
pub const HUGE_PAGE_2M_ORDER: usize = 9;
/// Number of 4 KiB subpages in a 2 MiB huge page.
pub const HUGE_PAGE_2M_PAGES: usize = 1usize << HUGE_PAGE_2M_ORDER;
/// Size of a 2 MiB huge page in bytes.
pub const HUGE_PAGE_2M_SIZE: usize = HUGE_PAGE_2M_PAGES * PAGE_SIZE;
const HUGE_PAGE_2M_MASK: u64 = (HUGE_PAGE_2M_SIZE as u64) - 1;

const PAGE_FREE: u8 = 0;
const PAGE_ALLOC_START_BASE: u8 = 1;
const PAGE_ALLOC_ORDER0: u8 = PAGE_ALLOC_START_BASE;
const PAGE_ALLOC_TAIL_BASE: u8 = 0x40;
/// Issue #109 §1.3: order-0 frame exclusively owned by one CPU's PCP magazine.
///
/// Disjoint from `PAGE_FREE` (0), `PAGE_ALLOC_START` (1..=12), `PAGE_ALLOC_TAIL`
/// (0x40..=0x4B), and `PAGE_RESERVED` (0xFF), allowing lock-free atomic CAS
/// transitions (`0x01 <-> 0x80`) on the PCP fast path without weakening R74-4
/// order-mismatch, double-free, or reserved-page checks.
const PAGE_PCP_CACHED: u8 = 0x80;
/// Issue #109 §1.3: free page returned from PCP whose 4 KiB contents were
/// already scrubbed to all zeros before leaving PCP. Cleared to `PAGE_FREE`
/// (dirty) whenever allocated and later freed through any non-PCP path, so
/// PCP refill skips redundant 4 KiB memsets without weakening Invariant S2.
const PAGE_FREE_ZEROED: u8 = 0x81;
/// Exclusive transitional freeing state held by a direct/multi-order buddy
/// release while reconciling per-frame rmap / `GLOBAL_LRU` metadata outside
/// `GLOBAL_BUDDY` before committing the block back to `free_map`.
const PAGE_FREEING: u8 = 0x82;
const PAGE_RESERVED: u8 = u8::MAX;

#[inline]
fn is_free_page_state(state: u8) -> bool {
    state == PAGE_FREE || state == PAGE_FREE_ZEROED
}

/// Per-CPU page cache tuning (Issue #109 §1.3 / P9).
///
/// Hysteresis band (`REFILL=24`, `DRAIN=48`, `HIGH=192`) absorbs full 8-child
/// fork/reap waves (~88–96 order-0 page-table + COW frames per wave) inside the
/// local CPU's pre-zeroed magazine without spilling into global buddy coalescing
/// and 4 KiB re-zeroing, while bounding idle per-CPU memory to 768 KiB
/// (reclaimed synchronously across all CPUs before any allocation fails or OOM).
const PCP_HIGH_WATERMARK: usize = 192;
const PCP_REFILL_BATCH: usize = 24;
const PCP_DRAIN_BATCH: usize = 48;
/// Stack-buffer chunk size for PCP drain/batch operations so raising
/// `PCP_HIGH_WATERMARK` does not inflate kernel stack frames.
const PCP_STACK_CHUNK: usize = 64;
const _: () = assert!(PCP_REFILL_BATCH <= 32);
const _: () = assert!(PCP_DRAIN_BATCH <= PCP_STACK_CHUNK);

#[inline]
fn allocation_start_state(order: usize) -> Option<u8> {
    (order < ORDER_COUNT).then_some(PAGE_ALLOC_START_BASE + order as u8)
}

#[inline]
fn allocation_tail_state(order: usize) -> Option<u8> {
    (order < ORDER_COUNT).then_some(PAGE_ALLOC_TAIL_BASE + order as u8)
}

#[inline]
fn decode_allocation_start(state: u8) -> Option<usize> {
    let order = state.checked_sub(PAGE_ALLOC_START_BASE)? as usize;
    (order < ORDER_COUNT).then_some(order)
}

#[inline]
fn decode_allocation_tail(state: u8) -> Option<usize> {
    let order = state.checked_sub(PAGE_ALLOC_TAIL_BASE)? as usize;
    (order < ORDER_COUNT).then_some(order)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuddyInitError {
    EmptyRegion,
    RegionMisaligned,
    AddressOverflow,
    MetadataSizeOverflow,
    MetadataAllocationFailed,
    MetadataCorrupt,
    AlreadyInitialized,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocError {
    InvalidOrder,
    Exhausted,
    /// Allocation or transient-cache reclaim saw lock contention while
    /// reclaimable frames remained; fault callers should retry (`Busy`/`EAGAIN`).
    Busy,
    AllocatorUnavailable,
    AddressOverflow,
    MetadataCorrupt,
    AllocatorPoisoned,
}

/// Buddy分配器的核心结构
/// Fail-closed reason returned by checked physical-block deallocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FreeError {
    InvalidCount,
    OrderTooLarge,
    AllocatorUnavailable,
    AddressBelowBase,
    AddressMisaligned,
    RangeOutOfBounds,
    NotAllocationStart,
    OrderMismatch,
    PageNotAllocated,
    ReservedPage,
    /// Issue #109 §1.3: COW/shared-anon `PAGE_REF_COUNT` slot is still non-zero;
    /// refusing reclamation closes any UAF window before the frame can enter PCP.
    PageStillReferenced,
    /// Deallocation could not complete in the current context without blocking:
    /// either a non-blocking free could not acquire the buddy allocator lock
    /// without spinning, or a published frame still carries non-zero per-frame
    /// rmap/LRU metadata that requires a blocking two-phase reconciliation
    /// outside `GLOBAL_BUDDY`. Ownership remains with the caller until a
    /// blocking release succeeds.
    Busy,
    MetadataCorrupt,
    AllocatorPoisoned,
}

impl FreeError {
    /// Whether a rejected free proves allocator metadata corruption.  Caller
    /// misuse (wrong order, duplicate free, or an out-of-range frame) must be
    /// rejected and logged without poisoning unrelated live allocations; only
    /// an internally inconsistent ledger warrants quarantine.
    #[inline]
    fn is_metadata_corruption(self) -> bool {
        matches!(self, Self::MetadataCorrupt | Self::AllocatorPoisoned)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FreeBit {
    word_index: usize,
    mask: u64,
    order: usize,
    block_idx: usize,
}

/// Fixed-length atomic per-page state storage (Issue #109 §1.3).
///
/// Unlike `MetadataStore<T>`, `PageStateStore` intentionally does NOT implement
/// `DerefMut`: both `BuddyAllocator` and the lock-free PCP fast path access
/// elements strictly through shared `&[AtomicU8]` references, avoiding any
/// `&mut` aliasing UB under Stacked/Tree Borrows while keeping exact 1 B/page
/// storage size (`size_of::<AtomicU8>() == 1`). Wrapping heap backing in `Arc`
/// allows unlocked NUMA/compaction scans to hold a safe, zero-copy reference
/// without raw pointers even across allocator replacement.
#[derive(Clone)]
enum PageStateStore {
    Heap(alloc::sync::Arc<Vec<AtomicU8>>),
    Boot(&'static [AtomicU8]),
}

impl PageStateStore {
    fn try_heap(len: usize, fill: u8) -> Result<Self, BuddyInitError> {
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(len)
            .map_err(|_| BuddyInitError::MetadataAllocationFailed)?;
        for _ in 0..len {
            storage.push(AtomicU8::new(fill));
        }
        Ok(Self::Heap(
            alloc::sync::Arc::try_new(storage)
                .map_err(|_| BuddyInitError::MetadataAllocationFailed)?,
        ))
    }

    #[inline]
    fn load(&self, index: usize) -> u8 {
        self[index].load(Ordering::Acquire)
    }

    #[inline]
    fn store(&self, index: usize, value: u8) {
        self[index].store(value, Ordering::Release);
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        match self {
            Self::Heap(storage) => storage.capacity(),
            Self::Boot(storage) => storage.len(),
        }
    }

    #[cfg(test)]
    fn snapshot_bytes(&self) -> Vec<u8> {
        self.iter()
            .map(|slot| slot.load(Ordering::Acquire))
            .collect()
    }
}

impl core::ops::Deref for PageStateStore {
    type Target = [AtomicU8];

    fn deref(&self) -> &[AtomicU8] {
        match self {
            Self::Heap(storage) => storage,
            Self::Boot(storage) => storage,
        }
    }
}

#[cfg(test)]
impl PartialEq for PageStateStore {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .zip(other.iter())
                .all(|(a, b)| a.load(Ordering::Acquire) == b.load(Ordering::Acquire))
    }
}

#[cfg(test)]
impl core::fmt::Debug for PageStateStore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.iter().map(|slot| slot.load(Ordering::Acquire)))
            .finish()
    }
}

/// F8: fixed-length buddy metadata storage. A boot allocator uses
/// frames reserved out of its own managed window (`Boot`), so metadata that
/// scales with physical memory never occupies the kernel heap. Hosted tests and
/// the boot self-test own a fallibly allocated vector (`Heap`). Neither form
/// changes length after construction.
enum MetadataStore<T: 'static> {
    Heap(Vec<T>),
    Boot(&'static mut [T]),
}

impl<T> MetadataStore<T> {
    fn try_heap(len: usize, fill: T) -> Result<Self, BuddyInitError>
    where
        T: Clone,
    {
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(len)
            .map_err(|_| BuddyInitError::MetadataAllocationFailed)?;
        storage.resize(len, fill);
        Ok(Self::Heap(storage))
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        match self {
            Self::Heap(storage) => storage.capacity(),
            Self::Boot(storage) => storage.len(),
        }
    }
}

impl<T> core::ops::Deref for MetadataStore<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Heap(storage) => storage,
            Self::Boot(storage) => storage,
        }
    }
}

impl<T> core::ops::DerefMut for MetadataStore<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Heap(storage) => storage,
            Self::Boot(storage) => storage,
        }
    }
}

/// Test snapshots compare metadata by content regardless of where it lives.
#[cfg(test)]
impl<T: Clone> Clone for MetadataStore<T> {
    fn clone(&self) -> Self {
        Self::Heap(self.to_vec())
    }
}

#[cfg(test)]
impl<T: PartialEq> PartialEq for MetadataStore<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

#[cfg(test)]
impl<T: core::fmt::Debug> core::fmt::Debug for MetadataStore<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        (**self).fmt(f)
    }
}

/// Per-order bitmap geometry for `total_pages`: word offsets, valid block
/// counts and the total word count.
struct FreeMapLayout {
    word_base: [usize; ORDER_COUNT + 1],
    valid_blocks: [usize; ORDER_COUNT],
    total_words: usize,
}

impl FreeMapLayout {
    fn new(total_pages: usize) -> Result<Self, BuddyInitError> {
        let mut word_base = [0usize; ORDER_COUNT + 1];
        let mut valid_blocks = [0usize; ORDER_COUNT];
        let mut total_words = 0usize;

        for order in 0..ORDER_COUNT {
            let block_pages = 1usize << order;
            let blocks = total_pages / block_pages;
            let words = blocks / u64::BITS as usize
                + usize::from(!blocks.is_multiple_of(u64::BITS as usize));
            valid_blocks[order] = blocks;
            word_base[order] = total_words;
            total_words = total_words
                .checked_add(words)
                .ok_or(BuddyInitError::MetadataSizeOverflow)?;
        }
        word_base[ORDER_COUNT] = total_words;
        Ok(Self {
            word_base,
            valid_blocks,
            total_words,
        })
    }
}

/// Fixed-size, allocation-free-after-init representation of every free buddy
/// block.  Order `o`, block `b` represents the exact page range
/// `[b << o, (b + 1) << o)`.  All order bitmaps live in one word array whose
/// length never changes after construction.
struct FixedFreeMap {
    words: MetadataStore<u64>,
    word_base: [usize; ORDER_COUNT + 1],
    valid_blocks: [usize; ORDER_COUNT],
    block_count: [usize; ORDER_COUNT],
    search_cursor: [usize; ORDER_COUNT],
}

impl FixedFreeMap {
    /// Build over zeroed storage of exactly `layout.total_words` words.
    fn from_storage(
        layout: FreeMapLayout,
        words: MetadataStore<u64>,
    ) -> Result<Self, BuddyInitError> {
        if words.len() != layout.total_words || words.iter().any(|word| *word != 0) {
            return Err(BuddyInitError::MetadataCorrupt);
        }
        Ok(Self {
            words,
            word_base: layout.word_base,
            valid_blocks: layout.valid_blocks,
            block_count: [0; ORDER_COUNT],
            search_cursor: [0; ORDER_COUNT],
        })
    }

    #[inline]
    fn location(&self, order: usize, block_idx: usize) -> Option<FreeBit> {
        if order >= ORDER_COUNT {
            return None;
        }
        let block_pages = 1usize << order;
        if block_idx & (block_pages - 1) != 0 {
            return None;
        }
        let block_no = block_idx >> order;
        if block_no >= self.valid_blocks[order] {
            return None;
        }
        let word_offset = block_no / u64::BITS as usize;
        let word_index = self.word_base[order].checked_add(word_offset)?;
        if word_index >= self.word_base[order + 1] || word_index >= self.words.len() {
            return None;
        }
        Some(FreeBit {
            word_index,
            mask: 1u64 << (block_no % u64::BITS as usize),
            order,
            block_idx,
        })
    }

    #[inline]
    fn is_set(&self, bit: FreeBit) -> bool {
        self.words
            .get(bit.word_index)
            .is_some_and(|word| word & bit.mask != 0)
    }

    #[inline]
    fn first_set_in_word(
        &self,
        order: usize,
        word_offset: usize,
        search_mask: u64,
    ) -> Option<FreeBit> {
        let word_index = self.word_base.get(order)?.checked_add(word_offset)?;
        if word_index >= *self.word_base.get(order + 1)? {
            return None;
        }

        let block_word = *self.words.get(word_index)? & search_mask;
        if block_word == 0 {
            return None;
        }

        let bit_in_word = block_word.trailing_zeros() as usize;
        let block_no = word_offset
            .checked_mul(u64::BITS as usize)?
            .checked_add(bit_in_word)?;
        if block_no >= *self.valid_blocks.get(order)? {
            return None;
        }
        let block_idx = block_no.checked_shl(order as u32)?;
        Some(FreeBit {
            word_index,
            mask: 1u64 << bit_in_word,
            order,
            block_idx,
        })
    }

    /// Find a free block by scanning bitmap words from the per-order cursor.
    ///
    /// This deliberately never walks individual zero bits: the allocator lock
    /// is global, and a sparse order-0 map can contain hundreds of thousands of
    /// blocks.  Each bitmap word is examined at most once (apart from splitting
    /// the cursor word into suffix/prefix masks), and `trailing_zeros` locates
    /// the first candidate in constant time.  Bits beyond `valid_blocks` are
    /// masked out so malformed tail storage can never yield an out-of-range
    /// block.
    fn find_first(&self, order: usize) -> Option<FreeBit> {
        let blocks = *self.valid_blocks.get(order)?;
        if blocks == 0 || self.block_count.get(order).copied()? == 0 {
            return None;
        }

        let word_start = *self.word_base.get(order)?;
        let word_end = *self.word_base.get(order + 1)?;
        let word_count = word_end.checked_sub(word_start)?;
        if word_count == 0 {
            return None;
        }

        let start_block = self.search_cursor[order].min(blocks - 1);
        let start_word = start_block / u64::BITS as usize;
        let start_bit = start_block % u64::BITS as usize;

        let valid_mask = |word_offset: usize| {
            let first_block = word_offset.saturating_mul(u64::BITS as usize);
            let remaining = blocks.saturating_sub(first_block);
            match remaining {
                0 => 0,
                n if n >= u64::BITS as usize => u64::MAX,
                n => (1u64 << n) - 1,
            }
        };

        // Cursor word, from the cursor bit to the end.
        let suffix_mask = u64::MAX << start_bit;
        if let Some(bit) =
            self.first_set_in_word(order, start_word, suffix_mask & valid_mask(start_word))
        {
            return Some(bit);
        }

        // Remaining whole words through the end of this order's bitmap.
        for word_offset in start_word + 1..word_count {
            if let Some(bit) = self.first_set_in_word(order, word_offset, valid_mask(word_offset)) {
                return Some(bit);
            }
        }

        // Wrap to whole words before the cursor word.
        for word_offset in 0..start_word {
            if let Some(bit) = self.first_set_in_word(order, word_offset, valid_mask(word_offset)) {
                return Some(bit);
            }
        }

        // Finally inspect the prefix of the cursor word.  Avoid a shift by 64.
        if start_bit != 0 {
            let prefix_mask = (1u64 << start_bit) - 1;
            if let Some(bit) =
                self.first_set_in_word(order, start_word, prefix_mask & valid_mask(start_word))
            {
                return Some(bit);
            }
        }
        None
    }

    /// Find the first free block of `order` whose page index range
    /// `[block_idx, block_idx + (1 << order))` does NOT overlap
    /// `[exclude_start, exclude_end)`.
    fn find_first_excluding(
        &self,
        order: usize,
        exclude_start: usize,
        exclude_end: usize,
    ) -> Option<FreeBit> {
        if exclude_start >= exclude_end {
            return self.find_first(order);
        }
        let blocks = *self.valid_blocks.get(order)?;
        if blocks == 0 || self.block_count.get(order).copied()? == 0 {
            return None;
        }
        let word_start = *self.word_base.get(order)?;
        let word_end = *self.word_base.get(order + 1)?;
        let word_count = word_end.checked_sub(word_start)?;
        if word_count == 0 {
            return None;
        }
        let span = 1usize << order;
        for word_offset in 0..word_count {
            let word_index = word_start + word_offset;
            let first_block = word_offset.saturating_mul(u64::BITS as usize);
            let remaining = blocks.saturating_sub(first_block);
            let valid_mask = match remaining {
                0 => 0,
                n if n >= u64::BITS as usize => u64::MAX,
                n => (1u64 << n) - 1,
            };
            let mut word = *self.words.get(word_index)? & valid_mask;
            while word != 0 {
                let bit_in_word = word.trailing_zeros() as usize;
                let block_no = first_block + bit_in_word;
                if let Some(block_idx) = block_no.checked_shl(order as u32) {
                    let block_end = block_idx.saturating_add(span);
                    if block_end <= exclude_start || block_idx >= exclude_end {
                        return Some(FreeBit {
                            word_index,
                            mask: 1u64 << bit_in_word,
                            order,
                            block_idx,
                        });
                    }
                }
                word &= word - 1;
            }
        }
        None
    }

    /// Find the first free block of `order` whose page index range
    /// `[block_idx, block_idx + (1 << order))` overlaps `[range_start, range_end)`.
    fn find_first_overlapping(
        &self,
        order: usize,
        range_start: usize,
        range_end: usize,
    ) -> Option<FreeBit> {
        if range_start >= range_end {
            return None;
        }
        let blocks = *self.valid_blocks.get(order)?;
        if blocks == 0 || self.block_count.get(order).copied()? == 0 {
            return None;
        }
        let min_block = range_start >> order;
        let max_block = ((range_end - 1) >> order).min(blocks - 1);
        if min_block > max_block {
            return None;
        }
        let word_start = *self.word_base.get(order)?;
        let word_end = *self.word_base.get(order + 1)?;
        let word_count = word_end.checked_sub(word_start)?;
        if word_count == 0 {
            return None;
        }
        let first_word_off = min_block / (u64::BITS as usize);
        let last_word_off = (max_block / (u64::BITS as usize)).min(word_count - 1);
        for word_offset in first_word_off..=last_word_off {
            let word_index = word_start + word_offset;
            let first_block = word_offset.saturating_mul(u64::BITS as usize);
            let remaining = blocks.saturating_sub(first_block);
            let mut mask = match remaining {
                0 => 0,
                n if n >= u64::BITS as usize => u64::MAX,
                n => (1u64 << n) - 1,
            };
            if word_offset == first_word_off {
                let lo_bit = min_block - first_block;
                if lo_bit >= u64::BITS as usize {
                    continue;
                }
                mask &= u64::MAX << lo_bit;
            }
            if word_offset == last_word_off {
                let hi_bit = max_block - first_block;
                if hi_bit < (u64::BITS as usize) - 1 {
                    mask &= (1u64 << (hi_bit + 1)) - 1;
                }
            }
            let word = *self.words.get(word_index)? & mask;
            if word != 0 {
                let bit_in_word = word.trailing_zeros() as usize;
                let block_no = first_block + bit_in_word;
                let block_idx = block_no.checked_shl(order as u32)?;
                return Some(FreeBit {
                    word_index,
                    mask: 1u64 << bit_in_word,
                    order,
                    block_idx,
                });
            }
        }
        None
    }

    #[inline]
    fn count_for_order(&self, order: usize) -> Option<usize> {
        self.block_count.get(order).copied()
    }

    /// Commit-only primitive. Every location and bit transition is preflighted
    /// before callers enter their mutation phase, so this performs no allocation
    /// and cannot change vector length/capacity.
    fn commit_set(&mut self, bit: FreeBit, value: bool) {
        let word = &mut self.words[bit.word_index];
        if value {
            *word |= bit.mask;
            self.block_count[bit.order] += 1;
            let block_no = bit.block_idx >> bit.order;
            if self.block_count[bit.order] == 1 || block_no < self.search_cursor[bit.order] {
                self.search_cursor[bit.order] = block_no;
            }
        } else {
            *word &= !bit.mask;
            self.block_count[bit.order] -= 1;
            let blocks = self.valid_blocks[bit.order];
            if blocks != 0 {
                self.search_cursor[bit.order] = ((bit.block_idx >> bit.order) + 1) % blocks;
            }
        }
    }

    fn count_actual(&self, order: usize) -> Option<usize> {
        if order >= ORDER_COUNT {
            return None;
        }
        Some(
            self.words[self.word_base[order]..self.word_base[order + 1]]
                .iter()
                .map(|word| word.count_ones() as usize)
                .sum(),
        )
    }
}

pub struct BuddyAllocator {
    /// Fixed post-init free-block index. Runtime alloc/free only toggles bits.
    free_map: FixedFreeMap,

    /// Exact per-page ownership state: free, reserved, PCP-cached, allocation
    /// start(order), or allocation tail(order). Shared atomic storage allows
    /// lock-free order-0 PCP CAS transitions alongside buddy metadata checks.
    page_state: PageStateStore,

    /// 内存起始物理地址
    base_addr: PhysAddr,

    /// 总页数
    total_pages: usize,

    /// 空闲页数
    free_pages: usize,

    /// Pages permanently reserved out of the allocator.
    ///
    /// Reserved pages are marked allocated in `bitmap` with `alloc_order == 0`,
    /// so they are never placed in a free list, never handed out by
    /// `alloc_pages`, and never accepted by `free_pages`. They model physical
    /// frames owned by another subsystem (the kernel heap, the kernel image,
    /// the framebuffer, firmware/boot-services ranges) that must never enter
    /// the buddy free pool. `free_pages == total_pages - reserved_pages` at init.
    reserved_pages: usize,

    /// Sticky fail-closed state set only for internal metadata contradictions.
    /// Invalid caller frees do not poison an otherwise sound allocator.
    poisoned: bool,

    /// Primary ACPI SRAT NUMA proximity domain owning `base_addr` (0 on single-node).
    numa_node: u16,

    /// Clear sticky per-frame rmap overflow flags during validated non-PCP
    /// frees. Enabled only for kernel zones published into `GLOBAL_BUDDY` so
    /// standalone unit-test allocators never mutate global rmap metadata.
    clear_rmap_on_free: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FreePhase {
    Direct,
    FromPcp,
    FinishReconciled,
}

impl BuddyAllocator {
    /// 创建新的Buddy分配器
    ///
    /// # 参数
    /// * `base_addr` - 管理的内存区域起始地址
    /// * `size` - 管理的内存区域大小（字节）
    pub fn new(base_addr: PhysAddr, size: usize) -> Result<Self, BuddyInitError> {
        // An allocator with no reservations manages the whole region.
        Self::new_with_reservations(base_addr, size, &[])
    }

    /// Create a Buddy allocator with permanent physical reservations.
    ///
    /// Each `reserved` entry is `(absolute_phys_start, len_bytes)`. Reserved
    /// ranges are clamped to the managed window `[base_addr, base_addr + size)`
    /// and rounded **outward** to whole pages, so any 4 KiB frame even partially
    /// overlapping a reservation is withheld from the allocator. This replaces
    /// the R166 "carve the larger half" heuristic: the buddy keeps the entire
    /// region minus precise per-page holes, reclaiming the memory the carve
    /// discarded while still guaranteeing the two physical-memory owners (heap
    /// and buddy) never share a frame.
    pub fn new_with_reservations(
        base_addr: PhysAddr,
        size: usize,
        reserved: &[(u64, u64)],
    ) -> Result<Self, BuddyInitError> {
        let total_pages = Self::validated_page_count(base_addr, size)?;
        let layout = FreeMapLayout::new(total_pages)?;
        let page_state = PageStateStore::try_heap(total_pages, PAGE_FREE)?;
        let words = MetadataStore::try_heap(layout.total_words, 0u64)?;
        Self::from_metadata(base_addr, total_pages, reserved, layout, page_state, words)
    }

    /// F8: bytes of boot storage `new_with_reservations_in` needs for a
    /// managed window of `size` bytes: one state byte per page, padded to a
    /// word boundary, followed by the order bitmaps.
    pub fn metadata_bytes(size: usize) -> Result<usize, BuddyInitError> {
        let total_pages = size / PAGE_SIZE;
        let layout = FreeMapLayout::new(total_pages)?;
        Self::state_bytes(total_pages)?
            .checked_add(Self::word_bytes(&layout)?)
            .ok_or(BuddyInitError::MetadataSizeOverflow)
    }

    /// F8: build the allocator over caller-provided `'static` storage of
    /// at least `metadata_bytes(size)` bytes, starting 8-byte aligned. Boot
    /// passes frames it has reserved out of the managed window, so the
    /// per-page state and order bitmaps never come from the kernel heap. The
    /// storage contents are overwritten.
    pub fn new_with_reservations_in(
        base_addr: PhysAddr,
        size: usize,
        reserved: &[(u64, u64)],
        storage: &'static mut [u8],
    ) -> Result<Self, BuddyInitError> {
        let total_pages = Self::validated_page_count(base_addr, size)?;
        let layout = FreeMapLayout::new(total_pages)?;
        let state_bytes = Self::state_bytes(total_pages)?;
        let word_bytes = Self::word_bytes(&layout)?;
        let required = state_bytes
            .checked_add(word_bytes)
            .ok_or(BuddyInitError::MetadataSizeOverflow)?;
        if storage.len() < required {
            return Err(BuddyInitError::MetadataAllocationFailed);
        }

        let (state_region, word_region) = storage.split_at_mut(state_bytes);
        let page_state_bytes = state_region.split_at_mut(total_pages).0;
        page_state_bytes.fill(PAGE_FREE);
        let page_state_ptr = page_state_bytes.as_ptr().cast::<AtomicU8>();
        // SAFETY: `page_state_bytes` is exclusively owned `'static` storage of
        // `total_pages` initialized `PAGE_FREE` bytes; `AtomicU8` has identical
        // size (1) and alignment (1) to `u8`. Converting immediately to a shared
        // `&'static [AtomicU8]` drops the `&mut [u8]` borrow so all subsequent
        // accesses are exclusively shared atomic operations.
        let page_state: &'static [AtomicU8] =
            unsafe { core::slice::from_raw_parts(page_state_ptr, total_pages) };
        let word_region = word_region.split_at_mut(word_bytes).0;
        word_region.fill(0);
        let word_ptr = word_region.as_mut_ptr();
        if (word_ptr as usize) % core::mem::align_of::<u64>() != 0 {
            return Err(BuddyInitError::RegionMisaligned);
        }
        // SAFETY: `word_region` is an exclusively owned `'static` byte range of
        // exactly `total_words * 8` bytes, 8-byte aligned (checked above) and
        // zero-filled; every bit pattern is a valid `u64`. The byte slice is
        // not used again, so this is the only reference to the range.
        let words: &'static mut [u64] =
            unsafe { core::slice::from_raw_parts_mut(word_ptr.cast::<u64>(), layout.total_words) };

        Self::from_metadata(
            base_addr,
            total_pages,
            reserved,
            layout,
            PageStateStore::Boot(page_state),
            MetadataStore::Boot(words),
        )
    }

    fn validated_page_count(base_addr: PhysAddr, size: usize) -> Result<usize, BuddyInitError> {
        if size == 0 {
            return Err(BuddyInitError::EmptyRegion);
        }
        if !size.is_multiple_of(PAGE_SIZE) || !base_addr.as_u64().is_multiple_of(PAGE_SIZE as u64) {
            return Err(BuddyInitError::RegionMisaligned);
        }
        let size_u64 = u64::try_from(size).map_err(|_| BuddyInitError::AddressOverflow)?;
        let region_end = base_addr
            .as_u64()
            .checked_add(size_u64)
            .ok_or(BuddyInitError::AddressOverflow)?;
        if region_end == 0 || PhysAddr::try_new(region_end - 1).is_err() {
            return Err(BuddyInitError::AddressOverflow);
        }
        Ok(size / PAGE_SIZE)
    }

    /// Page-state bytes rounded up so the bitmap words that follow stay
    /// 8-byte aligned.
    fn state_bytes(total_pages: usize) -> Result<usize, BuddyInitError> {
        total_pages
            .checked_next_multiple_of(core::mem::size_of::<u64>())
            .ok_or(BuddyInitError::MetadataSizeOverflow)
    }

    fn word_bytes(layout: &FreeMapLayout) -> Result<usize, BuddyInitError> {
        layout
            .total_words
            .checked_mul(core::mem::size_of::<u64>())
            .ok_or(BuddyInitError::MetadataSizeOverflow)
    }

    fn from_metadata(
        base_addr: PhysAddr,
        total_pages: usize,
        reserved: &[(u64, u64)],
        layout: FreeMapLayout,
        page_state: PageStateStore,
        words: MetadataStore<u64>,
    ) -> Result<Self, BuddyInitError> {
        if page_state.len() != total_pages
            || page_state
                .iter()
                .any(|state| state.load(Ordering::Acquire) != PAGE_FREE)
        {
            return Err(BuddyInitError::MetadataCorrupt);
        }

        let mut allocator = BuddyAllocator {
            free_map: FixedFreeMap::from_storage(layout, words)?,
            page_state,
            base_addr,
            total_pages,
            // Set to the true free count after reservations are marked below.
            free_pages: 0,
            reserved_pages: 0,
            poisoned: false,
            numa_node: 0,
            clear_rmap_on_free: false,
        };

        // Mark reserved pages BEFORE building the free lists so the free-list
        // construction skips them entirely.
        allocator.mark_reserved_ranges(reserved);
        allocator.free_pages = total_pages.saturating_sub(allocator.reserved_pages);
        debug_assert!(
            allocator.reserved_pages <= total_pages,
            "reserved pages exceed total pages"
        );

        // 初始化：仅用未保留的连续区段构建空闲链表
        allocator.init_memory_region()?;
        allocator.validate_metadata().map_err(|_| {
            allocator.poisoned = true;
            BuddyInitError::MetadataCorrupt
        })?;
        Ok(allocator)
    }

    /// Permanently withhold reserved physical ranges from the allocator.
    ///
    /// Marks each reserved page allocated in `bitmap` while leaving its
    /// `alloc_order` at 0. The combination means a reserved page is (a) never
    /// added to a free list by `init_memory_region`, (b) never the buddy of a
    /// mergeable block (`is_buddy_free` rejects any page with `bitmap == true`),
    /// and (c) rejected by `free_pages` (which requires `alloc_order != 0`). The
    /// page is therefore unreachable by allocation for the allocator's lifetime.
    fn mark_reserved_ranges(&mut self, reserved: &[(u64, u64)]) {
        let region_start = self.base_addr.as_u64();
        // Multiply in u64 space so the byte count cannot wrap in usize for a
        // pathological total_pages (R167 review hardening). total_pages is bounded
        // by the selected region size in practice, but this keeps the public
        // constructor robust for any caller.
        let region_bytes = self.total_pages as u64 * PAGE_SIZE as u64;
        let region_end = region_start.saturating_add(region_bytes);
        let page = PAGE_SIZE as u64;

        for &(phys_start, len_bytes) in reserved {
            if len_bytes == 0 {
                continue;
            }
            let phys_end = phys_start.saturating_add(len_bytes);

            // Skip ranges that do not intersect the managed window.
            if phys_end <= region_start || phys_start >= region_end {
                continue;
            }

            // Intersect with the window and convert to in-window byte OFFSETS.
            // Both offsets lie in [0, region_bytes], so the page math below is
            // overflow-free and avoids the absolute-address `align_up` saturation
            // edge near u64::MAX (R167 Codex review). The intersection is
            // non-empty, so rel_start < rel_end.
            let rel_start = phys_start.max(region_start) - region_start;
            let rel_end = phys_end.min(region_end) - region_start;

            // Round OUTWARD to whole pages: floor(start), ceil(end), so any frame
            // even partially covered by the reservation is fully withheld. The
            // ceil is written as div + remainder-bump (not `rel_end + page - 1`)
            // so it cannot wrap even if rel_end were near u64::MAX (R167 review).
            let start_idx = (rel_start / page) as usize;
            let end_idx = ((rel_end / page) as usize + usize::from(!rel_end.is_multiple_of(page)))
                .min(self.total_pages);

            for page_idx in start_idx..end_idx {
                // De-duplicate overlapping reservations. Bounds are guaranteed by
                // construction: start_idx < total_pages and end_idx <= total_pages.
                if self.page_state.load(page_idx) == PAGE_FREE {
                    self.page_state.store(page_idx, PAGE_RESERVED);
                    self.reserved_pages += 1;
                }
            }
        }
    }

    /// Return a previously `PAGE_RESERVED` boot-only span (such as the
    /// extracted initramfs archive) back to the buddy free lists, coalescing
    /// buddies automatically (`#433 bootloader-7`).
    ///
    /// Non-reserved pages and pages outside this zone are ignored so the call
    /// is safe and idempotent.
    pub(crate) fn reclaim_reserved_range(&mut self, phys_base: u64, page_count: usize) -> usize {
        if self.poisoned || page_count == 0 || !phys_base.is_multiple_of(PAGE_SIZE as u64) {
            return 0;
        }
        let Some(span_bytes) = (page_count as u64).checked_mul(PAGE_SIZE as u64) else {
            return 0;
        };
        let Some(phys_end) = phys_base.checked_add(span_bytes) else {
            return 0;
        };
        let region_start = self.base_addr.as_u64();
        let region_bytes = (self.total_pages as u64).saturating_mul(PAGE_SIZE as u64);
        let Some(region_end) = region_start.checked_add(region_bytes) else {
            return 0;
        };
        if phys_end <= region_start || phys_base >= region_end {
            return 0;
        }
        let Some(order0_state) = allocation_start_state(0) else {
            return 0;
        };
        let overlap_start = phys_base.max(region_start);
        let overlap_end = phys_end.min(region_end);
        let start_idx = ((overlap_start - region_start) / PAGE_SIZE as u64) as usize;
        let end_idx = ((overlap_end - region_start) / PAGE_SIZE as u64) as usize;
        let mut reclaimed = 0usize;
        for page_idx in start_idx..end_idx.min(self.total_pages) {
            if self.page_state.load(page_idx) != PAGE_RESERVED {
                continue;
            }
            let page_phys = region_start + (page_idx as u64) * PAGE_SIZE as u64;
            // Release the reservation count BEFORE calling `try_free_pages_internal`
            // because the internal free invariant asserts
            // `new_free_pages <= total_pages - reserved_pages`.
            self.reserved_pages = self.reserved_pages.saturating_sub(1);
            self.page_state.store(page_idx, order0_state);
            match self.try_free_pages_internal(
                PhysFrame::containing_address(PhysAddr::new(page_phys)),
                0,
                FreePhase::Direct,
            ) {
                Ok(()) => {
                    reclaimed += 1;
                }
                Err(_) => {
                    self.reserved_pages = self.reserved_pages.saturating_add(1);
                    self.page_state.store(page_idx, PAGE_RESERVED);
                    break;
                }
            }
        }
        reclaimed
    }

    /// 初始化内存区域
    ///
    /// Builds the free lists from the maximal runs of **non-reserved**
    /// pages. Each run is decomposed into buddy-aligned power-of-two blocks, so
    /// no free block ever spans a reserved page. With no reservations this
    /// reproduces the original greedy decomposition exactly.
    fn init_memory_region(&mut self) -> Result<(), BuddyInitError> {
        let mut run_start: Option<usize> = None;

        for page_idx in 0..self.total_pages {
            if self.page_state.load(page_idx) == PAGE_RESERVED {
                // Reserved/allocated page: close any open free run before it.
                if let Some(start) = run_start.take() {
                    self.add_free_run(start, page_idx)?;
                }
            } else if run_start.is_none() {
                run_start = Some(page_idx);
            }
        }

        if let Some(start) = run_start {
            self.add_free_run(start, self.total_pages)?;
        }
        Ok(())
    }

    /// Decompose a non-reserved page run `[start_idx, end_idx)` into
    /// buddy-aligned power-of-two blocks and push them onto the free lists.
    fn add_free_run(&mut self, mut start_idx: usize, end_idx: usize) -> Result<(), BuddyInitError> {
        while start_idx < end_idx {
            let remaining = end_idx - start_idx;
            let order = largest_aligned_order(start_idx, remaining);
            let bit = self
                .free_map
                .location(order, start_idx)
                .ok_or(BuddyInitError::MetadataCorrupt)?;
            if self.free_map.is_set(bit) || self.free_map.block_count[order] == usize::MAX {
                return Err(BuddyInitError::MetadataCorrupt);
            }
            self.free_map.commit_set(bit, true);
            start_idx += 1 << order;
        }
        Ok(())
    }

    /// 分配指定阶数的内存块
    ///
    /// # 参数
    /// * `order` - 需要分配的块的阶数（2^order * PAGE_SIZE）
    ///
    /// # 返回
    /// 成功返回分配的物理帧，失败返回None
    pub fn alloc_pages(&mut self, order: usize) -> Option<PhysFrame> {
        self.try_alloc_pages(order).ok()
    }

    /// Transactional physical allocation. Every bitmap/state/counter change is
    /// preflighted before the first mutation; the commit phase only toggles
    /// fixed-size metadata and therefore cannot allocate or partially fail.
    pub fn try_alloc_pages(&mut self, order: usize) -> Result<PhysFrame, AllocError> {
        self.try_alloc_pages_internal(order).map(|(frame, _)| frame)
    }

    fn try_alloc_pages_internal(&mut self, order: usize) -> Result<(PhysFrame, bool), AllocError> {
        if self.poisoned {
            return Err(AllocError::AllocatorPoisoned);
        }
        if order >= ORDER_COUNT {
            return Err(AllocError::InvalidOrder);
        }

        let mut source = None;
        for current_order in order..ORDER_COUNT {
            let recorded = self.free_map.count_for_order(current_order).unwrap_or(0);
            if recorded == 0 {
                continue;
            }
            let found = self.free_map.find_first(current_order);
            match found {
                None => {
                    self.poisoned = true;
                    return Err(AllocError::MetadataCorrupt);
                }
                Some(bit) => {
                    source = Some(bit);
                    break;
                }
            }
        }
        let source = source.ok_or(AllocError::Exhausted)?;
        self.commit_alloc_from_source(order, source)
    }

    fn commit_alloc_from_source(
        &mut self,
        order: usize,
        source: FreeBit,
    ) -> Result<(PhysFrame, bool), AllocError> {
        let source_pages = 1usize << source.order;
        if !self.range_is_free(source.block_idx, source_pages) {
            self.poisoned = true;
            return Err(AllocError::MetadataCorrupt);
        }

        #[cfg(any(debug_assertions, test, feature = "host_harness"))]
        {
            let mut allowed = [None; ORDER_COUNT];
            allowed[0] = Some(source);
            if self.has_unexpected_free_overlap(source.block_idx, source_pages, &allowed) {
                self.poisoned = true;
                return Err(AllocError::MetadataCorrupt);
            }
        }

        let target_pages = 1usize << order;
        let new_free_pages = self.free_pages.checked_sub(target_pages).ok_or_else(|| {
            self.poisoned = true;
            AllocError::MetadataCorrupt
        })?;
        let byte_offset = source
            .block_idx
            .checked_mul(PAGE_SIZE)
            .and_then(|offset| u64::try_from(offset).ok())
            .ok_or(AllocError::AddressOverflow)?;
        let phys_u64 = self
            .base_addr
            .as_u64()
            .checked_add(byte_offset)
            .ok_or(AllocError::AddressOverflow)?;
        let phys = PhysAddr::try_new(phys_u64).map_err(|_| AllocError::AddressOverflow)?;
        let frame = PhysFrame::from_start_address(phys).map_err(|_| AllocError::AddressOverflow)?;

        let mut split_bits = [None; ORDER_COUNT];
        let mut split_count = 0usize;
        let mut current_order = source.order;
        while current_order > order {
            current_order -= 1;
            let buddy_idx = source
                .block_idx
                .checked_add(1usize << current_order)
                .ok_or(AllocError::MetadataCorrupt)?;
            let bit = self
                .free_map
                .location(current_order, buddy_idx)
                .ok_or(AllocError::MetadataCorrupt)?;
            if self.free_map.is_set(bit) || self.free_map.block_count[current_order] == usize::MAX {
                self.poisoned = true;
                return Err(AllocError::MetadataCorrupt);
            }
            split_bits[split_count] = Some(bit);
            split_count += 1;
        }
        if self.free_map.block_count[source.order] == 0 {
            self.poisoned = true;
            return Err(AllocError::MetadataCorrupt);
        }

        // Commit: all vector indices, bit transitions, state ranges, and
        // counter arithmetic above are now proven.
        self.free_map.commit_set(source, false);
        for bit in split_bits.iter().take(split_count).flatten().copied() {
            self.free_map.commit_set(bit, true);
        }
        let start_state = allocation_start_state(order).ok_or(AllocError::InvalidOrder)?;
        let tail_state = allocation_tail_state(order).ok_or(AllocError::InvalidOrder)?;
        let was_zeroed = order == 0 && self.page_state.load(source.block_idx) == PAGE_FREE_ZEROED;
        self.page_state.store(source.block_idx, start_state);
        for index in source.block_idx + 1..source.block_idx + target_pages {
            self.page_state.store(index, tail_state);
        }
        self.free_pages = new_free_pages;
        Ok((frame, was_zeroed))
    }

    /// Allocate a single order-0 frame strictly outside `[exclude_phys_start, exclude_phys_end)`,
    /// splitting only free blocks of order `< max_split_order` so compaction never
    /// fragments an existing free high-order block to build another one.
    pub fn try_alloc_order0_excluding_range(
        &mut self,
        exclude_phys_start: u64,
        exclude_phys_end: u64,
        max_split_order: usize,
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.poisoned {
            return Err(AllocError::AllocatorPoisoned);
        }
        let cap_order = max_split_order.min(ORDER_COUNT);
        if cap_order == 0 {
            return Err(AllocError::Exhausted);
        }
        let zone_start = self.base_addr.as_u64();
        let zone_bytes = (self.total_pages as u64).saturating_mul(PAGE_SIZE as u64);
        let zone_end = zone_start.saturating_add(zone_bytes);
        let (exclude_start, exclude_end) =
            if exclude_phys_end <= zone_start || exclude_phys_start >= zone_end {
                (0usize, 0usize)
            } else {
                let ov_start = exclude_phys_start.max(zone_start);
                let ov_end = exclude_phys_end.min(zone_end);
                let s = ((ov_start - zone_start) / PAGE_SIZE as u64) as usize;
                let e = ((ov_end - zone_start).div_ceil(PAGE_SIZE as u64)) as usize;
                (s, e.min(self.total_pages))
            };

        let mut source = None;
        for current_order in 0..cap_order {
            if self.free_map.count_for_order(current_order).unwrap_or(0) == 0 {
                continue;
            }
            if let Some(bit) =
                self.free_map
                    .find_first_excluding(current_order, exclude_start, exclude_end)
            {
                source = Some(bit);
                break;
            }
        }
        let source = source.ok_or(AllocError::Exhausted)?;
        self.commit_alloc_from_source(0, source)
    }

    /// Split free block `source` down to the exact order-0 page `target_idx`
    /// (`source.block_idx <= target_idx < source.block_idx + (1 << source.order)`),
    /// pushing every sibling half back into `free_map` and marking `target_idx` allocated.
    fn commit_alloc_order0_at_target(
        &mut self,
        source: FreeBit,
        target_idx: usize,
    ) -> Result<(PhysFrame, bool), AllocError> {
        let source_pages = 1usize << source.order;
        let source_end = source
            .block_idx
            .checked_add(source_pages)
            .ok_or(AllocError::MetadataCorrupt)?;
        if target_idx < source.block_idx || target_idx >= source_end {
            return Err(AllocError::MetadataCorrupt);
        }
        if !self.range_is_free(source.block_idx, source_pages) {
            self.poisoned = true;
            return Err(AllocError::MetadataCorrupt);
        }
        #[cfg(any(debug_assertions, test, feature = "host_harness"))]
        {
            let mut allowed = [None; ORDER_COUNT];
            allowed[0] = Some(source);
            if self.has_unexpected_free_overlap(source.block_idx, source_pages, &allowed) {
                self.poisoned = true;
                return Err(AllocError::MetadataCorrupt);
            }
        }
        let new_free_pages = self.free_pages.checked_sub(1).ok_or_else(|| {
            self.poisoned = true;
            AllocError::MetadataCorrupt
        })?;
        let byte_offset = target_idx
            .checked_mul(PAGE_SIZE)
            .and_then(|offset| u64::try_from(offset).ok())
            .ok_or(AllocError::AddressOverflow)?;
        let phys_u64 = self
            .base_addr
            .as_u64()
            .checked_add(byte_offset)
            .ok_or(AllocError::AddressOverflow)?;
        let phys = PhysAddr::try_new(phys_u64).map_err(|_| AllocError::AddressOverflow)?;
        let frame = PhysFrame::from_start_address(phys).map_err(|_| AllocError::AddressOverflow)?;

        let mut split_bits = [None; ORDER_COUNT];
        let mut split_count = 0usize;
        let mut current_order = source.order;
        let mut cur_start = source.block_idx;
        while current_order > 0 {
            current_order -= 1;
            let half = 1usize << current_order;
            let mid = cur_start
                .checked_add(half)
                .ok_or(AllocError::MetadataCorrupt)?;
            let buddy_idx = if target_idx < mid {
                // Keep left half `[cur_start, mid)`, return right half `mid`.
                mid
            } else {
                // Keep right half `[mid, cur_start + 2*half)`, return left half `cur_start`.
                let left = cur_start;
                cur_start = mid;
                left
            };
            let bit = self
                .free_map
                .location(current_order, buddy_idx)
                .ok_or(AllocError::MetadataCorrupt)?;
            if self.free_map.is_set(bit) || self.free_map.block_count[current_order] == usize::MAX {
                self.poisoned = true;
                return Err(AllocError::MetadataCorrupt);
            }
            split_bits[split_count] = Some(bit);
            split_count += 1;
        }
        debug_assert_eq!(cur_start, target_idx);
        if self.free_map.block_count[source.order] == 0 {
            self.poisoned = true;
            return Err(AllocError::MetadataCorrupt);
        }

        self.free_map.commit_set(source, false);
        for bit in split_bits.iter().take(split_count).flatten().copied() {
            self.free_map.commit_set(bit, true);
        }
        let was_zeroed = self.page_state.load(target_idx) == PAGE_FREE_ZEROED;
        self.page_state.store(target_idx, PAGE_ALLOC_ORDER0);
        self.free_pages = new_free_pages;
        Ok((frame, was_zeroed))
    }

    /// Allocate a block of `order` pages strictly below `max_phys_exclusive`
    /// (`phys + (1 << order) * PAGE_SIZE <= max_phys_exclusive`), scanning from
    /// page index 0 rather than `search_cursor[order]` so advancing ordinary
    /// allocations never cause spurious exhaustion.
    pub fn try_alloc_pages_below(
        &mut self,
        order: usize,
        max_phys_exclusive: u64,
    ) -> Result<PhysFrame, AllocError> {
        if self.poisoned {
            return Err(AllocError::AllocatorPoisoned);
        }
        if order >= ORDER_COUNT {
            return Err(AllocError::InvalidOrder);
        }
        let zone_start = self.base_addr.as_u64();
        let target_pages = 1usize << order;
        let block_bytes = (target_pages as u64).saturating_mul(PAGE_SIZE as u64);
        if max_phys_exclusive <= zone_start || max_phys_exclusive - zone_start < block_bytes {
            return Err(AllocError::Exhausted);
        }
        let max_end_pages =
            (((max_phys_exclusive - zone_start) / PAGE_SIZE as u64) as usize).min(self.total_pages);
        if max_end_pages < target_pages {
            return Err(AllocError::Exhausted);
        }
        // `commit_alloc_from_source` always allocates the lowest `target_pages`
        // prefix `[source.block_idx, source.block_idx + target_pages)` and splits
        // off upper buddies, so any free block with `block_idx < max_start_exclusive`
        // yields a block strictly below `max_phys_exclusive`.
        let max_start_exclusive = max_end_pages - target_pages + 1;
        let mut source = None;
        for current_order in order..ORDER_COUNT {
            if self.free_map.count_for_order(current_order).unwrap_or(0) == 0 {
                continue;
            }
            if let Some(bit) =
                self.free_map
                    .find_first_overlapping(current_order, 0, max_start_exclusive)
            {
                if bit
                    .block_idx
                    .checked_add(target_pages)
                    .is_some_and(|end| end <= max_end_pages)
                {
                    source = Some(bit);
                    break;
                }
            }
        }
        let source = source.ok_or(AllocError::Exhausted)?;
        let (frame, _) = self.commit_alloc_from_source(order, source)?;
        Ok(frame)
    }

    /// Allocate a single order-0 frame strictly contained inside physical range
    /// `[phys_start, phys_end)`, splitting only free blocks of order `< max_split_order`
    /// toward the target sub-range.
    pub fn try_alloc_order0_in_phys_range_max_order(
        &mut self,
        phys_start: u64,
        phys_end: u64,
        max_split_order: usize,
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.poisoned {
            return Err(AllocError::AllocatorPoisoned);
        }
        let cap_order = max_split_order.min(ORDER_COUNT);
        if cap_order == 0 || phys_start >= phys_end {
            return Err(AllocError::Exhausted);
        }
        let zone_start = self.base_addr.as_u64();
        let zone_bytes = (self.total_pages as u64).saturating_mul(PAGE_SIZE as u64);
        let zone_end = zone_start.saturating_add(zone_bytes);
        if phys_end <= zone_start || phys_start >= zone_end {
            return Err(AllocError::Exhausted);
        }
        let ov_start = phys_start.max(zone_start);
        let ov_end = phys_end.min(zone_end);
        let range_start = ((ov_start - zone_start).div_ceil(PAGE_SIZE as u64)) as usize;
        let range_end = (((ov_end - zone_start) / PAGE_SIZE as u64) as usize).min(self.total_pages);
        if range_start >= range_end {
            return Err(AllocError::Exhausted);
        }
        let mut source = None;
        for current_order in 0..cap_order {
            if self.free_map.count_for_order(current_order).unwrap_or(0) == 0 {
                continue;
            }
            if let Some(bit) =
                self.free_map
                    .find_first_overlapping(current_order, range_start, range_end)
            {
                source = Some(bit);
                break;
            }
        }
        let source = source.ok_or(AllocError::Exhausted)?;
        let target_idx = source.block_idx.max(range_start);
        self.commit_alloc_order0_at_target(source, target_idx)
    }

    /// Allocate a single order-0 frame strictly contained inside physical range
    /// `[phys_start, phys_end)`, splitting higher-order blocks intersecting the range
    /// toward the target sub-range if necessary.
    pub fn try_alloc_order0_in_phys_range(
        &mut self,
        phys_start: u64,
        phys_end: u64,
    ) -> Result<(PhysFrame, bool), AllocError> {
        self.try_alloc_order0_in_phys_range_max_order(phys_start, phys_end, ORDER_COUNT)
    }

    /// Count `(usable_total_pages, free_pages)` within physical range `[phys_start, phys_end)`.
    pub fn page_counts_in_phys_range(&self, phys_start: u64, phys_end: u64) -> (usize, usize) {
        if phys_start >= phys_end || self.total_pages == 0 {
            return (0, 0);
        }
        let zone_start = self.base_addr.as_u64();
        let zone_bytes = (self.total_pages as u64).saturating_mul(PAGE_SIZE as u64);
        let zone_end = zone_start.saturating_add(zone_bytes);
        if phys_end <= zone_start || phys_start >= zone_end {
            return (0, 0);
        }
        if phys_start <= zone_start && phys_end >= zone_end {
            return (
                self.total_pages.saturating_sub(self.reserved_pages),
                self.free_pages,
            );
        }
        let ov_start = phys_start.max(zone_start);
        let ov_end = phys_end.min(zone_end);
        let range_start = ((ov_start - zone_start).div_ceil(PAGE_SIZE as u64)) as usize;
        let range_end = (((ov_end - zone_start) / PAGE_SIZE as u64) as usize).min(self.total_pages);
        if range_start >= range_end {
            return (0, 0);
        }
        let mut total = 0usize;
        let mut free = 0usize;
        for idx in range_start..range_end {
            let st = self.page_state.load(idx);
            if st != PAGE_RESERVED {
                total += 1;
                if is_free_page_state(st) {
                    free += 1;
                }
            }
        }
        (total, free)
    }

    /// Update this zone's primary NUMA proximity domain from the active ACPI SRAT topology.
    pub fn refresh_numa_node(&mut self) {
        self.numa_node = crate::numa::node_for_phys_addr(self.base_addr.as_u64());
    }

    /// Return `true` when this zone currently holds at least one free block
    /// large enough to satisfy `target_order` (using order-10 when `target_order == 9`
    /// and the zone base is not 2 MiB aligned).
    pub fn has_free_order_block(&self, target_order: usize) -> bool {
        if self.poisoned || target_order >= ORDER_COUNT {
            return false;
        }
        let effective = if target_order == HUGE_PAGE_2M_ORDER
            && (self.base_addr.as_u64() & HUGE_PAGE_2M_MASK) != 0
        {
            HUGE_PAGE_2M_ORDER + 1
        } else {
            target_order
        };
        if effective >= ORDER_COUNT {
            return false;
        }
        (effective..ORDER_COUNT).any(|o| self.free_map.count_for_order(o).unwrap_or(0) > 0)
    }

    #[inline]
    fn compact_span_order(&self) -> usize {
        if (self.base_addr.as_u64() & HUGE_PAGE_2M_MASK) == 0 {
            HUGE_PAGE_2M_ORDER
        } else {
            HUGE_PAGE_2M_ORDER + 1
        }
    }

    #[inline]
    fn compact_block_bounds(&self) -> (u64, usize, usize) {
        let span_order = self.compact_span_order();
        let span_pages = 1usize << span_order;
        let count = self.total_pages / span_pages;
        (self.base_addr.as_u64(), count, span_pages)
    }

    fn inspect_span_block(
        &self,
        block_phys: u64,
        span_pages: usize,
    ) -> (usize, usize, usize, usize, usize) {
        let start_idx = ((block_phys - self.base_addr.as_u64()) / PAGE_SIZE as u64) as usize;
        let mut free_cnt = 0usize;
        let mut pcp_cnt = 0usize;
        let mut order0_cnt = 0usize;
        let mut unmovable_cnt = 0usize;
        let mut inspected = 0usize;
        for idx in start_idx..start_idx + span_pages {
            inspected += 1;
            let st = self.page_state.load(idx);
            if is_free_page_state(st) {
                free_cnt += 1;
            } else if st == PAGE_PCP_CACHED {
                pcp_cnt += 1;
            } else if st == PAGE_ALLOC_ORDER0 {
                order0_cnt += 1;
            } else {
                // Any unmovable/reserved/higher-order page disqualifies this
                // pageblock from coalescing; bail immediately (Linux pageblock
                // skip analog) instead of scanning the remaining 511/1023 pages.
                unmovable_cnt = 1;
                break;
            }
        }
        (free_cnt, pcp_cnt, order0_cnt, unmovable_cnt, inspected)
    }

    fn collect_span_block_order0(
        &self,
        block_phys: u64,
        span_pages: usize,
        out_frames: &mut [u64],
    ) -> usize {
        let start_idx = ((block_phys - self.base_addr.as_u64()) / PAGE_SIZE as u64) as usize;
        let mut written = 0usize;
        for off in 0..span_pages {
            if written >= out_frames.len() {
                break;
            }
            if self.page_state.load(start_idx + off) == PAGE_ALLOC_ORDER0 {
                out_frames[written] = block_phys + (off as u64) * PAGE_SIZE as u64;
                written += 1;
            }
        }
        written
    }

    /// Scan up to `max_blocks` zone-relative buddy huge-page blocks (order-9 = 2 MiB
    /// for 2 MiB-aligned zones, order-10 = 4 MiB for unaligned zones) starting at
    /// `block_cursor`, choosing the sparsest partially-occupied block with zero
    /// unmovable/reserved pages and writing its `PAGE_ALLOC_ORDER0` candidate
    /// physical addresses into `out_frames`.
    pub fn scan_compactable_2m_block(
        &self,
        block_cursor: usize,
        max_blocks: usize,
        out_frames: &mut [u64],
    ) -> PageblockScanResult {
        if self.poisoned || max_blocks == 0 || out_frames.is_empty() {
            return PageblockScanResult::default();
        }
        let (first_base, total_blocks, span_pages) = self.compact_block_bounds();
        if total_blocks == 0 {
            return PageblockScanResult::default();
        }
        let span_bytes = (span_pages as u64) * (PAGE_SIZE as u64);
        let to_scan = max_blocks.min(total_blocks);
        let start = block_cursor % total_blocks;
        let mut best_block_phys = 0u64;
        let mut best_block_no = 0usize;
        let mut best_order0 = usize::MAX;
        let mut scanned_pages = 0usize;
        let mut free_pages_seen = 0usize;

        for step in 0..to_scan {
            let block_no = (start + step) % total_blocks;
            let block_phys = first_base + (block_no as u64) * span_bytes;
            let (free_cnt, pcp_cnt, order0_cnt, unmovable_cnt, inspected) =
                self.inspect_span_block(block_phys, span_pages);
            scanned_pages += inspected;
            free_pages_seen += free_cnt;
            if unmovable_cnt > 0 || order0_cnt == 0 {
                continue;
            }
            if free_cnt + pcp_cnt == 0 && order0_cnt > out_frames.len() {
                continue;
            }
            if order0_cnt < best_order0 {
                best_order0 = order0_cnt;
                best_block_phys = block_phys;
                best_block_no = block_no;
            }
        }

        if best_block_phys == 0 {
            return PageblockScanResult {
                block_phys: 0,
                block_bytes: 0,
                candidate_count: 0,
                total_order0_in_block: 0,
                scanned_pages,
                free_pages_seen,
                next_cursor: (start + to_scan) % total_blocks,
            };
        }

        let candidate_count =
            self.collect_span_block_order0(best_block_phys, span_pages, out_frames);
        PageblockScanResult {
            block_phys: best_block_phys,
            block_bytes: span_bytes,
            candidate_count,
            total_order0_in_block: best_order0,
            scanned_pages,
            free_pages_seen,
            next_cursor: (best_block_no + 1) % total_blocks,
        }
    }

    /// Issue #109 §1.3: allocate a batch of up to `out.len()` order-0 frames
    /// under a single buddy-lock hold for PCP refill.
    ///
    /// `out[0]` is marked `PAGE_ALLOC_ORDER0` (returned immediately to the
    /// caller), while `out[1..count]` are marked `PAGE_PCP_CACHED` (exclusive to
    /// the refilling CPU's PCP magazine). Returns `(count, zeroed_mask)` where
    /// bit `i` of `zeroed_mask` is set iff `out[i]` was in `PAGE_FREE_ZEROED`
    /// (already scrubbed when drained from PCP). Returns `Err(AllocError::Exhausted)`
    /// only if zero frames could be allocated.
    fn try_alloc_pcp_batch(&mut self, out: &mut [PhysFrame]) -> Result<(usize, u32), AllocError> {
        if out.is_empty() || out.len() > 32 {
            return Err(AllocError::InvalidOrder);
        }
        let mut count = 0usize;
        let mut zeroed_mask = 0u32;
        while count < out.len() {
            match self.try_alloc_pages_internal(0) {
                Ok((frame, was_zeroed)) => {
                    if was_zeroed {
                        zeroed_mask |= 1u32 << count;
                    }
                    if count > 0 {
                        let idx = ((frame.start_address().as_u64() - self.base_addr.as_u64())
                            / PAGE_SIZE as u64) as usize;
                        self.page_state.store(idx, PAGE_PCP_CACHED);
                    }
                    out[count] = frame;
                    count += 1;
                }
                Err(AllocError::Exhausted) if count > 0 => break,
                Err(err) => return Err(err),
            }
        }
        Ok((count, zeroed_mask))
    }

    /// Allocate up to `out.len()` (max 32) order-0 frames directly in
    /// `PAGE_ALLOC_ORDER0` state in a single buddy-lock acquisition.
    /// Bit `i` of `zeroed_mask` is set iff `out[i]` was in `PAGE_FREE_ZEROED`
    /// (already scrubbed when drained from PCP). Returns `Err(AllocError::Exhausted)`
    /// only if zero frames could be allocated.
    fn try_alloc_direct_batch(
        &mut self,
        out: &mut [PhysFrame],
    ) -> Result<(usize, u32), AllocError> {
        if out.is_empty() || out.len() > 32 {
            return Err(AllocError::InvalidOrder);
        }
        let mut count = 0usize;
        let mut zeroed_mask = 0u32;
        while count < out.len() {
            match self.try_alloc_pages_internal(0) {
                Ok((frame, was_zeroed)) => {
                    if was_zeroed {
                        zeroed_mask |= 1u32 << count;
                    }
                    out[count] = frame;
                    count += 1;
                }
                Err(AllocError::Exhausted) if count > 0 => break,
                Err(err) => return Err(err),
            }
        }
        Ok((count, zeroed_mask))
    }

    /// Allocate a physically 2 MiB-aligned contiguous span of 512 4 KiB frames
    /// and convert all 512 subpages to independent `PAGE_ALLOC_ORDER0` ownership.
    ///
    /// Marking every subpage as order-0 lets any later 2 MiB -> 4 KiB page-table
    /// split, CoW copy, partial `munmap`, or per-subpage free work seamlessly
    /// through the standard order-0 path without `OrderMismatch` errors.
    pub fn try_alloc_2m_huge_as_order0(&mut self) -> Result<(PhysFrame, bool), AllocError> {
        if self.base_addr.as_u64() & HUGE_PAGE_2M_MASK == 0 {
            let (frame, was_zeroed) = self.try_alloc_pages_internal(HUGE_PAGE_2M_ORDER)?;
            let block_idx = ((frame.start_address().as_u64() - self.base_addr.as_u64())
                / PAGE_SIZE as u64) as usize;
            for index in block_idx..block_idx + HUGE_PAGE_2M_PAGES {
                self.page_state.store(index, PAGE_ALLOC_ORDER0);
            }
            debug_assert_eq!(frame.start_address().as_u64() & HUGE_PAGE_2M_MASK, 0);
            return Ok((frame, was_zeroed));
        }

        // Unaligned zone base fallback: allocate order-10 (4 MiB = 1024 pages),
        // locate the guaranteed 2 MiB-aligned 512-page subwindow inside it,
        // convert all 1024 pages to order-0, and return the prefix and suffix
        // subpages to the buddy allocator so buddies coalesce naturally.
        let (frame, was_zeroed) = self.try_alloc_pages_internal(HUGE_PAGE_2M_ORDER + 1)?;
        let raw_phys = frame.start_address().as_u64();
        let raw_idx = ((raw_phys - self.base_addr.as_u64()) / PAGE_SIZE as u64) as usize;
        let total_pages = HUGE_PAGE_2M_PAGES * 2;
        for index in raw_idx..raw_idx + total_pages {
            self.page_state.store(index, PAGE_ALLOC_ORDER0);
        }

        let aligned_phys = (raw_phys + HUGE_PAGE_2M_MASK) & !HUGE_PAGE_2M_MASK;
        let aligned_end = aligned_phys + HUGE_PAGE_2M_SIZE as u64;
        let raw_end = raw_phys + (total_pages * PAGE_SIZE) as u64;
        debug_assert!(aligned_phys >= raw_phys && aligned_end <= raw_end);

        let mut cur = raw_phys;
        while cur < aligned_phys {
            let subframe = PhysFrame::containing_address(PhysAddr::new(cur));
            let _ = self.try_free_pages_internal(subframe, 0, FreePhase::Direct);
            cur += PAGE_SIZE as u64;
        }
        cur = aligned_end;
        while cur < raw_end {
            let subframe = PhysFrame::containing_address(PhysAddr::new(cur));
            let _ = self.try_free_pages_internal(subframe, 0, FreePhase::Direct);
            cur += PAGE_SIZE as u64;
        }

        Ok((
            PhysFrame::containing_address(PhysAddr::new(aligned_phys)),
            was_zeroed,
        ))
    }

    /// Allocate `2^order` contiguous physical pages only if the zone still has
    /// strictly more than `reserve_pages` free frames left after the allocation.
    #[inline]
    pub fn alloc_pages_with_reserve(
        &mut self,
        order: usize,
        reserve_pages: usize,
    ) -> Option<PhysFrame> {
        let needed = 1usize.checked_shl(order as u32)?;
        if self.free_pages < reserve_pages.saturating_add(needed) {
            return None;
        }
        self.alloc_pages(order)
    }

    /// 释放内存块
    ///
    /// # Arguments
    /// * `frame` - 要释放的物理帧
    /// * `order` - 块的阶数
    ///
    /// # Safety
    /// 调用者必须确保该帧确实是之前分配的，且未被双重释放
    pub fn free_pages(&mut self, frame: PhysFrame, order: usize) {
        if let Err(error) = self.try_free_pages(frame, order) {
            // Never silently discard a failed deallocation.
            // Quarantine only when the allocator's own metadata is corrupt;
            // a caller-supplied wrong order/address is a rejected request and
            // must not strand every otherwise-valid allocation.
            if error.is_metadata_corruption() {
                self.poisoned = true;
            }
            kprintln!(
                "[buddy] rejected free_pages: {:?}{}",
                error,
                if error.is_metadata_corruption() {
                    "; allocator quarantined"
                } else {
                    "; allocator remains available"
                }
            );
        }
    }

    /// 合并相邻的buddy块
    /// Checked deallocation used when a caller must prove that a physical
    /// block really returned to the buddy allocator before releasing related
    /// admission or identity state.
    pub fn try_free_pages(&mut self, frame: PhysFrame, order: usize) -> Result<(), FreeError> {
        self.try_free_pages_internal(frame, order, FreePhase::Direct)
    }

    /// Issue #109 §1.3: return a PCP-cached order-0 frame (`PAGE_PCP_CACHED`)
    /// back to the global buddy free lists and coalesce buddies.
    fn try_free_pcp_page(&mut self, frame: PhysFrame) -> Result<(), FreeError> {
        self.try_free_pages_internal(frame, 0, FreePhase::FromPcp)
    }

    /// Finish freeing a block previously claimed in `PAGE_FREEING` after
    /// external rmap/LRU reconciliation completed outside `GLOBAL_BUDDY`.
    fn try_finish_free_claimed_pages(
        &mut self,
        frame: PhysFrame,
        order: usize,
    ) -> Result<(), FreeError> {
        self.try_free_pages_internal(frame, order, FreePhase::FinishReconciled)
    }

    /// Validate a direct non-PCP block (including COW refcounts) and, when
    /// `self.clear_rmap_on_free` is enabled and any page in
    /// `[frame, frame + pages * 4096)` has non-zero per-frame rmap metadata,
    /// either fail closed with `FreeError::Busy` (`reject_dirty_as_busy == true`
    /// for strictly nonblocking frees) or atomically claim the block into
    /// `PAGE_FREEING` so the caller can drop `GLOBAL_BUDDY`, run authoritative
    /// rmap/LRU reconciliation without lock-order inversion, and finish
    /// committing.
    ///
    /// Always validates `poisoned`, `order`, alignment, zone range, and
    /// allocation start/order in O(1), followed by O(2^order) tail-state and
    /// COW refcount checks BEFORE scanning per-frame rmap metadata, so invalid
    /// requests return their exact validation error without scanning unbounded
    /// ranges or masking `OrderMismatch` with `PageStillReferenced` or `Busy`.
    fn try_claim_pages_for_reconcile<FRef>(
        &mut self,
        frame: PhysFrame,
        order: usize,
        reject_dirty_as_busy: bool,
        read_refcount: &FRef,
    ) -> Result<bool, FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
    {
        if self.poisoned {
            return Err(FreeError::AllocatorPoisoned);
        }
        if order >= ORDER_COUNT {
            return Err(FreeError::OrderTooLarge);
        }
        let addr = frame.start_address();
        if addr < self.base_addr {
            return Err(FreeError::AddressBelowBase);
        }
        let offset = addr.as_u64() - self.base_addr.as_u64();
        if offset % PAGE_SIZE as u64 != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        let block_idx = (offset / PAGE_SIZE as u64) as usize;
        let pages = 1usize << order;
        if block_idx & (pages - 1) != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        if block_idx
            .checked_add(pages)
            .is_none_or(|end| end > self.total_pages)
        {
            return Err(FreeError::RangeOutOfBounds);
        }

        let start_state = self
            .page_state
            .get(block_idx)
            .map(|slot| slot.load(Ordering::Acquire))
            .ok_or(FreeError::RangeOutOfBounds)?;
        if start_state == PAGE_RESERVED {
            return Err(FreeError::ReservedPage);
        }
        if is_free_page_state(start_state)
            || start_state == PAGE_PCP_CACHED
            || start_state == PAGE_FREEING
            || decode_allocation_tail(start_state).is_some()
        {
            return Err(FreeError::NotAllocationStart);
        }
        let recorded_order =
            decode_allocation_start(start_state).ok_or(FreeError::NotAllocationStart)?;
        if recorded_order != order {
            return Err(FreeError::OrderMismatch);
        }
        let expected_tail = allocation_tail_state(order).ok_or(FreeError::OrderTooLarge)?;
        if (block_idx + 1..block_idx + pages).any(|index| {
            self.page_state
                .get(index)
                .map(|slot| slot.load(Ordering::Acquire))
                != Some(expected_tail)
        }) {
            self.poisoned = true;
            return Err(FreeError::MetadataCorrupt);
        }

        for offset_pages in 0..pages {
            let page_phys = addr.as_u64() + (offset_pages as u64) * PAGE_SIZE as u64;
            if read_refcount(page_phys, block_idx + offset_pages) != 0 {
                return Err(FreeError::PageStillReferenced);
            }
        }

        if !self.clear_rmap_on_free {
            return Ok(false);
        }

        if !crate::rmap::rmap_frame_range_needs_reconcile(addr.as_u64(), pages) {
            return Ok(false);
        }
        if reject_dirty_as_busy {
            // Strictly nonblocking free cannot spin on rmap/LRU or a second
            // buddy lock phase: fail closed with zero state mutation so the
            // caller defers reconciliation to a blocking release context.
            return Err(FreeError::Busy);
        }

        if order == 0 {
            // Same-allocation-lifetime atomic claim serializing against
            // concurrent lock-free PCP frees that do not hold `self.buddy`.
            if let Err(observed) = self.page_state[block_idx].compare_exchange(
                start_state,
                PAGE_FREEING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                return Err(if observed == PAGE_RESERVED {
                    FreeError::ReservedPage
                } else {
                    FreeError::NotAllocationStart
                });
            }
        } else {
            for index in block_idx..block_idx + pages {
                self.page_state.store(index, PAGE_FREEING);
            }
        }
        Ok(true)
    }

    fn try_free_pages_internal(
        &mut self,
        frame: PhysFrame,
        order: usize,
        phase: FreePhase,
    ) -> Result<(), FreeError> {
        if self.poisoned {
            return Err(FreeError::AllocatorPoisoned);
        }
        if order >= ORDER_COUNT {
            return Err(FreeError::OrderTooLarge);
        }

        let addr = frame.start_address();
        if addr < self.base_addr {
            return Err(FreeError::AddressBelowBase);
        }
        let offset = addr.as_u64() - self.base_addr.as_u64();
        if offset % PAGE_SIZE as u64 != 0 {
            return Err(FreeError::AddressMisaligned);
        }

        let block_idx = (offset / PAGE_SIZE as u64) as usize;
        let pages = 1usize << order;
        // Buddy alignment is relative to the managed-region base, not physical
        // address zero.
        if block_idx & (pages - 1) != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        if block_idx
            .checked_add(pages)
            .is_none_or(|end| end > self.total_pages)
        {
            return Err(FreeError::RangeOutOfBounds);
        }

        let start_state = self
            .page_state
            .get(block_idx)
            .map(|slot| slot.load(Ordering::Acquire))
            .ok_or(FreeError::RangeOutOfBounds)?;
        match phase {
            FreePhase::FromPcp => {
                if order != 0 || start_state != PAGE_PCP_CACHED {
                    self.poisoned = true;
                    return Err(FreeError::MetadataCorrupt);
                }
            }
            FreePhase::FinishReconciled => {
                if (block_idx..block_idx + pages).any(|index| {
                    self.page_state
                        .get(index)
                        .map(|slot| slot.load(Ordering::Acquire))
                        != Some(PAGE_FREEING)
                }) {
                    self.poisoned = true;
                    return Err(FreeError::MetadataCorrupt);
                }
            }
            FreePhase::Direct => {
                if start_state == PAGE_RESERVED {
                    return Err(FreeError::ReservedPage);
                }
                if is_free_page_state(start_state)
                    || start_state == PAGE_PCP_CACHED
                    || start_state == PAGE_FREEING
                    || decode_allocation_tail(start_state).is_some()
                {
                    return Err(FreeError::NotAllocationStart);
                }
                let recorded_order =
                    decode_allocation_start(start_state).ok_or(FreeError::NotAllocationStart)?;
                if recorded_order != order {
                    return Err(FreeError::OrderMismatch);
                }
                let expected_tail = allocation_tail_state(order).ok_or(FreeError::OrderTooLarge)?;
                if (block_idx + 1..block_idx + pages).any(|index| {
                    self.page_state
                        .get(index)
                        .map(|slot| slot.load(Ordering::Acquire))
                        != Some(expected_tail)
                }) {
                    self.poisoned = true;
                    return Err(FreeError::MetadataCorrupt);
                }
            }
        }

        #[cfg(any(debug_assertions, test, feature = "host_harness"))]
        {
            let no_allowed_bits = [None; ORDER_COUNT];
            if self.has_unexpected_free_overlap(block_idx, pages, &no_allowed_bits) {
                self.poisoned = true;
                return Err(FreeError::MetadataCorrupt);
            }
        }

        let mut merge_bits = [None; ORDER_COUNT];
        let mut merge_count = 0usize;
        let mut merged_start = block_idx;
        let mut final_order = order;
        while final_order < ORDER_COUNT - 1 {
            let buddy_pages = 1usize << final_order;
            let buddy_idx = merged_start ^ buddy_pages;
            if buddy_idx
                .checked_add(buddy_pages)
                .is_none_or(|end| end > self.total_pages)
            {
                break;
            }
            let bit = self
                .free_map
                .location(final_order, buddy_idx)
                .ok_or_else(|| {
                    self.poisoned = true;
                    FreeError::MetadataCorrupt
                })?;
            if self.free_map.is_set(bit) {
                if !self.range_is_free(buddy_idx, buddy_pages)
                    || self.free_map.block_count[final_order] == 0
                {
                    self.poisoned = true;
                    return Err(FreeError::MetadataCorrupt);
                }
                merge_bits[merge_count] = Some(bit);
                merge_count += 1;
                merged_start = core::cmp::min(merged_start, buddy_idx);
                final_order += 1;
            } else {
                // A wholly-free buddy must have one exact maximal bit. If all
                // of its pages are free but that bit is absent, free space is
                // multiply split, lost, or otherwise inconsistently indexed.
                if self.range_is_free(buddy_idx, buddy_pages) {
                    self.poisoned = true;
                    return Err(FreeError::MetadataCorrupt);
                }
                break;
            }
        }

        #[cfg(any(debug_assertions, test, feature = "host_harness"))]
        if self.has_unexpected_free_overlap(merged_start, 1usize << final_order, &merge_bits) {
            self.poisoned = true;
            return Err(FreeError::MetadataCorrupt);
        }
        let final_bit = self
            .free_map
            .location(final_order, merged_start)
            .ok_or_else(|| {
                self.poisoned = true;
                FreeError::MetadataCorrupt
            })?;
        if self.free_map.is_set(final_bit) || self.free_map.block_count[final_order] == usize::MAX {
            self.poisoned = true;
            return Err(FreeError::MetadataCorrupt);
        }
        let new_free_pages = self.free_pages.checked_add(pages).ok_or_else(|| {
            self.poisoned = true;
            FreeError::MetadataCorrupt
        })?;
        if new_free_pages > self.total_pages.saturating_sub(self.reserved_pages) {
            self.poisoned = true;
            return Err(FreeError::MetadataCorrupt);
        }

        // Commit only after the entire merge chain and final destination are
        // proven. On published kernel allocators (`clear_rmap_on_free == true`),
        // direct `FreePhase::Direct` frees (such as `try_with_allocator*`
        // rollback callbacks) are permitted ONLY for clean frames (`slot == 0`):
        // any frame carrying non-zero rmap/LRU metadata fails closed with
        // `FreeError::Busy` BEFORE any buddy mutation so dirty frames can never
        // bypass authoritative outside-buddy reconciliation.
        if phase == FreePhase::Direct
            && self.clear_rmap_on_free
            && crate::rmap::rmap_frame_range_needs_reconcile(addr.as_u64(), pages)
        {
            return Err(FreeError::Busy);
        }
        // For direct non-PCP order-0 frees, claim exclusive ownership
        // atomically (`PAGE_ALLOC_ORDER0 -> PAGE_PCP_CACHED`) to serialize
        // overlapping release attempts within the same allocation lifetime
        // against concurrent lock-free PCP frees that do not hold `self.buddy`.
        // (Caller single-owner lifecycle discipline still prevents a delayed
        // stale release after an intervening free+reallocation cycle; single-
        // byte `page_state` does not carry a generation tag.) Because no buddy
        // or rmap metadata has been mutated yet, a lost CAS aborts cleanly with
        // zero rollback needed.
        if phase == FreePhase::Direct && order == 0 {
            if let Err(observed) = self.page_state[block_idx].compare_exchange(
                start_state,
                PAGE_PCP_CACHED,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                return Err(if observed == PAGE_RESERVED {
                    FreeError::ReservedPage
                } else {
                    FreeError::NotAllocationStart
                });
            }
        }
        for bit in merge_bits.iter().take(merge_count).flatten().copied() {
            self.free_map.commit_set(bit, false);
        }
        let free_state = if phase == FreePhase::FromPcp {
            PAGE_FREE_ZEROED
        } else {
            PAGE_FREE
        };
        for index in block_idx..block_idx + pages {
            self.page_state.store(index, free_state);
        }
        self.free_map.commit_set(final_bit, true);
        self.free_pages = new_free_pages;
        Ok(())
    }

    #[inline]
    fn range_is_free(&self, start_idx: usize, pages: usize) -> bool {
        start_idx
            .checked_add(pages)
            .filter(|end| *end <= self.page_state.len())
            .is_some_and(|end| {
                self.page_state[start_idx..end]
                    .iter()
                    .all(|state| is_free_page_state(state.load(Ordering::Acquire)))
            })
    }

    fn bit_is_allowed(bit: FreeBit, allowed: &[Option<FreeBit>; ORDER_COUNT]) -> bool {
        allowed
            .iter()
            .flatten()
            .any(|candidate| candidate.order == bit.order && candidate.block_idx == bit.block_idx)
    }

    /// Check every free-map order for any block overlapping `[start, start+pages)`
    /// except the exact fixed set explicitly allowed by the transaction.
    fn has_unexpected_free_overlap(
        &self,
        start_idx: usize,
        pages: usize,
        allowed: &[Option<FreeBit>; ORDER_COUNT],
    ) -> bool {
        let Some(end_idx) = start_idx.checked_add(pages) else {
            return true;
        };
        if pages == 0 || end_idx > self.total_pages {
            return true;
        }

        for order in 0..ORDER_COUNT {
            let block_pages = 1usize << order;
            let first = start_idx / block_pages;
            let last = (end_idx - 1) / block_pages;
            for block_no in first..=last {
                let Some(block_idx) = block_no.checked_mul(block_pages) else {
                    return true;
                };
                let Some(bit) = self.free_map.location(order, block_idx) else {
                    continue;
                };
                if self.free_map.is_set(bit) && !Self::bit_is_allowed(bit, allowed) {
                    return true;
                }
            }
        }
        false
    }

    /// Full invariant audit used at construction and by regression tests. The
    /// runtime fast path still preflights every region it mutates; this global
    /// pass additionally proves count/coverage/maximal-coalescing consistency.
    fn validate_metadata(&self) -> Result<(), ()> {
        if self.page_state.len() != self.total_pages {
            return Err(());
        }

        let mut weighted_free = 0usize;
        for order in 0..ORDER_COUNT {
            let actual = self.free_map.count_actual(order).ok_or(())?;
            if actual != self.free_map.block_count[order] {
                return Err(());
            }
            weighted_free = weighted_free
                .checked_add(actual.checked_mul(1usize << order).ok_or(())?)
                .ok_or(())?;

            if order + 1 < ORDER_COUNT {
                for block_no in 0..self.free_map.valid_blocks[order] {
                    let block_idx = block_no << order;
                    let bit = self.free_map.location(order, block_idx).ok_or(())?;
                    if self.free_map.is_set(bit) {
                        let buddy_idx = block_idx ^ (1usize << order);
                        if let Some(buddy) = self.free_map.location(order, buddy_idx) {
                            if self.free_map.is_set(buddy) {
                                return Err(());
                            }
                        }
                    }
                }
            }
        }
        if weighted_free != self.free_pages {
            return Err(());
        }

        let mut reserved = 0usize;
        let mut page = 0usize;
        while page < self.total_pages {
            let state = self.page_state.load(page);
            if state == PAGE_RESERVED {
                let none = [None; ORDER_COUNT];
                if self.has_unexpected_free_overlap(page, 1, &none) {
                    return Err(());
                }
                reserved = reserved.checked_add(1).ok_or(())?;
                page += 1;
                continue;
            }
            if state == PAGE_PCP_CACHED || state == PAGE_FREEING {
                let none = [None; ORDER_COUNT];
                if self.has_unexpected_free_overlap(page, 1, &none) {
                    return Err(());
                }
                page += 1;
                continue;
            }
            if is_free_page_state(state) {
                let mut covering = 0usize;
                for order in 0..ORDER_COUNT {
                    let block_pages = 1usize << order;
                    let block_idx = (page / block_pages) * block_pages;
                    if let Some(bit) = self.free_map.location(order, block_idx) {
                        covering += usize::from(self.free_map.is_set(bit));
                    }
                }
                if covering != 1 {
                    return Err(());
                }
                page += 1;
                continue;
            }

            let Some(order) = decode_allocation_start(state) else {
                return Err(());
            };
            let pages = 1usize << order;
            if page & (pages - 1) != 0
                || page
                    .checked_add(pages)
                    .is_none_or(|end| end > self.total_pages)
            {
                return Err(());
            }
            let tail = allocation_tail_state(order).ok_or(())?;
            if (page + 1..page + pages).any(|index| self.page_state.load(index) != tail) {
                return Err(());
            }
            let none = [None; ORDER_COUNT];
            if self.has_unexpected_free_overlap(page, pages, &none) {
                return Err(());
            }
            page += pages;
        }
        if reserved != self.reserved_pages {
            return Err(());
        }
        Ok(())
    }

    /// 获取统计信息
    pub fn stats(&self) -> AllocatorStats {
        AllocatorStats {
            total_pages: self.total_pages,
            free_pages: self.free_pages,
            // Reserved pages are unavailable, so they count as "used"
            // (used_pages == total - free). Consumers reading used/free as
            // capacity therefore see reserved frames as occupied, which is
            // accurate — they can never be allocated.
            reserved_pages: self.reserved_pages,
            used_pages: self.total_pages - self.free_pages,
            fragmentation: self.calculate_fragmentation(),
        }
    }

    /// 计算内存碎片率
    fn calculate_fragmentation(&self) -> f32 {
        let mut largest_free_block = 0;

        for order in 0..ORDER_COUNT {
            let block_size = 1 << order;
            if self.free_map.block_count[order] != 0 && block_size > largest_free_block {
                largest_free_block = block_size;
            }
        }

        if self.free_pages == 0 {
            return 0.0;
        }

        1.0 - (largest_free_block as f32 / self.free_pages as f32)
    }
}

/// Largest buddy order whose block both fits in `remaining` pages and
/// is aligned at `start_idx`. Caps at `ORDER_COUNT - 1`. Always returns a valid
/// order (0 fits because `remaining >= 1` and every index is 1-aligned).
fn largest_aligned_order(start_idx: usize, remaining: usize) -> usize {
    let mut order = ORDER_COUNT - 1;
    while order > 0 {
        let block_pages = 1usize << order;
        if block_pages <= remaining && (start_idx & (block_pages - 1)) == 0 {
            return order;
        }
        order -= 1;
    }
    0
}

/// 分配器统计信息
#[derive(Debug, Clone, Copy)]
pub struct AllocatorStats {
    pub total_pages: usize,
    pub free_pages: usize,
    /// Pages permanently withheld from allocation (heap, kernel image,
    /// framebuffer, firmware ranges). Included in `used_pages`.
    pub reserved_pages: usize,
    pub used_pages: usize,
    pub fragmentation: f32,
}

/// Issue #109 §1.3: observability counters for the Per-CPU Page Cache (PCP).
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct PcpStats {
    pub hits: u64,
    pub misses: u64,
    pub refills: u64,
    pub drains: u64,
    pub frees_cached: u64,
    pub cross_cpu_drains: u64,
    pub refcount_rejections: u64,
    pub cached_pages: usize,
}

#[inline]
fn with_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(feature = "host_harness")]
    {
        f()
    }
}

/// Zero all 4096 bytes of an exclusively owned physical frame before it enters
/// PCP or is returned to an order-0 caller (Issue #109 §1.3 Invariant S2).
#[inline]
fn scrub_frame_phys(frame: PhysFrame) {
    #[cfg(not(feature = "host_harness"))]
    {
        let virt = crate::page_table::phys_to_virt(frame.start_address());
        // SAFETY: caller proved exclusive ownership (`PAGE_PCP_CACHED` or
        // `PAGE_ALLOC_ORDER0`, unmapped on all CPUs after TLB shootdown ACK)
        // and the managed buddy window lies inside the high-half direct map.
        unsafe {
            core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, PAGE_SIZE);
        }
    }
    #[cfg(feature = "host_harness")]
    {
        let _ = frame;
    }
}

/// Zero all 2 MiB of a freshly allocated contiguous 512-frame huge-page span.
#[inline]
fn scrub_2m_huge_frame_phys(frame: PhysFrame) {
    #[cfg(not(feature = "host_harness"))]
    {
        let virt = crate::page_table::phys_to_virt(frame.start_address());
        // SAFETY: caller holds exclusive ownership of all 512 contiguous order-0
        // frames starting at `frame`, which lie inside the high-half direct map.
        unsafe {
            core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, HUGE_PAGE_2M_SIZE);
        }
    }
    #[cfg(feature = "host_harness")]
    {
        let _ = frame;
    }
}

#[inline]
fn debug_assert_frame_zeroed_phys(frame: PhysFrame) {
    #[cfg(all(debug_assertions, not(feature = "host_harness")))]
    {
        let virt = crate::page_table::phys_to_virt(frame.start_address());
        // SAFETY: caller proved exclusive ownership (`PAGE_PCP_CACHED`, unmapped
        // on all CPUs) and guaranteed all 4096 bytes were already cleared to zero.
        let words = unsafe { core::slice::from_raw_parts(virt.as_ptr::<u64>(), PAGE_SIZE / 8) };
        debug_assert!(
            words.iter().all(|&w| w == 0),
            "free_prezeroed_pages_batch received non-zero frame 0x{:x}",
            frame.start_address().as_u64()
        );
    }
    #[cfg(not(all(debug_assertions, not(feature = "host_harness"))))]
    {
        let _ = frame;
    }
}

#[inline]
fn read_production_cow_refcount_phys(phys: u64, _zone_page_idx: usize) -> u32 {
    crate::memory::cow_refcount_slot_for_phys(phys)
        .map(|slot| slot.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[inline]
fn current_pcp_cpu_id() -> usize {
    cpu_local::current_cpu_id() % cpu_local::max_cpus()
}

struct PcpMagazine {
    frames: [u64; PCP_HIGH_WATERMARK],
    len: usize,
}

impl PcpMagazine {
    const fn new() -> Self {
        Self {
            frames: [0; PCP_HIGH_WATERMARK],
            len: 0,
        }
    }
}

/// Cache-line-isolated per-CPU order-0 page magazine and hot counters (Issue #109 §1.3).
///
/// Keeping `cached_count`, `hits`, and `frees_cached` inside the CPU's own
/// 64-byte-aligned slot guarantees ZERO global atomic RMWs on the PCP alloc/free
/// hot path, eliminating cross-CPU cache-line bouncing.
///
/// Lock ordering rule L1: `pcp[c].lock` and `buddy` are NEVER held simultaneously,
/// making deadlock impossible even under concurrent cross-CPU drains or nested
/// `#PF` faults (hot path uses `try_lock` under `IF=0` and falls back to `buddy`
/// without spinning).
#[repr(align(64))]
struct CacheAlignedPcp {
    lock: Mutex<PcpMagazine>,
    /// Pages currently owned by this CPU's PCP (cached in `lock` + in-flight
    /// refill/drain batches accounted under `buddy` lock). Summed across CPUs
    /// under `buddy` lock in `stats()` for exact `free_pages` conservation.
    cached_count: AtomicUsize,
    hits: AtomicU64,
    frees_cached: AtomicU64,
}

impl CacheAlignedPcp {
    const fn new() -> Self {
        Self {
            lock: Mutex::new(PcpMagazine::new()),
            cached_count: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            frees_cached: AtomicU64::new(0),
        }
    }
}

const _: () = assert!(core::mem::align_of::<CacheAlignedPcp>() == 64);

struct ZoneStateView {
    base: AtomicU64,
    pages: AtomicUsize,
    page_state_ptr: AtomicUsize,
}

impl ZoneStateView {
    const fn empty() -> Self {
        Self {
            base: AtomicU64::new(0),
            pages: AtomicUsize::new(0),
            page_state_ptr: AtomicUsize::new(0),
        }
    }
}

struct BuddyZoneSet {
    zones: [Option<BuddyAllocator>; MAX_BUDDY_ZONES],
    len: usize,
}

impl BuddyZoneSet {
    const fn empty() -> Self {
        Self {
            zones: [const { None }; MAX_BUDDY_ZONES],
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    fn as_ref(&self) -> Option<&BuddyAllocator> {
        self.zones[0].as_ref()
    }

    #[cfg(test)]
    fn as_mut(&mut self) -> Option<&mut BuddyAllocator> {
        self.zones[0].as_mut()
    }

    fn total_free_pages(&self) -> usize {
        self.zones[..self.len]
            .iter()
            .filter_map(|z| z.as_ref())
            .map(|z| z.free_pages)
            .sum()
    }

    fn mark_all_poisoned(&mut self) {
        for z in self.zones[..self.len].iter_mut().flatten() {
            z.poisoned = true;
        }
    }

    fn zone_for_phys_mut(&mut self, phys: u64) -> Result<&mut BuddyAllocator, FreeError> {
        if self.len == 0 {
            return Err(FreeError::AllocatorUnavailable);
        }
        let mut min_base = u64::MAX;
        for z in self.zones[..self.len].iter_mut().flatten() {
            let base = z.base_addr.as_u64();
            if base < min_base {
                min_base = base;
            }
            let end = base.saturating_add((z.total_pages as u64) * PAGE_SIZE as u64);
            if phys >= base && phys < end {
                return Ok(z);
            }
        }
        if phys < min_base {
            Err(FreeError::AddressBelowBase)
        } else {
            Err(FreeError::RangeOutOfBounds)
        }
    }

    fn best_zone_mut(&mut self) -> Option<&mut BuddyAllocator> {
        let mut best_idx: Option<usize> = None;
        let mut best_free = 0usize;
        // Prefer higher zones on ties to preserve low `<4 GiB` RAM for constrained callers.
        for idx in (0..self.len).rev() {
            if let Some(z) = self.zones[idx].as_ref() {
                if best_idx.is_none() || z.free_pages > best_free {
                    best_idx = Some(idx);
                    best_free = z.free_pages;
                }
            }
        }
        best_idx.and_then(|idx| self.zones[idx].as_mut())
    }

    fn try_alloc_pcp_batch(&mut self, batch: &mut [PhysFrame]) -> Result<(usize, u32), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            match z.try_alloc_pcp_batch(batch) {
                Ok(res) => return Ok(res),
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    last_err = err;
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                        return Err(err);
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_direct_batch(
        &mut self,
        out: &mut [PhysFrame],
    ) -> Result<(usize, u32), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            match z.try_alloc_direct_batch(out) {
                Ok(res) => return Ok(res),
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    last_err = err;
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                        return Err(err);
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_pages(&mut self, order: usize) -> Result<PhysFrame, AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            match z.try_alloc_pages(order) {
                Ok(frame) => return Ok(frame),
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    last_err = err;
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                        return Err(err);
                    }
                }
            }
        }
        Err(last_err)
    }

    fn has_free_order_block(&self, target_order: usize) -> bool {
        for idx in (0..self.len).rev() {
            if let Some(z) = self.zones[idx].as_ref() {
                if z.has_free_order_block(target_order) {
                    return true;
                }
            }
        }
        false
    }

    fn try_alloc_order0_excluding_range(
        &mut self,
        exclude_phys_start: u64,
        exclude_phys_end: u64,
        target_order: usize,
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        // Pass 1: prefer zones that do not overlap the excluded buddy span.
        // Pass 2: fall back to the overlapping zone outside `[exclude_phys_start, exclude_phys_end)`.
        for want_overlapping in [false, true] {
            for idx in 0..self.len {
                let Some(z) = self.zones[idx].as_mut() else {
                    continue;
                };
                let z_start = z.base_addr.as_u64();
                let z_end =
                    z_start.saturating_add((z.total_pages as u64).saturating_mul(PAGE_SIZE as u64));
                let overlaps = exclude_phys_start < z_end && exclude_phys_end > z_start;
                if overlaps != want_overlapping {
                    continue;
                }
                let zone_max_split = if target_order == HUGE_PAGE_2M_ORDER {
                    z.compact_span_order()
                } else {
                    target_order
                };
                match z.try_alloc_order0_excluding_range(
                    exclude_phys_start,
                    exclude_phys_end,
                    zone_max_split,
                ) {
                    Ok(res) => return Ok(res),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => {
                        last_err = err;
                        if matches!(
                            err,
                            AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                        ) {
                            self.mark_all_poisoned();
                            return Err(err);
                        }
                    }
                }
            }
        }
        Err(last_err)
    }

    fn refresh_zone_numa_nodes(&mut self) {
        for z in self.zones[..self.len].iter_mut().flatten() {
            z.refresh_numa_node();
        }
    }

    fn try_alloc_order0_for_ranges(
        &mut self,
        ranges: &[(u64, u64)],
    ) -> Result<(PhysFrame, bool), AllocError> {
        self.try_alloc_order0_for_ranges_max_order(ranges, ORDER_COUNT)
    }

    fn try_alloc_order0_for_ranges_max_order(
        &mut self,
        ranges: &[(u64, u64)],
        max_split_order: usize,
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        // Prefer higher zones first to preserve low `<4 GiB` DMA RAM.
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            for &(r_start, r_end) in ranges {
                match z.try_alloc_order0_in_phys_range_max_order(r_start, r_end, max_split_order) {
                    Ok(res) => return Ok(res),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => {
                        last_err = err;
                        if matches!(
                            err,
                            AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                        ) {
                            self.mark_all_poisoned();
                            return Err(err);
                        }
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_order0_excluding_range_for_node(
        &mut self,
        exclude_phys_start: u64,
        exclude_phys_end: u64,
        target_order: usize,
        node_ranges: &[(u64, u64)],
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        if node_ranges.is_empty() {
            return Err(AllocError::Exhausted);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            let max_split_order = if target_order == HUGE_PAGE_2M_ORDER
                && (z.base_addr.as_u64() & HUGE_PAGE_2M_MASK) != 0
            {
                HUGE_PAGE_2M_ORDER + 1
            } else {
                target_order
            };
            for &(r_start, r_end) in node_ranges {
                // Subtract `[exclude_phys_start, exclude_phys_end)` from `[r_start, r_end)`.
                let subs = if exclude_phys_end <= r_start || exclude_phys_start >= r_end {
                    [(r_start, r_end), (0, 0)]
                } else {
                    let left = (r_start, r_end.min(exclude_phys_start));
                    let right = (r_start.max(exclude_phys_end), r_end);
                    [left, right]
                };
                for &(sub_s, sub_e) in &subs {
                    if sub_s >= sub_e {
                        continue;
                    }
                    match z.try_alloc_order0_in_phys_range_max_order(sub_s, sub_e, max_split_order)
                    {
                        Ok(res) => return Ok(res),
                        Err(AllocError::Exhausted) => {}
                        Err(err) => {
                            last_err = err;
                            if matches!(
                                err,
                                AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                            ) {
                                self.mark_all_poisoned();
                                return Err(err);
                            }
                        }
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_order0_on_node(
        &mut self,
        node: u16,
        ranges: &[(u64, u64)],
        allow_uma_wildcard: bool,
    ) -> Result<(PhysFrame, bool), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        if !ranges.is_empty() {
            return self.try_alloc_order0_for_ranges(ranges);
        }
        // Only fall back to wildcard node-0 allocation on single-node UMA topologies
        // without SRAT memory ranges; on multi-node systems a node with zero SRAT
        // memory ranges is memoryless and strictly exhausted.
        if !allow_uma_wildcard || node != 0 {
            return Err(AllocError::Exhausted);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            if z.numa_node != 0 {
                continue;
            }
            let z_start = z.base_addr.as_u64();
            let z_end = z_start.saturating_add((z.total_pages as u64) * PAGE_SIZE as u64);
            match z.try_alloc_order0_in_phys_range(z_start, z_end) {
                Ok(res) => return Ok(res),
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    last_err = err;
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                        return Err(err);
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_2m_huge_as_order0(&mut self) -> Result<(PhysFrame, bool), AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        let mut last_err = AllocError::Exhausted;
        for idx in (0..self.len).rev() {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            match z.try_alloc_2m_huge_as_order0() {
                Ok(res) => return Ok(res),
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    last_err = err;
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                        return Err(err);
                    }
                }
            }
        }
        Err(last_err)
    }

    fn try_alloc_pages_below(
        &mut self,
        order: usize,
        max_phys_exclusive: u64,
    ) -> Result<PhysFrame, AllocError> {
        if self.len == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }
        if order >= ORDER_COUNT {
            return Err(AllocError::InvalidOrder);
        }
        let block_bytes = (1u64 << order) * PAGE_SIZE as u64;
        // Scan lowest-to-highest so constrained callers draw from low zones first.
        for idx in 0..self.len {
            let Some(z) = self.zones[idx].as_mut() else {
                continue;
            };
            let base = z.base_addr.as_u64();
            if base >= max_phys_exclusive {
                continue;
            }
            match z.try_alloc_pages_below(order, max_phys_exclusive) {
                Ok(frame) => {
                    let phys = frame.start_address().as_u64();
                    debug_assert!(phys
                        .checked_add(block_bytes)
                        .is_some_and(|e| e <= max_phys_exclusive));
                    return Ok(frame);
                }
                Err(AllocError::Exhausted) => {}
                Err(err) => {
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.mark_all_poisoned();
                    }
                    return Err(err);
                }
            }
        }
        Err(AllocError::Exhausted)
    }

    fn try_free_pcp_page(&mut self, frame: PhysFrame) -> Result<(), FreeError> {
        let phys = frame.start_address().as_u64();
        let zone = self.zone_for_phys_mut(phys)?;
        let res = zone.try_free_pcp_page(frame);
        if let Err(err) = res {
            if err.is_metadata_corruption() {
                self.mark_all_poisoned();
            }
        }
        res
    }

    fn try_free_pages(&mut self, frame: PhysFrame, order: usize) -> Result<(), FreeError> {
        let phys = frame.start_address().as_u64();
        if phys % PAGE_SIZE as u64 != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        let zone = self.zone_for_phys_mut(phys)?;
        let res = zone.try_free_pages(frame, order);
        if let Err(err) = res {
            if err.is_metadata_corruption() {
                self.mark_all_poisoned();
            }
        }
        res
    }

    fn try_claim_pages_for_reconcile<FRef>(
        &mut self,
        frame: PhysFrame,
        order: usize,
        reject_dirty_as_busy: bool,
        read_refcount: &FRef,
    ) -> Result<bool, FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
    {
        let phys = frame.start_address().as_u64();
        if phys % PAGE_SIZE as u64 != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        let zone = self.zone_for_phys_mut(phys)?;
        let res =
            zone.try_claim_pages_for_reconcile(frame, order, reject_dirty_as_busy, read_refcount);
        if let Err(err) = res {
            if err.is_metadata_corruption() {
                self.mark_all_poisoned();
            }
        }
        res
    }

    fn try_finish_free_claimed_pages(
        &mut self,
        frame: PhysFrame,
        order: usize,
    ) -> Result<(), FreeError> {
        let phys = frame.start_address().as_u64();
        let zone = self.zone_for_phys_mut(phys)?;
        let res = zone.try_finish_free_claimed_pages(frame, order);
        if let Err(err) = res {
            if err.is_metadata_corruption() {
                self.mark_all_poisoned();
            }
        }
        res
    }

    fn stats(&self) -> Option<AllocatorStats> {
        if self.len == 0 {
            return None;
        }
        let mut total_pages = 0usize;
        let mut free_pages = 0usize;
        let mut reserved_pages = 0usize;
        let mut used_pages = 0usize;
        let mut weighted_frag = 0.0f32;
        for z in self.zones[..self.len].iter().flatten() {
            let zs = z.stats();
            total_pages = total_pages.saturating_add(zs.total_pages);
            free_pages = free_pages.saturating_add(zs.free_pages);
            reserved_pages = reserved_pages.saturating_add(zs.reserved_pages);
            used_pages = used_pages.saturating_add(zs.used_pages);
            weighted_frag += zs.fragmentation * (zs.free_pages as f32);
        }
        let fragmentation = if free_pages > 0 {
            weighted_frag / (free_pages as f32)
        } else {
            0.0
        };
        Some(AllocatorStats {
            total_pages,
            free_pages,
            reserved_pages,
            used_pages,
            fragmentation,
        })
    }

    fn free_and_total_pages(&self) -> Option<(usize, usize)> {
        if self.len == 0 {
            return None;
        }
        let mut free_pages = 0usize;
        let mut total_pages = 0usize;
        for z in self.zones[..self.len].iter().flatten() {
            free_pages = free_pages.saturating_add(z.free_pages);
            total_pages = total_pages.saturating_add(z.total_pages);
        }
        Some((free_pages, total_pages))
    }
}

/// Self-contained Multi-Zone Buddy + Per-CPU Page Cache pool (Issue #109 §1.3, N3.1a #67).
///
/// Production uses the single static `GLOBAL_BUDDY`; hosted unit tests
/// instantiate isolated `PcpBuddyPool` values so parallel test execution never
/// races on global allocator state while still exercising the exact production
/// fast path, state machine, conservation accounting, and cross-CPU drain.
struct PcpBuddyPool {
    buddy: Mutex<BuddyZoneSet>,
    pcp: [CacheAlignedPcp; cpu_local::max_cpus()],
    zone_views: [ZoneStateView; MAX_BUDDY_ZONES],
    zone_count: AtomicUsize,
    /// Approximate global buddy free page count mirrored under `self.buddy.lock()`.
    /// Used strictly as a conservative lock-free fast path in `has_at_least_free_pages()`
    /// when far from OOM (`>= required + LOCKFREE_FREE_HEADROOM_PAGES`).
    buddy_free_pages: AtomicUsize,
    /// Total managed pages mirrored under `self.buddy.lock()` for lock-free `sysinfo`.
    buddy_total_pages: AtomicUsize,
    /// CPU ID currently executing a `try_with_allocator*` closure while holding
    /// `self.buddy` (`u32::MAX` when idle), so that CPU can draw from its
    /// dedicated non-stealable LRU reserve chunk/bucket without contention.
    buddy_holder_cpu: core::sync::atomic::AtomicU32,
    /// Minimum free-page watermark derived from `total_pages` when zones are published
    /// (`#455 mm-alloc-cache-3`). Enforced per [`AllocClass`] so user faults cannot
    /// drain the last frames and starve kernel allocations or OOM-victim teardown.
    min_watermark_pages: AtomicUsize,
    poisoned: AtomicBool,
    /// Enabled only for the global kernel pool (`GLOBAL_BUDDY`) so standalone
    /// unit-test `PcpBuddyPool` instances never touch global rmap metadata.
    clear_rmap_on_free: AtomicBool,
    stat_misses: AtomicU64,
    stat_refills: AtomicU64,
    stat_drains: AtomicU64,
    stat_cross_cpu_drains: AtomicU64,
    stat_refcount_rejections: AtomicU64,
}

impl PcpBuddyPool {
    const fn new() -> Self {
        Self {
            buddy: Mutex::new(BuddyZoneSet::empty()),
            pcp: [const { CacheAlignedPcp::new() }; cpu_local::max_cpus()],
            zone_views: [const { ZoneStateView::empty() }; MAX_BUDDY_ZONES],
            zone_count: AtomicUsize::new(0),
            buddy_free_pages: AtomicUsize::new(0),
            buddy_total_pages: AtomicUsize::new(0),
            buddy_holder_cpu: core::sync::atomic::AtomicU32::new(u32::MAX),
            min_watermark_pages: AtomicUsize::new(0),
            poisoned: AtomicBool::new(false),
            clear_rmap_on_free: AtomicBool::new(false),
            stat_misses: AtomicU64::new(0),
            stat_refills: AtomicU64::new(0),
            stat_drains: AtomicU64::new(0),
            stat_cross_cpu_drains: AtomicU64::new(0),
            stat_refcount_rejections: AtomicU64::new(0),
        }
    }

    #[inline]
    fn with_buddy_locked<R>(&self, f: impl FnOnce(&mut BuddyZoneSet) -> R) -> R {
        with_irqs_disabled(|| {
            let mut guard = self.buddy.lock();
            f(&mut guard)
        })
    }

    #[inline]
    fn try_with_buddy_locked<R>(&self, f: impl FnOnce(&mut BuddyZoneSet) -> R) -> Option<R> {
        with_irqs_disabled(|| {
            let mut guard = self.buddy.try_lock()?;
            Some(f(&mut guard))
        })
    }

    #[inline]
    fn sync_buddy_free_pages(&self, guard: &BuddyZoneSet) {
        let (free, total) = guard.free_and_total_pages().unwrap_or((0, 0));
        self.buddy_free_pages.store(free, Ordering::Release);
        self.buddy_total_pages.store(total, Ordering::Release);
    }

    fn reclaim_reserved_pages(&self, phys_base: u64, page_count: usize) -> usize {
        if page_count == 0 {
            return 0;
        }
        self.with_buddy_locked(|guard| {
            let mut reclaimed = 0usize;
            for idx in 0..guard.len {
                if let Some(zone) = guard.zones[idx].as_mut() {
                    reclaimed += zone.reclaim_reserved_range(phys_base, page_count);
                }
            }
            if reclaimed > 0 {
                self.sync_buddy_free_pages(guard);
            }
            reclaimed
        })
    }

    #[inline]
    fn min_watermark_pages(&self) -> usize {
        self.min_watermark_pages.load(Ordering::Acquire)
    }

    #[inline]
    fn buddy_free_pages_locked(guard: &BuddyZoneSet) -> usize {
        guard
            .free_and_total_pages()
            .map(|(free, _)| free)
            .unwrap_or(0)
    }

    #[inline]
    fn watermark_allows_locked(
        &self,
        guard: &BuddyZoneSet,
        requested: usize,
        class: AllocClass,
    ) -> bool {
        let reserve = class.reserve_pages(self.min_watermark_pages());
        if reserve == 0 {
            return true;
        }
        // Strictly check global buddy free pages (excluding un-drained PCP
        // magazines) so concurrent PCP pops on other CPUs can never race with
        // buddy allocations to breach `reserve`. When `buddy_free` is below
        // `reserve + requested`, callers drain PCP magazines into buddy first.
        Self::buddy_free_pages_locked(guard) >= reserve.saturating_add(requested)
    }

    #[inline]
    fn watermark_allows_pcp_fast(&self, class: AllocClass) -> bool {
        let reserve = class.reserve_pages(self.min_watermark_pages());
        if reserve == 0 {
            return true;
        }
        // Because PCP pops never decrement `buddy_free_pages`, requiring
        // `buddy_free_pages >= reserve` guarantees `total_free >= buddy_free >= reserve`
        // even if all CPUs drain their PCP magazines concurrently.
        self.buddy_free_pages.load(Ordering::Acquire) >= reserve
    }

    #[cfg(test)]
    fn publish(&self, allocator: BuddyAllocator) {
        let mut one = [Some(allocator)];
        self.publish_zones(&mut one);
    }

    #[cfg(test)]
    fn publish_zones(&self, allocators: &mut [Option<BuddyAllocator>]) {
        self.try_publish_zones(allocators, false)
            .expect("N3.1a: buddy zones must be published exactly once");
    }

    fn try_publish_zones(
        &self,
        allocators: &mut [Option<BuddyAllocator>],
        enable_clear_rmap: bool,
    ) -> Result<(), BuddyInitError> {
        if allocators.is_empty() || allocators.len() > MAX_BUDDY_ZONES {
            return Err(BuddyInitError::EmptyRegion);
        }
        let zone_count = allocators.iter().filter(|slot| slot.is_some()).count();
        if zone_count == 0 || zone_count > MAX_BUDDY_ZONES {
            return Err(BuddyInitError::EmptyRegion);
        }
        self.with_buddy_locked(|guard| {
            // Single-publication invariant (matching `COW_REFCOUNT_TABLES`):
            // `zone_views` and `zone_count` transition `0 -> count` at most
            // once, so lock-free PCP / COW readers never observe torn
            // zone-view updates, skipped refcount checks, or stale drains.
            // Reject BEFORE mutating any incoming allocator's `clear_rmap_on_free`.
            if guard.len != 0 || self.zone_count.load(Ordering::Acquire) != 0 {
                return Err(BuddyInitError::AlreadyInitialized);
            }
            *guard = BuddyZoneSet::empty();
            let mut any_poisoned = false;
            let mut count = 0usize;
            for slot in allocators.iter_mut() {
                let Some(mut allocator) = slot.take() else {
                    continue;
                };
                if enable_clear_rmap {
                    allocator.clear_rmap_on_free = true;
                }
                any_poisoned |= allocator.poisoned;
                let base = allocator.base_addr.as_u64();
                let total_pages = allocator.total_pages;
                let ptr = allocator.page_state.as_ptr() as usize;
                self.zone_views[count].base.store(base, Ordering::Relaxed);
                self.zone_views[count]
                    .page_state_ptr
                    .store(ptr, Ordering::Relaxed);
                self.zone_views[count]
                    .pages
                    .store(total_pages, Ordering::Relaxed);
                guard.zones[count] = Some(allocator);
                count += 1;
            }
            guard.len = count;
            if enable_clear_rmap {
                self.clear_rmap_on_free.store(true, Ordering::Release);
            }
            self.sync_buddy_free_pages(guard);
            let total_pages = guard.free_and_total_pages().map(|(_, t)| t).unwrap_or(0);
            self.min_watermark_pages
                .store(compute_min_watermark_pages(total_pages), Ordering::Release);
            self.poisoned.store(any_poisoned, Ordering::Release);
            self.zone_count.store(count, Ordering::Release);
            Ok(())
        })
    }

    #[inline]
    fn zone0_state_snapshot(&self) -> Option<(u64, usize, *const AtomicU8)> {
        if self.zone_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let view = &self.zone_views[0];
        let base = view.base.load(Ordering::Relaxed);
        let len = view.pages.load(Ordering::Relaxed);
        let ptr = view.page_state_ptr.load(Ordering::Relaxed) as *const AtomicU8;
        if ptr.is_null() || len == 0 {
            return None;
        }
        Some((base, len, ptr))
    }

    #[inline]
    fn state_slot_for_phys_with_zone0(
        &self,
        phys: u64,
        zone0: Option<(u64, usize, *const AtomicU8)>,
    ) -> Result<(&AtomicU8, usize), FreeError> {
        if let Some((base, len, ptr)) = zone0 {
            if phys & (PAGE_SIZE as u64 - 1) == 0 && phys >= base {
                let page_idx = ((phys - base) >> 12) as usize;
                if page_idx < len {
                    // SAFETY: `publish_zones` stores fixed non-moving `page_state`
                    // storage before releasing `zone_count`; accessed strictly via
                    // shared `&AtomicU8`.
                    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
                    return Ok((&slice[page_idx], page_idx));
                }
            }
        }
        self.state_slot_for_phys(phys)
    }

    fn state_slot_for_phys(&self, phys: u64) -> Result<(&AtomicU8, usize), FreeError> {
        let count = self.zone_count.load(Ordering::Acquire);
        if count == 0 {
            return Err(FreeError::AllocatorUnavailable);
        }
        if phys % PAGE_SIZE as u64 != 0 {
            return Err(FreeError::AddressMisaligned);
        }
        let mut min_base = u64::MAX;
        for idx in 0..count {
            let view = &self.zone_views[idx];
            let base = view.base.load(Ordering::Relaxed);
            let len = view.pages.load(Ordering::Relaxed);
            if base < min_base {
                min_base = base;
            }
            if phys >= base {
                let page_idx = ((phys - base) / PAGE_SIZE as u64) as usize;
                if page_idx < len {
                    let ptr = view.page_state_ptr.load(Ordering::Relaxed) as *const AtomicU8;
                    if ptr.is_null() {
                        return Err(FreeError::AllocatorUnavailable);
                    }
                    // SAFETY: `publish_zones` stores fixed non-moving `page_state`
                    // storage before releasing `zone_count`; accessed strictly via
                    // shared `&AtomicU8`.
                    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
                    return Ok((&slice[page_idx], page_idx));
                }
            }
        }
        if phys < min_base {
            Err(FreeError::AddressBelowBase)
        } else {
            Err(FreeError::RangeOutOfBounds)
        }
    }

    #[inline]
    fn mark_poisoned(&self) {
        self.poisoned.store(true, Ordering::Release);
        let _ = self.try_with_buddy_locked(|guard| {
            guard.mark_all_poisoned();
        });
    }

    fn return_pcp_frames_to_buddy(&self, cpu: usize, frames: &[u64], count_already_in_total: bool) {
        if frames.is_empty() {
            return;
        }
        let first_err = self.with_buddy_locked(|guard| {
            let mut err_out: Option<FreeError> = None;
            if count_already_in_total {
                self.pcp[cpu]
                    .cached_count
                    .fetch_sub(frames.len(), Ordering::AcqRel);
            }
            if !guard.is_empty() {
                for &phys in frames {
                    let frame = PhysFrame::containing_address(PhysAddr::new(phys));
                    if let Err(err) = guard.try_free_pcp_page(frame) {
                        if err.is_metadata_corruption() {
                            self.poisoned.store(true, Ordering::Release);
                        }
                        if err_out.is_none() {
                            err_out = Some(err);
                        }
                    }
                }
                self.sync_buddy_free_pages(guard);
            }
            err_out
        });
        if let Some(err) = first_err {
            kprintln!("[buddy][pcp] drain return failed: {:?}", err);
        }
    }

    /// Synchronously drain every CPU's PCP magazine back to the global buddy
    /// allocator so cached order-0 frames coalesce into higher-order blocks.
    ///
    /// Lock ordering: acquires at most one `pcp[cpu]` lock at a time in
    /// ascending CPU index order, copies frames into a stack buffer, releases
    /// `pcp[cpu]`, and only then acquires `self.buddy`.
    fn drain_all_pcp(&self, cpu_limit: usize) -> usize {
        const MAX_CHUNKS_PER_CPU: usize = PCP_HIGH_WATERMARK.div_ceil(PCP_STACK_CHUNK);
        let mut total_drained = 0usize;
        let limit = core::cmp::min(cpu_limit, self.pcp.len());
        let mut buf = [0u64; PCP_STACK_CHUNK];

        for cpu in 0..limit {
            for _ in 0..MAX_CHUNKS_PER_CPU {
                let drained = with_irqs_disabled(|| {
                    let mut mag = self.pcp[cpu].lock.lock();
                    let n = mag.len.min(PCP_STACK_CHUNK);
                    if n > 0 {
                        let start = mag.len - n;
                        buf[..n].copy_from_slice(&mag.frames[start..mag.len]);
                        mag.len = start;
                    }
                    n
                });
                if drained == 0 {
                    break;
                }
                self.return_pcp_frames_to_buddy(cpu, &buf[..drained], true);
                total_drained += drained;
            }
        }
        if total_drained > 0 {
            self.stat_cross_cpu_drains.fetch_add(1, Ordering::Relaxed);
        }
        total_drained
    }

    #[cfg(test)]
    fn try_alloc_order0_with<FScrub>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        scrub: FScrub,
        run_oom: bool,
    ) -> Result<PhysFrame, AllocError>
    where
        FScrub: Fn(PhysFrame),
    {
        self.try_alloc_order0_inner(
            cpu_id,
            cpu_limit,
            scrub,
            run_oom,
            run_oom,
            AllocClass::Kernel,
        )
    }

    fn try_alloc_order0_inner<FScrub>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        scrub: FScrub,
        proactive_reclaim: bool,
        run_oom: bool,
        class: AllocClass,
    ) -> Result<PhysFrame, AllocError>
    where
        FScrub: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }

        let cpu = cpu_id % self.pcp.len();

        // Fast path: pop one pre-zeroed frame from this CPU's PCP magazine
        // touching ONLY this CPU's 64B cache line (zero global atomics) when
        // global buddy alone holds `reserve`, re-checked inside the magazine
        // lock so concurrent CPUs cannot breach the watermark.
        if self.zone_count.load(Ordering::Acquire) > 0 && self.watermark_allows_pcp_fast(class) {
            let popped = with_irqs_disabled(|| {
                let mut mag = self.pcp[cpu].lock.try_lock()?;
                if mag.len == 0 || !self.watermark_allows_pcp_fast(class) {
                    return None;
                }
                mag.len -= 1;
                let idx = mag.len;
                let phys = mag.frames[idx];
                self.pcp[cpu].cached_count.fetch_sub(1, Ordering::AcqRel);
                let prev_hits = self.pcp[cpu].hits.load(Ordering::Relaxed);
                self.pcp[cpu]
                    .hits
                    .store(prev_hits.wrapping_add(1), Ordering::Relaxed);
                Some(phys)
            });

            if let Some(phys) = popped {
                let Ok((slot, _)) = self.state_slot_for_phys(phys) else {
                    self.mark_poisoned();
                    return Err(AllocError::MetadataCorrupt);
                };
                match slot.compare_exchange(
                    PAGE_PCP_CACHED,
                    PAGE_ALLOC_ORDER0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        return Ok(PhysFrame::containing_address(PhysAddr::new(phys)));
                    }
                    Err(_) => {
                        self.mark_poisoned();
                        return Err(AllocError::MetadataCorrupt);
                    }
                }
            }
        }

        // Cold path: refill up to PCP_REFILL_BATCH order-0 frames in a single
        // buddy-lock acquisition.
        self.stat_misses.fetch_add(1, Ordering::Relaxed);
        let mut batch = [PhysFrame::containing_address(PhysAddr::new(0)); PCP_REFILL_BATCH];

        let mut refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
        let mut transient_busy = false;
        let mut saw_busy = false;
        for _ in 0..8 {
            if !matches!(refill_result, Err(AllocError::Exhausted)) {
                break;
            }
            let pcp_reclaimed = self.drain_all_pcp(cpu_limit);
            let transient = oom_killer::reclaim_transient_caches_nonblocking();
            transient_busy = transient.busy;
            if transient.busy {
                saw_busy = true;
            }
            if pcp_reclaimed > 0 || transient.reclaimed_pages > 0 {
                if !transient.busy {
                    saw_busy = false;
                }
                refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
            } else if transient.busy {
                core::hint::spin_loop();
            } else {
                if saw_busy {
                    // A concurrent drain finished while we waited; re-check
                    // Buddy once before escalating to OOM.
                    let _ = self.drain_all_pcp(cpu_limit);
                    refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
                }
                break;
            }
        }
        if matches!(refill_result, Err(AllocError::Exhausted)) && run_oom {
            let mut reclaim_busy = false;
            let mut saw_reclaim_busy = false;
            for _ in 0..4 {
                let outcome = invoke_low_watermark_reclaim(LOW_WATERMARK_RECLAIM_BATCH);
                if outcome.reclaimed_pages > 0 || outcome.busy {
                    let _ = self.drain_all_pcp(cpu_limit);
                    refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
                    if !matches!(refill_result, Err(AllocError::Exhausted)) {
                        reclaim_busy = false;
                        break;
                    }
                }
                reclaim_busy = outcome.busy;
                if outcome.busy {
                    saw_reclaim_busy = true;
                    core::hint::spin_loop();
                } else if outcome.reclaimed_pages == 0 {
                    if saw_reclaim_busy {
                        // A concurrent reclaim pass finished between probes and may
                        // have returned frames into another CPU's PCP magazine;
                        // drain and retry once before escalating to OOM.
                        let _ = self.drain_all_pcp(cpu_limit);
                        refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
                    }
                    break;
                }
            }
            if matches!(refill_result, Err(AllocError::Exhausted))
                && (reclaim_busy || transient_busy)
            {
                let _ = self.drain_all_pcp(cpu_limit);
                refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
                if matches!(refill_result, Err(AllocError::Exhausted)) {
                    return Err(AllocError::Busy);
                }
            }
        } else if matches!(refill_result, Err(AllocError::Exhausted)) && transient_busy {
            return Err(AllocError::Busy);
        }
        if matches!(refill_result, Err(AllocError::Exhausted)) && run_oom {
            oom_killer::on_allocation_failure(
                class
                    .reserve_pages(self.min_watermark_pages())
                    .saturating_add(1),
            );
            if oom_killer::oom_context_safe() {
                let outcome = oom_killer::poll_and_handle_oom();
                let _ = self.drain_all_pcp(cpu_limit);
                refill_result = self.refill_batch_from_buddy(cpu, &mut batch, class);
                if outcome.retry_pending() && matches!(refill_result, Err(AllocError::Exhausted)) {
                    return Err(AllocError::Busy);
                }
            } else {
                return Err(AllocError::Busy);
            }
        }

        let (count, zeroed_mask) = refill_result?;
        self.stat_refills.fetch_add(1, Ordering::Relaxed);

        // Proactive low-watermark reclaim strictly OUTSIDE buddy locks
        // on the cold refill path (zero overhead on PCP fast path hits).
        if proactive_reclaim {
            let wm = LOW_WATERMARK_PAGES.load(Ordering::Relaxed);
            if wm > 0 && !self.has_at_least_free_pages(wm) {
                let _ = crate::reclaim::wakeup_kswapd();
                let _ = invoke_low_watermark_reclaim(LOW_WATERMARK_RECLAIM_BATCH);
            }
        }

        // Invariant S2: scrub every unzeroed frame pulled from buddy before
        // reuse or caching in PCP. Frames drained earlier from PCP already carry
        // `PAGE_FREE_ZEROED` and skip redundant 4 KiB memsets.
        for (i, &frame) in batch[..count].iter().enumerate() {
            if (zeroed_mask & (1u32 << i)) == 0 {
                scrub(frame);
            }
        }

        if count > 1 {
            let extra = count - 1;
            let mut extra_phys = [0u64; PCP_REFILL_BATCH];
            for (i, frame) in batch[1..count].iter().enumerate() {
                extra_phys[i] = frame.start_address().as_u64();
            }

            let pushed = with_irqs_disabled(|| {
                let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                    return 0;
                };
                let space = PCP_HIGH_WATERMARK.saturating_sub(mag.len);
                let to_push = core::cmp::min(extra, space);
                let mut idx = mag.len;
                for &phys in &extra_phys[..to_push] {
                    mag.frames[idx] = phys;
                    idx += 1;
                }
                mag.len = idx;
                to_push
            });

            if pushed < extra {
                self.return_pcp_frames_to_buddy(cpu, &extra_phys[pushed..extra], true);
            }
        }

        Ok(batch[0])
    }

    /// Non-blocking pre-zeroed order-0 allocation for `#PF` / exception context.
    ///
    /// Pops a pre-zeroed frame from this CPU's PCP magazine via `try_lock` (zero
    /// buddy lock, zero memset). When the local magazine is empty, allocates a
    /// single order-0 frame under `buddy.try_lock()` (draining remote CPUs' PCP
    /// magazines non-blockingly if global buddy is empty) and scrubs it strictly
    /// outside the buddy lock if needed. Never blocks and never runs OOM reclaim.
    fn try_alloc_zeroed_order0_nonblocking_with<FScrub>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        scrub: FScrub,
        class: AllocClass,
    ) -> Result<PhysFrame, AllocError>
    where
        FScrub: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        if self.zone_count.load(Ordering::Acquire) == 0 {
            return Err(AllocError::AllocatorUnavailable);
        }

        let cpu = cpu_id % self.pcp.len();

        // Fast path: pop one pre-zeroed frame from this CPU's PCP magazine.
        // Return `Busy` immediately if this CPU's magazine lock is already held
        // by an interrupted outer context on the same CPU. Skip fast path if
        // taking a frame would breach this allocation class's reserve floor.
        let fast_pop = if self.watermark_allows_pcp_fast(class) {
            with_irqs_disabled(|| {
                let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                    return Err(AllocError::Busy);
                };
                if mag.len == 0 || !self.watermark_allows_pcp_fast(class) {
                    return Ok(None);
                }
                mag.len -= 1;
                let idx = mag.len;
                let phys = mag.frames[idx];
                self.pcp[cpu].cached_count.fetch_sub(1, Ordering::AcqRel);
                let prev_hits = self.pcp[cpu].hits.load(Ordering::Relaxed);
                self.pcp[cpu]
                    .hits
                    .store(prev_hits.wrapping_add(1), Ordering::Relaxed);
                Ok(Some(phys))
            })?
        } else {
            None
        };

        if let Some(phys) = fast_pop {
            let Ok((slot, _)) = self.state_slot_for_phys(phys) else {
                self.mark_poisoned();
                return Err(AllocError::MetadataCorrupt);
            };
            match slot.compare_exchange(
                PAGE_PCP_CACHED,
                PAGE_ALLOC_ORDER0,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(PhysFrame::containing_address(PhysAddr::new(phys))),
                Err(_) => {
                    self.mark_poisoned();
                    return Err(AllocError::MetadataCorrupt);
                }
            }
        }

        // Cold path: allocate a single order-0 frame directly under a non-blocking
        // `buddy.try_lock()`. Never refill extra PCP frames on the `#PF` path so
        // magazine contention can never force a blocking `return_pcp_frames_to_buddy`
        // (`self.buddy.lock()`) call while `IF == 0`. If global buddy is empty,
        // drain remote CPUs' PCP magazines non-blockingly before reporting
        // `Exhausted` (or `Busy` if any magazine lock was contended).
        let mut single = [PhysFrame::containing_address(PhysAddr::new(0)); 1];
        let (_, zeroed_mask) = {
            let res = self
                .try_with_buddy_locked(|guard| {
                    let mut pcp_contended = false;
                    let mut res = if self.watermark_allows_locked(guard, 1, class) {
                        guard.try_alloc_pcp_batch(&mut single)
                    } else {
                        Err(AllocError::Exhausted)
                    };
                    if matches!(res, Err(AllocError::Exhausted)) {
                        let reserve = class.reserve_pages(self.min_watermark_pages());
                        pcp_contended = self.drain_pcp_into_locked_zones(
                            guard,
                            cpu_limit,
                            usize::MAX,
                            reserve.saturating_add(1),
                        );
                        if self.poisoned.load(Ordering::Acquire) {
                            self.sync_buddy_free_pages(guard);
                            return Err(AllocError::AllocatorPoisoned);
                        }
                        if !self.watermark_allows_locked(guard, 1, class) {
                            self.sync_buddy_free_pages(guard);
                            return Err(if pcp_contended {
                                AllocError::Busy
                            } else {
                                AllocError::Exhausted
                            });
                        }
                        res = guard.try_alloc_pcp_batch(&mut single);
                    }
                    self.sync_buddy_free_pages(guard);
                    match res {
                        Ok(ok) => Ok(ok),
                        Err(AllocError::Exhausted) if pcp_contended => Err(AllocError::Busy),
                        Err(err) => {
                            if matches!(
                                err,
                                AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                            ) {
                                self.poisoned.store(true, Ordering::Release);
                            }
                            Err(err)
                        }
                    }
                })
                .unwrap_or(Err(AllocError::Busy));
            match res {
                Ok(ok) => ok,
                Err(err) => return Err(err),
            }
        };

        self.stat_misses.fetch_add(1, Ordering::Relaxed);
        self.stat_refills.fetch_add(1, Ordering::Relaxed);

        // Invariant S2: scrub unzeroed frame strictly outside buddy/PT locks.
        if (zeroed_mask & 1u32) == 0 {
            scrub(single[0]);
        }

        Ok(single[0])
    }

    /// Return a freshly allocated, untouched, still-zeroed order-0 frame to this
    /// CPU's PCP magazine without blocking or re-scrubbing. Falls back to a
    /// non-blocking buddy return if the magazine is full.
    fn try_return_unused_zeroed_pcp_frame_with(&self, frame: PhysFrame, cpu_id: usize) -> bool {
        if self.poisoned.load(Ordering::Acquire) {
            return false;
        }
        let addr = frame.start_address().as_u64();
        let Ok((slot, _)) = self.state_slot_for_phys(addr) else {
            return false;
        };
        if slot
            .compare_exchange(
                PAGE_ALLOC_ORDER0,
                PAGE_PCP_CACHED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }

        let cpu = cpu_id % self.pcp.len();
        let pushed = with_irqs_disabled(|| {
            let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                return false;
            };
            if mag.len >= PCP_HIGH_WATERMARK {
                return false;
            }
            let idx = mag.len;
            mag.frames[idx] = addr;
            mag.len = idx + 1;
            self.pcp[cpu].cached_count.fetch_add(1, Ordering::AcqRel);
            true
        });
        if pushed {
            return true;
        }

        if let Some(ok) = self.try_with_buddy_locked(|guard| {
            let ok = guard.try_free_pcp_page(frame).is_ok();
            self.sync_buddy_free_pages(guard);
            ok
        }) {
            return ok;
        }

        // Revert state so caller can retry or drop via blocking path outside IRQ.
        let _ = slot.compare_exchange(
            PAGE_PCP_CACHED,
            PAGE_ALLOC_ORDER0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        false
    }

    /// Allocate up to `out.len()` pre-zeroed order-0 frames in batched PCP and
    /// buddy holds, returning the number of frames filled (`0..=out.len()`).
    ///
    /// Preserves Invariant S2 (every returned frame is zeroed) and Invariant S3
    /// (`buddy.free_pages + sum(pcp.cached_count)` conservation). On metadata
    /// corruption or poisoned allocator, returns `Err(...)` immediately.
    fn try_alloc_order0_batch_with<FScrub>(
        &self,
        out: &mut [PhysFrame],
        cpu_id: usize,
        cpu_limit: usize,
        scrub: FScrub,
        run_oom: bool,
        class: AllocClass,
    ) -> Result<usize, AllocError>
    where
        FScrub: Fn(PhysFrame) + Copy,
    {
        if out.is_empty() {
            return Ok(0);
        }
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }

        let cpu = cpu_id % self.pcp.len();
        let mut filled = 0usize;

        // Fast path: pop pre-zeroed frames from this CPU's PCP magazine in
        // chunked lock holds while global buddy alone holds `reserve` (re-checked
        // inside the magazine lock so concurrent CPUs cannot breach the watermark).
        if let Some(zone0) = self.zone0_state_snapshot() {
            let mut popped_phys = [0u64; PCP_STACK_CHUNK];
            while filled < out.len() {
                if !self.watermark_allows_pcp_fast(class) {
                    break;
                }
                let max_pop = (out.len() - filled).min(PCP_STACK_CHUNK);
                let popped = with_irqs_disabled(|| {
                    let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                        return 0;
                    };
                    if !self.watermark_allows_pcp_fast(class) {
                        return 0;
                    }
                    let take = mag.len.min(max_pop);
                    if take == 0 {
                        return 0;
                    }
                    let start = mag.len - take;
                    popped_phys[..take].copy_from_slice(&mag.frames[start..mag.len]);
                    mag.len = start;
                    self.pcp[cpu].cached_count.fetch_sub(take, Ordering::AcqRel);
                    let prev_hits = self.pcp[cpu].hits.load(Ordering::Relaxed);
                    self.pcp[cpu]
                        .hits
                        .store(prev_hits.wrapping_add(take as u64), Ordering::Relaxed);
                    take
                });
                if popped == 0 {
                    break;
                }

                for &phys in &popped_phys[..popped] {
                    let Ok((slot, _)) = self.state_slot_for_phys_with_zone0(phys, Some(zone0))
                    else {
                        self.mark_poisoned();
                        return Err(AllocError::MetadataCorrupt);
                    };
                    if slot
                        .compare_exchange(
                            PAGE_PCP_CACHED,
                            PAGE_ALLOC_ORDER0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                    {
                        self.mark_poisoned();
                        return Err(AllocError::MetadataCorrupt);
                    }
                    out[filled] = PhysFrame::containing_address(PhysAddr::new(phys));
                    filled += 1;
                }
            }
        }

        // Fill any remainder directly from buddy in up to `PCP_REFILL_BATCH`
        // chunks (single buddy lock per chunk), delegating single-page tails
        // to `try_alloc_order0_inner` so the PCP magazine also gets topped up.
        while filled < out.len() {
            let remaining = out.len() - filled;
            if remaining == 1 {
                match self.try_alloc_order0_inner(cpu_id, cpu_limit, scrub, run_oom, run_oom, class)
                {
                    Ok(frame) => {
                        out[filled] = frame;
                        filled += 1;
                    }
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
                        return Err(AllocError::MetadataCorrupt);
                    }
                    Err(AllocError::Busy) if filled == 0 => return Err(AllocError::Busy),
                    Err(_) => break,
                }
                break;
            }

            let chunk_len = remaining.min(PCP_REFILL_BATCH);
            let alloc_direct = |buf: &mut [PhysFrame]| -> Result<(usize, u32), AllocError> {
                self.with_buddy_locked(|guard| {
                    let reserve = class.reserve_pages(self.min_watermark_pages());
                    let allowed = if reserve == 0 {
                        buf.len()
                    } else {
                        Self::buddy_free_pages_locked(guard)
                            .saturating_sub(reserve)
                            .min(buf.len())
                    };
                    if allowed == 0 {
                        return Err(AllocError::Exhausted);
                    }
                    let res = guard.try_alloc_direct_batch(&mut buf[..allowed]);
                    self.sync_buddy_free_pages(guard);
                    if matches!(
                        res,
                        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                    ) {
                        self.poisoned.store(true, Ordering::Release);
                    }
                    res
                })
            };

            let target = &mut out[filled..filled + chunk_len];
            let mut result = alloc_direct(target);
            let mut transient_busy = false;
            let mut saw_busy = false;
            for _ in 0..8 {
                if !matches!(result, Err(AllocError::Exhausted)) {
                    break;
                }
                let pcp_reclaimed = self.drain_all_pcp(cpu_limit);
                let transient = oom_killer::reclaim_transient_caches_nonblocking();
                transient_busy = transient.busy;
                if transient.busy {
                    saw_busy = true;
                }
                if pcp_reclaimed > 0 || transient.reclaimed_pages > 0 {
                    if !transient.busy {
                        saw_busy = false;
                    }
                    result = alloc_direct(target);
                } else if transient.busy {
                    core::hint::spin_loop();
                } else {
                    if saw_busy {
                        let _ = self.drain_all_pcp(cpu_limit);
                        result = alloc_direct(target);
                    }
                    break;
                }
            }
            if matches!(result, Err(AllocError::Exhausted)) && run_oom {
                let mut reclaim_busy = false;
                let mut saw_reclaim_busy = false;
                for _ in 0..4 {
                    let outcome =
                        invoke_low_watermark_reclaim(remaining.max(LOW_WATERMARK_RECLAIM_BATCH));
                    if outcome.reclaimed_pages > 0 || outcome.busy {
                        let _ = self.drain_all_pcp(cpu_limit);
                        result = alloc_direct(target);
                        if !matches!(result, Err(AllocError::Exhausted)) {
                            reclaim_busy = false;
                            break;
                        }
                    }
                    reclaim_busy = outcome.busy;
                    if outcome.busy {
                        saw_reclaim_busy = true;
                        core::hint::spin_loop();
                    } else if outcome.reclaimed_pages == 0 {
                        if saw_reclaim_busy {
                            let _ = self.drain_all_pcp(cpu_limit);
                            result = alloc_direct(target);
                        }
                        break;
                    }
                }
                if matches!(result, Err(AllocError::Exhausted)) && (reclaim_busy || transient_busy)
                {
                    let _ = self.drain_all_pcp(cpu_limit);
                    result = alloc_direct(target);
                    if matches!(result, Err(AllocError::Exhausted)) {
                        break;
                    }
                }
            } else if matches!(result, Err(AllocError::Exhausted)) && transient_busy {
                break;
            }
            if matches!(result, Err(AllocError::Exhausted)) && run_oom {
                oom_killer::on_allocation_failure(
                    class
                        .reserve_pages(self.min_watermark_pages())
                        .saturating_add(remaining),
                );
                if oom_killer::oom_context_safe() {
                    let outcome = oom_killer::poll_and_handle_oom();
                    let _ = self.drain_all_pcp(cpu_limit);
                    result = alloc_direct(target);
                    // Preserve ownership of any batch prefix already delivered.
                    if filled == 0
                        && outcome.retry_pending()
                        && matches!(result, Err(AllocError::Exhausted))
                    {
                        return Err(AllocError::Busy);
                    }
                } else if filled == 0 {
                    return Err(AllocError::Busy);
                }
            }

            match result {
                Ok((got, zeroed_mask)) => {
                    for (i, &frame) in target[..got].iter().enumerate() {
                        if (zeroed_mask & (1u32 << i)) == 0 {
                            scrub(frame);
                        }
                    }
                    filled += got;
                }
                Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
                    return Err(AllocError::MetadataCorrupt);
                }
                Err(_) => break,
            }
        }

        Ok(filled)
    }

    /// Free a slice of order-0 frames in batched PCP and buddy holds.
    ///
    /// Preserves Invariant S1 (refcount == 0 circuit-breaker), Invariant S2
    /// (4 KiB scrub after claiming `PAGE_PCP_CACHED` and before exposing to
    /// PCP/buddy), and Invariant S3 (`cached_count` conservation). Invalid
    /// frames are rejected individually without poisoning unrelated allocations.
    #[cfg(test)]
    fn free_order0_batch_with<FRef, FScrub>(
        &self,
        frames: &[PhysFrame],
        cpu_id: usize,
        read_refcount: FRef,
        scrub: FScrub,
    ) where
        FRef: Fn(usize) -> u32,
        FScrub: Fn(PhysFrame),
    {
        self.free_order0_batch_with_phys(frames, cpu_id, |_, idx| read_refcount(idx), scrub);
    }

    fn free_order0_batch_with_phys<FRef, FScrub>(
        &self,
        frames: &[PhysFrame],
        cpu_id: usize,
        read_refcount: FRef,
        scrub: FScrub,
    ) where
        FRef: Fn(u64, usize) -> u32,
        FScrub: Fn(PhysFrame),
    {
        if frames.is_empty() || self.poisoned.load(Ordering::Acquire) {
            return;
        }
        let Some(zone0) = self.zone0_state_snapshot() else {
            return;
        };

        let cpu = cpu_id % self.pcp.len();
        let mut claimed = [0u64; PCP_STACK_CHUNK];

        for chunk in frames.chunks(PCP_STACK_CHUNK) {
            let mut claimed_len = 0usize;
            for &frame in chunk {
                let addr = frame.start_address().as_u64();
                let Ok((slot, idx)) = self.state_slot_for_phys_with_zone0(addr, Some(zone0)) else {
                    continue;
                };
                if read_refcount(addr, idx) != 0 {
                    self.stat_refcount_rejections
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if slot
                    .compare_exchange(
                        PAGE_ALLOC_ORDER0,
                        PAGE_PCP_CACHED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    continue;
                }
                // Frame is now exclusively owned (`PAGE_PCP_CACHED`) and not
                // yet visible to PCP or buddy allocators, with no buddy lock
                // held: reconcile sticky rmap overflow and any residual anon
                // metadata before scrubbing and publishing.
                if self.clear_rmap_on_free.load(Ordering::Acquire) {
                    crate::rmap::rmap_reconcile_frame_on_free(addr, 1);
                }
                // Invariant S2: zero before exposing to PCP or buddy.
                scrub(frame);
                claimed[claimed_len] = addr;
                claimed_len += 1;
            }

            if claimed_len == 0 {
                continue;
            }

            let pushed = with_irqs_disabled(|| {
                let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                    return 0;
                };
                let space = PCP_HIGH_WATERMARK.saturating_sub(mag.len);
                let to_push = claimed_len.min(space);
                if to_push > 0 {
                    let start = mag.len;
                    mag.frames[start..start + to_push].copy_from_slice(&claimed[..to_push]);
                    mag.len = start + to_push;
                    self.pcp[cpu]
                        .cached_count
                        .fetch_add(to_push, Ordering::AcqRel);
                    let prev_frees = self.pcp[cpu].frees_cached.load(Ordering::Relaxed);
                    self.pcp[cpu]
                        .frees_cached
                        .store(prev_frees.wrapping_add(to_push as u64), Ordering::Relaxed);
                }
                to_push
            });

            if pushed < claimed_len {
                // Overflow (or contended PCP lock): return the remaining
                // pre-scrubbed `PAGE_PCP_CACHED` frames directly to buddy in
                // one lock hold (`from_cached_count = false` since they were
                // never added to `cached_count`).
                self.return_pcp_frames_to_buddy(cpu, &claimed[pushed..claimed_len], false);
            }
        }
    }

    fn refill_batch_from_buddy(
        &self,
        cpu: usize,
        batch: &mut [PhysFrame],
        class: AllocClass,
    ) -> Result<(usize, u32), AllocError> {
        self.with_buddy_locked(|guard| {
            let reserve = class.reserve_pages(self.min_watermark_pages());
            let allowed = if reserve == 0 {
                batch.len()
            } else {
                Self::buddy_free_pages_locked(guard)
                    .saturating_sub(reserve)
                    .min(batch.len())
            };
            if allowed == 0 {
                return Err(AllocError::Exhausted);
            }
            let res = guard.try_alloc_pcp_batch(&mut batch[..allowed]);
            self.sync_buddy_free_pages(guard);
            match res {
                Ok((count, zeroed_mask)) => {
                    // Conserve `buddy.free_pages + sum(pcp[c].cached_count)`
                    // atomically under the buddy lock (Invariant S3).
                    if count > 1 {
                        self.pcp[cpu]
                            .cached_count
                            .fetch_add(count - 1, Ordering::AcqRel);
                    }
                    Ok((count, zeroed_mask))
                }
                Err(err) => {
                    if matches!(
                        err,
                        AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                    ) {
                        self.poisoned.store(true, Ordering::Release);
                    }
                    Err(err)
                }
            }
        })
    }

    fn try_alloc_multi_with(
        &self,
        order: usize,
        pages_needed: usize,
        cpu_limit: usize,
        run_oom: bool,
        class: AllocClass,
    ) -> Result<PhysFrame, AllocError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let alloc_once = || -> Result<PhysFrame, AllocError> {
            self.with_buddy_locked(|guard| {
                if !self.watermark_allows_locked(guard, pages_needed, class) {
                    return Err(AllocError::Exhausted);
                }
                let res = guard.try_alloc_pages(order);
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                res
            })
        };

        match alloc_once() {
            Ok(frame) => return Ok(frame),
            Err(AllocError::Exhausted) => {}
            Err(err) => return Err(err),
        }

        // Drain all CPUs' PCP caches and registered transient frame caches
        // (e.g. post-shootdown kstack reuse cache) first so cached blocks can
        // satisfy or coalesce into the request before triggering OOM.
        let mut transient_busy = false;
        let mut saw_busy = false;
        for _ in 0..8 {
            let pcp_reclaimed = self.drain_all_pcp(cpu_limit);
            let transient = oom_killer::reclaim_transient_caches_nonblocking();
            transient_busy = transient.busy;
            if transient.busy {
                saw_busy = true;
            }
            if pcp_reclaimed > 0 || transient.reclaimed_pages > 0 {
                if !transient.busy {
                    saw_busy = false;
                }
                match alloc_once() {
                    Ok(frame) => return Ok(frame),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => return Err(err),
                }
            } else if transient.busy {
                core::hint::spin_loop();
            } else {
                if saw_busy {
                    // A concurrent drain finished while we waited; re-check
                    // Buddy once before escalating to OOM.
                    let _ = self.drain_all_pcp(cpu_limit);
                    match alloc_once() {
                        Ok(frame) => return Ok(frame),
                        Err(AllocError::Exhausted) => {}
                        Err(err) => return Err(err),
                    }
                }
                break;
            }
        }
        if order > 0 && order <= HUGE_PAGE_2M_ORDER && !transient_busy {
            crate::reclaim::request_kcompactd(order as u32);
        }
        if !run_oom {
            return Err(if transient_busy {
                AllocError::Busy
            } else {
                AllocError::Exhausted
            });
        }

        // Direct reclaim of clean page-cache + cached empty slabs before
        // honoring `transient_busy` or escalating to OOM kill (strictly outside buddy locks).
        let mut reclaim_busy = false;
        let mut saw_reclaim_busy = false;
        for _ in 0..4 {
            let outcome =
                invoke_low_watermark_reclaim(pages_needed.max(LOW_WATERMARK_RECLAIM_BATCH));
            if outcome.reclaimed_pages > 0 || outcome.busy {
                let _ = self.drain_all_pcp(cpu_limit);
                match alloc_once() {
                    Ok(frame) => return Ok(frame),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => return Err(err),
                }
            }
            reclaim_busy = outcome.busy;
            if outcome.busy {
                saw_reclaim_busy = true;
                core::hint::spin_loop();
            } else if outcome.reclaimed_pages == 0 {
                if saw_reclaim_busy {
                    let _ = self.drain_all_pcp(cpu_limit);
                    match alloc_once() {
                        Ok(frame) => return Ok(frame),
                        Err(AllocError::Exhausted) => {}
                        Err(err) => return Err(err),
                    }
                }
                break;
            }
        }
        if reclaim_busy || transient_busy {
            let _ = self.drain_all_pcp(cpu_limit);
            match alloc_once() {
                Ok(frame) => return Ok(frame),
                Err(AllocError::Exhausted) => return Err(AllocError::Busy),
                Err(err) => return Err(err),
            }
        }

        oom_killer::on_allocation_failure(
            class
                .reserve_pages(self.min_watermark_pages())
                .saturating_add(pages_needed),
        );
        if !oom_killer::oom_context_safe() {
            return Err(AllocError::Busy);
        }
        // Run reclaim only after releasing BUDDY_ALLOCATOR so recovery
        // cannot recursively acquire the allocator guard.
        let outcome = oom_killer::poll_and_handle_oom();
        let _ = self.drain_all_pcp(cpu_limit);

        let final_res = alloc_once();
        if matches!(final_res, Err(AllocError::Exhausted))
            && order > 0
            && order <= HUGE_PAGE_2M_ORDER
        {
            crate::reclaim::request_kcompactd(order as u32);
        }
        if outcome.retry_pending() && matches!(final_res, Err(AllocError::Exhausted)) {
            return Err(AllocError::Busy);
        }
        final_res
    }

    fn try_alloc_2m_huge_as_order0_with<F>(
        &self,
        cpu_limit: usize,
        run_oom: bool,
        class: AllocClass,
        scrub_2m: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let alloc_once = || -> Result<(PhysFrame, bool), AllocError> {
            self.with_buddy_locked(|guard| {
                if !self.watermark_allows_locked(guard, HUGE_PAGE_2M_PAGES, class) {
                    return Err(AllocError::Exhausted);
                }
                let res = guard.try_alloc_2m_huge_as_order0();
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                res
            })
        };

        let finish = |(frame, was_zeroed): (PhysFrame, bool)| -> PhysFrame {
            if !was_zeroed {
                scrub_2m(frame);
            }
            frame
        };

        match alloc_once() {
            Ok(pair) => return Ok(finish(pair)),
            Err(AllocError::Exhausted) => {}
            Err(err) => return Err(err),
        }

        // Drain all CPUs' PCP caches and transient caches to coalesce contiguous
        // order-9/order-10 blocks before attempting reclaim.
        for _ in 0..4 {
            let pcp_reclaimed = self.drain_all_pcp(cpu_limit);
            let transient = oom_killer::reclaim_transient_caches_nonblocking();
            if pcp_reclaimed > 0 || transient.reclaimed_pages > 0 {
                match alloc_once() {
                    Ok(pair) => return Ok(finish(pair)),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => return Err(err),
                }
            } else if !transient.busy {
                break;
            } else {
                core::hint::spin_loop();
            }
        }

        crate::reclaim::request_kcompactd(HUGE_PAGE_2M_ORDER as u32);
        if !run_oom {
            return Err(AllocError::Exhausted);
        }

        let mut reclaim_busy = false;
        let mut saw_reclaim_busy = false;
        for _ in 0..4 {
            let outcome =
                invoke_low_watermark_reclaim(HUGE_PAGE_2M_PAGES.max(LOW_WATERMARK_RECLAIM_BATCH));
            if outcome.reclaimed_pages > 0 || outcome.busy {
                let _ = self.drain_all_pcp(cpu_limit);
                match alloc_once() {
                    Ok(pair) => return Ok(finish(pair)),
                    Err(AllocError::Exhausted) => {}
                    Err(err) => return Err(err),
                }
            }
            reclaim_busy = outcome.busy;
            if outcome.busy {
                saw_reclaim_busy = true;
                core::hint::spin_loop();
            } else if outcome.reclaimed_pages == 0 {
                if saw_reclaim_busy {
                    let _ = self.drain_all_pcp(cpu_limit);
                    match alloc_once() {
                        Ok(pair) => return Ok(finish(pair)),
                        Err(AllocError::Exhausted) => {}
                        Err(err) => return Err(err),
                    }
                }
                break;
            }
        }
        if reclaim_busy {
            let _ = self.drain_all_pcp(cpu_limit);
            match alloc_once() {
                Ok(pair) => return Ok(finish(pair)),
                Err(AllocError::Exhausted) => return Err(AllocError::Busy),
                Err(err) => return Err(err),
            }
        }

        crate::reclaim::request_kcompactd(HUGE_PAGE_2M_ORDER as u32);
        Err(AllocError::Exhausted)
    }

    fn try_alloc_2m_huge_as_order0_nonblocking_with<F>(
        &self,
        cpu_limit: usize,
        class: AllocClass,
        scrub_2m: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let res = self
            .try_with_buddy_locked(|guard| {
                let mut pcp_contended = false;
                let mut res = if self.watermark_allows_locked(guard, HUGE_PAGE_2M_PAGES, class) {
                    guard.try_alloc_2m_huge_as_order0()
                } else {
                    Err(AllocError::Exhausted)
                };
                if matches!(res, Err(AllocError::Exhausted)) {
                    pcp_contended =
                        self.drain_pcp_into_locked_zones(guard, cpu_limit, usize::MAX, usize::MAX);
                    if self.poisoned.load(Ordering::Acquire) {
                        self.sync_buddy_free_pages(guard);
                        return Err(AllocError::AllocatorPoisoned);
                    }
                    if self.watermark_allows_locked(guard, HUGE_PAGE_2M_PAGES, class) {
                        res = guard.try_alloc_2m_huge_as_order0();
                    } else {
                        res = Err(if pcp_contended {
                            AllocError::Busy
                        } else {
                            AllocError::Exhausted
                        });
                    }
                }
                if matches!(res, Err(AllocError::Exhausted)) && pcp_contended {
                    res = Err(AllocError::Busy);
                }
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                res
            })
            .unwrap_or(Err(AllocError::Busy));
        if matches!(res, Err(AllocError::Exhausted)) {
            crate::reclaim::request_kcompactd(HUGE_PAGE_2M_ORDER as u32);
        }
        let (frame, was_zeroed) = res?;
        if !was_zeroed {
            scrub_2m(frame);
        }
        Ok(frame)
    }

    fn try_alloc_order0_excluding_range_with<F>(
        &self,
        exclude_phys_start: u64,
        exclude_phys_end: u64,
        target_order: usize,
        scrub: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let res = self.with_buddy_locked(|guard| {
            let res = guard.try_alloc_order0_excluding_range(
                exclude_phys_start,
                exclude_phys_end,
                target_order,
            );
            self.sync_buddy_free_pages(guard);
            if matches!(
                res,
                Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
            ) {
                self.poisoned.store(true, Ordering::Release);
            }
            res
        });
        let (frame, was_zeroed) = res?;
        if !was_zeroed {
            scrub(frame);
        }
        Ok(frame)
    }

    /// Try to pop one pre-zeroed frame matching `node_ranges` from CPU `cpu`'s PCP
    /// magazine without blocking. Scans from the top of the bounded magazine down so
    /// frames for a bound node buried underneath another node's frames are still found.
    ///
    /// Returns `Ok(Some(frame))` on hit, `Ok(None)` when the magazine had no matching
    /// frame, `Err(AllocError::Busy)` if `cpu`'s magazine lock was contended, or
    /// `Err(AllocError::MetadataCorrupt)` if the frame's page-state CAS fails.
    fn try_pop_pcp_frame_for_ranges(
        &self,
        cpu: usize,
        node_ranges: &[(u64, u64)],
        allow_uma_wildcard: bool,
        class: AllocClass,
    ) -> Result<Option<PhysFrame>, AllocError> {
        if self.zone_count.load(Ordering::Acquire) == 0 {
            return Ok(None);
        }
        if node_ranges.is_empty() && !allow_uma_wildcard {
            return Ok(None);
        }
        if self.pcp[cpu].cached_count.load(Ordering::Acquire) == 0 {
            return Ok(None);
        }
        let popped = with_irqs_disabled(|| {
            let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                return Err(AllocError::Busy);
            };
            if mag.len == 0 || !self.watermark_allows_pcp_fast(class) {
                return Ok(None);
            }
            let mut match_idx = None;
            for idx in (0..mag.len).rev() {
                let phys = mag.frames[idx];
                let matches = if node_ranges.is_empty() {
                    allow_uma_wildcard
                } else {
                    node_ranges.iter().any(|&(s, e)| phys >= s && phys < e)
                };
                if matches {
                    match_idx = Some(idx);
                    break;
                }
            }
            let Some(idx) = match_idx else {
                return Ok(None);
            };
            let phys = mag.frames[idx];
            let last = mag.len - 1;
            mag.frames[idx] = mag.frames[last];
            mag.len = last;
            self.pcp[cpu].cached_count.fetch_sub(1, Ordering::AcqRel);
            let prev_hits = self.pcp[cpu].hits.load(Ordering::Relaxed);
            self.pcp[cpu]
                .hits
                .store(prev_hits.wrapping_add(1), Ordering::Relaxed);
            Ok(Some(phys))
        })?;

        let Some(phys) = popped else {
            return Ok(None);
        };
        let Ok((slot, _)) = self.state_slot_for_phys(phys) else {
            self.mark_poisoned();
            return Err(AllocError::MetadataCorrupt);
        };
        match slot.compare_exchange(
            PAGE_PCP_CACHED,
            PAGE_ALLOC_ORDER0,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(Some(PhysFrame::containing_address(PhysAddr::new(phys)))),
            Err(_) => {
                self.mark_poisoned();
                Err(AllocError::MetadataCorrupt)
            }
        }
    }

    fn try_alloc_order0_excluding_range_on_node_with<F>(
        &self,
        exclude_phys_start: u64,
        exclude_phys_end: u64,
        target_order: usize,
        node: u16,
        scrub: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let mut ranges = [(0u64, 0u64); crate::numa::MAX_NUMA_MEM_RANGES];
        let range_cnt = crate::numa::phys_ranges_for_node(node, &mut ranges);
        let node_ranges = &ranges[..range_cnt];
        if node_ranges.is_empty() {
            if crate::numa::has_mem_ranges() || node != 0 {
                return Err(AllocError::Exhausted);
            }
            return self.try_alloc_order0_excluding_range_with(
                exclude_phys_start,
                exclude_phys_end,
                target_order,
                scrub,
            );
        }
        let res = self.with_buddy_locked(|guard| {
            let res = guard.try_alloc_order0_excluding_range_for_node(
                exclude_phys_start,
                exclude_phys_end,
                target_order,
                node_ranges,
            );
            self.sync_buddy_free_pages(guard);
            if matches!(
                res,
                Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
            ) {
                self.poisoned.store(true, Ordering::Release);
            }
            res
        });
        let (frame, was_zeroed) = res?;
        if !was_zeroed {
            scrub(frame);
        }
        Ok(frame)
    }

    fn try_alloc_zeroed_order0_on_node_with<F>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        node: u16,
        nonblocking: bool,
        class: AllocClass,
        scrub: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let mut ranges = [(0u64, 0u64); crate::numa::MAX_NUMA_MEM_RANGES];
        let range_cnt = crate::numa::phys_ranges_for_node(node, &mut ranges);
        let node_ranges = &ranges[..range_cnt];
        let allow_uma_wildcard = !crate::numa::has_mem_ranges() && node == 0;
        self.try_alloc_zeroed_order0_for_node_ranges_with(
            cpu_id,
            cpu_limit,
            node,
            node_ranges,
            allow_uma_wildcard,
            nonblocking,
            class,
            scrub,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_alloc_zeroed_order0_for_node_ranges_with<F>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        node: u16,
        node_ranges: &[(u64, u64)],
        allow_uma_wildcard: bool,
        nonblocking: bool,
        class: AllocClass,
        scrub: F,
    ) -> Result<PhysFrame, AllocError>
    where
        F: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        // Fail closed immediately for a memoryless NUMA node on a multi-node topology.
        if node_ranges.is_empty() && !allow_uma_wildcard {
            return Err(AllocError::Exhausted);
        }

        let local_cpu = cpu_id % self.pcp.len();
        let mut saw_pcp_busy = false;

        // Fast path: scan this CPU's pre-zeroed PCP magazine for any frame residing
        // in `node`'s physical ranges without touching the global buddy lock.
        if self.watermark_allows_pcp_fast(class) {
            match self.try_pop_pcp_frame_for_ranges(
                local_cpu,
                node_ranges,
                allow_uma_wildcard,
                class,
            ) {
                Ok(Some(frame)) => return Ok(frame),
                Ok(None) => {}
                Err(AllocError::Busy) => saw_pcp_busy = true,
                Err(err) => return Err(err),
            }
        }

        let attempt = || -> Result<(PhysFrame, bool), AllocError> {
            let run = |guard: &mut BuddyZoneSet| {
                let mut pcp_contended = false;
                let mut res = if self.watermark_allows_locked(guard, 1, class) {
                    guard.try_alloc_order0_on_node(node, node_ranges, allow_uma_wildcard)
                } else {
                    Err(AllocError::Exhausted)
                };
                if nonblocking && matches!(res, Err(AllocError::Exhausted)) {
                    pcp_contended =
                        self.drain_pcp_into_locked_zones(guard, cpu_limit, usize::MAX, usize::MAX);
                    if self.poisoned.load(Ordering::Acquire) {
                        self.sync_buddy_free_pages(guard);
                        return Err(AllocError::AllocatorPoisoned);
                    }
                    if self.watermark_allows_locked(guard, 1, class) {
                        res = guard.try_alloc_order0_on_node(node, node_ranges, allow_uma_wildcard);
                    }
                }
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                if matches!(res, Err(AllocError::Exhausted)) && pcp_contended {
                    return Err(AllocError::Busy);
                }
                res
            };
            if nonblocking {
                self.try_with_buddy_locked(run)
                    .unwrap_or(Err(AllocError::Busy))
            } else {
                self.with_buddy_locked(run)
            }
        };

        let mut res = attempt();
        if matches!(res, Err(AllocError::Exhausted)) {
            if !nonblocking {
                // Blocking path (e.g. cross-node migration): drain all CPUs' PCP
                // magazines back to buddy and retry once before declaring exhaustion.
                let drained = self.drain_all_pcp(cpu_limit);
                if drained > 0 {
                    res = attempt();
                }
            } else if self.watermark_allows_pcp_fast(class) {
                // Non-blocking #PF path: frames for the bound node may sit inside
                // another CPU's PCP magazine (or our own magazine if it was busy).
                // Scan all CPUs' magazines non-blockingly before reporting Exhausted;
                // if any magazine was contended, return Busy so #PF retries cleanly
                // instead of raising a false fatal OutOfMemory.
                let limit = cpu_limit.clamp(1, self.pcp.len());
                for other_cpu in 0..limit {
                    if other_cpu == local_cpu && !saw_pcp_busy {
                        continue;
                    }
                    if !self.watermark_allows_pcp_fast(class) {
                        break;
                    }
                    match self.try_pop_pcp_frame_for_ranges(
                        other_cpu,
                        node_ranges,
                        allow_uma_wildcard,
                        class,
                    ) {
                        Ok(Some(frame)) => return Ok(frame),
                        Ok(None) => {}
                        Err(AllocError::Busy) => saw_pcp_busy = true,
                        Err(err) => return Err(err),
                    }
                }
                if saw_pcp_busy {
                    return Err(AllocError::Busy);
                }
            }
        }
        let (frame, was_zeroed) = res?;
        if !was_zeroed {
            scrub(frame);
        }
        Ok(frame)
    }

    fn try_alloc_below_with(
        &self,
        order: usize,
        max_phys_exclusive: u64,
        cpu_limit: usize,
        class: AllocClass,
    ) -> Result<PhysFrame, AllocError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let needed = 1usize
            .checked_shl(order as u32)
            .ok_or(AllocError::InvalidOrder)?;
        let alloc_once = || -> Result<PhysFrame, AllocError> {
            self.with_buddy_locked(|guard| {
                if !self.watermark_allows_locked(guard, needed, class) {
                    return Err(AllocError::Exhausted);
                }
                let res = guard.try_alloc_pages_below(order, max_phys_exclusive);
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                res
            })
        };
        match alloc_once() {
            Ok(frame) => Ok(frame),
            Err(AllocError::Exhausted) => {
                let _ = self.drain_all_pcp(cpu_limit);
                alloc_once()
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(test)]
    fn try_free_order0_with<FRef, FScrub>(
        &self,
        frame: PhysFrame,
        cpu_id: usize,
        read_refcount: FRef,
        scrub: FScrub,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(usize) -> u32,
        FScrub: Fn(PhysFrame),
    {
        self.try_free_order0_with_phys(frame, cpu_id, |_, idx| read_refcount(idx), scrub)
    }

    fn try_free_order0_with_phys<FRef, FScrub>(
        &self,
        frame: PhysFrame,
        cpu_id: usize,
        read_refcount: FRef,
        scrub: FScrub,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
        FScrub: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(FreeError::AllocatorPoisoned);
        }
        let addr = frame.start_address().as_u64();
        let (slot, idx) = self.state_slot_for_phys(addr)?;

        // Invariant S1 circuit-breaker: refuse freeing any frame whose COW or
        // shared-anonymous `PAGE_REF_COUNT` slot is still non-zero.
        if read_refcount(addr, idx) != 0 {
            self.stat_refcount_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(FreeError::PageStillReferenced);
        }

        // Lock-free atomic state claim: proves `frame` is a live order-0 block
        // (rejecting double-free, partial free of order > 0, interior tails,
        // and reserved pages without taking the global buddy lock).
        if let Err(old) = slot.compare_exchange(
            PAGE_ALLOC_ORDER0,
            PAGE_PCP_CACHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            if self.poisoned.load(Ordering::Acquire) {
                return Err(FreeError::AllocatorPoisoned);
            }
            if old == PAGE_RESERVED {
                return Err(FreeError::ReservedPage);
            }
            if is_free_page_state(old)
                || old == PAGE_PCP_CACHED
                || decode_allocation_tail(old).is_some()
            {
                return Err(FreeError::NotAllocationStart);
            }
            if let Some(recorded_order) = decode_allocation_start(old) {
                if recorded_order != 0 {
                    return Err(FreeError::OrderMismatch);
                }
            }
            return Err(FreeError::NotAllocationStart);
        }

        // Frame is now exclusively owned (`PAGE_PCP_CACHED`) and not yet
        // visible to PCP or buddy allocators, with no buddy lock held:
        // reconcile sticky rmap overflow and any residual anon metadata
        // before scrubbing and publishing.
        if self.clear_rmap_on_free.load(Ordering::Acquire) {
            crate::rmap::rmap_reconcile_frame_on_free(addr, 1);
        }

        // Invariant S2: zero all 4096 bytes after claiming exclusive ownership
        // (`PAGE_PCP_CACHED`) and before exposing the frame to PCP or buddy.
        scrub(frame);

        let cpu = cpu_id % self.pcp.len();
        let mut drain_buf = [0u64; PCP_DRAIN_BATCH];
        let mut drained_count = 0usize;
        let cached = with_irqs_disabled(|| {
            let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                return false;
            };
            if mag.len >= PCP_HIGH_WATERMARK {
                let start = mag.len - PCP_DRAIN_BATCH;
                drain_buf.copy_from_slice(&mag.frames[start..mag.len]);
                mag.len = start;
                drained_count = PCP_DRAIN_BATCH;
            }
            let idx = mag.len;
            mag.frames[idx] = addr;
            mag.len = idx + 1;
            self.pcp[cpu].cached_count.fetch_add(1, Ordering::AcqRel);
            let prev_frees = self.pcp[cpu].frees_cached.load(Ordering::Relaxed);
            self.pcp[cpu]
                .frees_cached
                .store(prev_frees.wrapping_add(1), Ordering::Relaxed);
            true
        });

        if !cached {
            // Contended with a remote `drain_all_pcp`: return directly to buddy.
            // `frame` was never added to `cached_count`.
            let one = [addr];
            self.return_pcp_frames_to_buddy(cpu, &one, false);
            return Ok(());
        }

        if drained_count > 0 {
            self.stat_drains.fetch_add(1, Ordering::Relaxed);
            self.return_pcp_frames_to_buddy(cpu, &drain_buf[..drained_count], true);
        }
        Ok(())
    }

    #[cfg(test)]
    fn try_free_multi_with<FRef>(
        &self,
        frame: PhysFrame,
        order: usize,
        read_refcount: FRef,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(usize) -> u32,
    {
        self.try_free_multi_impl(frame, order, |_, idx| read_refcount(idx), false)
    }

    fn try_free_multi_with_phys<FRef>(
        &self,
        frame: PhysFrame,
        order: usize,
        read_refcount: FRef,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
    {
        self.try_free_multi_impl(frame, order, read_refcount, false)
    }

    fn try_alloc_pages_nonblocking_no_oom(
        &self,
        order: usize,
        min_free_after: usize,
    ) -> Result<PhysFrame, AllocError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let pages = 1usize
            .checked_shl(order as u32)
            .ok_or(AllocError::InvalidOrder)?;
        let class = effective_alloc_class(AllocClass::Kernel);
        self.try_with_buddy_locked(|guard| {
            if self.poisoned.load(Ordering::Acquire) {
                guard.mark_all_poisoned();
                return Err(AllocError::AllocatorPoisoned);
            }
            let effective_floor =
                min_free_after.max(class.reserve_pages(self.min_watermark_pages()));
            if effective_floor > 0
                && Self::buddy_free_pages_locked(guard) < effective_floor.saturating_add(pages)
            {
                return Err(AllocError::Exhausted);
            }
            let res = guard.try_alloc_pages(order);
            self.sync_buddy_free_pages(guard);
            if matches!(
                res,
                Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
            ) {
                self.poisoned.store(true, Ordering::Release);
            }
            res
        })
        .unwrap_or(Err(AllocError::Busy))
    }

    /// Wait for `self.buddy` cleanly across ordinary IRQ-masked allocator holds
    /// (`buddy_holder_cpu == u32::MAX`), returning `Err(AllocError::Busy)`
    /// immediately if a `try_with_allocator` closure currently holds `self.buddy`
    /// (preventing any AB-BA deadlock with `RmapShard`/`flush_lock` while
    /// eliminating spurious `Busy` drops under sustained ordinary buddy traffic).
    fn try_alloc_pages_wait_unless_try_with_allocator_no_oom(
        &self,
        order: usize,
    ) -> Result<PhysFrame, AllocError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let pages = 1usize
            .checked_shl(order as u32)
            .ok_or(AllocError::InvalidOrder)?;
        let class = effective_alloc_class(AllocClass::Kernel);
        loop {
            if let Some(res) = self.try_with_buddy_locked(|guard| {
                if self.poisoned.load(Ordering::Acquire) {
                    guard.mark_all_poisoned();
                    return Err(AllocError::AllocatorPoisoned);
                }
                if !self.watermark_allows_locked(guard, pages, class) {
                    return Err(AllocError::Exhausted);
                }
                let res = guard.try_alloc_pages(order);
                self.sync_buddy_free_pages(guard);
                if matches!(
                    res,
                    Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
                ) {
                    self.poisoned.store(true, Ordering::Release);
                }
                res
            }) {
                return res;
            }
            if self.buddy_holder_cpu.load(Ordering::Acquire) != u32::MAX {
                return Err(AllocError::Busy);
            }
            core::hint::spin_loop();
        }
    }

    fn try_alloc_pages_blocking_no_oom(&self, order: usize) -> Result<PhysFrame, AllocError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let pages = 1usize
            .checked_shl(order as u32)
            .ok_or(AllocError::InvalidOrder)?;
        let class = effective_alloc_class(AllocClass::Kernel);
        self.with_buddy_locked(|guard| {
            if self.poisoned.load(Ordering::Acquire) {
                guard.mark_all_poisoned();
                return Err(AllocError::AllocatorPoisoned);
            }
            if !self.watermark_allows_locked(guard, pages, class) {
                return Err(AllocError::Exhausted);
            }
            let res = guard.try_alloc_pages(order);
            self.sync_buddy_free_pages(guard);
            if matches!(
                res,
                Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned)
            ) {
                self.poisoned.store(true, Ordering::Release);
            }
            res
        })
    }

    fn try_free_multi_nonblocking_with_phys<FRef>(
        &self,
        frame: PhysFrame,
        order: usize,
        read_refcount: FRef,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
    {
        self.try_free_multi_impl(frame, order, read_refcount, true)
    }

    fn try_free_multi_impl<FRef>(
        &self,
        frame: PhysFrame,
        order: usize,
        read_refcount: FRef,
        nonblocking: bool,
    ) -> Result<(), FreeError>
    where
        FRef: Fn(u64, usize) -> u32,
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(FreeError::AllocatorPoisoned);
        }
        if order >= ORDER_COUNT {
            return Err(FreeError::OrderTooLarge);
        }
        let addr = frame.start_address().as_u64();
        let pages = 1usize << order;
        let phase1 = |guard: &mut BuddyZoneSet| -> Result<bool, FreeError> {
            match guard.try_claim_pages_for_reconcile(frame, order, nonblocking, &read_refcount) {
                Ok(true) => Ok(true),
                Ok(false) => {
                    let res = guard.try_free_pages(frame, order);
                    self.sync_buddy_free_pages(guard);
                    if let Err(err) = res {
                        if err.is_metadata_corruption() {
                            self.poisoned.store(true, Ordering::Release);
                        }
                    }
                    res.map(|()| false)
                }
                Err(err) => {
                    if err == FreeError::PageStillReferenced {
                        self.stat_refcount_rejections
                            .fetch_add(1, Ordering::Relaxed);
                    } else if err.is_metadata_corruption() {
                        self.poisoned.store(true, Ordering::Release);
                    }
                    Err(err)
                }
            }
        };
        let claimed_for_reconcile = if nonblocking {
            // Strictly nonblocking: never spins on a second buddy lock or
            // rmap/LRU lock. Dirty ranges are rejected as `Busy` inside
            // `phase1` before mutating any state.
            self.try_with_buddy_locked(phase1)
                .unwrap_or(Err(FreeError::Busy))?
        } else {
            self.with_buddy_locked(phase1)?
        };
        if !claimed_for_reconcile {
            return Ok(());
        }

        // Phase 2 (blocking only): `self.buddy` is NOT held and every page in
        // `[addr, addr + pages * 4096)` is exclusively owned in `PAGE_FREEING`.
        // Reconcile `KERNEL_RMAP` (including `overflow_cache`), `GLOBAL_LRU`,
        // and `ANON_MAPCOUNT` cleanly without any `GLOBAL_BUDDY -> RmapShard/LRU`
        // lock-order inversion.
        crate::rmap::rmap_reconcile_frame_on_free(addr, pages);

        // Phase 3: Re-acquire `self.buddy` to coalesce and expose the cleanly
        // reconciled block.
        self.with_buddy_locked(|guard| {
            let res = guard.try_finish_free_claimed_pages(frame, order);
            self.sync_buddy_free_pages(guard);
            if let Err(err) = res {
                if err.is_metadata_corruption() {
                    self.poisoned.store(true, Ordering::Release);
                }
            }
            res
        })
    }

    fn total_cached_pages(&self) -> usize {
        self.pcp
            .iter()
            .map(|slot| slot.cached_count.load(Ordering::Acquire))
            .sum()
    }

    fn stats(&self) -> Option<AllocatorStats> {
        self.with_buddy_locked(|guard| {
            let cached = self.total_cached_pages();
            let mut s = guard.stats()?;
            // Invariant S3: `buddy.free_pages + sum(pcp[c].cached_count)` is exact
            // under the buddy lock (refill and drain update both together inside it).
            s.free_pages = s.free_pages.saturating_add(cached).min(s.total_pages);
            s.used_pages = s.total_pages.saturating_sub(s.free_pages);
            Some(s)
        })
    }

    /// Fast capacity check for lazy `mmap` overcommit admission without running
    /// `calculate_fragmentation()` or scanning all 64 PCP slots when the global
    /// buddy zones already have at least `required` free pages.
    fn has_at_least_free_pages(&self, required: usize) -> bool {
        // Lock-free fast path when buddy free pages comfortably exceed the
        // requested size (headroom absorbs concurrent PCP refills without
        // acquiring the global buddy lock). Falls back to exact locked check
        // near OOM or before allocator initialization.
        const LOCKFREE_FREE_HEADROOM_PAGES: usize = 512;
        if let Some(threshold) = required.checked_add(LOCKFREE_FREE_HEADROOM_PAGES) {
            if self.buddy_free_pages.load(Ordering::Acquire) >= threshold {
                return true;
            }
        }
        self.with_buddy_locked(|guard| {
            let Some((free_pages, total_pages)) = guard.free_and_total_pages() else {
                return true;
            };
            if free_pages >= required {
                return true;
            }
            let total_free = free_pages
                .saturating_add(self.total_cached_pages())
                .min(total_pages);
            total_free >= required
        })
    }

    /// Integer-only `(free_pages, total_pages)` snapshot (including PCP cached pages)
    /// without running `calculate_fragmentation()` floating-point math.
    fn free_and_total_pages_with_pcp(&self) -> Option<(usize, usize)> {
        self.with_buddy_locked(|guard| {
            let (free_pages, total_pages) = guard.free_and_total_pages()?;
            let total_free = free_pages
                .saturating_add(self.total_cached_pages())
                .min(total_pages);
            Some((total_free, total_pages))
        })
    }

    /// Lock-free approximate `(free_pages, total_pages)` for `sysinfo(2)`
    /// (zero `self.buddy.lock()`, scans only online CPUs' PCP counts).
    #[inline]
    fn free_and_total_pages_fast(&self) -> Option<(usize, usize)> {
        let total_pages = self.buddy_total_pages.load(Ordering::Acquire);
        if total_pages == 0 {
            return None;
        }
        let buddy_free = self.buddy_free_pages.load(Ordering::Acquire);
        let online = cpu_local::num_online_cpus().clamp(1, self.pcp.len());
        let mut cached = 0usize;
        for slot in &self.pcp[..online] {
            cached = cached.saturating_add(slot.cached_count.load(Ordering::Relaxed));
        }
        Some((
            buddy_free.saturating_add(cached).min(total_pages),
            total_pages,
        ))
    }

    fn pcp_stats(&self) -> PcpStats {
        let mut hits = 0u64;
        let mut frees_cached = 0u64;
        let mut cached_pages = 0usize;
        for slot in &self.pcp {
            hits = hits.wrapping_add(slot.hits.load(Ordering::Relaxed));
            frees_cached = frees_cached.wrapping_add(slot.frees_cached.load(Ordering::Relaxed));
            cached_pages = cached_pages.saturating_add(slot.cached_count.load(Ordering::Acquire));
        }
        PcpStats {
            hits,
            misses: self.stat_misses.load(Ordering::Relaxed),
            refills: self.stat_refills.load(Ordering::Relaxed),
            drains: self.stat_drains.load(Ordering::Relaxed),
            frees_cached,
            cross_cpu_drains: self.stat_cross_cpu_drains.load(Ordering::Relaxed),
            refcount_rejections: self.stat_refcount_rejections.load(Ordering::Relaxed),
            cached_pages,
        }
    }

    /// Issue #109 rollup audit (ASTRA-3): Non-blocking fault-safe borrow of the
    /// underlying [`BuddyAllocator`] with bounded PCP recovery.
    ///
    /// Fault allocators (`handle_shared_anonymous_fault`, `try_grow_user_stack`,
    /// `map_hold` spare staging) call this directly on `BuddyAllocator`. If the
    /// buddy is low/empty while order-0 frames are cached in PCP magazines,
    /// drain any uncontended magazines back into `allocator` using strictly
    /// non-blocking `try_lock` (preserving deadlock freedom because no path
    /// holds a PCP magazine lock while acquiring `buddy`). If magazines were
    /// contended and buddy remains below `PCP_REFILL_BATCH`, fail closed with
    /// `None` (`Busy`/`EAGAIN`) rather than reporting spurious `ENOMEM`.
    /// Non-blocking bounded PCP recovery while `allocator` is held under
    /// Drain all CPUs' PCP magazines into `zones` without blocking while
    /// holding `self.buddy`. Skips draining when `zones.total_free_pages() >= skip_above`
    /// or no PCP frames are cached. Returns `true` when contention or in-flight
    /// PCP pages remain while `zones.total_free_pages() < busy_below`, signaling
    /// the caller to fail closed with `None`/`Busy`.
    fn drain_pcp_into_locked_zones(
        &self,
        zones: &mut BuddyZoneSet,
        cpu_limit: usize,
        skip_above: usize,
        busy_below: usize,
    ) -> bool {
        if zones.total_free_pages() >= skip_above || self.total_cached_pages() == 0 {
            return false;
        }
        const MAX_CHUNKS_PER_CPU: usize = PCP_HIGH_WATERMARK.div_ceil(PCP_STACK_CHUNK);
        let limit = core::cmp::min(cpu_limit, self.pcp.len());
        let mut buf = [0u64; PCP_STACK_CHUNK];
        let mut total_drained = 0usize;
        let mut saw_contention = false;

        for cpu in 0..limit {
            if self.pcp[cpu].cached_count.load(Ordering::Acquire) == 0 {
                continue;
            }
            for _ in 0..MAX_CHUNKS_PER_CPU {
                let drained = with_irqs_disabled(|| {
                    let Some(mut mag) = self.pcp[cpu].lock.try_lock() else {
                        return None;
                    };
                    let n = mag.len.min(PCP_STACK_CHUNK);
                    if n > 0 {
                        let start = mag.len - n;
                        buf[..n].copy_from_slice(&mag.frames[start..mag.len]);
                        mag.len = start;
                    }
                    Some(n)
                });
                match drained {
                    None => {
                        saw_contention = true;
                        break;
                    }
                    Some(0) => break,
                    Some(n) => {
                        self.pcp[cpu].cached_count.fetch_sub(n, Ordering::AcqRel);
                        for &phys in &buf[..n] {
                            let frame = PhysFrame::containing_address(PhysAddr::new(phys));
                            if let Err(err) = zones.try_free_pcp_page(frame) {
                                if err.is_metadata_corruption() {
                                    self.poisoned.store(true, Ordering::Release);
                                }
                                kprintln!("[buddy][pcp] fault drain return failed: {:?}", err);
                            }
                        }
                        total_drained += n;
                    }
                }
            }
        }

        if total_drained > 0 {
            self.stat_cross_cpu_drains.fetch_add(1, Ordering::Relaxed);
        }
        (saw_contention || self.total_cached_pages() > 0) && zones.total_free_pages() < busy_below
    }

    fn try_alloc_order0_nonblocking_with<FScrub>(
        &self,
        cpu_id: usize,
        cpu_limit: usize,
        scrub: FScrub,
        class: AllocClass,
    ) -> Result<PhysFrame, AllocError>
    where
        FScrub: Fn(PhysFrame),
    {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(AllocError::AllocatorPoisoned);
        }
        let cpu = cpu_id % self.pcp.len();
        if self.zone_count.load(Ordering::Acquire) > 0 && self.watermark_allows_pcp_fast(class) {
            let popped = with_irqs_disabled(|| {
                let mut mag = self.pcp[cpu].lock.try_lock()?;
                if mag.len == 0 || !self.watermark_allows_pcp_fast(class) {
                    return None;
                }
                mag.len -= 1;
                let idx = mag.len;
                let phys = mag.frames[idx];
                self.pcp[cpu].cached_count.fetch_sub(1, Ordering::AcqRel);
                let prev_hits = self.pcp[cpu].hits.load(Ordering::Relaxed);
                self.pcp[cpu]
                    .hits
                    .store(prev_hits.wrapping_add(1), Ordering::Relaxed);
                Some(phys)
            });
            if let Some(phys) = popped {
                let Ok((slot, _)) = self.state_slot_for_phys(phys) else {
                    self.mark_poisoned();
                    return Err(AllocError::MetadataCorrupt);
                };
                match slot.compare_exchange(
                    PAGE_PCP_CACHED,
                    PAGE_ALLOC_ORDER0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Ok(PhysFrame::containing_address(PhysAddr::new(phys))),
                    Err(_) => {
                        self.mark_poisoned();
                        return Err(AllocError::MetadataCorrupt);
                    }
                }
            }
        }

        let res = match self.try_with_allocator_with_reserves_impl(
            cpu_limit,
            class,
            false,
            |alloc, reserves| {
                let zone_reserve = reserves.for_class(class);
                if alloc.free_pages < zone_reserve.saturating_add(1) {
                    return Err(AllocError::Exhausted);
                }
                alloc.try_alloc_pages(0)
            },
        ) {
            None => return Err(AllocError::Busy),
            Some(res) => res,
        };
        match res {
            Ok(frame) => {
                scrub(frame);
                Ok(frame)
            }
            Err(err) => {
                if matches!(
                    err,
                    AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned
                ) {
                    self.mark_poisoned();
                }
                Err(err)
            }
        }
    }

    fn try_with_allocator_with<T, F>(&self, cpu_limit: usize, f: F) -> Option<T>
    where
        F: FnOnce(&mut BuddyAllocator) -> T,
    {
        self.try_with_allocator_with_reserves_impl(
            cpu_limit,
            AllocClass::Emergency,
            false,
            |allocator, _| f(allocator),
        )
    }

    /// Acquire the global buddy lock non-blockingly (with IRQs disabled),
    /// drain PCP caches, pre-warm per-CPU LRU reserves when `prewarm_lru` is
    /// set, pick the best zone, and pass both the zone allocator and the exact
    /// per-zone `User`/`Kernel` reserve floors
    /// (`global_reserve.saturating_sub(other_zones_free)`).
    fn try_with_allocator_with_reserves<T, F>(
        &self,
        cpu_limit: usize,
        class: AllocClass,
        f: F,
    ) -> Option<T>
    where
        F: FnOnce(&mut BuddyAllocator, ZoneReserves) -> T,
    {
        self.try_with_allocator_with_reserves_impl(cpu_limit, class, true, f)
    }

    fn try_with_allocator_with_reserves_impl<T, F>(
        &self,
        cpu_limit: usize,
        class: AllocClass,
        prewarm_lru: bool,
        f: F,
    ) -> Option<T>
    where
        F: FnOnce(&mut BuddyAllocator, ZoneReserves) -> T,
    {
        struct BuddyHolderGuard<'a>(&'a core::sync::atomic::AtomicU32);
        impl Drop for BuddyHolderGuard<'_> {
            fn drop(&mut self) {
                self.0.store(u32::MAX, Ordering::Release);
            }
        }

        // Keep `f` in a single `Option<F>` slot (never moved through a generic
        // `FirstPass<T, F>` return enum or duplicated across two call sites)
        // and keep pre-warming/teardown in non-generic `#[inline(never)]`
        // helpers so `#PF` callers stay well inside the 32 KiB kernel stack.
        let mut f_opt = Some(f);
        let mut retried = false;
        loop {
            let mut needs_reclaim = false;
            let out = with_irqs_disabled(|| {
                let Some(mut guard) = self.buddy.try_lock() else {
                    return None;
                };
                if guard.is_empty() {
                    return None;
                }
                let min_wm = self.min_watermark_pages();
                let global_reserve = class.reserve_pages(min_wm);
                let skip_above = global_reserve.saturating_add(PCP_HIGH_WATERMARK);
                let busy_below = global_reserve.saturating_add(PCP_REFILL_BATCH);
                if !self.poisoned.load(Ordering::Acquire) {
                    if self
                        .drain_pcp_into_locked_zones(&mut guard, cpu_limit, skip_above, busy_below)
                    {
                        return None;
                    }
                    if !retried
                        && guard.total_free_pages() < busy_below
                        && oom_killer::has_transient_cache_reclaim()
                    {
                        needs_reclaim = true;
                        return None;
                    }
                }
                let reserves =
                    self.prepare_locked_zone_set(&mut guard, min_wm, busy_below, prewarm_lru)?;
                let allocator = guard.best_zone_mut()?;
                // Publish `buddy_holder_cpu` strictly AFTER reserve pre-warming
                // has completed so concurrent IRQ-disabled LRU drains never
                // observe `Busy` before reserves are populated.
                let _holder = if prewarm_lru {
                    self.buddy_holder_cpu
                        .store(cpu_local::current_cpu_id() as u32, Ordering::Release);
                    Some(BuddyHolderGuard(&self.buddy_holder_cpu))
                } else {
                    None
                };
                let out = (f_opt.take().unwrap())(allocator, reserves);
                let zone_poisoned = allocator.poisoned;
                drop(_holder);
                self.finish_locked_zone_set(&mut guard, zone_poisoned);
                Some(out)
            });
            if !needs_reclaim {
                return out;
            }
            retried = true;
            let reclaim = oom_killer::reclaim_transient_caches_nonblocking();
            if reclaim.busy {
                return None;
            }
        }
    }

    fn try_with_allocator_with_reserve<T, F>(
        &self,
        cpu_limit: usize,
        class: AllocClass,
        f: F,
    ) -> Option<T>
    where
        F: FnOnce(&mut BuddyAllocator, usize) -> T,
    {
        self.try_with_allocator_with_reserves(cpu_limit, class, |allocator, reserves| {
            f(allocator, reserves.for_class(class))
        })
    }

    #[inline(never)]
    fn prepare_locked_zone_set(
        &self,
        guard: &mut BuddyZoneSet,
        min_wm: usize,
        #[allow(unused_variables)] busy_below: usize,
        prewarm_lru: bool,
    ) -> Option<ZoneReserves> {
        // Propagate pool-level poisoning to every zone without returning `None`,
        // so fault callers receive a terminal `AllocatorPoisoned` error from the
        // callback instead of mistaking permanent poisoning for transient `Busy`.
        if self.poisoned.load(Ordering::Acquire) {
            guard.mark_all_poisoned();
        }

        #[cfg(not(feature = "host_harness"))]
        if prewarm_lru
            && !self.poisoned.load(Ordering::Acquire)
            && crate::reclaim::lru_reserve_needs_prewarm()
        {
            self.prewarm_lru_reserve_locked(guard, min_wm, busy_below);
        }

        let total_free = guard.total_free_pages();
        let allocator = guard.best_zone_mut()?;
        let other_zones_free = total_free.saturating_sub(allocator.free_pages);
        Some(ZoneReserves::from_global(min_wm, other_zones_free))
    }

    #[cfg(not(feature = "host_harness"))]
    #[inline(never)]
    fn prewarm_lru_reserve_locked(
        &self,
        guard: &mut BuddyZoneSet,
        min_wm: usize,
        busy_below: usize,
    ) {
        let free_pages = guard.total_free_pages();
        let low_wm = low_watermark_pages();
        // Never allow LRU prewarming to pull global free pages below either
        // the kernel watermark reserve or the caller's `busy_below` floor
        // (so PCP contention discounted before prewarming can never become
        // a false `Exhausted` after prewarming).
        let prewarm_floor = effective_alloc_class(AllocClass::Kernel)
            .reserve_pages(min_wm)
            .max(busy_below);
        crate::reclaim::prewarm_lru_reserve_with(
            free_pages,
            low_wm,
            prewarm_floor,
            |op| match op {
                crate::reclaim::LruPrewarmOp::Alloc(pages) => {
                    if self.poisoned.load(Ordering::Acquire)
                        || pages == 0
                        || !pages.is_power_of_two()
                        || Self::buddy_free_pages_locked(guard)
                            < prewarm_floor.saturating_add(pages)
                    {
                        return None;
                    }
                    let order = pages.trailing_zeros() as usize;
                    if order >= ORDER_COUNT {
                        return None;
                    }
                    match guard.try_alloc_pages(order) {
                        Ok(frame) => Some(frame),
                        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
                            self.poisoned.store(true, Ordering::Release);
                            None
                        }
                        Err(_) => None,
                    }
                }
                crate::reclaim::LruPrewarmOp::Free(frame, pages) => {
                    if pages > 0 && pages.is_power_of_two() {
                        let order = pages.trailing_zeros() as usize;
                        if order < ORDER_COUNT {
                            if let Err(err) = guard.try_free_pages(frame, order) {
                                if err.is_metadata_corruption() {
                                    self.poisoned.store(true, Ordering::Release);
                                }
                            }
                        }
                    }
                    None
                }
            },
        );
        if self.poisoned.load(Ordering::Acquire) {
            guard.mark_all_poisoned();
        }
        self.sync_buddy_free_pages(guard);
    }

    #[inline(never)]
    fn finish_locked_zone_set(&self, guard: &mut BuddyZoneSet, zone_poisoned: bool) {
        if zone_poisoned {
            self.poisoned.store(true, Ordering::Release);
            guard.mark_all_poisoned();
        }
        self.sync_buddy_free_pages(guard);
    }

    /// Compute `(usable_total_pages, free_pages)` for NUMA `node` while holding
    /// `self.buddy` (with interrupts disabled) only for O(MAX_BUDDY_ZONES)
    /// metadata snapshotting; any partial-overlap per-page `AtomicU8` scan
    /// runs outside the lock with interrupts enabled.
    fn node_page_counts(
        &self,
        node: u16,
        ranges: &[(u64, u64)],
        allow_uma_wildcard: bool,
    ) -> (usize, usize) {
        if ranges.is_empty() {
            if !allow_uma_wildcard || node != 0 {
                return (0, 0);
            }
            return self.with_buddy_locked(|guard| {
                let mut total = 0usize;
                let mut free = 0usize;
                for z in guard.zones[..guard.len].iter().flatten() {
                    if z.numa_node == 0 {
                        total =
                            total.saturating_add(z.total_pages.saturating_sub(z.reserved_pages));
                        free = free.saturating_add(z.free_pages);
                    }
                }
                (total, free)
            });
        }

        let mut zone_meta = [(0u64, 0usize, 0usize, 0usize); MAX_BUDDY_ZONES];
        let mut zone_states: [Option<PageStateStore>; MAX_BUDDY_ZONES] =
            [const { None }; MAX_BUDDY_ZONES];
        let zone_len = self.with_buddy_locked(|guard| {
            let mut n = 0usize;
            for z in guard.zones[..guard.len].iter().flatten() {
                zone_meta[n] = (
                    z.base_addr.as_u64(),
                    z.total_pages,
                    z.total_pages.saturating_sub(z.reserved_pages),
                    z.free_pages,
                );
                zone_states[n] = Some(z.page_state.clone());
                n += 1;
            }
            n
        });

        let mut total = 0usize;
        let mut free = 0usize;
        for idx in 0..zone_len {
            let (z_start, z_pages, z_usable, z_free) = zone_meta[idx];
            if z_pages == 0 {
                continue;
            }
            let z_bytes = (z_pages as u64).saturating_mul(PAGE_SIZE as u64);
            let z_end = z_start.saturating_add(z_bytes);
            let states: &[AtomicU8] = match zone_states[idx].as_deref() {
                Some(s) => s,
                None => continue,
            };
            let scan_pages = z_pages.min(states.len());
            for &(r_start, r_end) in ranges {
                if r_start >= r_end || r_end <= z_start || r_start >= z_end {
                    continue;
                }
                if r_start <= z_start && r_end >= z_end {
                    total = total.saturating_add(z_usable);
                    free = free.saturating_add(z_free);
                    continue;
                }
                let ov_start = r_start.max(z_start);
                let ov_end = r_end.min(z_end);
                let range_start = ((ov_start - z_start).div_ceil(PAGE_SIZE as u64)) as usize;
                let range_end = (((ov_end - z_start) / PAGE_SIZE as u64) as usize).min(scan_pages);
                if range_start >= range_end {
                    continue;
                }
                for st_cell in &states[range_start..range_end] {
                    let st = st_cell.load(Ordering::Relaxed);
                    if st != PAGE_RESERVED {
                        total = total.saturating_add(1);
                        if is_free_page_state(st) {
                            free = free.saturating_add(1);
                        }
                    }
                }
            }
        }
        (total, free)
    }

    /// Lock-free, IRQ-enabled compaction block scan over cloned `PageStateStore`
    /// handles so compaction never disables interrupts, holds `self.buddy`
    /// across multi-block scans, or dereferences raw pointers.
    fn scan_compactable_2m_block(
        &self,
        cursor: usize,
        max_blocks: usize,
        out_frames: &mut [u64],
    ) -> PageblockScanResult {
        if max_blocks == 0 || out_frames.is_empty() {
            return PageblockScanResult::default();
        }
        let mut total_blocks = 0usize;
        let mut zone_counts = [0usize; MAX_BUDDY_ZONES];
        let mut zone_first = [0u64; MAX_BUDDY_ZONES];
        let mut zone_pages = [0usize; MAX_BUDDY_ZONES];
        let mut zone_states: [Option<PageStateStore>; MAX_BUDDY_ZONES] =
            [const { None }; MAX_BUDDY_ZONES];
        let mut zone_span_pages = [0usize; MAX_BUDDY_ZONES];
        let count = self.with_buddy_locked(|guard| {
            let mut n = 0usize;
            for z in guard.zones[..guard.len].iter().flatten() {
                let base = z.base_addr.as_u64();
                let pages = z.total_pages.min(z.page_state.len());
                if pages == 0 {
                    continue;
                }
                let span_order = if (base & HUGE_PAGE_2M_MASK) == 0 {
                    HUGE_PAGE_2M_ORDER
                } else {
                    HUGE_PAGE_2M_ORDER + 1
                };
                let span_pages = 1usize << span_order;
                let blocks = pages / span_pages;
                zone_first[n] = base;
                zone_pages[n] = pages;
                zone_states[n] = Some(z.page_state.clone());
                zone_counts[n] = blocks;
                zone_span_pages[n] = span_pages;
                total_blocks = total_blocks.saturating_add(blocks);
                n += 1;
            }
            n
        });
        if count == 0 || total_blocks == 0 {
            return PageblockScanResult::default();
        }
        let to_scan = max_blocks.min(total_blocks);
        let start = cursor % total_blocks;
        let mut best_zone = 0usize;
        let mut best_block_phys = 0u64;
        let mut best_span_pages = 0usize;
        let mut best_flat_idx = 0usize;
        let mut best_order0 = usize::MAX;
        let mut scanned_pages = 0usize;
        let mut free_pages_seen = 0usize;

        for step in 0..to_scan {
            let flat_idx = (start + step) % total_blocks;
            let mut rem = flat_idx;
            let mut chosen_zone = None;
            for idx in (0..count).rev() {
                let c = zone_counts[idx];
                if rem < c {
                    chosen_zone = Some((idx, rem));
                    break;
                }
                rem -= c;
            }
            let Some((z_idx, local_block)) = chosen_zone else {
                continue;
            };
            let Some(states) = zone_states[z_idx].as_deref() else {
                continue;
            };
            let z_pages = zone_pages[z_idx].min(states.len());
            let span_pages = zone_span_pages[z_idx];
            let start_idx = local_block * span_pages;
            if start_idx + span_pages > z_pages {
                continue;
            }
            let span_bytes = (span_pages as u64) * (PAGE_SIZE as u64);
            let block_phys = zone_first[z_idx] + (local_block as u64) * span_bytes;
            let mut free_cnt = 0usize;
            let mut pcp_cnt = 0usize;
            let mut order0_cnt = 0usize;
            let mut unmovable_cnt = 0usize;
            let mut inspected = 0usize;
            for st_cell in &states[start_idx..start_idx + span_pages] {
                inspected += 1;
                let st = st_cell.load(Ordering::Relaxed);
                if is_free_page_state(st) {
                    free_cnt += 1;
                } else if st == PAGE_PCP_CACHED {
                    pcp_cnt += 1;
                } else if st == PAGE_ALLOC_ORDER0 {
                    order0_cnt += 1;
                } else {
                    unmovable_cnt = 1;
                    break;
                }
            }
            scanned_pages += inspected;
            free_pages_seen += free_cnt;
            if unmovable_cnt > 0 || order0_cnt == 0 {
                continue;
            }
            if free_cnt + pcp_cnt == 0 && order0_cnt > out_frames.len() {
                continue;
            }
            if order0_cnt < best_order0 {
                best_order0 = order0_cnt;
                best_zone = z_idx;
                best_block_phys = block_phys;
                best_span_pages = span_pages;
                best_flat_idx = flat_idx;
            }
        }

        if best_block_phys == 0 {
            return PageblockScanResult {
                block_phys: 0,
                block_bytes: 0,
                candidate_count: 0,
                total_order0_in_block: 0,
                scanned_pages,
                free_pages_seen,
                next_cursor: (start + to_scan) % total_blocks,
            };
        }

        let start_idx = ((best_block_phys - zone_first[best_zone]) / PAGE_SIZE as u64) as usize;
        let mut candidate_count = 0usize;
        if let Some(states) = zone_states[best_zone].as_deref() {
            let z_pages = zone_pages[best_zone].min(states.len());
            if start_idx + best_span_pages <= z_pages {
                for off in 0..best_span_pages {
                    if candidate_count >= out_frames.len() {
                        break;
                    }
                    if states[start_idx + off].load(Ordering::Relaxed) == PAGE_ALLOC_ORDER0 {
                        out_frames[candidate_count] =
                            best_block_phys + (off as u64) * PAGE_SIZE as u64;
                        candidate_count += 1;
                    }
                }
            }
        }
        PageblockScanResult {
            block_phys: best_block_phys,
            block_bytes: (best_span_pages as u64) * (PAGE_SIZE as u64),
            candidate_count,
            total_order0_in_block: best_order0,
            scanned_pages,
            free_pages_seen,
            next_cursor: (best_flat_idx + 1) % total_blocks,
        }
    }
}

/// Physical frame allocation watermark class (`#455 mm-alloc-cache-3`).
///
/// Enforces per-class minimum free-page reserves so user page faults cannot
/// exhaust the last physical frames and starve kernel slab refills or
/// OOM-victim teardown:
/// - [`AllocClass::User`]: refuses once satisfying the request would dip below
///   `min_pages` (`free_pages <= min_pages` for single-page faults).
/// - [`AllocClass::Kernel`]: may draw down to `min_pages / 2`.
/// - [`AllocClass::Emergency`]: OOM victims (`pending_kill`), reclaim (`kswapd0`),
///   and writeback (`bdi-flush`) may draw all the way down to `0` free frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocClass {
    User,
    Kernel,
    Emergency,
}

impl AllocClass {
    /// Minimum free-page floor that must remain after satisfying an allocation
    /// of this class.
    #[inline]
    pub const fn reserve_pages(self, min_pages: usize) -> usize {
        match self {
            Self::User => min_pages,
            Self::Kernel => min_pages / 2,
            Self::Emergency => 0,
        }
    }
}

/// Lock-free hook registered by `kernel_core` returning `true` when the
/// current task is an emergency memory-freeing context (OOM victim with
/// `pending_kill`, `kswapd0`, or `bdi-flush` writeback).
pub type EmergencyAllocHook = fn() -> bool;

static EMERGENCY_ALLOC_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the lock-free emergency allocation context predicate from `kernel_core`.
pub fn register_emergency_alloc_hook(hook: EmergencyAllocHook) {
    EMERGENCY_ALLOC_HOOK.store(hook as usize, Ordering::Release);
}

/// Return `true` iff the current task is permitted to draw from the emergency
/// reserve below `min_pages / 2`.
#[inline]
pub fn current_is_emergency_alloc() -> bool {
    let addr = EMERGENCY_ALLOC_HOOK.load(Ordering::Acquire);
    if addr == 0 {
        return false;
    }
    // SAFETY: `addr` was stored from a valid `EmergencyAllocHook` fn pointer.
    let hook: EmergencyAllocHook = unsafe { core::mem::transmute(addr) };
    hook()
}

/// Elevate `AllocClass::Kernel` to `AllocClass::Emergency` when the current
/// task is an OOM victim, reclaim, or writeback context. `AllocClass::User`
/// is never elevated so dying/faulting user tasks cannot drain the kernel reserve.
#[inline]
fn effective_alloc_class(class: AllocClass) -> AllocClass {
    match class {
        AllocClass::Kernel if current_is_emergency_alloc() => AllocClass::Emergency,
        other => other,
    }
}

/// Pure RAM -> minimum reserve watermark formula in 4 KiB pages.
///
/// Matches [`crate::reclaim::ZoneWatermarks::from_total_pages`] for all normal
/// systems (`total_pages >= 64`) and clamps to `total_pages / 4` on tiny
/// synthetic unit-test pools (`total_pages < 64`).
#[inline]
pub const fn compute_min_watermark_pages(total_pages: usize) -> usize {
    if total_pages == 0 {
        return 0;
    }
    let wm = crate::reclaim::ZoneWatermarks::from_total_pages(total_pages).min_pages;
    let max_quarter = total_pages / 4;
    if wm > max_quarter {
        max_quarter
    } else {
        wm
    }
}

/// Active global buddy minimum reserve watermark in 4 KiB pages.
#[inline]
pub fn min_watermark_pages() -> usize {
    GLOBAL_BUDDY.min_watermark_pages()
}

/// Outcome of a low-watermark reclaim pass.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct LowWatermarkReclaimOutcome {
    pub reclaimed_pages: usize,
    pub busy: bool,
}

/// Low-watermark reclaim callback invoked outside any buddy lock
/// when free physical pages drop below the RAM-scaled low watermark or before
/// escalating to OOM. Returns reclaimed 4 KiB pages plus whether reclaim
/// encountered transient cache-lock contention.
pub type LowWatermarkReclaimHook = fn(usize) -> LowWatermarkReclaimOutcome;

/// Reclaim batch target (pages) on proactive low-watermark pressure.
pub const LOW_WATERMARK_RECLAIM_BATCH: usize = 32;

/// Observability counters for buddy low-watermark reclamation.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct LowWatermarkReclaimStats {
    pub low_watermark_pages: usize,
    pub invocations: u64,
    pub pages_reclaimed: u64,
}

static LOW_WATERMARK_PAGES: AtomicUsize = AtomicUsize::new(0);
static LOW_WATERMARK_RECLAIM_HOOK: AtomicUsize = AtomicUsize::new(0);
static LOW_WATERMARK_RECLAIM_ACTIVE: AtomicBool = AtomicBool::new(false);
static LOW_WATERMARK_INVOCATIONS: AtomicU64 = AtomicU64::new(0);
static LOW_WATERMARK_PAGES_RECLAIMED: AtomicU64 = AtomicU64::new(0);

/// Pure RAM -> buddy low-watermark formula: `3.125%` (`total_pages / 32`),
/// clamped to `[64, 4096]` pages (`256 KiB .. 16 MiB`).
#[inline]
pub const fn compute_low_watermark_pages(total_pages: usize) -> usize {
    if total_pages == 0 {
        return 0;
    }
    let raw = total_pages / 32;
    if raw < 64 {
        if total_pages < 64 {
            total_pages / 4
        } else {
            64
        }
    } else if raw > 4096 {
        4096
    } else {
        raw
    }
}

/// Register the buddy low-watermark reclaim callback (e.g., clean page-cache
/// eviction + cached empty-slab flush). Lock-free publication.
pub fn register_low_watermark_reclaim_hook(hook: LowWatermarkReclaimHook) {
    LOW_WATERMARK_RECLAIM_HOOK.store(hook as usize, Ordering::Release);
}

/// Configure the active low watermark from total managed pages.
pub fn configure_low_watermark(total_pages: usize) -> usize {
    let wm = compute_low_watermark_pages(total_pages);
    LOW_WATERMARK_PAGES.store(wm, Ordering::Release);
    wm
}

/// Active buddy low watermark in 4 KiB pages.
#[inline]
pub fn low_watermark_pages() -> usize {
    LOW_WATERMARK_PAGES.load(Ordering::Acquire)
}

/// Snapshot of buddy low-watermark reclaim statistics.
#[inline]
pub fn low_watermark_reclaim_stats() -> LowWatermarkReclaimStats {
    LowWatermarkReclaimStats {
        low_watermark_pages: LOW_WATERMARK_PAGES.load(Ordering::Acquire),
        invocations: LOW_WATERMARK_INVOCATIONS.load(Ordering::Relaxed),
        pages_reclaimed: LOW_WATERMARK_PAGES_RECLAIMED.load(Ordering::Relaxed),
    }
}

/// Invoke the registered low-watermark reclaim hook safely outside any buddy
/// lock. Non-reentrant and skipped in IRQ/soft-progress context so reclaim
/// cannot deadlock on page-cache or slab locks.
fn invoke_low_watermark_reclaim(target_pages: usize) -> LowWatermarkReclaimOutcome {
    if target_pages == 0 {
        return LowWatermarkReclaimOutcome::default();
    }
    let hook_addr = LOW_WATERMARK_RECLAIM_HOOK.load(Ordering::Acquire);
    if hook_addr == 0 {
        return LowWatermarkReclaimOutcome::default();
    }
    #[cfg(not(feature = "host_harness"))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || crate::page_table::pt_lock_held_by_current_cpu()
        {
            return LowWatermarkReclaimOutcome::default();
        }
        let cpu = cpu_local::current_cpu();
        if cpu.in_irq() || cpu.in_soft_progress() {
            return LowWatermarkReclaimOutcome::default();
        }
    }
    if LOW_WATERMARK_RECLAIM_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return LowWatermarkReclaimOutcome {
            reclaimed_pages: 0,
            busy: true,
        };
    }
    // SAFETY: `hook_addr` was stored from a valid `LowWatermarkReclaimHook` fn pointer.
    let hook: LowWatermarkReclaimHook = unsafe { core::mem::transmute(hook_addr) };
    let outcome = hook(target_pages);
    LOW_WATERMARK_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    if outcome.reclaimed_pages > 0 {
        LOW_WATERMARK_PAGES_RECLAIMED.fetch_add(outcome.reclaimed_pages as u64, Ordering::Relaxed);
    }
    LOW_WATERMARK_RECLAIM_ACTIVE.store(false, Ordering::Release);
    outcome
}

/// 全局 Buddy + PCP 物理页分配器实例
static GLOBAL_BUDDY: PcpBuddyPool = PcpBuddyPool::new();

/// Borrow the physical allocator without waiting or invoking OOM
/// recovery. Intended for bounded synchronous exception work that must either
/// complete with one allocator ownership interval or fail closed. Keeping the
/// guard across the callback also makes rollback frees infallible with respect
/// to allocator-lock contention.
pub fn try_with_allocator<T, F>(f: F) -> Option<T>
where
    F: FnOnce(&mut BuddyAllocator) -> T,
{
    GLOBAL_BUDDY.try_with_allocator_with_reserves_impl(
        cpu_local::max_cpus(),
        AllocClass::Emergency,
        true,
        |allocator, _| f(allocator),
    )
}

#[cfg(not(feature = "host_harness"))]
#[inline]
pub(crate) fn is_global_buddy_held_by_current_cpu() -> bool {
    GLOBAL_BUDDY.buddy_holder_cpu.load(Ordering::Acquire) == cpu_local::current_cpu_id() as u32
}

/// Per-zone projected reserve floors derived from the global minimum watermark
/// and free pages in sibling zones (`#455 mm-alloc-cache-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneReserves {
    /// Per-zone reserve enforcing `AllocClass::User` (`min_pages` globally).
    pub user: usize,
    /// Per-zone reserve enforcing `AllocClass::Kernel` (`min_pages / 2` globally).
    pub kernel: usize,
}

impl ZoneReserves {
    #[inline]
    fn from_global(min_wm: usize, other_zones_free: usize) -> Self {
        Self {
            user: AllocClass::User
                .reserve_pages(min_wm)
                .saturating_sub(other_zones_free),
            kernel: AllocClass::Kernel
                .reserve_pages(min_wm)
                .saturating_sub(other_zones_free),
        }
    }

    #[inline]
    pub fn for_class(self, class: AllocClass) -> usize {
        match class {
            AllocClass::User => self.user,
            AllocClass::Kernel => self.kernel,
            AllocClass::Emergency => 0,
        }
    }
}

/// Non-blocking global buddy access passing both the selected zone and the
/// exact per-zone `User`/`Kernel` reserve floors needed to uphold global
/// watermarks across all buddy zones (`#455 mm-alloc-cache-3`).
pub fn try_with_allocator_with_reserves<T, F>(class: AllocClass, f: F) -> Option<T>
where
    F: FnOnce(&mut BuddyAllocator, ZoneReserves) -> T,
{
    GLOBAL_BUDDY.try_with_allocator_with_reserves(cpu_local::max_cpus(), class, f)
}

/// Non-blocking global buddy access passing both the selected zone and the
/// exact per-zone reserve floor needed to uphold `class`'s global watermark
/// across all buddy zones (`#455 mm-alloc-cache-3`).
pub fn try_with_allocator_with_reserve<T, F>(class: AllocClass, f: F) -> Option<T>
where
    F: FnOnce(&mut BuddyAllocator, usize) -> T,
{
    GLOBAL_BUDDY.try_with_allocator_with_reserve(cpu_local::max_cpus(), class, f)
}

/// 初始化全局Buddy分配器
///
/// # 参数
/// * `base_addr` - 物理内存起始地址
/// * `size` - 管理的内存大小
/// * `reserved` - R167-B: permanent physical reservations `(phys_start, len_bytes)`
///   to withhold from the free pool (kernel heap, kernel image, framebuffer,
///   firmware/boot-services ranges that fall inside the managed window).
pub fn init_buddy_allocator(
    base_addr: PhysAddr,
    size: usize,
    reserved: &[(u64, u64)],
) -> Result<(), BuddyInitError> {
    let allocator = BuddyAllocator::new_with_reservations(base_addr, size, reserved)?;
    publish_buddy_allocator(allocator)
}

/// F8: initialize the global allocator with metadata in boot-reserved
/// `storage` (see `BuddyAllocator::new_with_reservations_in`) instead of the
/// kernel heap. `storage` must lie inside a `reserved` range so the allocator
/// never hands its own metadata frames out.
pub fn init_buddy_allocator_in(
    base_addr: PhysAddr,
    size: usize,
    reserved: &[(u64, u64)],
    storage: &'static mut [u8],
) -> Result<(), BuddyInitError> {
    let allocator = BuddyAllocator::new_with_reservations_in(base_addr, size, reserved, storage)?;
    publish_buddy_allocator(allocator)
}

/// Publish multiple disjoint buddy zones (e.g., low RAM `<3 GiB`
/// and high RAM `>=4 GiB` across the PCI MMIO hole) into `GLOBAL_BUDDY`.
pub fn init_buddy_allocator_zones(
    allocators: &mut [Option<BuddyAllocator>],
) -> Result<(), BuddyInitError> {
    if allocators.is_empty() || allocators.len() > MAX_BUDDY_ZONES {
        return Err(BuddyInitError::EmptyRegion);
    }
    let mut zone_count = 0usize;
    let mut total_pages = 0usize;
    let mut reserved_pages = 0usize;
    let mut free_pages = 0usize;
    for slot in allocators.iter() {
        if let Some(a) = slot.as_ref() {
            zone_count += 1;
            total_pages = total_pages.saturating_add(a.total_pages);
            reserved_pages = reserved_pages.saturating_add(a.reserved_pages);
            free_pages = free_pages.saturating_add(a.free_pages);
        }
    }
    if zone_count == 0 || zone_count > MAX_BUDDY_ZONES {
        return Err(BuddyInitError::EmptyRegion);
    }

    GLOBAL_BUDDY.try_publish_zones(allocators, true)?;
    let _ = configure_low_watermark(total_pages);

    let size = total_pages * PAGE_SIZE;
    klog_always!("Buddy allocator initialized ({} zone(s)):", zone_count);
    klog_always!("  Size: {} MB", size / (1024 * 1024));
    klog_always!("  Total pages: {}", total_pages);
    klog_always!("  Reserved pages: {}", reserved_pages);
    klog_always!("  Free pages: {}", free_pages);
    Ok(())
}

/// Number of active disjoint physical zones published into `GLOBAL_BUDDY`.
#[inline]
pub fn zone_count() -> usize {
    GLOBAL_BUDDY.zone_count.load(Ordering::Acquire)
}

/// Return a previously reserved boot-only physical range (e.g., extracted
/// initramfs frames) back to the global buddy allocator (`#433 bootloader-7`).
pub fn reclaim_reserved_pages(phys_base: u64, page_count: usize) -> usize {
    GLOBAL_BUDDY.reclaim_reserved_pages(phys_base, page_count)
}

/// Allocate `count` contiguous physical pages strictly below `max_phys_exclusive`
/// (e.g., for legacy 32-bit DMA or low-RAM callers).
pub fn alloc_physical_pages_below(count: usize, max_phys_exclusive: u64) -> Option<PhysFrame> {
    if count == 0 || max_phys_exclusive == 0 {
        return None;
    }
    let pages_needed = count.checked_next_power_of_two()?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return None;
    }
    match GLOBAL_BUDDY.try_alloc_below_with(
        order,
        max_phys_exclusive,
        cpu_local::max_cpus(),
        effective_alloc_class(AllocClass::Kernel),
    ) {
        Ok(frame) => {
            if order == 0 {
                scrub_frame_phys(frame);
            }
            Some(frame)
        }
        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
            panic!("physical allocator metadata is corrupt/poisoned")
        }
        Err(_) => None,
    }
}

fn publish_buddy_allocator(allocator: BuddyAllocator) -> Result<(), BuddyInitError> {
    // Snapshot stats before the allocator is moved under the lock.
    #[cfg(debug_assertions)]
    let base_addr = allocator.base_addr;
    let size = allocator.total_pages * PAGE_SIZE;
    let total_pages = allocator.total_pages;
    let reserved_pages = allocator.reserved_pages;
    let free_pages = allocator.free_pages;
    let mut one = [Some(allocator)];
    GLOBAL_BUDDY.try_publish_zones(&mut one, true)?;
    let _ = configure_low_watermark(total_pages);

    klog_always!("Buddy allocator initialized:");
    // Use kprintln! (debug-only) to avoid leaking physical memory base
    // address in release builds. Same kptr-safety policy as R130-5 and R131-8.
    kprintln!("  Base address: 0x{:x}", base_addr);
    klog_always!("  Size: {} MB", size / (1024 * 1024));
    klog_always!("  Total pages: {}", total_pages);
    // Surface the reservation accounting so a misconfigured reservation
    // (e.g. the whole region withheld) is visible in the boot log.
    klog_always!("  Reserved pages: {}", reserved_pages);
    klog_always!("  Free pages: {}", free_pages);
    Ok(())
}

/// 分配物理页面
///
/// # Arguments
/// * `count` - 需要分配的页面数量（必须 > 0）
///
/// # Returns
/// 成功返回物理帧，失败返回 None
///
/// # OOM Handling
/// 如果分配失败，会先排空各核 PCP 缓存，若仍不足再触发 OOM killer 尝试回收内存并重试一次
pub fn alloc_physical_pages(count: usize) -> Option<PhysFrame> {
    match try_alloc_physical_pages(count) {
        Ok(frame) => Some(frame),
        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
            panic!("physical allocator metadata is corrupt/poisoned")
        }
        Err(_) => None,
    }
}

/// Allocate `count` contiguous physical pages without invoking the global OOM
/// killer (still drains PCP and nonblocking transient caches on exhaustion).
pub fn alloc_physical_pages_no_oom(count: usize) -> Option<PhysFrame> {
    if count == 0 {
        return None;
    }
    let pages_needed = count.checked_next_power_of_two()?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return None;
    }
    let class = effective_alloc_class(AllocClass::Kernel);
    let res = if order == 0 {
        GLOBAL_BUDDY.try_alloc_order0_inner(
            current_pcp_cpu_id(),
            cpu_local::max_cpus(),
            scrub_frame_phys,
            true,
            false,
            class,
        )
    } else {
        GLOBAL_BUDDY.try_alloc_multi_with(order, pages_needed, cpu_local::max_cpus(), false, class)
    };
    match res {
        Ok(frame) => Some(frame),
        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
            panic!("physical allocator metadata is corrupt/poisoned")
        }
        Err(_) => None,
    }
}

/// Allocate up to `out.len()` pre-zeroed order-0 physical frames in batched
/// PCP and buddy holds, returning how many slots in `out` were filled.
pub fn alloc_physical_pages_batch(out: &mut [PhysFrame]) -> usize {
    match GLOBAL_BUDDY.try_alloc_order0_batch_with(
        out,
        current_pcp_cpu_id(),
        cpu_local::max_cpus(),
        scrub_frame_phys,
        true,
        effective_alloc_class(AllocClass::Kernel),
    ) {
        Ok(count) => count,
        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
            panic!("physical allocator metadata is corrupt/poisoned")
        }
        Err(_) => 0,
    }
}

/// Best-effort batched order-0 allocation for speculative frame caches (such as
/// intermediate COW page-table pools): returns `0..=out.len()` pre-zeroed frames
/// from PCP/buddy without invoking the global OOM killer for optional spares.
pub fn alloc_physical_pages_batch_best_effort(out: &mut [PhysFrame]) -> usize {
    match GLOBAL_BUDDY.try_alloc_order0_batch_with(
        out,
        current_pcp_cpu_id(),
        cpu_local::max_cpus(),
        scrub_frame_phys,
        false,
        AllocClass::User,
    ) {
        Ok(count) => count,
        Err(AllocError::MetadataCorrupt | AllocError::AllocatorPoisoned) => {
            panic!("physical allocator metadata is corrupt/poisoned")
        }
        Err(_) => 0,
    }
}

/// Allocate one pre-zeroed order-0 frame without blocking (safe in `#PF` context)
/// under [`AllocClass::User`] watermark enforcement.
///
/// Hits this CPU's pre-zeroed PCP magazine with zero buddy-lock contention and
/// zero memset; refills directly via `buddy.try_lock()` on miss. Refuses with
/// `Err(AllocError::Exhausted)` once free pages drop to or below `min_pages`.
pub fn try_alloc_zeroed_order0_nonblocking() -> Result<PhysFrame, AllocError> {
    try_alloc_zeroed_order0_nonblocking_with_class(AllocClass::User)
}

/// Allocate one pre-zeroed order-0 frame without blocking using an explicit
/// [`AllocClass`] watermark policy.
pub fn try_alloc_zeroed_order0_nonblocking_with_class(
    class: AllocClass,
) -> Result<PhysFrame, AllocError> {
    GLOBAL_BUDDY.try_alloc_zeroed_order0_nonblocking_with(
        current_pcp_cpu_id(),
        cpu_local::max_cpus(),
        scrub_frame_phys,
        effective_alloc_class(class),
    )
}

/// Tag all registered buddy zones with their primary NUMA proximity domain after
/// ACPI SRAT/SLIT topology installation.
pub fn refresh_zone_numa_nodes() {
    if GLOBAL_BUDDY.poisoned.load(Ordering::Acquire) {
        return;
    }
    GLOBAL_BUDDY.with_buddy_locked(|guard| guard.refresh_zone_numa_nodes());
}

/// Return `(usable_total_pages, free_pages)` belonging to NUMA `node` across all
/// registered buddy zones (including frames cached in PCP only as non-free in buddy).
pub fn numa_node_page_counts(node: u16) -> (usize, usize) {
    if GLOBAL_BUDDY.poisoned.load(Ordering::Acquire) {
        return (0, 0);
    }
    let mut ranges = [(0u64, 0u64); crate::numa::MAX_NUMA_MEM_RANGES];
    let range_cnt = crate::numa::phys_ranges_for_node(node, &mut ranges);
    let allow_uma_wildcard = !crate::numa::has_mem_ranges() && node == 0;
    GLOBAL_BUDDY.node_page_counts(node, &ranges[..range_cnt], allow_uma_wildcard)
}

/// Allocate one pre-zeroed order-0 frame strictly on NUMA `node` (blocking; drains
/// PCP magazines once on exhaustion before failing). Used by NUMA page migration.
pub fn alloc_zeroed_order0_on_node_blocking(node: u16) -> Result<PhysFrame, AllocError> {
    let class = effective_alloc_class(AllocClass::Kernel);
    if crate::numa::online_nodes_mask() == 1 {
        if node != 0 {
            return Err(AllocError::Exhausted);
        }
        return GLOBAL_BUDDY.try_alloc_order0_inner(
            current_pcp_cpu_id(),
            cpu_local::max_cpus(),
            scrub_frame_phys,
            true,
            false,
            class,
        );
    }
    GLOBAL_BUDDY.try_alloc_zeroed_order0_on_node_with(
        current_pcp_cpu_id(),
        cpu_local::max_cpus(),
        node,
        false,
        class,
        scrub_frame_phys,
    )
}

/// Allocate one pre-zeroed order-0 frame following the caller's NUMA memory policy
/// (`MPOL_*`, `nodemask`, `local_node`, `home_node`, `interleave_cursor`) without
/// blocking (safe in `#PF` demand-fault paths).
///
/// Traverses the SLIT-distance-ordered zonelist for the policy (`MPOL_BIND` strictly
/// forbids fallback outside `nodemask`) and updates per-node NUMA telemetry counters.
pub fn try_alloc_zeroed_order0_numa_nonblocking(
    policy: u32,
    nodemask: u64,
    local_node: u16,
    home_node: i16,
    interleave_cursor: u64,
) -> Result<PhysFrame, AllocError> {
    if crate::numa::online_nodes_mask() == 1 {
        if policy == crate::numa::MPOL_BIND && nodemask != 0 && (nodemask & 1) == 0 {
            return Err(AllocError::Exhausted);
        }
        let frame = try_alloc_zeroed_order0_nonblocking()?;
        crate::numa::record_numa_alloc(0, 0, 0, policy == crate::numa::MPOL_INTERLEAVE);
        return Ok(frame);
    }

    let mut zonelist = [0u16; crate::numa::MAX_ACPI_NUMA_NODES];
    let zlen = crate::numa::build_policy_zonelist(
        policy,
        nodemask,
        local_node,
        home_node,
        interleave_cursor,
        &mut zonelist,
    );
    if zlen == 0 {
        return Err(AllocError::Exhausted);
    }

    let preferred = zonelist[0];
    let cpu_id = current_pcp_cpu_id();
    let cpu_limit = cpu_local::max_cpus();
    for &target_node in &zonelist[..zlen] {
        match GLOBAL_BUDDY.try_alloc_zeroed_order0_on_node_with(
            cpu_id,
            cpu_limit,
            target_node,
            true,
            AllocClass::User,
            scrub_frame_phys,
        ) {
            Ok(frame) => {
                crate::numa::record_numa_alloc(
                    target_node,
                    preferred,
                    local_node,
                    policy == crate::numa::MPOL_INTERLEAVE,
                );
                return Ok(frame);
            }
            Err(AllocError::Exhausted) => continue,
            Err(err) => return Err(err),
        }
    }
    Err(AllocError::Exhausted)
}

/// Allocate a physically 2 MiB-aligned, zeroed 512-page span whose subpages are
/// owned as independent order-0 frames (safe for subsequent 2 MiB -> 4 KiB
/// split, CoW, and partial `munmap`).
pub fn alloc_2m_huge_frame_as_order0() -> Result<PhysFrame, AllocError> {
    GLOBAL_BUDDY.try_alloc_2m_huge_as_order0_with(
        cpu_local::max_cpus(),
        true,
        AllocClass::User,
        scrub_2m_huge_frame_phys,
    )
}

/// Result of scanning up to `max_blocks` zone-relative buddy huge-page blocks for
/// a partially-occupied span that `kcompactd0` can evacuate via order-0 migration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageblockScanResult {
    /// Physical base address of the chosen buddy span (`0` if none).
    pub block_phys: u64,
    /// Size in bytes of the chosen buddy span (`2 MiB` for 2 MiB-aligned zones,
    /// `4 MiB` / order-10 for unaligned zones).
    pub block_bytes: u64,
    /// Number of `PAGE_ALLOC_ORDER0` candidate frames written into `out_frames`.
    pub candidate_count: usize,
    /// Total `PAGE_ALLOC_ORDER0` frames currently allocated inside `block_phys`.
    pub total_order0_in_block: usize,
    /// Number of 4 KiB pages scanned during selection (`compact_migrate_scanned`).
    pub scanned_pages: usize,
    /// Number of free 4 KiB pages seen during selection (`compact_free_scanned`).
    pub free_pages_seen: usize,
    /// Next resumable block cursor for subsequent scans.
    pub next_cursor: usize,
}

/// Return `true` when any managed buddy zone already holds a free block able to
/// satisfy `target_order` (without splitting or migrating).
pub fn has_free_order_block(target_order: usize) -> bool {
    if GLOBAL_BUDDY.poisoned.load(Ordering::Acquire) {
        return false;
    }
    GLOBAL_BUDDY.with_buddy_locked(|guard| guard.has_free_order_block(target_order))
}

/// Scan up to `max_blocks` zone-relative buddy huge-page blocks across all managed
/// zones starting from `cursor`, choosing the sparsest movable candidate block
/// and filling `out_frames` with its `PAGE_ALLOC_ORDER0` frame addresses.
pub fn scan_compactable_2m_block(
    cursor: usize,
    max_blocks: usize,
    out_frames: &mut [u64],
) -> PageblockScanResult {
    if GLOBAL_BUDDY.poisoned.load(Ordering::Acquire) {
        return PageblockScanResult::default();
    }
    GLOBAL_BUDDY.scan_compactable_2m_block(cursor, max_blocks, out_frames)
}

/// Allocate a zeroed order-0 migration destination frame strictly outside
/// `[exclude_phys_start, exclude_phys_end)`, splitting only free blocks below
/// `target_order` (or order-10 in unaligned zones when `target_order == 9`) so
/// compaction never fragments an existing free high-order block.
pub fn alloc_order0_frame_excluding_range(
    exclude_phys_start: u64,
    exclude_phys_end: u64,
    target_order: usize,
) -> Result<PhysFrame, AllocError> {
    GLOBAL_BUDDY.try_alloc_order0_excluding_range_with(
        exclude_phys_start,
        exclude_phys_end,
        target_order,
        scrub_frame_phys,
    )
}

/// Allocate a zeroed order-0 compaction destination frame strictly inside NUMA `node`
/// and outside `[exclude_phys_start, exclude_phys_end)` so background compaction
/// preserves NUMA placement policies.
pub fn alloc_order0_frame_excluding_range_on_node(
    exclude_phys_start: u64,
    exclude_phys_end: u64,
    target_order: usize,
    node: u16,
) -> Result<PhysFrame, AllocError> {
    if crate::numa::online_nodes_mask() == 1 {
        return alloc_order0_frame_excluding_range(
            exclude_phys_start,
            exclude_phys_end,
            target_order,
        );
    }
    GLOBAL_BUDDY.try_alloc_order0_excluding_range_on_node_with(
        exclude_phys_start,
        exclude_phys_end,
        target_order,
        node,
        scrub_frame_phys,
    )
}

/// Non-blocking 2 MiB huge-page allocation safe for `#PF` demand-fault paths.
/// Returns `Err(AllocError::Busy)` if the buddy lock is contended and
/// `Err(AllocError::Exhausted)` if no contiguous 2 MiB span is available.
pub fn try_alloc_2m_huge_frame_as_order0_nonblocking() -> Result<PhysFrame, AllocError> {
    GLOBAL_BUDDY.try_alloc_2m_huge_as_order0_nonblocking_with(
        cpu_local::max_cpus(),
        AllocClass::User,
        scrub_2m_huge_frame_phys,
    )
}

/// Return an untouched, still-zeroed order-0 frame obtained from
/// [`try_alloc_zeroed_order0_nonblocking`] back to this CPU's PCP magazine
/// without blocking or re-zeroing.
pub fn try_return_unused_zeroed_pcp_frame(frame: PhysFrame) -> bool {
    GLOBAL_BUDDY.try_return_unused_zeroed_pcp_frame_with(frame, current_pcp_cpu_id())
}

/// Free a batch of order-0 physical frames, scrubbing each frame (Invariant S2)
/// and returning them through this CPU's PCP magazine in batched lock holds.
pub fn free_physical_pages_batch(frames: &[PhysFrame]) {
    GLOBAL_BUDDY.free_order0_batch_with_phys(
        frames,
        current_pcp_cpu_id(),
        read_production_cow_refcount_phys,
        scrub_frame_phys,
    );
}

/// Free a batch of order-0 physical frames that the caller has already proven
/// are 100% zero-filled (e.g. sparse-cleared page tables during address-space
/// teardown or unused pre-zeroed frames from a COW table pool).
///
/// Preserves Invariant S1 (refcount == 0), Invariant S2 (all-zero frames in
/// PCP/buddy, verified in debug builds), and Invariant S3 (`cached_count`).
///
/// # Safety
///
/// Every frame in `frames` must be exclusively owned, unmapped on all CPUs,
/// and contain all-zero bytes across its entire 4 KiB span.
pub unsafe fn free_prezeroed_pages_batch(frames: &[PhysFrame]) {
    GLOBAL_BUDDY.free_order0_batch_with_phys(
        frames,
        current_pcp_cpu_id(),
        read_production_cow_refcount_phys,
        debug_assert_frame_zeroed_phys,
    );
}

/// Fallible physical allocation with error classification. OOM recovery runs
/// only for genuine free-space exhaustion (after draining all CPUs' PCP caches);
/// invalid orders and poisoned metadata never masquerade as memory pressure.
pub fn try_alloc_physical_pages(count: usize) -> Result<PhysFrame, AllocError> {
    try_alloc_physical_pages_with_class(count, AllocClass::Kernel)
}

/// Fallible physical allocation with explicit [`AllocClass`] watermark policy.
pub fn try_alloc_physical_pages_with_class(
    count: usize,
    class: AllocClass,
) -> Result<PhysFrame, AllocError> {
    if count == 0 {
        return Err(AllocError::InvalidOrder);
    }
    let pages_needed = count
        .checked_next_power_of_two()
        .ok_or(AllocError::InvalidOrder)?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return Err(AllocError::InvalidOrder);
    }

    let eff = effective_alloc_class(class);
    if order == 0 {
        return GLOBAL_BUDDY.try_alloc_order0_inner(
            current_pcp_cpu_id(),
            cpu_local::max_cpus(),
            scrub_frame_phys,
            true,
            true,
            eff,
        );
    }

    GLOBAL_BUDDY.try_alloc_multi_with(order, pages_needed, cpu_local::max_cpus(), true, eff)
}

/// Explicit sleeping-context variant. The caller has released all spin
/// locks and supplies a bounded, interruptible wait for reclaim progress.
/// A single retry preserves the error if another allocator took the pages.
pub fn try_alloc_physical_pages_with_wait(
    count: usize,
    wait: impl FnOnce() -> bool,
) -> Result<PhysFrame, AllocError> {
    match try_alloc_physical_pages(count) {
        Err(AllocError::Busy) if oom_killer::oom_context_safe() && wait() => {
            try_alloc_physical_pages(count)
        }
        result => result,
    }
}

/// Strictly non-blocking order-0 allocation for exception paths (such as CoW
/// `#PF`). Never spins on PCP, buddy, or transient-cache locks and propagates
/// contention as `Err(AllocError::Busy)` so fault handlers can retry via `IRETQ`.
pub fn try_alloc_order0_nonblocking() -> Result<PhysFrame, AllocError> {
    GLOBAL_BUDDY.try_alloc_order0_nonblocking_with(
        current_pcp_cpu_id(),
        cpu_local::max_cpus(),
        scrub_frame_phys,
        AllocClass::User,
    )
}

/// Checked counterpart to `free_physical_pages`.
///
/// Validates exact buddy-relative base, allocation order, `PAGE_REF_COUNT == 0`,
/// and allocation state of every page. Order-0 frames are scrubbed and cached in
/// the local CPU's PCP magazine without touching the global buddy lock.
pub fn try_free_physical_pages(frame: PhysFrame, count: usize) -> Result<(), FreeError> {
    if count == 0 {
        return Err(FreeError::InvalidCount);
    }
    let pages = count
        .checked_next_power_of_two()
        .ok_or(FreeError::InvalidCount)?;
    if pages != count {
        return Err(FreeError::InvalidCount);
    }
    let order = pages.trailing_zeros() as usize;
    if order == 0 {
        return GLOBAL_BUDDY.try_free_order0_with_phys(
            frame,
            current_pcp_cpu_id(),
            read_production_cow_refcount_phys,
            scrub_frame_phys,
        );
    }
    GLOBAL_BUDDY.try_free_multi_with_phys(frame, order, read_production_cow_refcount_phys)
}

/// Strictly non-blocking, no-OOM physical allocation for optional metadata
/// growth (such as LRU chunk/bucket expansion) reachable while a caller may
/// already hold `GLOBAL_BUDDY` (e.g. `try_with_allocator`). Never spins on the
/// buddy lock, never invokes direct reclaim, and never triggers the OOM killer.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
pub(crate) fn try_alloc_physical_pages_nonblocking_no_oom(
    count: usize,
) -> Result<PhysFrame, AllocError> {
    try_alloc_physical_pages_nonblocking_with_headroom(count, 0)
}

/// Strictly non-blocking, no-OOM physical allocation that atomically enforces
/// `guard.total_free_pages() >= min_free_after + alloc_pages` while holding
/// `GLOBAL_BUDDY`, preventing concurrent reserve refills from breaching watermarks.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
pub(crate) fn try_alloc_physical_pages_nonblocking_with_headroom(
    count: usize,
    min_free_after: usize,
) -> Result<PhysFrame, AllocError> {
    if count == 0 {
        return Err(AllocError::InvalidOrder);
    }
    let pages_needed = count
        .checked_next_power_of_two()
        .ok_or(AllocError::InvalidOrder)?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return Err(AllocError::InvalidOrder);
    }
    GLOBAL_BUDDY.try_alloc_pages_nonblocking_no_oom(order, min_free_after)
}

/// Wait across ordinary IRQ-masked buddy holds (`buddy_holder_cpu == u32::MAX`)
/// without invoking OOM or reclaim, returning `Err(AllocError::Busy)`
/// immediately whenever a `try_with_allocator` closure holds `GLOBAL_BUDDY`.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
pub(crate) fn try_alloc_physical_pages_wait_unless_try_with_allocator_no_oom(
    count: usize,
) -> Result<PhysFrame, AllocError> {
    if count == 0 {
        return Err(AllocError::InvalidOrder);
    }
    let pages_needed = count
        .checked_next_power_of_two()
        .ok_or(AllocError::InvalidOrder)?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return Err(AllocError::InvalidOrder);
    }
    GLOBAL_BUDDY.try_alloc_pages_wait_unless_try_with_allocator_no_oom(order)
}

/// Blocking (mutex-waiting), strictly no-OOM and no-reclaim physical allocation
/// for LRU metadata growth on interrupt-enabled, lock-free paths where this CPU
/// does NOT hold `GLOBAL_BUDDY`, `RmapShard`, `AS_PT_LOCK`, or `flush_lock`.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
pub(crate) fn try_alloc_physical_pages_blocking_no_oom(
    count: usize,
) -> Result<PhysFrame, AllocError> {
    if count == 0 {
        return Err(AllocError::InvalidOrder);
    }
    let pages_needed = count
        .checked_next_power_of_two()
        .ok_or(AllocError::InvalidOrder)?;
    let order = pages_needed.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return Err(AllocError::InvalidOrder);
    }
    GLOBAL_BUDDY.try_alloc_pages_blocking_no_oom(order)
}

/// Strictly non-blocking checked deallocation for interrupt-masked or
/// fault-path transient-cache reclaim. Returns `Err(FreeError::Busy)` without
/// spinning whenever either the global buddy lock is contended OR any page in
/// the span still carries non-zero per-frame rmap/LRU metadata requiring
/// blocking reconciliation outside `GLOBAL_BUDDY`. Ownership remains with the
/// caller until a blocking release succeeds.
pub fn try_free_physical_pages_nonblocking(
    frame: PhysFrame,
    count: usize,
) -> Result<(), FreeError> {
    if count == 0 {
        return Err(FreeError::InvalidCount);
    }
    let pages = count
        .checked_next_power_of_two()
        .ok_or(FreeError::InvalidCount)?;
    if pages != count {
        return Err(FreeError::InvalidCount);
    }
    let order = pages.trailing_zeros() as usize;
    if order >= ORDER_COUNT {
        return Err(FreeError::OrderTooLarge);
    }
    GLOBAL_BUDDY.try_free_multi_nonblocking_with_phys(
        frame,
        order,
        read_production_cow_refcount_phys,
    )
}

pub fn free_physical_pages(frame: PhysFrame, count: usize) {
    // count=0 must be a no-op; 0.next_power_of_two() == 1
    // which would silently free 1 page.
    if count == 0 {
        return;
    }

    // Use checked variant to avoid panic on overflow in debug builds
    let pages = match count.checked_next_power_of_two() {
        Some(p) => p,
        None => return, // count too large to represent as power-of-two order
    };
    let order = pages.trailing_zeros() as usize;

    let result = if order == 0 {
        GLOBAL_BUDDY.try_free_order0_with_phys(
            frame,
            current_pcp_cpu_id(),
            read_production_cow_refcount_phys,
            scrub_frame_phys,
        )
    } else {
        GLOBAL_BUDDY.try_free_multi_with_phys(frame, order, read_production_cow_refcount_phys)
    };

    if let Err(_error) = result {
        kprintln!(
            "[buddy] rejected free_physical_pages: {:?}{}",
            _error,
            if _error.is_metadata_corruption() {
                "; allocator quarantined"
            } else {
                "; allocator remains available"
            }
        );
    }
}

/// Synchronously drain every CPU's PCP cache back to the global buddy allocator.
pub fn drain_all_pcp_caches() -> usize {
    GLOBAL_BUDDY.drain_all_pcp(cpu_local::max_cpus())
}

/// Snapshot Per-CPU Page Cache statistics.
pub fn pcp_stats() -> PcpStats {
    GLOBAL_BUDDY.pcp_stats()
}

/// 获取分配器统计信息
pub fn get_allocator_stats() -> Option<AllocatorStats> {
    GLOBAL_BUDDY.stats()
}

/// Fast exact check whether at least `required` order-0 pages are currently free
/// (skips fragmentation float math and 64-CPU PCP scans in the common case).
pub fn has_at_least_free_pages(required: usize) -> bool {
    GLOBAL_BUDDY.has_at_least_free_pages(required)
}

/// Integer-only `(free_pages, total_pages)` snapshot including PCP cached pages.
pub fn free_and_total_pages() -> Option<(usize, usize)> {
    GLOBAL_BUDDY.free_and_total_pages_with_pcp()
}

/// Managed capacity for OOM scoring. Victim selection may hold process
/// locks, so read only the published total and never scan per-CPU caches.
#[inline]
pub(crate) fn managed_page_count() -> usize {
    GLOBAL_BUDDY.buddy_total_pages.load(Ordering::Acquire)
}

/// Lock-free approximate `(free_pages, total_pages)` snapshot for `sysinfo(2)`.
#[inline]
pub fn free_and_total_pages_fast() -> Option<(usize, usize)> {
    GLOBAL_BUDDY.free_and_total_pages_fast()
}

// 测试代码已移除（no_std环境不支持标准测试框架）
// 可以在内核初始化时运行自测函数

/// 运行Buddy分配器自测
pub fn run_self_test() {
    kprintln!("Running Buddy allocator self-test...");

    let base = PhysAddr::new(0x10000000); // 256MB处
    let size = 16 * 1024 * 1024; // 16MB测试区域
    let mut allocator =
        BuddyAllocator::new(base, size).expect("Test setup failed: buddy metadata allocation");

    // 测试1: 基础分配
    let frame1 = allocator
        .alloc_pages(0)
        .expect("Test 1 failed: Cannot allocate 1 page");
    assert!(
        frame1.start_address() == base,
        "Test 1 failed: Wrong address"
    );
    kprintln!("  Test 1 passed: Basic allocation");

    // 测试2: 分配和释放
    let initial_free = allocator.free_pages;
    let frame2 = allocator
        .alloc_pages(3)
        .expect("Test 2 failed: Cannot allocate 8 pages");
    assert!(
        allocator.free_pages == initial_free - 8,
        "Test 2 failed: Wrong free count"
    );
    allocator.free_pages(frame2, 3);
    assert!(
        allocator.free_pages == initial_free,
        "Test 2 failed: Free count not restored"
    );
    kprintln!("  Test 2 passed: Allocation and free");

    // 测试3: Buddy合并
    let frame3 = allocator.alloc_pages(0).unwrap();
    let frame4 = allocator.alloc_pages(0).unwrap();
    allocator.free_pages(frame3, 0);
    allocator.free_pages(frame4, 0);
    let frame5 = allocator.alloc_pages(1); // 应该能分配大小为2的块
    assert!(frame5.is_some(), "Test 3 failed: Buddy merge failed");
    kprintln!("  Test 3 passed: Buddy merge");

    kprintln!("All Buddy allocator tests passed!");
}

/// Self-test for reservation-aware construction.
///
/// Builds an allocator over a 1 MiB region with a 256 KiB reserved hole in the
/// middle, then drains every allocatable single page. Verifies, order-
/// independently (no assumption about which block is handed out first):
///   1. `reserved_pages` and `free_pages` accounting is exact;
///   2. no allocated frame ever falls inside the reserved hole;
///   3. the number of allocatable pages equals `total - reserved`.
/// This proves reserved frames are never placed in a free list nor split out of
/// a larger block.
pub fn run_reservation_self_test() {
    kprintln!("Running Buddy reservation self-test...");

    let base_u64: u64 = 0x2000_0000; // 512 MiB, distinct from run_self_test's region
    let base = PhysAddr::new(base_u64);
    let size = 1024 * 1024; // 1 MiB = 256 pages
    let total_pages = size / PAGE_SIZE;

    // Reserve pages [64, 128) of the region: a 256 KiB hole in the middle.
    let resv_pages = 64usize;
    let resv_phys = base_u64 + (64 * PAGE_SIZE) as u64;
    let resv_len = (resv_pages * PAGE_SIZE) as u64;

    let mut allocator = BuddyAllocator::new_with_reservations(base, size, &[(resv_phys, resv_len)])
        .expect("Reservation test setup failed: buddy metadata allocation");

    assert!(
        allocator.reserved_pages == resv_pages,
        "Reservation test failed: wrong reserved_pages count"
    );
    assert!(
        allocator.free_pages == total_pages - resv_pages,
        "Reservation test failed: wrong free_pages count"
    );

    // Drain all single-page allocations; none may land in the reserved hole.
    let resv_lo = resv_phys;
    let resv_hi = resv_phys + resv_len;
    let region_hi = base_u64 + size as u64;
    let mut allocated = 0usize;
    while let Some(frame) = allocator.alloc_pages(0) {
        let a = frame.start_address().as_u64();
        assert!(
            a < resv_lo || a >= resv_hi,
            "Reservation test failed: allocated a reserved frame"
        );
        assert!(
            a >= base_u64 && a < region_hi,
            "Reservation test failed: allocated frame outside region"
        );
        allocated += 1;
        assert!(
            allocated <= total_pages,
            "Reservation test failed: allocator overran region"
        );
    }
    assert!(
        allocated == total_pages - resv_pages,
        "Reservation test failed: allocatable count != total - reserved"
    );

    kprintln!(
        "  Reservation self-test passed: {} pages allocatable, {} reserved",
        allocated,
        resv_pages
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn metadata_shape(
        allocator: &BuddyAllocator,
    ) -> (*const AtomicU8, usize, usize, *const u64, usize, usize) {
        (
            allocator.page_state.as_ptr(),
            allocator.page_state.len(),
            allocator.page_state.capacity(),
            allocator.free_map.words.as_ptr(),
            allocator.free_map.words.len(),
            allocator.free_map.words.capacity(),
        )
    }

    #[test]
    fn fixed_metadata_does_not_grow_during_split_and_merge() {
        let base = PhysAddr::new(0x3000_0000);
        let mut allocator = BuddyAllocator::new(base, 16 * 1024 * 1024).expect("construct");
        let shape = metadata_shape(&allocator);
        let initial_free = allocator.free_pages;

        let mut frames = Vec::new();
        frames.try_reserve_exact(1024).expect("test frame ledger");
        for _ in 0..1024 {
            frames.push(allocator.try_alloc_pages(0).expect("order-0 split"));
        }
        for frame in frames.into_iter().rev() {
            allocator.try_free_pages(frame, 0).expect("order-0 merge");
        }

        assert_eq!(allocator.free_pages, initial_free);
        assert_eq!(metadata_shape(&allocator), shape);
        assert_eq!(allocator.validate_metadata(), Ok(()));
    }

    /// Leak `bytes` of 8-byte-aligned storage pre-filled with `fill`, standing
    /// in for boot-reserved frames reached through the direct map.
    fn leaked_storage(bytes: usize, fill: u64) -> &'static mut [u8] {
        let words = bytes.div_ceil(8);
        let mut backing = Vec::new();
        backing.try_reserve_exact(words).expect("test storage");
        backing.resize(words, fill);
        let backing: &'static mut [u64] = backing.leak();
        // SAFETY: the leaked words are exclusively owned for 'static and every
        // byte of a u64 is a valid u8.
        unsafe { core::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), words * 8) }
    }

    #[test]
    fn boot_storage_matches_heap_allocator_and_overwrites_storage() {
        let base = PhysAddr::new(0x3800_0000);
        let size = 16 * 1024 * 1024;
        let reserved = [(0x3800_0000 + 0x10_0000, 0x3000u64)];
        let bytes = BuddyAllocator::metadata_bytes(size).expect("metadata size");
        // 4096 pages of state plus the order bitmaps.
        assert!(bytes >= size / PAGE_SIZE);

        // Garbage-filled storage must be fully reinitialized, not trusted.
        let storage = leaked_storage(bytes, u64::MAX);
        let mut boot = BuddyAllocator::new_with_reservations_in(base, size, &reserved, storage)
            .expect("boot-storage allocator");
        let mut heap =
            BuddyAllocator::new_with_reservations(base, size, &reserved).expect("heap allocator");
        assert!(matches!(boot.page_state, PageStateStore::Boot(_)));
        assert!(matches!(boot.free_map.words, MetadataStore::Boot(_)));
        assert_eq!(boot.page_state, heap.page_state);
        assert_eq!(boot.free_map.words, heap.free_map.words);
        assert_eq!(boot.free_pages, heap.free_pages);
        assert_eq!(boot.reserved_pages, heap.reserved_pages);

        let mut frames = Vec::new();
        frames.try_reserve_exact(32).expect("test frame ledger");
        for order in [0usize, 3, 10, 0, 5, 1] {
            let frame = boot.try_alloc_pages(order).expect("boot alloc");
            assert_eq!(heap.try_alloc_pages(order), Ok(frame));
            frames.push((frame, order));
        }
        for (frame, order) in frames.into_iter().rev() {
            assert_eq!(boot.try_free_pages(frame, order), Ok(()));
            assert_eq!(heap.try_free_pages(frame, order), Ok(()));
        }
        assert_eq!(boot.page_state, heap.page_state);
        assert_eq!(boot.free_map.words, heap.free_map.words);
        assert_eq!(boot.validate_metadata(), Ok(()));
    }

    #[test]
    fn boot_storage_rejects_short_or_misaligned_storage() {
        let base = PhysAddr::new(0x3c00_0000);
        let size = 2 * 1024 * 1024;
        let bytes = BuddyAllocator::metadata_bytes(size).expect("metadata size");

        let short = leaked_storage(bytes, 0);
        let short = short.split_at_mut(bytes - 1).0;
        assert_eq!(
            BuddyAllocator::new_with_reservations_in(base, size, &[], short).err(),
            Some(BuddyInitError::MetadataAllocationFailed)
        );

        // Shift the start by one byte: the state bytes are still long enough,
        // but the bitmap words would be misaligned.
        let shifted = leaked_storage(bytes + 8, 0).split_at_mut(1).1;
        assert_eq!(
            BuddyAllocator::new_with_reservations_in(base, size, &[], shifted).err(),
            Some(BuddyInitError::RegionMisaligned)
        );
    }

    #[test]
    fn rejected_frees_leave_metadata_byte_exact() {
        let base = PhysAddr::new(0x3400_0000);
        let mut allocator = BuddyAllocator::new(base, 2 * 1024 * 1024).expect("construct");
        let frame = allocator.try_alloc_pages(2).expect("allocate order 2");

        let words = allocator.free_map.words.clone();
        let states = allocator.page_state.snapshot_bytes();
        let counts = allocator.free_map.block_count;
        let cursors = allocator.free_map.search_cursor;
        let free_pages = allocator.free_pages;
        assert_eq!(
            allocator.try_free_pages(frame, 1),
            Err(FreeError::OrderMismatch)
        );
        assert_eq!(allocator.free_map.words, words);
        assert_eq!(allocator.page_state.snapshot_bytes(), states);
        assert_eq!(allocator.free_map.block_count, counts);
        assert_eq!(allocator.free_map.search_cursor, cursors);
        assert_eq!(allocator.free_pages, free_pages);
        assert!(!allocator.poisoned);

        let interior = PhysFrame::from_start_address(frame.start_address() + PAGE_SIZE as u64)
            .expect("aligned interior frame");
        assert_eq!(
            allocator.try_free_pages(interior, 2),
            Err(FreeError::AddressMisaligned)
        );
        assert_eq!(allocator.free_map.words, words);
        assert_eq!(allocator.page_state.snapshot_bytes(), states);
        assert_eq!(allocator.free_pages, free_pages);

        allocator.try_free_pages(frame, 2).expect("valid free");
        let words = allocator.free_map.words.clone();
        let states = allocator.page_state.snapshot_bytes();
        let counts = allocator.free_map.block_count;
        let free_pages = allocator.free_pages;
        assert_eq!(
            allocator.try_free_pages(frame, 2),
            Err(FreeError::NotAllocationStart)
        );
        assert_eq!(allocator.free_map.words, words);
        assert_eq!(allocator.page_state.snapshot_bytes(), states);
        assert_eq!(allocator.free_map.block_count, counts);
        assert_eq!(allocator.free_pages, free_pages);
        assert!(!allocator.poisoned);
    }

    #[test]
    fn overlapping_free_metadata_poison_is_fail_closed() {
        let base = PhysAddr::new(0x3800_0000);
        let mut allocator = BuddyAllocator::new(base, 2 * 1024 * 1024).expect("construct");
        let frame = allocator.try_alloc_pages(0).expect("allocate");
        let block_idx = ((frame.start_address() - base) / PAGE_SIZE as u64) as usize;
        let injected = allocator
            .free_map
            .location(0, block_idx)
            .expect("in-range free bit");
        assert!(!allocator.free_map.is_set(injected));
        allocator.free_map.commit_set(injected, true);

        let words = allocator.free_map.words.clone();
        let states = allocator.page_state.snapshot_bytes();
        let free_pages = allocator.free_pages;
        assert_eq!(
            allocator.try_free_pages(frame, 0),
            Err(FreeError::MetadataCorrupt)
        );
        assert!(allocator.poisoned);
        assert_eq!(allocator.free_map.words, words);
        assert_eq!(allocator.page_state.snapshot_bytes(), states);
        assert_eq!(allocator.free_pages, free_pages);
        assert_eq!(
            allocator.try_alloc_pages(0),
            Err(AllocError::AllocatorPoisoned)
        );
    }

    #[test]
    fn constructor_handles_holes_and_rejects_truncated_regions() {
        let base = PhysAddr::new(0x3c00_0000);
        assert_eq!(
            BuddyAllocator::new(base, PAGE_SIZE - 1).err(),
            Some(BuddyInitError::RegionMisaligned)
        );

        let size = 13 * PAGE_SIZE;
        let reservations = [
            (base.as_u64() + PAGE_SIZE as u64 / 2, PAGE_SIZE as u64),
            (base.as_u64() + 11 * PAGE_SIZE as u64, 4 * PAGE_SIZE as u64),
        ];
        let allocator =
            BuddyAllocator::new_with_reservations(base, size, &reservations).expect("holes");
        assert_eq!(allocator.reserved_pages, 4);
        assert_eq!(allocator.free_pages, 9);
        assert_eq!(allocator.validate_metadata(), Ok(()));
    }

    fn make_test_pool(base: u64, size: usize, reserved: &[(u64, u64)]) -> PcpBuddyPool {
        let pool = PcpBuddyPool::new();
        let allocator = BuddyAllocator::new_with_reservations(PhysAddr::new(base), size, reserved)
            .expect("test buddy pool");
        pool.publish(allocator);
        pool
    }

    #[test]
    fn pcp_hit_and_lifo_reuse_without_buddy_drift() {
        let pool = make_test_pool(0x4000_0000, 4 * 1024 * 1024, &[]);
        let initial_free = pool.stats().unwrap().free_pages;

        let f1 = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("first order-0 alloc refills PCP");
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - 1);
        assert_eq!(pool.pcp_stats().refills, 1);

        pool.try_free_order0_with(f1, 0, |_| 0, |_| {})
            .expect("free into PCP");
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);

        let f2 = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("LIFO PCP hit");
        assert_eq!(f2, f1, "PCP must LIFO-reuse the most recently freed frame");
        assert_eq!(pool.pcp_stats().hits, 1);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - 1);

        pool.try_free_order0_with(f2, 0, |_| 0, |_| {})
            .expect("final free");
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        pool.drain_all_pcp(4);
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    #[test]
    fn pcp_scrub_before_reuse_on_refill_and_free() {
        let pool = make_test_pool(0x4100_0000, 2 * 1024 * 1024, &[]);
        let scrubs = AtomicUsize::new(0);

        // Cold miss refills PCP_REFILL_BATCH (16) pages -> all 16 scrubbed.
        let f1 = pool
            .try_alloc_order0_with(
                0,
                4,
                |_| {
                    scrubs.fetch_add(1, Ordering::Relaxed);
                },
                false,
            )
            .expect("cold alloc");
        assert_eq!(scrubs.load(Ordering::Relaxed), PCP_REFILL_BATCH);

        // Freeing f1 scrubs before pushing into PCP (+1).
        pool.try_free_order0_with(
            f1,
            0,
            |_| 0,
            |_| {
                scrubs.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("free scrubs");
        assert_eq!(scrubs.load(Ordering::Relaxed), PCP_REFILL_BATCH + 1);

        // Popping f1 from PCP reuses the already-scrubbed frame (0 extra scrubs).
        let f2 = pool
            .try_alloc_order0_with(
                0,
                4,
                |_| {
                    scrubs.fetch_add(1, Ordering::Relaxed);
                },
                false,
            )
            .expect("hot hit");
        assert_eq!(f2, f1);
        assert_eq!(scrubs.load(Ordering::Relaxed), PCP_REFILL_BATCH + 1);

        // Return f2 to PCP (+1 scrub), drain all 16 zeroed frames back to buddy
        // (`PAGE_FREE_ZEROED`), then refill again: zero extra scrubs because
        // buddy remembers every drained PCP frame is already zeroed.
        pool.try_free_order0_with(
            f2,
            0,
            |_| 0,
            |_| {
                scrubs.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("free f2");
        assert_eq!(scrubs.load(Ordering::Relaxed), PCP_REFILL_BATCH + 2);
        assert_eq!(pool.drain_all_pcp(4), PCP_REFILL_BATCH);
        let f3 = pool
            .try_alloc_order0_with(
                0,
                4,
                |_| {
                    scrubs.fetch_add(1, Ordering::Relaxed);
                },
                false,
            )
            .expect("refill of already-zeroed buddy frames");
        assert_eq!(
            scrubs.load(Ordering::Relaxed),
            PCP_REFILL_BATCH + 2,
            "drained PCP frames marked PAGE_FREE_ZEROED must not be double-scrubbed on refill"
        );
        pool.try_free_order0_with(f3, 0, |_| 0, |_| {})
            .expect("cleanup f3");
        pool.drain_all_pcp(4);

        // Allocate and free an order-1 block directly via buddy (marks both
        // frames dirty `PAGE_FREE`); subsequent order-0 refill MUST scrub those
        // dirty frames again.
        let dirty_block = pool
            .try_alloc_multi_with(1, 2, 4, false, AllocClass::Kernel)
            .expect("order-1 alloc");
        pool.try_free_multi_with(dirty_block, 1, |_| 0)
            .expect("order-1 dirty free");
        let dirty_scrubs = AtomicUsize::new(0);
        let _ = pool
            .try_alloc_order0_with(
                0,
                4,
                |_| {
                    dirty_scrubs.fetch_add(1, Ordering::Relaxed);
                },
                false,
            )
            .expect("refill after dirty multi-order free");
        assert!(
            dirty_scrubs.load(Ordering::Relaxed) >= 2,
            "unscrubbed higher-order buddy frames must be scrubbed on order-0 refill"
        );
    }

    #[test]
    fn pcp_rejects_partial_free_of_higher_order_block() {
        let pool = make_test_pool(0x4200_0000, 2 * 1024 * 1024, &[]);
        let frame = pool
            .try_alloc_multi_with(3, 8, 4, false, AllocClass::Kernel)
            .expect("order-3 alloc");
        let free_after_alloc = pool.stats().unwrap().free_pages;

        // Attempting order-0 PCP free on an order-3 block must fail closed with
        // OrderMismatch without poisoning the allocator or altering free_pages.
        assert_eq!(
            pool.try_free_order0_with(frame, 0, |_| 0, |_| {}),
            Err(FreeError::OrderMismatch)
        );
        assert_eq!(pool.stats().unwrap().free_pages, free_after_alloc);
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert!(!pool.poisoned.load(Ordering::Acquire));

        // Tail page of the order-3 block must also be rejected.
        let tail = PhysFrame::containing_address(frame.start_address() + PAGE_SIZE as u64);
        assert_eq!(
            pool.try_free_order0_with(tail, 0, |_| 0, |_| {}),
            Err(FreeError::NotAllocationStart)
        );
        assert_eq!(pool.stats().unwrap().free_pages, free_after_alloc);

        // Proper order-3 free succeeds.
        assert_eq!(pool.try_free_multi_with(frame, 3, |_| 0), Ok(()));
    }

    #[test]
    fn pcp_rejects_double_free_and_reserved_frame() {
        let reserved_phys = 0x4300_0000 + 4 * PAGE_SIZE as u64;
        let pool = make_test_pool(
            0x4300_0000,
            2 * 1024 * 1024,
            &[(reserved_phys, PAGE_SIZE as u64)],
        );
        let initial_free = pool.stats().unwrap().free_pages;

        let reserved_frame = PhysFrame::containing_address(PhysAddr::new(reserved_phys));
        assert_eq!(
            pool.try_free_order0_with(reserved_frame, 0, |_| 0, |_| {}),
            Err(FreeError::ReservedPage)
        );
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);

        let f = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("alloc");
        assert_eq!(pool.try_free_order0_with(f, 0, |_| 0, |_| {}), Ok(()));
        let free_after_first = pool.stats().unwrap().free_pages;
        assert_eq!(free_after_first, initial_free);

        // Second free hits PAGE_PCP_CACHED -> rejected cleanly.
        assert_eq!(
            pool.try_free_order0_with(f, 0, |_| 0, |_| {}),
            Err(FreeError::NotAllocationStart)
        );
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert!(!pool.poisoned.load(Ordering::Acquire));
    }

    #[test]
    fn pcp_rejects_frame_with_nonzero_cow_refcount() {
        let pool = make_test_pool(0x4400_0000, 2 * 1024 * 1024, &[]);
        let f = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("alloc");
        let free_after_alloc = pool.stats().unwrap().free_pages;

        // Simulate active COW/shared mapping reference (refcount = 2).
        assert_eq!(
            pool.try_free_order0_with(f, 0, |_| 2, |_| {}),
            Err(FreeError::PageStillReferenced)
        );
        assert_eq!(pool.pcp_stats().refcount_rejections, 1);
        assert_eq!(pool.stats().unwrap().free_pages, free_after_alloc);

        // Once refcount drops to 0, reclamation succeeds.
        assert_eq!(pool.try_free_order0_with(f, 0, |_| 0, |_| {}), Ok(()));
        assert_eq!(pool.stats().unwrap().free_pages, free_after_alloc + 1);
    }

    #[test]
    fn pcp_overflow_drains_batch_and_coalesces() {
        let pool = make_test_pool(0x4500_0000, 4 * 1024 * 1024, &[]);
        let initial_free = pool.stats().unwrap().free_pages;
        let total = PCP_HIGH_WATERMARK + 16;

        let mut frames = Vec::new();
        for _ in 0..total {
            frames.push(
                pool.try_alloc_order0_with(0, 4, |_| {}, false)
                    .expect("alloc"),
            );
        }
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - total);

        for frame in frames {
            pool.try_free_order0_with(frame, 0, |_| 0, |_| {})
                .expect("free");
        }
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert!(
            pool.pcp_stats().drains >= 1,
            "overflowing PCP_HIGH_WATERMARK must trigger batch drain to buddy"
        );
        assert!(pool.pcp_stats().cached_pages <= PCP_HIGH_WATERMARK);

        pool.drain_all_pcp(4);
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    #[test]
    fn pcp_cross_cpu_drain_prevents_false_exhaustion() {
        // Tiny 16-page (64 KiB) buddy window: CPU 1 caches all 16 pages in
        // PCP (using Emergency class so the refill bypasses the Kernel reserve
        // floor), leaving buddy with 0 free pages.
        let pool = make_test_pool(0x4600_0000, 16 * PAGE_SIZE, &[]);
        let f = pool
            .try_alloc_order0_inner(1, 4, |_| {}, false, false, AllocClass::Emergency)
            .expect("cpu 1 refill");
        pool.try_free_order0_with(f, 1, |_| 0, |_| {})
            .expect("cpu 1 free back to PCP");
        assert_eq!(pool.pcp_stats().cached_pages, 16);
        assert_eq!(pool.buddy.lock().as_ref().unwrap().free_pages, 0);

        // CPU 0 requests an order-2 (4 contiguous pages) block: must drain
        // CPU 1's PCP, coalesce in buddy, and succeed instead of Exhausted.
        let block = pool
            .try_alloc_multi_with(2, 4, 4, false, AllocClass::Kernel)
            .expect("cross-CPU PCP drain must satisfy higher-order alloc");
        assert_eq!(pool.pcp_stats().cross_cpu_drains, 1);
        assert_eq!(pool.stats().unwrap().free_pages, 12);

        assert_eq!(pool.try_free_multi_with(block, 2, |_| 0), Ok(()));
        assert_eq!(pool.stats().unwrap().free_pages, 16);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn pcp_multithread_concurrent_alloc_free_stress() {
        use std::sync::Arc;
        use std::thread;

        let pool = Arc::new(make_test_pool(0x4700_0000, 16 * 1024 * 1024, &[]));
        let initial_free = pool.stats().unwrap().free_pages;
        let threads = 8usize;
        let iters = 1_500usize;

        let mut handles = Vec::new();
        for tid in 0..threads {
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                let mut held = [None; 8];
                for iter in 0..iters {
                    let slot = iter & 7;
                    if let Some(old) = held[slot].take() {
                        p.try_free_order0_with(old, tid, |_| 0, |_| {})
                            .expect("concurrent order-0 free");
                    }
                    let f = p
                        .try_alloc_order0_with(tid, threads, |_| {}, false)
                        .expect("concurrent order-0 alloc");
                    held[slot] = Some(f);

                    if iter % 64 == 0 {
                        if let Ok(multi) =
                            p.try_alloc_multi_with(2, 4, threads, false, AllocClass::Kernel)
                        {
                            p.try_free_multi_with(multi, 2, |_| 0)
                                .expect("concurrent order-2 free");
                        }
                    }
                }
                for frame in held.into_iter().flatten() {
                    p.try_free_order0_with(frame, tid, |_| 0, |_| {})
                        .expect("final thread free");
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }

        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        pool.drain_all_pcp(threads);
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert!(pool.pcp_stats().hits > 0, "concurrent stress must hit PCP");
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    /// Issue #109 rollup audit (ASTRA-3): `try_with_allocator` must recover
    /// order-0 frames cached in PCP magazines when buddy is empty, and fail
    /// closed (`None` / Busy) if the magazine holding the only free frames is
    /// contended instead of returning spurious OOM.
    #[test]
    fn try_with_allocator_recovers_pcp_frames_when_buddy_empty() {
        let pool = make_test_pool(0x4800_0000, 16 * PAGE_SIZE, &[]);
        let f = pool
            .try_alloc_order0_inner(1, 4, |_| {}, false, false, AllocClass::Emergency)
            .expect("cpu 1 refill");
        pool.try_free_order0_with(f, 1, |_| 0, |_| {})
            .expect("cpu 1 free back to PCP");
        assert_eq!(pool.pcp_stats().cached_pages, 16);
        assert_eq!(pool.buddy.lock().as_ref().unwrap().free_pages, 0);

        // When CPU 1's PCP magazine is contended and buddy is empty, must fail
        // closed with `None` (Busy/EAGAIN) rather than spurious `Some(None)` OOM.
        {
            let _held = pool.pcp[1].lock.lock();
            assert!(pool
                .try_with_allocator_with(4, |buddy| buddy.alloc_pages(0))
                .is_none());
        }

        // Once uncontended, `try_with_allocator_with` drains PCP and allocates.
        let frame = pool
            .try_with_allocator_with(4, |buddy| buddy.alloc_pages(0))
            .expect("try_with_allocator must succeed")
            .expect("fault allocator must recover cached PCP frame");
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert_eq!(pool.stats().unwrap().free_pages, 15);
        pool.buddy.lock().as_mut().unwrap().free_pages(frame, 0);
        assert_eq!(pool.stats().unwrap().free_pages, 16);

        // Simulate in-flight `drain_all_pcp` (magazine already emptied, `cached_count > 0`
        // awaiting buddy lock) while buddy has 0 free pages: must return retryable `None`.
        let mut drained_frames = [PhysFrame::containing_address(PhysAddr::new(0)); 16];
        {
            let mut b = pool.buddy.lock();
            for slot in &mut drained_frames {
                *slot = b.as_mut().unwrap().alloc_pages(0).expect("drain buddy");
            }
            assert_eq!(b.as_ref().unwrap().free_pages, 0);
        }
        pool.pcp[1].cached_count.store(1, Ordering::Release);
        assert!(
            pool.try_with_allocator_with(4, |buddy| buddy.alloc_pages(0))
                .is_none(),
            "in-flight PCP frames must fail closed with Busy (None) instead of spurious OOM"
        );
        pool.pcp[1].cached_count.store(0, Ordering::Release);
        {
            let mut b = pool.buddy.lock();
            for frame in drained_frames {
                b.as_mut().unwrap().free_pages(frame, 0);
            }
        }
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    #[test]
    fn pcp_batch_alloc_and_free_preserves_zeroing_and_conservation() {
        const BATCH: usize = PCP_HIGH_WATERMARK + 16;
        const POOL_PAGES: usize = 512;
        let pool = make_test_pool(0x5000_0000, POOL_PAGES * PAGE_SIZE, &[]);
        let initial_free = pool.stats().unwrap().free_pages;
        assert_eq!(initial_free, POOL_PAGES);

        let mut frames = [PhysFrame::containing_address(PhysAddr::new(0)); BATCH];
        let scrubbed = AtomicUsize::new(0);
        let got = pool
            .try_alloc_order0_batch_with(
                &mut frames,
                0,
                4,
                |_| {
                    scrubbed.fetch_add(1, Ordering::Relaxed);
                },
                false,
                AllocClass::Kernel,
            )
            .expect("batch alloc frames");
        assert_eq!(got, BATCH);
        assert_eq!(scrubbed.load(Ordering::Relaxed), BATCH);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - BATCH);

        // Batch-free all frames: PCP_HIGH_WATERMARK enter PCP, remainder overflow
        // directly to buddy as PAGE_FREE_ZEROED. Keep one frame referenced to verify Invariant S1.
        let ref_frame = frames[10];
        let ref_idx =
            ((ref_frame.start_address().as_u64() - 0x5000_0000) / PAGE_SIZE as u64) as usize;
        let free_scrubs = AtomicUsize::new(0);
        pool.free_order0_batch_with(
            &frames,
            0,
            |idx| if idx == ref_idx { 1 } else { 0 },
            |_| {
                free_scrubs.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(free_scrubs.load(Ordering::Relaxed), BATCH - 1);
        assert_eq!(pool.pcp_stats().cached_pages, PCP_HIGH_WATERMARK);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - 1);

        // Re-allocating BATCH-1 frames hits PCP + buddy PAGE_FREE_ZEROED:
        // ZERO redundant scrubs needed!
        let mut again = [PhysFrame::containing_address(PhysAddr::new(0)); BATCH - 1];
        let second_scrubs = AtomicUsize::new(0);
        let got2 = pool
            .try_alloc_order0_batch_with(
                &mut again,
                0,
                4,
                |_| {
                    second_scrubs.fetch_add(1, Ordering::Relaxed);
                },
                false,
                AllocClass::Kernel,
            )
            .expect("second batch alloc frames");
        assert_eq!(got2, BATCH - 1);
        assert_eq!(
            second_scrubs.load(Ordering::Relaxed),
            0,
            "PCP hits and PCP-drained PAGE_FREE_ZEROED frames must skip redundant scrubs"
        );
        assert_eq!(pool.stats().unwrap().free_pages, initial_free - BATCH);

        // Free everything cleanly (refcount now 0) and verify full conservation.
        pool.free_order0_batch_with(&again, 0, |_| 0, |_| {});
        pool.free_order0_batch_with(&[ref_frame], 0, |_| 0, |_| {});
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        pool.drain_all_pcp(4);
        assert_eq!(pool.pcp_stats().cached_pages, 0);
        assert_eq!(pool.stats().unwrap().free_pages, initial_free);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    #[test]
    fn multi_zone_pool_alloc_free_pcp_and_below_limit() {
        let low_base = 0x1000_0000u64; // 256 MiB
        let high_base = 0x1_0000_0000u64; // 4 GiB (above 3-4 GiB PCI hole)
        let zone_size = 512 * PAGE_SIZE; // 2 MiB per zone

        let low = BuddyAllocator::new(PhysAddr::new(low_base), zone_size).expect("low zone");
        let high = BuddyAllocator::new(PhysAddr::new(high_base), zone_size).expect("high zone");
        let pool = PcpBuddyPool::new();
        let mut zones = [Some(low), Some(high)];
        pool.publish_zones(&mut zones);

        let initial = pool.stats().expect("multi-zone stats");
        assert_eq!(initial.total_pages, 1024);
        assert_eq!(initial.free_pages, 1024);

        // Normal allocation prefers the highest zone first (>= 4 GiB).
        let high_frame = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("high-zone alloc");
        assert!(
            high_frame.start_address().as_u64() >= high_base,
            "expected allocation from high zone (>= 4 GiB), got {:#x}",
            high_frame.start_address().as_u64()
        );

        // Constrained allocation below 4 GiB draws strictly from low zone.
        let low_frame = pool
            .try_alloc_below_with(0, high_base, 4, AllocClass::Kernel)
            .expect("low-zone constrained alloc");
        let low_addr = low_frame.start_address().as_u64();
        assert!(
            low_addr >= low_base && low_addr < low_base + zone_size as u64,
            "expected allocation in low zone, got {:#x}",
            low_addr
        );

        // Free both frames back through PCP and drain across CPUs: exact conservation.
        pool.try_free_order0_with_phys(high_frame, 0, |_, _| 0, |_| {})
            .expect("free high frame");
        pool.try_free_order0_with_phys(low_frame, 1, |_, _| 0, |_| {})
            .expect("free low frame");
        let _ = pool.drain_all_pcp(4);
        let final_stats = pool.stats().expect("final multi-zone stats");
        assert_eq!(final_stats.free_pages, initial.free_pages);
        assert_eq!(final_stats.used_pages, 0);
    }

    #[test]
    fn multi_zone_rejects_hole_addresses_and_preserves_refcount_guard() {
        let low_base = 0x1000_0000u64;
        let high_base = 0x1_0000_0000u64;
        let zone_size = 256 * PAGE_SIZE;

        let low = BuddyAllocator::new(PhysAddr::new(low_base), zone_size).expect("low zone");
        let high = BuddyAllocator::new(PhysAddr::new(high_base), zone_size).expect("high zone");
        let pool = PcpBuddyPool::new();
        let mut zones = [Some(low), Some(high)];
        pool.publish_zones(&mut zones);

        // Address inside the PCI MMIO hole between Zone 0 and Zone 1 fails closed.
        let hole_frame = PhysFrame::containing_address(PhysAddr::new(0xE000_0000));
        assert_eq!(
            pool.try_free_order0_with_phys(hole_frame, 0, |_, _| 0, |_| {}),
            Err(FreeError::RangeOutOfBounds)
        );
        // Address below Zone 0 reports AddressBelowBase.
        let below_frame = PhysFrame::containing_address(PhysAddr::new(0x0010_0000));
        assert_eq!(
            pool.try_free_order0_with_phys(below_frame, 0, |_, _| 0, |_| {}),
            Err(FreeError::AddressBelowBase)
        );

        // Non-zero COW refcount on a Zone 1 (>4 GiB) frame rejects reclamation.
        let high_frame = pool
            .try_alloc_order0_with(0, 4, |_| {}, false)
            .expect("alloc high frame");
        let high_phys = high_frame.start_address().as_u64();
        assert_eq!(
            pool.try_free_order0_with_phys(
                high_frame,
                0,
                |phys, _| u32::from(phys == high_phys),
                |_| {}
            ),
            Err(FreeError::PageStillReferenced)
        );
        // Once refcount drops to 0, free succeeds cleanly.
        assert_eq!(
            pool.try_free_order0_with_phys(high_frame, 0, |_, _| 0, |_| {}),
            Ok(())
        );
    }

    #[test]
    fn buddy_low_watermark_formula_and_reclaim_hook_nonreentrant() {
        // Pure watermark formula across tiny, 256M, 2G, 4G, and 64G page counts.
        assert_eq!(compute_low_watermark_pages(0), 0);
        assert_eq!(compute_low_watermark_pages(32), 8);
        assert_eq!(compute_low_watermark_pages(1024), 64);
        assert_eq!(compute_low_watermark_pages(49_152), 1536); // ~192 MiB -> 6 MiB
        assert_eq!(compute_low_watermark_pages(512 * 1024), 4096); // 2 GiB -> 16 MiB cap
        assert_eq!(compute_low_watermark_pages(1024 * 1024), 4096); // 4 GiB -> 16 MiB cap

        static REENTRANT_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn reentrant_hook(target: usize) -> LowWatermarkReclaimOutcome {
            REENTRANT_CALLS.fetch_add(1, Ordering::AcqRel);
            // Nested call must be suppressed by the non-reentrancy guard and report busy!
            assert_eq!(
                invoke_low_watermark_reclaim(target),
                LowWatermarkReclaimOutcome {
                    reclaimed_pages: 0,
                    busy: true,
                }
            );
            LowWatermarkReclaimOutcome {
                reclaimed_pages: target,
                busy: false,
            }
        }

        let prev_hook = LOW_WATERMARK_RECLAIM_HOOK.load(Ordering::Acquire);
        REENTRANT_CALLS.store(0, Ordering::Release);
        register_low_watermark_reclaim_hook(reentrant_hook);
        let before = low_watermark_reclaim_stats();
        let outcome = invoke_low_watermark_reclaim(16);
        assert_eq!(
            outcome,
            LowWatermarkReclaimOutcome {
                reclaimed_pages: 16,
                busy: false,
            }
        );
        assert_eq!(REENTRANT_CALLS.load(Ordering::Acquire), 1);
        let after = low_watermark_reclaim_stats();
        assert!(after.invocations >= before.invocations + 1);
        assert!(after.pages_reclaimed >= before.pages_reclaimed + 16);
        LOW_WATERMARK_RECLAIM_HOOK.store(prev_hook, Ordering::Release);
    }

    #[test]
    fn alloc_2m_huge_as_order0_aligned_and_subpage_free_coalesces() {
        let base = PhysAddr::new(0x0040_0000); // 4 MiB (2 MiB aligned)
        let size = 4 * 1024 * 1024; // 4 MiB = 1024 pages
        let mut alloc = BuddyAllocator::new(base, size).expect("init aligned buddy");
        let initial_free = alloc.stats().free_pages;

        let (huge, _zeroed) = alloc
            .try_alloc_2m_huge_as_order0()
            .expect("allocate 2 MiB huge span");
        assert_eq!(
            huge.start_address().as_u64() & HUGE_PAGE_2M_MASK,
            0,
            "2 MiB huge frame must be physically 2 MiB aligned"
        );
        assert_eq!(alloc.stats().free_pages, initial_free - HUGE_PAGE_2M_PAGES);

        // Every subpage must be independently freeable as order-0 without OrderMismatch.
        let huge_phys = huge.start_address().as_u64();
        for i in 0..HUGE_PAGE_2M_PAGES {
            let sub = PhysFrame::containing_address(PhysAddr::new(huge_phys + (i as u64) * 4096));
            alloc
                .try_free_pages(sub, 0)
                .expect("free huge subpage as order-0");
        }
        assert_eq!(alloc.stats().free_pages, initial_free);

        // Coalescing must allow re-allocating a fresh 2 MiB huge span immediately.
        let (huge2, _) = alloc
            .try_alloc_2m_huge_as_order0()
            .expect("re-allocate coalesced 2 MiB huge span");
        assert_eq!(huge2.start_address().as_u64() & HUGE_PAGE_2M_MASK, 0);
    }

    #[test]
    fn alloc_2m_huge_as_order0_unaligned_zone_fallback() {
        let base = PhysAddr::new(0x0010_1000); // 4 KiB aligned, NOT 2 MiB aligned
        let size = 8 * 1024 * 1024; // 8 MiB = 2048 pages (contains order-10 block)
        let mut alloc = BuddyAllocator::new(base, size).expect("init unaligned buddy");
        let initial_free = alloc.stats().free_pages;

        let (huge, _) = alloc
            .try_alloc_2m_huge_as_order0()
            .expect("order-10 fallback must find 2 MiB-aligned window");
        let huge_phys = huge.start_address().as_u64();
        assert_eq!(huge_phys & HUGE_PAGE_2M_MASK, 0);
        assert!(huge_phys >= base.as_u64());
        assert!(huge_phys + HUGE_PAGE_2M_SIZE as u64 <= base.as_u64() + size as u64);
        assert_eq!(
            alloc.stats().free_pages,
            initial_free - HUGE_PAGE_2M_PAGES,
            "prefix and suffix subpages must be returned to buddy"
        );

        for i in 0..HUGE_PAGE_2M_PAGES {
            let sub = PhysFrame::containing_address(PhysAddr::new(huge_phys + (i as u64) * 4096));
            alloc
                .try_free_pages(sub, 0)
                .expect("free unaligned-zone huge subpage as order-0");
        }
        assert_eq!(alloc.stats().free_pages, initial_free);
    }

    #[test]
    fn compact_2m_block_scan_and_excluded_alloc_coalesces_order9() {
        let base = PhysAddr::new(0x0020_0000); // 2 MiB aligned
        let size = 4 * 1024 * 1024; // 4 MiB = two 2 MiB pageblocks
        let block0 = base.as_u64();
        let block1 = block0 + HUGE_PAGE_2M_SIZE as u64;
        let mut alloc = BuddyAllocator::new(base, size).expect("init 4 MiB buddy");

        // Fragment both 2 MiB pageblocks: allocate 2 frames in block0 and 1 frame in block1
        // by splitting both 2 MiB blocks into order-0 and freeing the rest.
        let (h0, _) = alloc.try_alloc_2m_huge_as_order0().expect("alloc h0");
        let (h1, _) = alloc.try_alloc_2m_huge_as_order0().expect("alloc h1");
        assert_eq!(h0.start_address().as_u64(), block0);
        assert_eq!(h1.start_address().as_u64(), block1);
        // Keep 2 order-0 pages in block0 (indices 0, 1) and 1 order-0 page in block1 (index 0).
        for i in 2..HUGE_PAGE_2M_PAGES {
            alloc
                .try_free_pages(
                    PhysFrame::containing_address(PhysAddr::new(block0 + (i as u64) * 4096)),
                    0,
                )
                .expect("free block0 rest");
        }
        for i in 1..HUGE_PAGE_2M_PAGES {
            alloc
                .try_free_pages(
                    PhysFrame::containing_address(PhysAddr::new(block1 + (i as u64) * 4096)),
                    0,
                )
                .expect("free block1 rest");
        }
        assert!(!alloc.has_free_order_block(HUGE_PAGE_2M_ORDER));
        assert!(matches!(
            alloc.try_alloc_2m_huge_as_order0(),
            Err(AllocError::Exhausted)
        ));

        // Scanner must pick block1 (1 allocated order-0 page vs 2 in block0).
        let mut cands = [0u64; 16];
        let scan = alloc.scan_compactable_2m_block(0, 4, &mut cands);
        assert_eq!(scan.block_phys, block1);
        assert_eq!(scan.candidate_count, 1);
        assert_eq!(scan.total_order0_in_block, 1);
        assert_eq!(cands[0], block1);

        // Excluded destination allocation must land outside block1 (inside block0)
        // and never split order >= HUGE_PAGE_2M_ORDER.
        let (dst, _) = alloc
            .try_alloc_order0_excluding_range(
                block1,
                block1 + HUGE_PAGE_2M_SIZE as u64,
                HUGE_PAGE_2M_ORDER,
            )
            .expect("allocate destination outside block1");
        let dst_phys = dst.start_address().as_u64();
        assert!(
            dst_phys >= block0 && dst_phys < block1,
            "destination {dst_phys:#x} must lie outside block1 ({block1:#x})"
        );

        // Simulating migration completion: free source page in block1 -> order-9 coalesces!
        alloc
            .try_free_pages(PhysFrame::containing_address(PhysAddr::new(cands[0])), 0)
            .expect("free migrated source frame");
        assert!(alloc.has_free_order_block(HUGE_PAGE_2M_ORDER));

        // Now excluding block0 with max_split_order == HUGE_PAGE_2M_ORDER must NOT split
        // the newly coalesced free 2 MiB block in block1.
        assert!(matches!(
            alloc.try_alloc_order0_excluding_range(
                block0,
                block0 + HUGE_PAGE_2M_SIZE as u64,
                HUGE_PAGE_2M_ORDER,
            ),
            Err(AllocError::Exhausted)
        ));

        // And a real 2 MiB allocation now succeeds immediately from coalesced block1!
        let (huge, _) = alloc
            .try_alloc_2m_huge_as_order0()
            .expect("alloc coalesced 2 MiB block");
        assert_eq!(huge.start_address().as_u64(), block1);
    }

    #[test]
    fn numa_phys_range_split_bind_exhaustion_and_interleave() {
        // Single contiguous 64-page buddy zone straddling two simulated NUMA SRAT ranges:
        // node 0: [base, base + 32 pages), node 1: [base + 32 pages, base + 64 pages).
        let base = 0x1000_0000u64;
        let half_bytes = 32u64 * PAGE_SIZE as u64;
        let full_bytes = 64usize * PAGE_SIZE;
        let node0_range = (base, base + half_bytes);
        let node1_range = (base + half_bytes, base + full_bytes as u64);

        let mut alloc = BuddyAllocator::new(PhysAddr::new(base), full_bytes)
            .expect("create 64-page buddy allocator");
        assert_eq!(
            alloc.page_counts_in_phys_range(node0_range.0, node0_range.1),
            (32, 32)
        );
        assert_eq!(
            alloc.page_counts_in_phys_range(node1_range.0, node1_range.1),
            (32, 32)
        );

        // Allocate strictly from node 1 out of a single initial order-6 block straddling both nodes.
        let mut node1_frames = Vec::new();
        for _ in 0..32 {
            let (frame, _) = alloc
                .try_alloc_order0_in_phys_range(node1_range.0, node1_range.1)
                .expect("alloc on node 1");
            let p = frame.start_address().as_u64();
            assert!(
                p >= node1_range.0 && p < node1_range.1,
                "frame {p:#x} must lie inside node 1 range"
            );
            node1_frames.push(frame);
        }

        // Node 1 is now strictly exhausted, while node 0 still has all 32 pages free.
        assert_eq!(
            alloc.page_counts_in_phys_range(node1_range.0, node1_range.1),
            (32, 0)
        );
        assert_eq!(
            alloc.page_counts_in_phys_range(node0_range.0, node0_range.1),
            (32, 32)
        );
        assert!(matches!(
            alloc.try_alloc_order0_in_phys_range(node1_range.0, node1_range.1),
            Err(AllocError::Exhausted)
        ));

        // Freeing back node 1 frames must coalesce cleanly without corrupting buddy metadata.
        for frame in node1_frames {
            alloc.try_free_pages(frame, 0).expect("free node 1 frame");
        }
        assert_eq!(
            alloc.page_counts_in_phys_range(node1_range.0, node1_range.1),
            (32, 32)
        );
        assert_eq!(alloc.free_pages, 64);

        // Simulated MPOL_INTERLEAVE alternating node 0 and node 1 placements.
        for step in 0..8usize {
            let (r_start, r_end) = if step % 2 == 0 {
                node0_range
            } else {
                node1_range
            };
            let (frame, _) = alloc
                .try_alloc_order0_in_phys_range(r_start, r_end)
                .expect("interleave alloc");
            let p = frame.start_address().as_u64();
            assert!(p >= r_start && p < r_end);
        }
        assert_eq!(
            alloc.page_counts_in_phys_range(node0_range.0, node0_range.1),
            (32, 28)
        );
        assert_eq!(
            alloc.page_counts_in_phys_range(node1_range.0, node1_range.1),
            (32, 28)
        );
    }

    #[test]
    fn numa_nonblocking_alloc_recovers_buried_local_and_remote_pcp_frames() {
        let base = 0x2000_0000u64;
        let half_bytes = 8u64 * PAGE_SIZE as u64;
        let full_bytes = 16usize * PAGE_SIZE;
        let node0_ranges = [(base, base + half_bytes)];
        let node1_ranges = [(base + half_bytes, base + full_bytes as u64)];

        let pool = PcpBuddyPool::new();
        pool.publish(
            BuddyAllocator::new(PhysAddr::new(base), full_bytes)
                .expect("create 16-page buddy allocator"),
        );

        // Drain all 8 frames of node 1 from buddy so node 1 buddy is completely empty.
        let mut node1_frames = Vec::new();
        for _ in 0..8 {
            let f = pool
                .try_alloc_zeroed_order0_for_node_ranges_with(
                    0,
                    4,
                    1,
                    &node1_ranges,
                    false,
                    true,
                    AllocClass::User,
                    |_| {},
                )
                .expect("alloc node 1 frame");
            node1_frames.push(f);
        }
        assert!(matches!(
            pool.try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                1,
                &node1_ranges,
                false,
                true,
                AllocClass::User,
                |_| {}
            ),
            Err(AllocError::Exhausted)
        ));

        // Allocate one node-0 frame to bury a node-1 frame below it on CPU 0's PCP.
        let node0_frame = pool
            .try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                0,
                &node0_ranges,
                false,
                true,
                AllocClass::User,
                |_| {},
            )
            .expect("alloc node 0 frame");

        // Free one node-1 frame to CPU 0's PCP, then free a node-0 frame on top of it (buried!).
        pool.try_free_order0_with(node1_frames[0], 0, |_| 0, |_| {})
            .expect("free node 1 frame to cpu 0 pcp");
        pool.try_free_order0_with(node0_frame, 0, |_| 0, |_| {})
            .expect("free node 0 frame on top of cpu 0 pcp");

        // A memoryless node 0 on a multi-node topology (empty ranges, allow_uma_wildcard=false)
        // must fail closed with Exhausted even while PCP and buddy hold frames from other nodes.
        assert!(matches!(
            pool.try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                0,
                &[],
                false,
                true,
                AllocClass::User,
                |_| {}
            ),
            Err(AllocError::Exhausted)
        ));

        // Non-blocking node-1 allocation on CPU 0 must find the buried node-1 frame!
        let recovered_local = pool
            .try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                1,
                &node1_ranges,
                false,
                true,
                AllocClass::User,
                |_| {},
            )
            .expect("recover buried local PCP frame on node 1");
        assert_eq!(recovered_local, node1_frames[0]);

        // Free a node-1 frame into CPU 2's PCP magazine, then allocate non-blockingly from CPU 0.
        pool.try_free_order0_with(node1_frames[1], 2, |_| 0, |_| {})
            .expect("free node 1 frame to cpu 2 pcp");
        let recovered_remote = pool
            .try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                1,
                &node1_ranges,
                false,
                true,
                AllocClass::User,
                |_| {},
            )
            .expect("recover remote CPU 2 PCP frame on node 1");
        assert_eq!(recovered_remote, node1_frames[1]);

        // With all PCP node-1 frames consumed and buddy empty on node 1, Exhausted is returned.
        assert!(matches!(
            pool.try_alloc_zeroed_order0_for_node_ranges_with(
                0,
                4,
                1,
                &node1_ranges,
                false,
                true,
                AllocClass::User,
                |_| {}
            ),
            Err(AllocError::Exhausted)
        ));
    }

    #[test]
    fn alloc_pages_below_ignores_high_search_cursor() {
        let base = 0x0100_0000u64; // 16 MiB
        let total_pages = 256usize; // 1 MiB zone
        let mut alloc =
            BuddyAllocator::new(PhysAddr::new(base), total_pages * PAGE_SIZE).expect("buddy");
        let cutoff = base + 64 * PAGE_SIZE as u64; // low 64 pages

        // Allocate order-2 (4-page) blocks past `cutoff` so `search_cursor[2]`
        // advances well above `cutoff`.
        let mut held = Vec::new();
        for _ in 0..24 {
            held.push(alloc.try_alloc_pages(2).expect("order-2 alloc"));
        }
        assert!(held.last().unwrap().start_address().as_u64() >= cutoff);

        // Free the very first low order-2 block below `cutoff`.
        let low_block = held.remove(0);
        assert!(low_block.start_address().as_u64() + 4 * PAGE_SIZE as u64 <= cutoff);
        alloc.try_free_pages(low_block, 2).expect("free low block");

        // `try_alloc_pages_below` must locate the low block despite high `search_cursor[2]`.
        let got = alloc
            .try_alloc_pages_below(2, cutoff)
            .expect("must find free block below cutoff");
        assert_eq!(got, low_block);
    }

    #[test]
    fn compact_scan_early_exits_on_first_unmovable_page() {
        let base = PhysAddr::new(0x0020_0000); // 2 MiB aligned
        let size = 4 * 1024 * 1024; // 4 MiB = two 2 MiB pageblocks
        let block0 = base.as_u64();
        let block1 = block0 + HUGE_PAGE_2M_SIZE as u64;
        let mut alloc = BuddyAllocator::new(base, size).expect("init 4 MiB buddy");

        // Allocate an order-1 (unmovable for 4K compaction) block at page 0 of block0.
        let _unmovable = alloc.try_alloc_pages(1).expect("order-1 in block0");
        // Make block1 have 1 order-0 page so it is compactable.
        let (h1, _) = alloc.try_alloc_2m_huge_as_order0().expect("alloc block1");
        assert_eq!(h1.start_address().as_u64(), block1);
        for i in 1..HUGE_PAGE_2M_PAGES {
            alloc
                .try_free_pages(
                    PhysFrame::containing_address(PhysAddr::new(block1 + (i as u64) * 4096)),
                    0,
                )
                .expect("free rest of block1");
        }

        let mut cands = [0u64; 8];
        let scan = alloc.scan_compactable_2m_block(0, 2, &mut cands);
        assert_eq!(scan.block_phys, block1);
        assert_eq!(scan.candidate_count, 1);
        // Block 0 must bail on page 0 (1 inspected page) rather than scanning all 512 pages.
        assert_eq!(scan.scanned_pages, 1 + HUGE_PAGE_2M_PAGES);
    }

    #[test]
    fn buddy_free_paths_clear_rmap_overflow_under_exclusive_ownership_only() {
        let _lru_serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
        // 2 MiB aligned, disjoint from all rmap GLOBAL_LRU/ANON_MAPCOUNT test zones.
        const TEST_BASE: u64 = 0x8000_0000;
        const REJECTED_INIT_BASE: u64 = 0xC000_0000;
        const TOTAL_PAGES: usize = 1024; // 4 MiB = two 2 MiB blocks
        const OVERFLOW_BITS: u64 =
            (1u64 << 58) | (1u64 << 59) | (1u64 << 60) | (1u64 << 61) | (1u64 << 62);

        // 0a. Dense oversized `init_buddy_allocator_zones` (> MAX_BUDDY_ZONES)
        //     must NOT enable `clear_rmap_on_free` on any retained allocator.
        let mut too_many: [Option<BuddyAllocator>; MAX_BUDDY_ZONES + 1] =
            core::array::from_fn(|i| {
                Some(
                    BuddyAllocator::new(
                        PhysAddr::new(REJECTED_INIT_BASE + (i as u64) * 0x0020_0000),
                        64 * PAGE_SIZE,
                    )
                    .expect("zone alloc"),
                )
            });
        assert_eq!(
            init_buddy_allocator_zones(&mut too_many),
            Err(BuddyInitError::EmptyRegion)
        );
        for slot in &too_many {
            assert!(!slot.as_ref().unwrap().clear_rmap_on_free);
        }

        // 0b. Sparse oversized slice (1 `None` + `MAX_BUDDY_ZONES` `Some` entries)
        //     specifically exercises the slice-length guard without mutating flags.
        let mut sparse_too_many: [Option<BuddyAllocator>; MAX_BUDDY_ZONES + 1] =
            core::array::from_fn(|i| {
                if i == 0 {
                    None
                } else {
                    Some(
                        BuddyAllocator::new(
                            PhysAddr::new(
                                REJECTED_INIT_BASE + 0x1000_0000 + (i as u64) * 0x0020_0000,
                            ),
                            64 * PAGE_SIZE,
                        )
                        .expect("sparse zone alloc"),
                    )
                }
            });
        assert_eq!(
            init_buddy_allocator_zones(&mut sparse_too_many),
            Err(BuddyInitError::EmptyRegion)
        );
        for slot in sparse_too_many.iter().flatten() {
            assert!(!slot.clear_rmap_on_free);
        }

        crate::memory::with_test_anon_mapcount_zone(TEST_BASE, TOTAL_PAGES, |_| {
            let slot_for = |phys: u64| {
                crate::memory::anon_mapcount_slot_for_phys(phys).expect("managed test slot")
            };

            // 1. Standalone allocator (clear_rmap_on_free == false) MUST NOT clear
            //    global metadata even when physical addresses overlap.
            let mut standalone =
                BuddyAllocator::new(PhysAddr::new(TEST_BASE), TOTAL_PAGES * PAGE_SIZE)
                    .expect("standalone buddy");
            let s_frame = standalone.try_alloc_pages(0).expect("alloc standalone");
            let s_phys = s_frame.start_address().as_u64();
            slot_for(s_phys).store(OVERFLOW_BITS, Ordering::Release);
            standalone
                .try_free_pages(s_frame, 0)
                .expect("free standalone");
            assert_eq!(
                slot_for(s_phys).load(Ordering::Acquire),
                OVERFLOW_BITS,
                "standalone allocator must not mutate global rmap metadata"
            );
            slot_for(s_phys).store(0, Ordering::Release);

            // 2. Kernel-enabled PcpBuddyPool reconciles sticky overflow bits and
            //    stale residual anon counts strictly BEFORE scrubbing/exposing
            //    frames to PCP or buddy across order-0, batch, multi-order, and
            //    nonblocking frees, while leaving rejected or Busy frees untouched.
            let kernel_alloc =
                BuddyAllocator::new(PhysAddr::new(TEST_BASE), TOTAL_PAGES * PAGE_SIZE)
                    .expect("kernel buddy");
            let pool = PcpBuddyPool::new();
            let mut initial_zones = [Some(kernel_alloc)];
            pool.try_publish_zones(&mut initial_zones, true)
                .expect("initial publish");

            // 0c. Double publication onto an already-published pool must return
            //     `AlreadyInitialized` and leave incoming allocators untouched.
            let mut duplicate_zones = [Some(
                BuddyAllocator::new(PhysAddr::new(REJECTED_INIT_BASE), 64 * PAGE_SIZE)
                    .expect("dup buddy"),
            )];
            assert_eq!(
                pool.try_publish_zones(&mut duplicate_zones, true),
                Err(BuddyInitError::AlreadyInitialized)
            );
            assert!(!duplicate_zones[0].as_ref().unwrap().clear_rmap_on_free);

            // 2a. Order-0 PCP free: both overflow bits and stale residual anon count
            //     must ALREADY be reconciled to 0 when scrub runs (proving cleanup
            //     happens under exclusive ownership before PCP push).
            let f0 = pool
                .try_alloc_order0_with(0, 1, |_| {}, false)
                .expect("alloc order-0");
            let p0 = f0.start_address().as_u64();
            slot_for(p0).store(OVERFLOW_BITS | 5, Ordering::Release);
            // Refcount != 0 rejection must leave metadata byte-for-byte intact.
            assert_eq!(
                pool.try_free_order0_with_phys(f0, 0, |_, _| 1, |_| {}),
                Err(FreeError::PageStillReferenced)
            );
            assert_eq!(slot_for(p0).load(Ordering::Acquire), OVERFLOW_BITS | 5);
            // Successful free clears overflow bits and stale residual count before scrub runs.
            let cleared_before_scrub = AtomicBool::new(false);
            pool.try_free_order0_with_phys(
                f0,
                0,
                |_, _| 0,
                |scrubbed| {
                    assert_eq!(scrubbed, f0);
                    let word = slot_for(p0).load(Ordering::Acquire);
                    cleared_before_scrub.store(word == 0, Ordering::Release);
                },
            )
            .expect("order-0 free");
            assert!(
                cleared_before_scrub.load(Ordering::Acquire),
                "overflow bits and stale residual counts must be cleared before scrub/PCP publication"
            );

            // 2b. Batch order-0 free: clears every claimed frame before scrub, skips rejected.
            let fb0 = pool
                .try_alloc_order0_with(0, 1, |_| {}, false)
                .expect("batch f0");
            let fb1 = pool
                .try_alloc_order0_with(0, 1, |_| {}, false)
                .expect("batch f1");
            let pb0 = fb0.start_address().as_u64();
            let pb1 = fb1.start_address().as_u64();
            slot_for(pb0).store(OVERFLOW_BITS, Ordering::Release);
            slot_for(pb1).store(OVERFLOW_BITS, Ordering::Release);
            let batch_scrub_clean = AtomicBool::new(false);
            pool.free_order0_batch_with_phys(
                &[fb0, fb1],
                0,
                |phys, _| if phys == pb1 { 1 } else { 0 },
                |scrubbed| {
                    assert_eq!(scrubbed, fb0);
                    batch_scrub_clean.store(
                        (slot_for(pb0).load(Ordering::Acquire) & OVERFLOW_BITS) == 0,
                        Ordering::Release,
                    );
                },
            );
            assert!(batch_scrub_clean.load(Ordering::Acquire));
            assert_eq!(
                slot_for(pb1).load(Ordering::Acquire),
                OVERFLOW_BITS,
                "rejected batch frame must preserve overflow metadata"
            );
            pool.try_free_order0_with_phys(fb1, 0, |_, _| 0, |_| {})
                .expect("free fb1");
            assert_eq!(slot_for(pb1).load(Ordering::Acquire), 0);

            // 2c. Multi-order (order-2 = 4 pages) nonblocking fast-path & fail-closed
            //     Busy rejection (buddy contention or dirty metadata), plus order/range
            //     error priority before metadata scan.
            let f_clean = pool
                .try_alloc_multi_with(2, 4, 1, false, AllocClass::Kernel)
                .expect("alloc clean order-2");
            // Clean (`slot == 0`) nonblocking free succeeds in one `try_lock`.
            pool.try_free_multi_nonblocking_with_phys(f_clean, 2, |_, _| 0)
                .expect("clean nonblocking order-2 free");

            let f_ord2 = pool
                .try_alloc_multi_with(2, 4, 1, false, AllocClass::Kernel)
                .expect("alloc order-2");
            let p_ord2 = f_ord2.start_address().as_u64();
            for i in 0..4u64 {
                slot_for(p_ord2 + i * 4096).store(OVERFLOW_BITS, Ordering::Release);
            }
            // Oversized order (`>= ORDER_COUNT`, e.g. `1usize << 40` pages) and
            // out-of-zone frames must fail in O(1) without scanning metadata.
            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(
                    PhysFrame::containing_address(PhysAddr::new(TEST_BASE + 0x1000_0000)),
                    40,
                    |_, _| 0,
                ),
                Err(FreeError::OrderTooLarge)
            );
            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(
                    PhysFrame::containing_address(PhysAddr::new(TEST_BASE + 0x1000_0000)),
                    2,
                    |_, _| 0,
                ),
                Err(FreeError::RangeOutOfBounds)
            );
            // Wrong-order free on a dirty block must report `OrderMismatch`, NOT `Busy`.
            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(f_ord2, 1, |_, _| 0),
                Err(FreeError::OrderMismatch)
            );
            // Contended buddy lock returns `Busy` without touching metadata.
            {
                let _hold = pool.buddy.lock();
                assert_eq!(
                    pool.try_free_multi_nonblocking_with_phys(f_ord2, 2, |_, _| 0),
                    Err(FreeError::Busy)
                );
            }
            // Uncontended strictly-nonblocking free on a dirty block also fails
            // closed with `Busy` (zero spinning / zero state mutation) so blocking
            // release reconciles it cleanly outside `self.buddy`.
            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(f_ord2, 2, |_, _| 0),
                Err(FreeError::Busy)
            );
            for i in 0..4u64 {
                assert_eq!(
                    slot_for(p_ord2 + i * 4096).load(Ordering::Acquire),
                    OVERFLOW_BITS,
                    "Busy nonblocking free must not touch metadata"
                );
            }
            pool.try_free_multi_with_phys(f_ord2, 2, |_, _| 0)
                .expect("blocking order-2 free reconciles dirty metadata");
            for i in 0..4u64 {
                assert_eq!(slot_for(p_ord2 + i * 4096).load(Ordering::Acquire), 0);
            }

            // 2d. Order-9 (512-page 2 MiB) free clears head and all 511 tails.
            let f_ord9 = pool
                .try_alloc_multi_with(9, 512, 1, false, AllocClass::Kernel)
                .expect("alloc order-9");
            let p_ord9 = f_ord9.start_address().as_u64();
            for i in 0..512u64 {
                slot_for(p_ord9 + i * 4096).store(OVERFLOW_BITS, Ordering::Release);
            }
            pool.try_free_multi_with_phys(f_ord9, 9, |_, _| 0)
                .expect("order-9 free");
            for i in 0..512u64 {
                assert_eq!(slot_for(p_ord9 + i * 4096).load(Ordering::Acquire), 0);
            }

            // 2e. Direct buddy frees with residual `ACCOUNTED_4K | OVERFLOW_4K | 1`
            //     and live `GLOBAL_LRU` residency:
            //     - Wrong-order free reports `OrderMismatch` (not `Busy`).
            //     - Nonblocking direct free MUST fail closed with `Busy` without
            //       exposing the frame or dropping its metadata/LRU state.
            //     - Raw `BuddyAllocator::try_free_pages` on a published zone
            //       (`clear_rmap_on_free == true`) MUST reject dirty frames with
            //       `Busy` so callback-based frees cannot bypass reconciliation,
            //       while clean frames succeed.
            //     - Blocking direct free MUST reconcile metadata, `KERNEL_RMAP`,
            //       and `GLOBAL_LRU` outside `self.buddy` cleanly back to 0 before
            //       the frame is re-exposed for reuse!
            let f_dirty = pool
                .try_alloc_multi_with(1, 2, 1, false, AllocClass::Kernel)
                .expect("alloc order-1 for dirty direct free");
            let p_dirty = f_dirty.start_address().as_u64();
            assert!(crate::rmap::rmap_add(
                p_dirty,
                901,
                0x5000_0000,
                crate::rmap::RMAP_FLAG_ANON
            ));
            slot_for(p_dirty).fetch_or(OVERFLOW_BITS, Ordering::AcqRel);
            assert_eq!(crate::reclaim::lru_anon_pages_in_range(p_dirty, 2), (0, 1));

            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(f_dirty, 0, |_, _| 0),
                Err(FreeError::OrderMismatch),
                "wrong-order free on LRU-accounted frame must report OrderMismatch"
            );
            // Wrong-order free spanning a neighboring page with nonzero COW
            // refcount MUST still report `OrderMismatch` (not `PageStillReferenced`),
            // while a valid-order free of a referenced page reports `PageStillReferenced`.
            let ref_rej_before = pool.pcp_stats().refcount_rejections;
            let f_ord1_a = pool
                .try_alloc_multi_with(1, 2, 1, false, AllocClass::Kernel)
                .expect("alloc order-1 a for refcount precedence");
            let f_ord1_b = pool
                .try_alloc_multi_with(1, 2, 1, false, AllocClass::Kernel)
                .expect("alloc order-1 b for refcount precedence");
            let aligned_ord1 = if ((f_ord1_a.start_address().as_u64() - TEST_BASE) / 4096) & 3 == 0
            {
                f_ord1_a
            } else {
                f_ord1_b
            };
            let p_aligned = aligned_ord1.start_address().as_u64();
            assert_eq!(((p_aligned - TEST_BASE) / 4096) & 3, 0);
            // Requesting order-2 free on an order-2-aligned order-1 block where
            // neighboring pages report refcount = 1 must return `OrderMismatch`.
            assert_eq!(
                pool.try_free_multi_with_phys(aligned_ord1, 2, |phys, _| {
                    u32::from(phys >= p_aligned + 2 * 4096)
                }),
                Err(FreeError::OrderMismatch),
                "wrong-order free must return OrderMismatch before scanning neighbor refcounts"
            );
            assert_eq!(pool.pcp_stats().refcount_rejections, ref_rej_before);
            // Valid order-1 free with interior page refcount != 0 reports PageStillReferenced.
            assert_eq!(
                pool.try_free_multi_with_phys(aligned_ord1, 1, |phys, _| {
                    u32::from(phys == p_aligned + 4096)
                }),
                Err(FreeError::PageStillReferenced)
            );
            assert_eq!(pool.pcp_stats().refcount_rejections, ref_rej_before + 1);
            pool.try_free_multi_with_phys(f_ord1_a, 1, |_, _| 0)
                .expect("free f_ord1_a once unreferenced");
            pool.try_free_multi_with_phys(f_ord1_b, 1, |_, _| 0)
                .expect("free f_ord1_b once unreferenced");

            assert_eq!(
                pool.try_free_multi_nonblocking_with_phys(f_dirty, 1, |_, _| 0),
                Err(FreeError::Busy),
                "nonblocking direct free must fail closed when metadata requires reconciliation"
            );
            assert_ne!(slot_for(p_dirty).load(Ordering::Acquire), 0);
            assert_eq!(crate::reclaim::lru_anon_pages_in_range(p_dirty, 2), (0, 1));

            // Raw `BuddyAllocator::try_free_pages` on a published zone rejects dirty
            // frames without mutating buddy or rmap state, while clean frames succeed.
            {
                let mut guard = pool.buddy.lock();
                let zone = guard.zones[0].as_mut().expect("published zone 0");
                assert_eq!(zone.try_free_pages(f_dirty, 1), Err(FreeError::Busy));
                let clean_raw = zone.try_alloc_pages(0).expect("alloc raw clean frame");
                assert_eq!(zone.try_free_pages(clean_raw, 0), Ok(()));
            }
            assert_ne!(slot_for(p_dirty).load(Ordering::Acquire), 0);
            assert_eq!(crate::reclaim::lru_anon_pages_in_range(p_dirty, 2), (0, 1));

            pool.try_free_multi_with_phys(f_dirty, 1, |_, _| 0)
                .expect("blocking direct free reconciles dirty LRU/rmap outside buddy lock");
            assert_eq!(slot_for(p_dirty).load(Ordering::Acquire), 0);
            assert_eq!(slot_for(p_dirty + 4096).load(Ordering::Acquire), 0);
            assert_eq!(crate::reclaim::lru_anon_pages_in_range(p_dirty, 2), (0, 0));
            assert_eq!(
                crate::rmap::rmap_lookup_flags(p_dirty, 901, 0x5000_0000),
                None
            );
            assert!(!crate::rmap::rmap_mapping_count_checked(p_dirty).incomplete);
        });
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn concurrent_pcp_and_nonblocking_order0_free_serialize_exclusively() {
        extern crate std;
        use std::sync::{Arc, Barrier};

        const POOL_BASE: u64 = 0xD000_0000;
        const POOL_PAGES: usize = 256;
        const ROUNDS: usize = 128;

        let alloc = BuddyAllocator::new(PhysAddr::new(POOL_BASE), POOL_PAGES * PAGE_SIZE)
            .expect("race pool buddy");
        let pool = Arc::new(PcpBuddyPool::new());
        let mut zones = [Some(alloc)];
        pool.try_publish_zones(&mut zones, true)
            .expect("publish race pool");

        for _ in 0..ROUNDS {
            let frame = pool
                .try_alloc_order0_with(0, 2, |_| {}, false)
                .expect("alloc race frame");
            let barrier = Arc::new(Barrier::new(2));
            let p1 = Arc::clone(&pool);
            let b1 = Arc::clone(&barrier);
            let t1 = std::thread::spawn(move || {
                b1.wait();
                p1.try_free_order0_with_phys(frame, 0, |_, _| 0, |_| {})
            });
            let p2 = Arc::clone(&pool);
            let b2 = Arc::clone(&barrier);
            let t2 = std::thread::spawn(move || {
                b2.wait();
                p2.try_free_multi_nonblocking_with_phys(frame, 0, |_, _| 0)
            });

            let r1 = t1.join().expect("pcp thread");
            let r2 = t2.join().expect("nonblocking thread");
            let successes = usize::from(r1.is_ok()) + usize::from(r2.is_ok());
            assert_eq!(
                successes, 1,
                "concurrent PCP and nonblocking order-0 free must serialize exclusively (r1={r1:?}, r2={r2:?})"
            );
            pool.drain_all_pcp(2);
            assert_eq!(pool.stats().unwrap().free_pages, POOL_PAGES);
            assert_eq!(
                pool.buddy.lock().as_ref().unwrap().validate_metadata(),
                Ok(())
            );
        }
    }

    #[test]
    fn min_watermark_reserve_enforces_user_kernel_and_emergency_classes() {
        // 512 pages (2 MiB): ZoneWatermarks::min_pages = 32, Kernel floor = 16, Emergency = 0.
        const POOL_PAGES: usize = 512;
        let pool = make_test_pool(0x6000_0000, POOL_PAGES * PAGE_SIZE, &[]);
        let min_pages = pool.min_watermark_pages();
        assert_eq!(min_pages, 32);
        let kernel_floor = AllocClass::Kernel.reserve_pages(min_pages);
        assert_eq!(kernel_floor, 16);

        // Drain User allocations down to exactly `min_pages` free frames.
        let mut held = Vec::new();
        let target_user_allocs = POOL_PAGES - min_pages;
        for _ in 0..target_user_allocs {
            let f = pool
                .try_alloc_zeroed_order0_nonblocking_with(0, 4, |_| {}, AllocClass::User)
                .expect("user alloc above min_pages must succeed");
            held.push(f);
        }
        assert_eq!(pool.stats().unwrap().free_pages, min_pages);

        // Even if some of those `min_pages` free frames sit in CPU 0's PCP
        // magazine (fast-path candidate), User must NOT dip below `min_pages`.
        let bounce = held.pop().unwrap();
        pool.try_free_order0_with(bounce, 0, |_| 0, |_| {})
            .expect("park one frame in CPU 0 PCP");
        assert_eq!(pool.stats().unwrap().free_pages, min_pages + 1);
        let re_taken = pool
            .try_alloc_zeroed_order0_nonblocking_with(0, 4, |_| {}, AllocClass::User)
            .expect("user alloc at min_pages + 1 must succeed");
        held.push(re_taken);
        assert_eq!(pool.stats().unwrap().free_pages, min_pages);

        // At `free_pages == min_pages`, EVERY User allocation path must fail closed.
        assert_eq!(
            pool.try_alloc_zeroed_order0_nonblocking_with(0, 4, |_| {}, AllocClass::User),
            Err(AllocError::Exhausted)
        );
        assert_eq!(
            pool.try_alloc_order0_nonblocking_with(0, 4, |_| {}, AllocClass::User),
            Err(AllocError::Exhausted)
        );
        assert_eq!(
            pool.try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::User),
            Err(AllocError::Exhausted)
        );
        assert_eq!(
            pool.try_alloc_multi_with(1, 2, 4, false, AllocClass::User),
            Err(AllocError::Exhausted)
        );
        let mut user_batch = [PhysFrame::containing_address(PhysAddr::new(0)); 4];
        assert_eq!(
            pool.try_alloc_order0_batch_with(
                &mut user_batch,
                0,
                4,
                |_| {},
                false,
                AllocClass::User,
            ),
            Ok(0)
        );
        assert_eq!(pool.stats().unwrap().free_pages, min_pages);

        // At `free_pages == min_pages`, Kernel allocations MUST succeed down to `min_pages / 2`.
        let k_one = pool
            .try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Kernel)
            .expect("kernel order-0 at min_pages must succeed");
        held.push(k_one);
        assert_eq!(pool.stats().unwrap().free_pages, min_pages - 1);

        let mut k_batch = [PhysFrame::containing_address(PhysAddr::new(0)); 32];
        let k_got = pool
            .try_alloc_order0_batch_with(&mut k_batch, 0, 4, |_| {}, false, AllocClass::Kernel)
            .expect("kernel batch must stop cleanly at min_pages / 2");
        assert_eq!(k_got, (min_pages - 1) - kernel_floor);
        held.extend_from_slice(&k_batch[..k_got]);
        assert_eq!(pool.stats().unwrap().free_pages, kernel_floor);

        // At `free_pages == min_pages / 2`, Kernel allocations must fail closed
        // to preserve the bottom half exclusively for Emergency contexts.
        assert_eq!(
            pool.try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Kernel),
            Err(AllocError::Exhausted)
        );
        assert_eq!(
            pool.try_alloc_multi_with(1, 2, 4, false, AllocClass::Kernel),
            Err(AllocError::Exhausted)
        );
        assert_eq!(pool.stats().unwrap().free_pages, kernel_floor);

        // Emergency allocations (OOM victims, reclaim, writeback) draw down to 0.
        for _ in 0..kernel_floor {
            let e = pool
                .try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Emergency)
                .expect("emergency alloc below min_pages / 2 must succeed");
            held.push(e);
        }
        assert_eq!(pool.stats().unwrap().free_pages, 0);
        assert_eq!(
            pool.try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Emergency),
            Err(AllocError::Exhausted)
        );

        // Free everything and verify exact conservation and clean metadata.
        pool.free_order0_batch_with(&held, 0, |_| 0, |_| {});
        pool.drain_all_pcp(4);
        assert_eq!(pool.stats().unwrap().free_pages, POOL_PAGES);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );
    }

    /// Regression test for #433 (`bootloader-7`): reclaiming a boot-reserved
    /// initramfs span returns every page to the buddy free lists, coalesces
    /// adjacent blocks, updates stats, and is idempotent on repeat calls.
    #[test]
    fn reclaim_reserved_range_returns_pages_and_coalesces_buddies() {
        const TOTAL_PAGES: usize = 64;
        const BASE: u64 = 0x2000_0000;
        const INITRAMFS_START: u64 = BASE + 16 * PAGE_SIZE as u64;
        const INITRAMFS_PAGES: usize = 16;
        let reserved = [(INITRAMFS_START, (INITRAMFS_PAGES as u64) * PAGE_SIZE as u64)];
        let alloc = BuddyAllocator::new_with_reservations(
            PhysAddr::new(BASE),
            TOTAL_PAGES * PAGE_SIZE,
            &reserved,
        )
        .expect("buddy with reserved initramfs span");
        assert_eq!(alloc.reserved_pages, INITRAMFS_PAGES);
        assert_eq!(alloc.free_pages, TOTAL_PAGES - INITRAMFS_PAGES);

        let pool = PcpBuddyPool::new();
        pool.publish(alloc);
        assert_eq!(
            pool.stats().unwrap().free_pages,
            TOTAL_PAGES - INITRAMFS_PAGES
        );

        let reclaimed = pool.reclaim_reserved_pages(INITRAMFS_START, INITRAMFS_PAGES);
        assert_eq!(reclaimed, INITRAMFS_PAGES);
        assert_eq!(pool.stats().unwrap().free_pages, TOTAL_PAGES);
        assert_eq!(pool.buddy_free_pages.load(Ordering::Acquire), TOTAL_PAGES);
        assert_eq!(pool.buddy.lock().as_ref().unwrap().reserved_pages, 0);
        assert_eq!(
            pool.buddy.lock().as_ref().unwrap().validate_metadata(),
            Ok(())
        );

        // Repeat call must be an idempotent no-op.
        assert_eq!(
            pool.reclaim_reserved_pages(INITRAMFS_START, INITRAMFS_PAGES),
            0
        );
        assert_eq!(pool.stats().unwrap().free_pages, TOTAL_PAGES);

        // All 64 pages should coalesce into a single order-6 block.
        let big = pool
            .try_alloc_multi_with(6, 0, 1, false, AllocClass::Kernel)
            .expect("reclaimed span must coalesce with surrounding free buddies");
        assert_eq!(big.start_address().as_u64(), BASE);
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/min_watermark_pcp_zone.rs"]
mod min_watermark_pcp_zone_regression_tests;
