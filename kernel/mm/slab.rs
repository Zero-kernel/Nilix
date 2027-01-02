//! Buddy-backed slab + large-page kernel heap allocator.
//!
//! Replaces the fixed 2 MiB early `linked_list_allocator` after the multi-zone
//! buddy allocator is published. Small allocations (`<= 4032 B`) are served
//! from 15 per-size-class 4 KiB slabs backed by buddy pages mapped via the
//! `PML4[273]` linear direct map; larger allocations route directly to
//! power-of-two buddy blocks (4 MiB layouts plus any alignment padding).
//!
//! # Locking & IRQ Safety
//!
//! Each CPU owns a cache-line-isolated [`PerCpuSlabBank`] (`MAX_SLAB_CPUS = 64`,
//! one active slab per size class) for lock-free-of-global-bin fast-path
//! allocation and same-CPU deallocation. Global per-class `SlabBin` locks are
//! acquired only on active-slab refill/drain or non-active frees.
//!
//! Strict lock hierarchy (all acquired with interrupts disabled on bare-metal):
//! 1. `PerCpuSlabBank[cpu][class]` (at most one CPU slot at a time)
//! 2. `SlabBin[class]` (never acquires any `PerCpuSlabBank`)
//! 3. `AlignedGlobalAccounting` (independent strict leaf lock: NEVER nests with
//!    `PerCpuSlabBank`, `SlabBin`, or `PageBackend`; acquired only on slow-path
//!    global refills, credit drains/flushes, and large-page pending/commit/abort
//!    transitions — never on local credit hits or fast-path local frees)
//! 4. `PageBackend` / `BuddyAllocator` (ALWAYS called outside all slab locks)
//!
//! # Memory Safety Invariants
//!
//! - Every slab page carries a 64-byte [`SlabPageHeader`] at page offset 0 with
//!   a 256-bit allocation bitmap (`[u64; 4]`) and magic/class tag.
//! - `dealloc` validates the magic, class index, slot alignment, slot bounds,
//!   and bitmap occupancy bit (fail-closed double-free and cross-class guard).
//! - Live allocations are bounded by a runtime RAM-scaled capacity ceiling
//!   (`capacity_bytes`): fast-path local credit hits and local frees stay
//!   lock-free on `PerCpuSlabBank[cpu].credit_bytes`, while slow-path global
//!   admission (before backend allocation), credit drains/flushes, and
//!   large-page commit/rollback transitions (after backend allocation returns)
//!   serialize under the leaf IRQ-safe `AlignedGlobalAccounting` lock, which is
//!   never held across `PageBackend` operations.
//! - Empty slabs above [`MAX_CACHED_EMPTY_SLABS`] are immediately returned to
//!   the buddy allocator, and [`reclaim_empty_slabs`] flushes all cached empty
//!   slabs on demand under memory pressure.

use core::alloc::Layout;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicIsize, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

/// Base page size (4 KiB).
pub const SLAB_PAGE_SIZE: usize = 4096;

/// Maximum logical request order. Over-alignment may need one extra
/// backing order, without increasing the 4 MiB request limit.
pub const MAX_LARGE_BUDDY_ORDER: usize = 10;
pub const MAX_LARGE_BUDDY_PAGES: usize = 1 << MAX_LARGE_BUDDY_ORDER;

/// Number of slab size classes (all 4 KiB single-page slabs).
pub const SLAB_CLASS_COUNT: usize = 15;

/// Default hysteresis limit of empty slabs retained per multi-object size class
/// before returning pages directly to the buddy allocator.
pub const MAX_CACHED_EMPTY_SLABS: usize = 2;

/// Per-class empty-slab hysteresis limit.
///
/// Single-object slabs (`4032 B`, holding `Arc<OwnerCpuMutex<Process>>` and
/// `Arc<SignalTable>`) churn in waves during `fork`/`waitpid`; caching up to
/// 32 empty slabs (128 KiB total, 100% reclaimable via [`reclaim_empty_slabs`])
/// avoids returning every vacated slab to the buddy allocator and zeroing 4 KiB
/// on every reap wave.
#[inline]
pub const fn max_cached_empty_slabs(class_idx: usize) -> usize {
    let cap = SLAB_CLASSES[class_idx].capacity;
    if cap == 1 {
        32
    } else if cap <= 4 {
        8
    } else {
        MAX_CACHED_EMPTY_SLABS
    }
}

/// Maximum logical CPUs supported by the per-CPU SLUB slab cache.
pub const MAX_SLAB_CPUS: usize = 64;

const NO_CPU: u16 = u16::MAX;

const SLAB_MAGIC: u32 = 0x534C_4142; // "SLAB"

const LIST_DETACHED: u8 = 0;
const LIST_PARTIAL: u8 = 1;
const LIST_FULL: u8 = 2;
const LIST_EMPTY: u8 = 3;
const LIST_CPU_ACTIVE: u8 = 4;

/// Geometry descriptor for one slab size class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlabClassSpec {
    pub slot_size: usize,
    pub slot_align: usize,
    pub pages_per_slab: usize,
    pub first_slot_off: usize,
    pub capacity: usize,
}

impl SlabClassSpec {
    const fn new(slot_size: usize, slot_align: usize, pages_per_slab: usize) -> Self {
        let header = size_of::<SlabPageHeader>();
        let first_slot_off = if header >= slot_align {
            (header + slot_align - 1) & !(slot_align - 1)
        } else {
            slot_align
        };
        let slab_bytes = pages_per_slab * SLAB_PAGE_SIZE;
        let capacity = (slab_bytes - first_slot_off) / slot_size;
        Self {
            slot_size,
            slot_align,
            pages_per_slab,
            first_slot_off,
            capacity,
        }
    }

    #[inline]
    pub const fn slab_bytes(&self) -> usize {
        self.pages_per_slab * SLAB_PAGE_SIZE
    }
}

/// Ordered table of 4 KiB slab size classes (`16 B` .. `4032 B`).
/// Intermediate classes (`48, 96, 192, 384, 768, 1344, 2016, 4032`) keep internal
/// fragmentation low while allowing 2-4 KiB hot objects (such as `SignalTable`
/// and `OwnerCpuMutex<Process>`) to reuse cached 4 KiB slabs without hitting
/// the buddy allocator and full-page zeroing on every fork/reap cycle.
/// Keeping every slab strictly 1 page (4 KiB) guarantees `ptr & !0xFFF`
/// locates the [`SlabPageHeader`] in O(1) regardless of buddy zone base
/// parity; larger or higher-aligned allocations route directly to buddy pages.
pub const SLAB_CLASSES: [SlabClassSpec; SLAB_CLASS_COUNT] = [
    SlabClassSpec::new(16, 16, 1),
    SlabClassSpec::new(32, 32, 1),
    SlabClassSpec::new(48, 16, 1),
    SlabClassSpec::new(64, 64, 1),
    SlabClassSpec::new(96, 32, 1),
    SlabClassSpec::new(128, 128, 1),
    SlabClassSpec::new(192, 64, 1),
    SlabClassSpec::new(256, 256, 1),
    SlabClassSpec::new(384, 64, 1),
    SlabClassSpec::new(512, 512, 1),
    SlabClassSpec::new(768, 64, 1),
    SlabClassSpec::new(1024, 1024, 1),
    SlabClassSpec::new(1344, 64, 1),
    SlabClassSpec::new(2016, 32, 1),
    SlabClassSpec::new(4032, 64, 1),
];

/// Exact 64-byte intrusive slab page header placed at offset 0 of every slab.
#[repr(C, align(64))]
struct SlabPageHeader {
    prev: *mut SlabPageHeader,
    next: *mut SlabPageHeader,
    /// Occupancy bitmap: bit `i` == 1 iff slot `i` is currently allocated.
    alloc_bitmap: [u64; 4],
    magic: u32,
    class_idx: u8,
    list_state: u8,
    /// Owning logical CPU when `list_state == LIST_CPU_ACTIVE`, or `NO_CPU`
    /// when resident in the global `SlabBin`.
    owner_cpu: AtomicU16,
    in_use: u16,
    capacity: u16,
    slot_size: u16,
    first_slot_off: u16,
}

const _: () = assert!(size_of::<SlabPageHeader>() == 64);

const _: () = {
    let mut i = 0;
    while i < SLAB_CLASS_COUNT {
        let spec = SLAB_CLASSES[i];
        assert!(spec.slot_align.is_power_of_two());
        assert!(spec.pages_per_slab.is_power_of_two());
        assert!(spec.first_slot_off >= size_of::<SlabPageHeader>());
        assert!(spec.first_slot_off % spec.slot_align == 0);
        assert!(spec.slot_size % spec.slot_align == 0);
        assert!(spec.capacity > 0 && spec.capacity <= 256);
        assert!(spec.first_slot_off + spec.capacity * spec.slot_size <= spec.slab_bytes());
        i += 1;
    }
};

/// Select the slab size class index for `layout`, or `None` if `layout` must
/// be served by the large-page buddy path.
#[inline]
pub const fn slab_class_index(layout: Layout) -> Option<usize> {
    let size = layout.size();
    let align = layout.align();
    let mut i = 0;
    while i < SLAB_CLASS_COUNT {
        let spec = SLAB_CLASSES[i];
        if size <= spec.slot_size && align <= spec.slot_align {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Compute `(requested_pages, buddy_pages)` for a large allocation, returning
/// `None` if the size or alignment exceeds the logical request limit.
///
/// `requested_pages` is the exact 4 KiB page count needed for the layout (used
/// for logical `live_bytes` accounting so power-of-two buddy order rounding
/// does not look like unattributed heap drift), while `buddy_pages` is the
/// power-of-two contiguous page count allocated from and freed back to buddy.
#[inline]
pub const fn large_alloc_pages(layout: Layout) -> Option<(usize, usize)> {
    let size = layout.size();
    let align = layout.align();
    let needed = if size >= align { size } else { align };
    let Some(rounded) = needed.checked_add(SLAB_PAGE_SIZE - 1) else {
        return None;
    };
    let raw_pages = rounded / SLAB_PAGE_SIZE;
    if raw_pages == 0 || raw_pages > MAX_LARGE_BUDDY_PAGES {
        return None;
    }
    // A buddy block is aligned relative to its zone. For over-aligned layouts
    // leave room for the next *strictly* aligned address and a base pointer
    // immediately before it. Both size and align are now bounded by 4 MiB.
    let backing_pages = if align > SLAB_PAGE_SIZE {
        (size + align).div_ceil(SLAB_PAGE_SIZE)
    } else {
        raw_pages
    };
    Some((raw_pages, backing_pages.next_power_of_two()))
}

/// Backing page allocator abstraction (buddy in production, `std::alloc` in host tests).
///
/// # Safety
/// Every `Some(ptr)` returned by [`Self::alloc_pages`] or [`Self::alloc_pages_no_oom`]
/// for a power-of-two `pages >= 1` MUST point to a uniquely owned, writable
/// contiguous region of at least `pages * SLAB_PAGE_SIZE` bytes aligned to at
/// least `SLAB_PAGE_SIZE` (4 KiB), remaining valid and unaliased until passed
/// back to [`Self::free_pages`] with the identical `(ptr, pages)` pair.
/// `SlabHeap` relies on these guarantees for slab metadata headers and
/// over-aligned large-block base-pointer back-links written immediately before
/// the aligned sub-pointer.
pub unsafe trait PageBackend: Sync {
    /// Allocate `pages` (power of two) contiguous, 4 KiB-aligned pages.
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>>;
    /// Non-OOM variant that attempts page allocation without invoking the
    /// global OOM killer, allowing callers to recover cached same-class slab
    /// slots from remote CPUs before escalating to OOM.
    fn alloc_pages_no_oom(&self, pages: usize) -> Option<NonNull<u8>> {
        self.alloc_pages(pages)
    }
    /// Free `pages` previously returned by [`Self::alloc_pages`].
    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize);
}

/// Production backend backed by the multi-zone buddy allocator via `PML4[273]`.
pub struct BuddyPageBackend;

impl BuddyPageBackend {
    fn map_pages(
        frame: x86_64::structures::paging::PhysFrame,
        pages: usize,
    ) -> Option<NonNull<u8>> {
        let len = (pages * SLAB_PAGE_SIZE) as u64;
        let ptr = crate::page_table::try_phys_to_virt(frame.start_address(), len)
            .and_then(|virt| NonNull::new(virt.as_mut_ptr()));
        if ptr.is_none() {
            crate::buddy_allocator::free_physical_pages(frame, pages);
        }
        ptr
    }
}

// SAFETY: `BuddyPageBackend` allocates power-of-two 4 KiB-aligned physical
// buddy blocks and maps their full `pages * SLAB_PAGE_SIZE` extent via the
// direct map, keeping each block exclusively owned until `free_pages`.
unsafe impl PageBackend for BuddyPageBackend {
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
        debug_assert!(pages > 0 && pages.is_power_of_two());
        let frame = crate::buddy_allocator::alloc_physical_pages(pages)?;
        Self::map_pages(frame, pages)
    }

    fn alloc_pages_no_oom(&self, pages: usize) -> Option<NonNull<u8>> {
        debug_assert!(pages > 0 && pages.is_power_of_two());
        let frame = crate::buddy_allocator::alloc_physical_pages_no_oom(pages)?;
        Self::map_pages(frame, pages)
    }

    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
        debug_assert!(pages > 0 && pages.is_power_of_two());
        let len = (pages * SLAB_PAGE_SIZE) as u64;
        let virt = x86_64::VirtAddr::new(ptr.as_ptr() as u64);
        let phys = crate::page_table::virt_to_phys_direct(virt, len)
            .expect("N3.1b slab: freed page pointer outside PML4[273] direct map");
        let frame = x86_64::structures::paging::PhysFrame::containing_address(phys);
        crate::buddy_allocator::free_physical_pages(frame, pages);
    }
}

/// Intrusive doubly-linked list head for slab pages of one state.
struct SlabList {
    head: *mut SlabPageHeader,
}

impl SlabList {
    const fn new() -> Self {
        Self {
            head: ptr::null_mut(),
        }
    }

    unsafe fn push_front(&mut self, node: *mut SlabPageHeader, state: u8) {
        debug_assert!((*node).prev.is_null() && (*node).next.is_null());
        (*node).prev = ptr::null_mut();
        (*node).next = self.head;
        (*node).list_state = state;
        if !self.head.is_null() {
            (*self.head).prev = node;
        }
        self.head = node;
    }

    unsafe fn pop_front(&mut self) -> Option<*mut SlabPageHeader> {
        let node = self.head;
        if node.is_null() {
            return None;
        }
        self.remove(node);
        Some(node)
    }

    unsafe fn remove(&mut self, node: *mut SlabPageHeader) {
        let prev = (*node).prev;
        let next = (*node).next;
        if !prev.is_null() {
            (*prev).next = next;
        } else {
            self.head = next;
        }
        if !next.is_null() {
            (*next).prev = prev;
        }
        (*node).prev = ptr::null_mut();
        (*node).next = ptr::null_mut();
        (*node).list_state = LIST_DETACHED;
    }
}

/// Per-size-class slab bin protected by its own IRQ-safe spinlock.
struct SlabBin {
    partial: SlabList,
    full: SlabList,
    empty: SlabList,
    empty_count: usize,
    total_slabs: usize,
}

// SAFETY: `SlabBin` owns the raw pointers in its intrusive lists exclusively
// under its surrounding `Mutex`.
unsafe impl Send for SlabBin {}

impl SlabBin {
    const fn new() -> Self {
        Self {
            partial: SlabList::new(),
            full: SlabList::new(),
            empty: SlabList::new(),
            empty_count: 0,
            total_slabs: 0,
        }
    }

    /// Pop one partial or cached-empty slab and transfer ownership to `cpu`.
    unsafe fn pop_for_cpu(&mut self, cpu: u16) -> Option<*mut SlabPageHeader> {
        let page = if let Some(p) = self.partial.pop_front() {
            p
        } else if let Some(empty_page) = self.empty.pop_front() {
            self.empty_count -= 1;
            empty_page
        } else {
            return None;
        };
        (*page).list_state = LIST_CPU_ACTIVE;
        (*page).owner_cpu.store(cpu, Ordering::Release);
        Some(page)
    }

    /// Re-attach a detached per-CPU active slab back to this global bin.
    /// Returns `Some(page_ptr)` if the slab is empty and exceeds hysteresis so
    /// the caller frees it to the backend outside all slab locks.
    unsafe fn return_cpu_slab(
        &mut self,
        header: *mut SlabPageHeader,
        class_idx: usize,
    ) -> Option<NonNull<u8>> {
        debug_assert_eq!((*header).list_state, LIST_CPU_ACTIVE);
        (*header).owner_cpu.store(NO_CPU, Ordering::Release);
        (*header).prev = ptr::null_mut();
        (*header).next = ptr::null_mut();
        if (*header).in_use == 0 {
            if self.empty_count < max_cached_empty_slabs(class_idx) {
                self.empty.push_front(header, LIST_EMPTY);
                self.empty_count += 1;
                None
            } else {
                self.total_slabs -= 1;
                (*header).magic = 0;
                (*header).list_state = LIST_DETACHED;
                NonNull::new(header as *mut u8)
            }
        } else if (*header).in_use == (*header).capacity {
            self.full.push_front(header, LIST_FULL);
            None
        } else {
            self.partial.push_front(header, LIST_PARTIAL);
            None
        }
    }

    /// Insert a newly initialized slab page and immediately allocate slot 0
    /// (fallback when the local CPU slot was populated concurrently).
    unsafe fn insert_and_alloc(&mut self, page: *mut SlabPageHeader) -> NonNull<u8> {
        self.total_slabs += 1;
        (*page).owner_cpu.store(NO_CPU, Ordering::Release);
        self.partial.push_front(page, LIST_PARTIAL);
        let ptr = alloc_slot_from_page(page);
        if (*page).in_use == (*page).capacity {
            self.partial.remove(page);
            self.full.push_front(page, LIST_FULL);
        }
        ptr
    }

    /// Free `ptr` belonging to `class_idx` in a bin-resident slab (`owner_cpu == NO_CPU`).
    /// Returns `Some(page_ptr)` if the slab became empty and exceeded hysteresis.
    unsafe fn free_slot(&mut self, ptr: *mut u8, class_idx: usize) -> Option<NonNull<u8>> {
        let spec = SLAB_CLASSES[class_idx];
        let slab_mask = !(spec.slab_bytes() - 1);
        let page_addr = (ptr as usize) & slab_mask;
        let header = page_addr as *mut SlabPageHeader;

        free_slot_in_header(header, ptr, class_idx);

        let state = (*header).list_state;
        if (*header).in_use == 0 {
            match state {
                LIST_PARTIAL => self.partial.remove(header),
                LIST_FULL => self.full.remove(header),
                other => panic!("N3.1b slab corrupt list_state {} on last free", other),
            }
            if self.empty_count < max_cached_empty_slabs(class_idx) {
                self.empty.push_front(header, LIST_EMPTY);
                self.empty_count += 1;
                None
            } else {
                self.total_slabs -= 1;
                (*header).magic = 0;
                NonNull::new(header as *mut u8)
            }
        } else if state == LIST_FULL {
            self.full.remove(header);
            self.partial.push_front(header, LIST_PARTIAL);
            None
        } else {
            debug_assert_eq!(state, LIST_PARTIAL);
            None
        }
    }

    /// Pop one cached empty slab to return to the page backend.
    unsafe fn pop_empty_slab(&mut self) -> Option<NonNull<u8>> {
        let header = self.empty.pop_front()?;
        self.empty_count -= 1;
        self.total_slabs -= 1;
        (*header).magic = 0;
        NonNull::new(header as *mut u8)
    }
}

/// Validate `ptr` against `header` and clear its occupancy bit.
///
/// Caller MUST exclusively hold whichever lock currently owns `header`
/// (`PerCpuSlabBank[owner][class]` when `LIST_CPU_ACTIVE`, or `SlabBin[class]`
/// when `owner_cpu == NO_CPU`).
unsafe fn free_slot_in_header(header: *mut SlabPageHeader, ptr: *mut u8, class_idx: usize) {
    let spec = SLAB_CLASSES[class_idx];
    let page_addr = header as usize;

    assert_eq!(
        (*header).magic,
        SLAB_MAGIC,
        "N3.1b slab corruption: invalid page magic on dealloc (ptr={:p})",
        ptr
    );
    assert_eq!(
        (*header).class_idx as usize,
        class_idx,
        "N3.1b slab corruption: cross-class dealloc (expected class {}, header class {})",
        class_idx,
        (*header).class_idx
    );

    let offset = (ptr as usize)
        .checked_sub(page_addr)
        .expect("slab ptr below page base");
    assert!(
        offset >= spec.first_slot_off,
        "N3.1b slab corruption: pointer inside slab header (offset={})",
        offset
    );
    let rel = offset - spec.first_slot_off;
    assert_eq!(
        rel % spec.slot_size,
        0,
        "N3.1b slab corruption: misaligned slot pointer (rel={}, slot_size={})",
        rel,
        spec.slot_size
    );
    let slot_idx = rel / spec.slot_size;
    assert!(
        slot_idx < spec.capacity,
        "N3.1b slab corruption: slot index {} >= capacity {}",
        slot_idx,
        spec.capacity
    );

    let word_idx = slot_idx / 64;
    let bit_mask = 1u64 << (slot_idx % 64);
    assert!(
        ((*header).alloc_bitmap[word_idx] & bit_mask) != 0,
        "N3.1b slab double free detected (class={}, slot={})",
        class_idx,
        slot_idx
    );
    (*header).alloc_bitmap[word_idx] &= !bit_mask;
    assert!((*header).in_use > 0, "N3.1b slab in_use counter underflow");
    (*header).in_use -= 1;
}

/// Initialize a freshly allocated slab page header at `page`.
unsafe fn init_slab_page(page: NonNull<u8>, class_idx: usize) -> *mut SlabPageHeader {
    let spec = SLAB_CLASSES[class_idx];
    let header = page.as_ptr() as *mut SlabPageHeader;
    ptr::write(
        header,
        SlabPageHeader {
            prev: ptr::null_mut(),
            next: ptr::null_mut(),
            alloc_bitmap: [0; 4],
            magic: SLAB_MAGIC,
            class_idx: class_idx as u8,
            list_state: LIST_DETACHED,
            owner_cpu: AtomicU16::new(NO_CPU),
            in_use: 0,
            capacity: spec.capacity as u16,
            slot_size: spec.slot_size as u16,
            first_slot_off: spec.first_slot_off as u16,
        },
    );
    header
}

/// Claim one free slot from `header` using its 256-bit occupancy bitmap.
unsafe fn alloc_slot_from_page(header: *mut SlabPageHeader) -> NonNull<u8> {
    let cap = (*header).capacity as usize;
    for (word_idx, word) in (*header).alloc_bitmap.iter_mut().enumerate() {
        let free_bits = !*word;
        if free_bits != 0 {
            let bit = free_bits.trailing_zeros() as usize;
            let slot_idx = word_idx * 64 + bit;
            if slot_idx < cap {
                *word |= 1u64 << bit;
                (*header).in_use += 1;
                let off =
                    (*header).first_slot_off as usize + slot_idx * (*header).slot_size as usize;
                let ptr = (header as *mut u8).add(off);
                return NonNull::new_unchecked(ptr);
            }
        }
    }
    panic!("N3.1b slab: partial slab had no free slot in bitmap");
}

#[cfg(all(test, feature = "host_harness"))]
type PublishHookFn = std::boxed::Box<dyn FnMut(PublishPoint)>;

#[cfg(all(test, feature = "host_harness"))]
std::thread_local! {
    static TEST_SLAB_CPU_ID: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static TEST_KERNEL_SLAB_LIVE_SCANS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static TEST_PUBLISH_HOOK: core::cell::RefCell<Option<PublishHookFn>> =
        const { core::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "host_harness"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PublishPoint {
    /// Fires immediately before surplus refill credit is published via
    /// `credit.fetch_add(surplus, AcqRel)`.
    BeforeSurplusCreditPublish { total: usize, surplus: usize },
    /// Fires immediately before `committed_reserved_atomic` is raised to
    /// `next_committed`.
    BeforeCommittedStore { total: usize, next_committed: usize },
    /// Fires immediately after `pending_large_bytes` is decremented on large
    /// allocation OOM rollback.
    AfterLargeRollback { bytes: usize },
    /// Fires inside `drain_all_cpu_credits_locked` or
    /// `drain_all_cpu_credits_frozen_locked` right before swapping `cpu`'s
    /// credit bank, allowing deterministic moving-credit interleaving tests.
    BeforeDrainBankSwap { cpu: usize },
    /// Fires inside `try_reserve_small_or_chunk` when the fast-path local
    /// credit check observes `SLAB_CREDIT_FROZEN_BIT` and routes to
    /// `accounting`.
    AllocSawFrozenBank { cpu: usize },
    /// Fires inside `release_live` when the fast-path local free observes
    /// `SLAB_CREDIT_FROZEN_BIT` (`LocalRelease::BankFrozen`) and routes to
    /// `accounting`.
    ReleaseSawFrozenBank { cpu: usize },
}

#[cfg(all(test, feature = "host_harness"))]
fn notify_publish_point(point: PublishPoint) {
    // Take the callback out while invoking so re-entrant allocations inside
    // the hook never borrow-conflict on `TEST_PUBLISH_HOOK`.
    let maybe_hook = TEST_PUBLISH_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(mut hook) = maybe_hook {
        hook(point);
        TEST_PUBLISH_HOOK.with(|slot| {
            let mut guard = slot.borrow_mut();
            if guard.is_none() {
                *guard = Some(hook);
            }
        });
    }
}

#[cfg(all(test, feature = "host_harness"))]
struct PublishHookGuard;

#[cfg(all(test, feature = "host_harness"))]
impl PublishHookGuard {
    fn install(f: impl FnMut(PublishPoint) + 'static) -> Self {
        TEST_PUBLISH_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(std::boxed::Box::new(f));
        });
        Self
    }
}

#[cfg(all(test, feature = "host_harness"))]
impl Drop for PublishHookGuard {
    fn drop(&mut self) {
        TEST_PUBLISH_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

#[cfg(all(test, feature = "host_harness"))]
pub(crate) fn test_kernel_slab_live_scans() -> usize {
    TEST_KERNEL_SLAB_LIVE_SCANS.with(|cell| cell.get())
}

#[cfg(all(test, feature = "host_harness"))]
pub(crate) struct TestCpuGuard {
    prev: usize,
}

#[cfg(all(test, feature = "host_harness"))]
impl TestCpuGuard {
    pub(crate) fn new(cpu: usize) -> Self {
        let prev = TEST_SLAB_CPU_ID.with(|cell| cell.replace(cpu));
        Self { prev }
    }
}

#[cfg(all(test, feature = "host_harness"))]
impl Drop for TestCpuGuard {
    fn drop(&mut self) {
        TEST_SLAB_CPU_ID.with(|cell| cell.set(self.prev));
    }
}

#[inline]
fn current_slab_cpu() -> usize {
    #[cfg(all(test, feature = "host_harness"))]
    {
        TEST_SLAB_CPU_ID.with(|cell| cell.get()) % MAX_SLAB_CPUS
    }
    #[cfg(not(all(test, feature = "host_harness")))]
    {
        cpu_local::current_cpu_id() % MAX_SLAB_CPUS
    }
}

#[inline]
fn with_bin_lock<R>(bin: &AlignedSlabBin, f: impl FnOnce(&mut SlabBin) -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        let mut guard = bin.0.lock();
        f(&mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = bin.0.lock();
            f(&mut guard)
        })
    }
}

#[inline]
fn with_cpu_slab_lock<R>(slot: &Mutex<CpuSlab>, f: impl FnOnce(&mut CpuSlab) -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        let mut guard = slot.lock();
        f(&mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = slot.lock();
            f(&mut guard)
        })
    }
}

/// Disable interrupts (on bare-metal), read the local CPU id so migration
/// cannot occur between CPU lookup and lock acquisition, and lock that CPU's
/// active slab slot for `class_idx`.
#[inline]
fn with_local_cpu_slab_lock<R>(
    per_cpu: &[PerCpuSlabBank; MAX_SLAB_CPUS],
    class_idx: usize,
    f: impl FnOnce(usize, &mut CpuSlab) -> R,
) -> R {
    #[cfg(feature = "host_harness")]
    {
        let cpu = current_slab_cpu();
        let mut guard = per_cpu[cpu].classes[class_idx].lock();
        f(cpu, &mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let cpu = current_slab_cpu();
            let mut guard = per_cpu[cpu].classes[class_idx].lock();
            f(cpu, &mut guard)
        })
    }
}

/// Observability snapshot of SLUB per-CPU active-slab hit counters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlabPerCpuStats {
    pub alloc_hits: usize,
    pub free_hits: usize,
    pub active_cpu_slabs: [usize; SLAB_CLASS_COUNT],
}

/// Per-CPU active slab slot for one size class.
struct CpuSlab {
    active: Option<*mut SlabPageHeader>,
}

// SAFETY: `CpuSlab` owns its `active` slab pointer exclusively under its `Mutex`.
unsafe impl Send for CpuSlab {}

impl CpuSlab {
    const fn new() -> Self {
        Self { active: None }
    }
}

/// Per-CPU pre-reserved live-byte refill quantum (16 KiB) and flush ceiling
/// (32 KiB) so small slab alloc/dealloc hits stay strictly on the local CPU's
/// cache line without bouncing global `SlabHeap` accounting on SMP.
const SLAB_CPU_CREDIT_CHUNK: usize = 16 * 1024;
const SLAB_CPU_CREDIT_MAX: usize = 32 * 1024;

/// Scale-independent proactive idle-credit drain watermark (half of
/// `BOOT_PEAK_USED_MAX_BYTES`) so multi-CPU idle credits cannot accumulate
/// above the fixed boot checkpoint ceiling even on RAM-scaled (`2x+`) heaps.
const SLAB_PROACTIVE_DRAIN_WATERMARK: usize = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES / 2;

/// Minimum net growth above the post-drain baseline required before another
/// proactive high-utilization drain runs (prevents alternating-CPU credit
/// ping-pong when running above the watermark).
const SLAB_PROACTIVE_DRAIN_HYSTERESIS: usize = 4 * SLAB_CPU_CREDIT_MAX;

/// Bounded number of drain sweeps attempted on near-cap admission failure or a
/// first `BOOT_PEAK_USED_MAX_BYTES` crossing (Sweep 1 is non-freezing; Sweep 2
/// escalates to a quiescent frozen-credit drain so moving credits cannot escape).
const SLAB_MAX_CAP_DRAIN_SWEEPS: usize = 2;

/// High-bit sentinel stored inside `PerCpuSlabBank::credit_bytes` during a
/// quiescent frozen drain (`drain_all_cpu_credits_frozen_locked`).
///
/// Fast-path alloc (`try_reserve_small_or_chunk`) tests this bit on the value
/// already loaded from its own private CPU credit cache line (zero extra loads
/// or global atomics), while fast-path local free (`release_live`) uses a local
/// load+CAS loop on that same private CPU credit cache line (zero extra cache
/// lines or global atomics). When set, both paths bypass the frozen bank and
/// serialize on `accounting`.
const SLAB_CREDIT_FROZEN_BIT: usize = 1usize << (usize::BITS - 1);
const SLAB_CREDIT_VALUE_MASK: usize = !SLAB_CREDIT_FROZEN_BIT;

/// Diagnostics can read a credit without invalidating the local hit counters.
#[repr(align(64))]
struct SlabCredit(AtomicUsize);

/// Cache-line-isolated read-mostly configuration (`active` and
/// `capacity_bytes`) so fast-path `is_active()` loads never share a cache line
/// with mutable global accounting atomics or `per_cpu_active_mask`.
#[repr(align(64))]
struct ReadMostlySlabConfig {
    active: AtomicBool,
    capacity_bytes: AtomicUsize,
}

impl ReadMostlySlabConfig {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            capacity_bytes: AtomicUsize::new(0),
        }
    }
}

/// Global slow-path reservation accounting state serialized under a strict
/// leaf IRQ-safe spinlock (`AlignedGlobalAccounting`).
///
/// Never touched on local per-CPU credit hits or fast-path local frees, and
/// never held across `PageBackend`, `CpuSlab`, or `SlabBin` operations.
struct GlobalAccountingState {
    /// Total committed bytes reserved against `capacity_bytes` (live committed
    /// allocations + unspent per-CPU `credit_bytes`). Excludes uncommitted
    /// in-flight large (`> SLAB_CPU_CREDIT_CHUNK`) allocations so failed
    /// overlapping large requests can never inflate `peak_reserved_bytes` or
    /// surface in `live_bytes()`.
    committed_reserved_bytes: usize,
    /// Uncommitted large (`> SLAB_CPU_CREDIT_CHUNK`) bytes currently inside
    /// `backend.alloc_pages`. Enforced against `capacity_bytes` alongside
    /// `committed_reserved_bytes`, and transferred to `committed_reserved_bytes`
    /// only when backing pages are successfully allocated.
    pending_large_bytes: usize,
    /// Post-drain committed+early baseline from the last proactive
    /// high-utilization drain, providing hysteresis so alternating CPUs above
    /// the watermark retain local credit locality.
    last_proactive_drain_baseline: usize,
}

impl GlobalAccountingState {
    const fn new() -> Self {
        Self {
            committed_reserved_bytes: 0,
            pending_large_bytes: 0,
            last_proactive_drain_baseline: 0,
        }
    }
}

#[repr(align(64))]
struct AlignedGlobalAccounting(Mutex<GlobalAccountingState>);

impl AlignedGlobalAccounting {
    const fn new() -> Self {
        Self(Mutex::new(GlobalAccountingState::new()))
    }
}

#[cfg(all(test, feature = "host_harness"))]
std::thread_local! {
    static TEST_HELD_ACCOUNTING_LOCK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "host_harness"))]
struct TestAccountingLockGuard(usize);

#[cfg(all(test, feature = "host_harness"))]
impl Drop for TestAccountingLockGuard {
    fn drop(&mut self) {
        TEST_HELD_ACCOUNTING_LOCK.with(|cell| cell.set(self.0));
    }
}

#[inline]
fn with_accounting_lock<R>(
    lock: &AlignedGlobalAccounting,
    f: impl FnOnce(&mut GlobalAccountingState) -> R,
) -> R {
    #[cfg(feature = "host_harness")]
    {
        #[cfg(test)]
        let _reentry_guard = {
            let addr = (lock as *const AlignedGlobalAccounting) as usize;
            let prev = TEST_HELD_ACCOUNTING_LOCK.with(|cell| {
                let cur = cell.get();
                assert_ne!(
                    cur, addr,
                    "test fail-fast: recursive acquisition of SlabHeap accounting lock"
                );
                cell.set(addr);
                cur
            });
            TestAccountingLockGuard(prev)
        };
        let mut guard = lock.0.lock();
        f(&mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = lock.0.lock();
            f(&mut guard)
        })
    }
}

/// Cache-line-isolated bank of per-class active slabs and local accounting
/// counters for a single CPU (eliminates cross-CPU false sharing and global
/// counter cache-line bouncing on the fast path).
#[repr(align(64))]
struct PerCpuSlabBank {
    classes: [Mutex<CpuSlab>; SLAB_CLASS_COUNT],
    alloc_hits: AtomicUsize,
    free_hits: AtomicUsize,
    credit_bytes: SlabCredit,
    class_live_delta: [AtomicIsize; SLAB_CLASS_COUNT],
}

impl PerCpuSlabBank {
    const fn new() -> Self {
        Self {
            classes: [const { Mutex::new(CpuSlab::new()) }; SLAB_CLASS_COUNT],
            alloc_hits: AtomicUsize::new(0),
            free_hits: AtomicUsize::new(0),
            credit_bytes: SlabCredit(AtomicUsize::new(0)),
            class_live_delta: [const { AtomicIsize::new(0) }; SLAB_CLASS_COUNT],
        }
    }
}

/// Observability snapshot of the buddy-backed slab + large-page kernel heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlabStats {
    pub active: bool,
    pub capacity_bytes: usize,
    pub live_bytes: usize,
    pub large_live_bytes: usize,
    pub backing_pages: usize,
    pub reclaimed_pages: usize,
    pub class_live_objects: [usize; SLAB_CLASS_COUNT],
    pub class_pages: [usize; SLAB_CLASS_COUNT],
}

/// Cache-line-isolated per-size-class bin to prevent cross-class false sharing
/// across CPUs during concurrent slab alloc/dealloc (e.g. fork/reap/fd churn).
#[repr(align(64))]
struct AlignedSlabBin(Mutex<SlabBin>);

impl AlignedSlabBin {
    const fn new() -> Self {
        Self(Mutex::new(SlabBin::new()))
    }
}

/// Buddy-backed slab + large-page allocator parameterized over [`PageBackend`].
pub struct SlabHeap<B: PageBackend> {
    backend: B,
    config: ReadMostlySlabConfig,
    /// Leaf IRQ-safe lock serializing slow-path global reservations, credit
    /// drains/flushes, and large-allocation pending->committed transitions.
    accounting: AlignedGlobalAccounting,
    /// Lock-free mirror of `GlobalAccountingState::committed_reserved_bytes`
    /// published with `Release` AFTER `peak_reserved_bytes` is updated.
    /// `live_bytes()` subtracts unspent per-CPU credits from this value.
    committed_reserved_atomic: AtomicUsize,
    /// High-water mark of `early_used + committed_reserved_bytes` across all
    /// committed slab reservations (including outstanding CPU credits). Starts
    /// at `0` at activation (so before the first committed slab allocation it
    /// remains `0` even if `early_used > 0`); callers reporting total kernel
    /// heap peak MUST combine it with `EARLY_PEAK_USED_BYTES` via
    /// `combine_heap_peak_used_bytes(early_peak, slab.peak_reserved_bytes())`.
    /// Only slow-path global commitments can increase it; never read or written
    /// on local credit hits.
    peak_reserved_bytes: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_credit_reads: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_remote_credit_ops: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_credit_drains: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_peak_ops: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_global_reserves: AtomicUsize,
    large_live_bytes: AtomicUsize,
    backing_pages: AtomicUsize,
    reclaimed_pages: AtomicUsize,
    /// Exact bitmask of CPUs holding an active slab for each class (bit `c`
    /// updated strictly while holding `per_cpu[c].classes[class]`).
    per_cpu_active_mask: [AtomicU64; SLAB_CLASS_COUNT],
    bins: [AlignedSlabBin; SLAB_CLASS_COUNT],
    per_cpu: [PerCpuSlabBank; MAX_SLAB_CPUS],
}

// Compile-time cache-line isolation proofs: read-mostly `config` (`active` and
// `capacity_bytes`), slow-path `accounting` lock, and per-CPU `credit_bytes`
// must never share a 64-byte line with hot mutable counters or active-slab
// bitmasks.
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ReadMostlySlabConfig>() == 64);
    assert!(align_of::<ReadMostlySlabConfig>() == 64);
    assert!(size_of::<AlignedGlobalAccounting>() == 64);
    assert!(align_of::<AlignedGlobalAccounting>() == 64);
    assert!(size_of::<SlabCredit>() == 64);
    assert!(align_of::<SlabCredit>() == 64);
    let config_line = offset_of!(SlabHeap<BuddyPageBackend>, config) / 64;
    assert!(config_line != offset_of!(SlabHeap<BuddyPageBackend>, accounting) / 64);
    assert!(config_line != offset_of!(SlabHeap<BuddyPageBackend>, committed_reserved_atomic) / 64);
    assert!(config_line != offset_of!(SlabHeap<BuddyPageBackend>, peak_reserved_bytes) / 64);
    assert!(config_line != offset_of!(SlabHeap<BuddyPageBackend>, per_cpu_active_mask) / 64);
    let credit_line = offset_of!(PerCpuSlabBank, credit_bytes) / 64;
    assert!(credit_line != offset_of!(PerCpuSlabBank, alloc_hits) / 64);
    assert!(credit_line != offset_of!(PerCpuSlabBank, free_hits) / 64);
};

impl<B: PageBackend> SlabHeap<B> {
    pub const fn new(backend: B) -> Self {
        Self {
            backend,
            config: ReadMostlySlabConfig::new(),
            accounting: AlignedGlobalAccounting::new(),
            committed_reserved_atomic: AtomicUsize::new(0),
            peak_reserved_bytes: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_credit_reads: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_remote_credit_ops: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_credit_drains: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_peak_ops: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_global_reserves: AtomicUsize::new(0),
            large_live_bytes: AtomicUsize::new(0),
            backing_pages: AtomicUsize::new(0),
            reclaimed_pages: AtomicUsize::new(0),
            per_cpu_active_mask: [const { AtomicU64::new(0) }; SLAB_CLASS_COUNT],
            bins: [const { AlignedSlabBin::new() }; SLAB_CLASS_COUNT],
            per_cpu: [const { PerCpuSlabBank::new() }; MAX_SLAB_CPUS],
        }
    }

    /// Activate the slab heap with `capacity_bytes` total normal-arena ceiling.
    ///
    /// Boot precondition: called once during initialization while early-heap
    /// allocation is serialized (before SMP APs start, and under
    /// `with_early_allocator_lock` in `memory::activate_scaled_slab_heap`).
    /// Leaves `peak_reserved_bytes` at `0` until the first committed slab
    /// reservation; total kernel heap peak is computed via
    /// `max(EARLY_PEAK_USED_BYTES, KERNEL_SLAB.peak_reserved_bytes())`.
    pub fn activate(&self, capacity_bytes: usize) {
        assert!(capacity_bytes > 0, "N3.1b slab capacity must be non-zero");
        self.config
            .capacity_bytes
            .store(capacity_bytes, Ordering::Relaxed);
        self.config.active.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.config.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.config.capacity_bytes.load(Ordering::Acquire)
    }

    #[inline]
    fn local_credit(&self, cpu: usize) -> &AtomicUsize {
        #[cfg(all(test, feature = "host_harness"))]
        debug_assert_eq!(cpu, current_slab_cpu());
        &self.per_cpu[cpu].credit_bytes.0
    }

    /// Disable interrupts (on bare-metal) around CPU-ID lookup and the
    /// corresponding local credit bank operation so task migration cannot
    /// split CPU selection from credit access.
    #[inline]
    fn with_local_credit_bank<R>(&self, f: impl FnOnce(usize, &AtomicUsize) -> R) -> R {
        #[cfg(feature = "host_harness")]
        {
            let cpu = current_slab_cpu();
            f(cpu, self.local_credit(cpu))
        }
        #[cfg(not(feature = "host_harness"))]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let cpu = current_slab_cpu();
                f(cpu, self.local_credit(cpu))
            })
        }
    }

    #[inline]
    fn read_credit_bank(&self, cpu: usize) -> usize {
        #[cfg(all(test, feature = "host_harness"))]
        {
            self.diagnostic_credit_reads.fetch_add(1, Ordering::Relaxed);
            if cpu != current_slab_cpu() {
                self.diagnostic_remote_credit_ops
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        self.per_cpu[cpu].credit_bytes.0.load(Ordering::Acquire) & SLAB_CREDIT_VALUE_MASK
    }

    #[inline]
    fn swap_credit_bank(&self, cpu: usize) -> usize {
        #[cfg(all(test, feature = "host_harness"))]
        {
            if cpu != current_slab_cpu() {
                self.diagnostic_remote_credit_ops
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let prev = self.per_cpu[cpu].credit_bytes.0.swap(0, Ordering::AcqRel);
        debug_assert_eq!(prev & SLAB_CREDIT_FROZEN_BIT, 0);
        prev & SLAB_CREDIT_VALUE_MASK
    }

    #[inline]
    fn load_peak_reserved_bytes(&self) -> usize {
        #[cfg(all(test, feature = "host_harness"))]
        self.diagnostic_peak_ops.fetch_add(1, Ordering::Relaxed);
        self.peak_reserved_bytes.load(Ordering::Acquire)
    }

    #[inline]
    fn record_peak_total(&self, total: usize) {
        if total > self.load_peak_reserved_bytes() {
            self.peak_reserved_bytes.fetch_max(total, Ordering::Release);
        }
    }

    /// Diagnostic scan of live slab + large-page bytes net of unspent per-CPU
    /// credits (and excluding uncommitted in-flight large-page reservations).
    ///
    /// Lock-free across multiple atomics: exact at quiescent checkpoints (as
    /// required by `check_coexistence`) and approximate during concurrent
    /// allocations, deallocations, and credit transfers.
    #[inline]
    pub fn live_bytes(&self) -> usize {
        let reserved = self.committed_reserved_atomic.load(Ordering::Acquire);
        let mut credits = 0usize;
        for cpu in 0..MAX_SLAB_CPUS {
            credits = credits.saturating_add(self.read_credit_bank(cpu));
        }
        reserved.saturating_sub(credits)
    }

    /// Committed slab-era peak (`early_used + committed_reserved_bytes`), or `0`
    /// before the first committed slab allocation. Combine with
    /// `EARLY_PEAK_USED_BYTES` via `max(early_peak, slab_peak)` to preserve
    /// `peak >= early_used + live_bytes()` before the first slab commit.
    #[inline]
    pub fn peak_reserved_bytes(&self) -> usize {
        self.load_peak_reserved_bytes()
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn test_peek_peak_reserved_bytes(&self) -> usize {
        self.peak_reserved_bytes.load(Ordering::Acquire)
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn test_pending_large_bytes(&self) -> usize {
        with_accounting_lock(&self.accounting, |state| state.pending_large_bytes)
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn diagnostic_counters(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.diagnostic_credit_reads.load(Ordering::Relaxed),
            self.diagnostic_remote_credit_ops.load(Ordering::Relaxed),
            self.diagnostic_credit_drains.load(Ordering::Relaxed),
            self.diagnostic_peak_ops.load(Ordering::Relaxed),
            self.diagnostic_global_reserves.load(Ordering::Relaxed),
        )
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn cpu_credit_bytes(&self, cpu: usize) -> usize {
        self.per_cpu[cpu % MAX_SLAB_CPUS]
            .credit_bytes
            .0
            .load(Ordering::Acquire)
            & SLAB_CREDIT_VALUE_MASK
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn test_is_credit_frozen(&self, cpu: usize) -> bool {
        (self.per_cpu[cpu % MAX_SLAB_CPUS]
            .credit_bytes
            .0
            .load(Ordering::Acquire)
            & SLAB_CREDIT_FROZEN_BIT)
            != 0
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    #[inline]
    pub fn backing_pages(&self) -> usize {
        self.backing_pages.load(Ordering::Acquire)
    }

    /// Reclaim all unspent per-CPU byte credits back into `committed_reserved_bytes`
    /// while holding the leaf `accounting` lock (fast non-freezing sweep).
    ///
    /// Note: lock-free local frees (`release_live`) and local credit hits
    /// intentionally run outside `accounting` during this first sweep. If a
    /// near-cap check or first `BOOT_PEAK_USED_MAX_BYTES` crossing still fails
    /// after Sweep 1, callers escalate to [`Self::drain_all_cpu_credits_frozen_locked`]
    /// on Sweep 2 so moving credits cannot escape.
    fn drain_all_cpu_credits_locked(&self, state: &mut GlobalAccountingState) {
        #[cfg(all(test, feature = "host_harness"))]
        self.diagnostic_credit_drains
            .fetch_add(1, Ordering::Relaxed);
        let mut reclaimed = 0usize;
        for cpu in 0..MAX_SLAB_CPUS {
            #[cfg(all(test, feature = "host_harness"))]
            notify_publish_point(PublishPoint::BeforeDrainBankSwap { cpu });
            reclaimed = reclaimed.saturating_add(self.swap_credit_bank(cpu));
        }
        if reclaimed > 0 {
            assert!(
                state.committed_reserved_bytes >= reclaimed,
                "N3.1b slab live_bytes credit drain underflow: prev={} sub={}",
                state.committed_reserved_bytes,
                reclaimed
            );
            state.committed_reserved_bytes -= reclaimed;
            self.committed_reserved_atomic
                .store(state.committed_reserved_bytes, Ordering::Release);
        }
    }

    /// Quiescently freeze and drain all per-CPU byte credits back into
    /// `committed_reserved_bytes` while holding the leaf `accounting` lock.
    ///
    /// Swapping `SLAB_CREDIT_FROZEN_BIT` into each CPU bank prevents any
    /// already-scanned CPU from depositing or consuming local credits behind
    /// the scan cursor; concurrent fast-path allocs and frees on frozen banks
    /// serialize on `accounting`. Once all banks are frozen, zero unspent
    /// credits exist anywhere in the system and `committed_reserved_bytes`
    /// equals exact true live bytes at that linearization point. An RAII guard
    /// unconditionally debits any reclaimed bytes and clears every frozen bank
    /// back to `0` before returning (even if a test hook panics mid-sweep).
    fn drain_all_cpu_credits_frozen_locked(&self, state: &mut GlobalAccountingState) {
        struct UnfreezeCreditsGuard<'a, B: PageBackend> {
            heap: &'a SlabHeap<B>,
            state: &'a mut GlobalAccountingState,
            frozen_count: usize,
            reclaimed: usize,
        }
        impl<B: PageBackend> Drop for UnfreezeCreditsGuard<'_, B> {
            fn drop(&mut self) {
                #[cfg(feature = "host_harness")]
                let unwinding = std::thread::panicking();
                #[cfg(not(feature = "host_harness"))]
                let unwinding = false;

                if self.reclaimed > 0 {
                    if !unwinding {
                        assert!(
                            self.state.committed_reserved_bytes >= self.reclaimed,
                            "N3.1b slab live_bytes frozen credit drain underflow: prev={} sub={}",
                            self.state.committed_reserved_bytes,
                            self.reclaimed
                        );
                    }
                    self.state.committed_reserved_bytes = self
                        .state
                        .committed_reserved_bytes
                        .saturating_sub(self.reclaimed);
                    self.heap
                        .committed_reserved_atomic
                        .store(self.state.committed_reserved_bytes, Ordering::Release);
                    self.reclaimed = 0;
                }
                let mut mismatch: Option<(usize, usize)> = None;
                for cpu in 0..self.frozen_count {
                    #[cfg(all(test, feature = "host_harness"))]
                    if cpu != current_slab_cpu() {
                        self.heap
                            .diagnostic_remote_credit_ops
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let prev = self.heap.per_cpu[cpu]
                        .credit_bytes
                        .0
                        .swap(0, Ordering::AcqRel);
                    if prev != SLAB_CREDIT_FROZEN_BIT && mismatch.is_none() {
                        mismatch = Some((cpu, prev));
                    }
                }
                if let Some((cpu, prev)) = mismatch {
                    if !unwinding {
                        debug_assert_eq!(
                            prev, SLAB_CREDIT_FROZEN_BIT,
                            "N3.1b slab frozen credit bank mutated while frozen on cpu {}",
                            cpu
                        );
                    }
                }
            }
        }

        #[cfg(all(test, feature = "host_harness"))]
        self.diagnostic_credit_drains
            .fetch_add(1, Ordering::Relaxed);
        let mut guard = UnfreezeCreditsGuard {
            heap: self,
            state,
            frozen_count: 0,
            reclaimed: 0,
        };
        for cpu in 0..MAX_SLAB_CPUS {
            #[cfg(all(test, feature = "host_harness"))]
            notify_publish_point(PublishPoint::BeforeDrainBankSwap { cpu });
            #[cfg(all(test, feature = "host_harness"))]
            if cpu != current_slab_cpu() {
                self.diagnostic_remote_credit_ops
                    .fetch_add(1, Ordering::Relaxed);
            }
            let prev = self.per_cpu[cpu]
                .credit_bytes
                .0
                .swap(SLAB_CREDIT_FROZEN_BIT, Ordering::AcqRel);
            guard.frozen_count = cpu + 1;
            debug_assert_eq!(prev & SLAB_CREDIT_FROZEN_BIT, 0);
            guard.reclaimed = guard
                .reclaimed
                .saturating_add(prev & SLAB_CREDIT_VALUE_MASK);
        }
        drop(guard);
    }

    /// Perform one bounded credit drain sweep, using the fast non-freezing scan
    /// on Sweep 1 (`*drain_sweeps == 0`) and escalating to the quiescent frozen
    /// drain on Sweep 2 (`*drain_sweeps >= 1`).
    #[inline]
    fn drain_sweep_locked(&self, state: &mut GlobalAccountingState, drain_sweeps: &mut usize) {
        if *drain_sweeps == 0 {
            self.drain_all_cpu_credits_locked(state);
        } else {
            self.drain_all_cpu_credits_frozen_locked(state);
        }
        *drain_sweeps += 1;
    }

    /// Flush any per-CPU credit excess above `SLAB_CPU_CREDIT_MAX` back into
    /// `committed_reserved_bytes` under `accounting_lock`.
    fn flush_excess_cpu_credit_locked(&self, cpu: usize, state: &mut GlobalAccountingState) {
        let credit = &self.per_cpu[cpu].credit_bytes.0;
        let mut flushed = 0usize;
        let mut cur = credit.load(Ordering::Acquire);
        debug_assert_eq!(cur & SLAB_CREDIT_FROZEN_BIT, 0);
        while cur > SLAB_CPU_CREDIT_MAX {
            let next = cur - SLAB_CPU_CREDIT_CHUNK;
            match credit.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    flushed = flushed.saturating_add(SLAB_CPU_CREDIT_CHUNK);
                    cur = next;
                }
                Err(observed) => {
                    debug_assert_eq!(observed & SLAB_CREDIT_FROZEN_BIT, 0);
                    cur = observed;
                }
            }
        }
        if flushed > 0 {
            assert!(
                state.committed_reserved_bytes >= flushed,
                "N3.1b slab live_bytes credit flush underflow: prev={} sub={}",
                state.committed_reserved_bytes,
                flushed
            );
            state.committed_reserved_bytes -= flushed;
            self.committed_reserved_atomic
                .store(state.committed_reserved_bytes, Ordering::Release);
        }
    }

    fn try_admit_committed_locked(
        &self,
        state: &mut GlobalAccountingState,
        bytes: usize,
        early_used: &AtomicUsize,
        cap: usize,
        drain_sweeps: &mut usize,
    ) -> Option<(usize, usize)> {
        let drain_watermark = (cap / 2).min(SLAB_PROACTIVE_DRAIN_WATERMARK);
        let drain_hysteresis = (cap / 4).min(SLAB_PROACTIVE_DRAIN_HYSTERESIS);
        let checked = |s: &GlobalAccountingState, early_now: usize| -> Option<usize> {
            let next_committed = s.committed_reserved_bytes.checked_add(bytes)?;
            let cap_total = next_committed
                .checked_add(s.pending_large_bytes)?
                .checked_add(early_now)?;
            if cap_total > cap {
                return None;
            }
            Some(next_committed)
        };

        let current_peak = self.load_peak_reserved_bytes();
        let mut early_now = early_used.load(Ordering::Acquire);
        if let Some(next_committed) = checked(state, early_now) {
            let projected_peak = next_committed.saturating_add(early_now);
            let crossing_boot_ceiling = projected_peak
                > crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                && current_peak <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES;
            if projected_peak > drain_watermark
                && projected_peak > current_peak
                && (crossing_boot_ceiling
                    || projected_peak.saturating_sub(state.last_proactive_drain_baseline)
                        >= drain_hysteresis)
            {
                let max_sweeps = if crossing_boot_ceiling {
                    SLAB_MAX_CAP_DRAIN_SWEEPS
                } else {
                    1
                };
                let mut next = Some(next_committed);
                while *drain_sweeps < max_sweeps {
                    self.drain_sweep_locked(state, drain_sweeps);
                    early_now = early_used.load(Ordering::Acquire);
                    next = checked(state, early_now);
                    match next {
                        Some(n)
                            if !crossing_boot_ceiling
                                || n.saturating_add(early_now)
                                    <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES =>
                        {
                            break;
                        }
                        None => break,
                        Some(_) => {}
                    }
                }
                if let Some(next_after_drain) = next {
                    state.last_proactive_drain_baseline =
                        next_after_drain.saturating_add(early_now);
                    return Some((next_after_drain, early_now));
                }
            } else {
                return Some((next_committed, early_now));
            }
        }

        // Near capacity: perform up to `SLAB_MAX_CAP_DRAIN_SWEEPS` bounded
        // sweeps (Sweep 1 fast non-freezing; Sweep 2 quiescent frozen drain) so
        // lock-free credit transfers cannot cause false OOM or inflate peak
        // across `BOOT_PEAK_USED_MAX_BYTES`.
        while *drain_sweeps < SLAB_MAX_CAP_DRAIN_SWEEPS {
            self.drain_sweep_locked(state, drain_sweeps);
            early_now = early_used.load(Ordering::Acquire);
            if let Some(next_committed) = checked(state, early_now) {
                let projected_peak = next_committed.saturating_add(early_now);
                let crossing_boot_ceiling = projected_peak
                    > crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                    && current_peak <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES;
                if crossing_boot_ceiling && *drain_sweeps < SLAB_MAX_CAP_DRAIN_SWEEPS {
                    continue;
                }
                state.last_proactive_drain_baseline = projected_peak;
                return Some((next_committed, early_now));
            }
        }
        None
    }

    /// Reserve `bytes <= SLAB_CPU_CREDIT_CHUNK` against the runtime normal-heap
    /// cap (refreshing `early_used` inside `accounting`), drawing from this
    /// CPU's local pre-reserved credit on the lock-free fast path without
    /// touching `early_used` or any global accounting state.
    ///
    /// On a global refill/reservation, `peak_reserved_bytes` is published with
    /// `Ordering::Release` BEFORE surplus credit is added to this CPU's credit
    /// bank and BEFORE `committed_reserved_atomic` is raised.
    fn try_reserve_small_or_chunk(&self, bytes: usize, early_used: &AtomicUsize) -> bool {
        debug_assert!(bytes <= SLAB_CPU_CREDIT_CHUNK);
        let hit_local = self.with_local_credit_bank(|cpu, credit| {
            let mut cur = credit.load(Ordering::Acquire);
            while (cur & SLAB_CREDIT_FROZEN_BIT) == 0 && cur >= bytes {
                match credit.compare_exchange_weak(
                    cur,
                    cur - bytes,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(observed) => cur = observed,
                }
            }
            #[cfg(all(test, feature = "host_harness"))]
            if (cur & SLAB_CREDIT_FROZEN_BIT) != 0 {
                notify_publish_point(PublishPoint::AllocSawFrozenBank { cpu });
            }
            #[cfg(not(all(test, feature = "host_harness")))]
            let _ = cpu;
            false
        });
        if hit_local {
            return true;
        }

        with_accounting_lock(&self.accounting, |state| {
            #[cfg(all(test, feature = "host_harness"))]
            self.diagnostic_global_reserves
                .fetch_add(1, Ordering::Relaxed);

            let cap = self.config.capacity_bytes.load(Ordering::Acquire);
            let mut drain_sweeps = 0usize;

            // Refill a batch credit chunk from global committed bytes when possible.
            // If a post-drain 16 KiB batch refill would cross
            // `BOOT_PEAK_USED_MAX_BYTES` while exact `bytes` stays under it,
            // fall through to the exact-reservation path so unspent batch
            // credit cannot independently breach the boot checkpoint ceiling.
            if bytes < SLAB_CPU_CREDIT_CHUNK {
                if let Some((next_committed, early_now)) = self.try_admit_committed_locked(
                    state,
                    SLAB_CPU_CREDIT_CHUNK,
                    early_used,
                    cap,
                    &mut drain_sweeps,
                ) {
                    let peak_total = next_committed.saturating_add(early_now).min(cap);
                    let batch_crosses_boot = peak_total
                        > crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                        && self.load_peak_reserved_bytes()
                            <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                        && state
                            .committed_reserved_bytes
                            .saturating_add(bytes)
                            .saturating_add(early_now)
                            <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES;
                    if !batch_crosses_boot {
                        state.committed_reserved_bytes = next_committed;
                        self.record_peak_total(peak_total);
                        let surplus = SLAB_CPU_CREDIT_CHUNK - bytes;
                        #[cfg(all(test, feature = "host_harness"))]
                        notify_publish_point(PublishPoint::BeforeSurplusCreditPublish {
                            total: peak_total,
                            surplus,
                        });
                        // Re-read local CPU ID under IRQ-disabled `accounting`
                        // so migration prior to lock acquisition cannot publish
                        // surplus credit into another CPU's bank.
                        let cpu = current_slab_cpu();
                        let credit = self.local_credit(cpu);
                        let prev = credit.fetch_add(surplus, Ordering::AcqRel);
                        debug_assert_eq!(prev & SLAB_CREDIT_FROZEN_BIT, 0);
                        if prev.saturating_add(surplus) > SLAB_CPU_CREDIT_MAX {
                            self.flush_excess_cpu_credit_locked(cpu, state);
                        }
                        #[cfg(all(test, feature = "host_harness"))]
                        notify_publish_point(PublishPoint::BeforeCommittedStore {
                            total: peak_total,
                            next_committed: state.committed_reserved_bytes,
                        });
                        self.committed_reserved_atomic
                            .store(state.committed_reserved_bytes, Ordering::Release);
                        return true;
                    }
                }
            }

            // Exact fallback (`bytes == SLAB_CPU_CREDIT_CHUNK`, near cap, or
            // immediately below `BOOT_PEAK_USED_MAX_BYTES`).
            let Some((next_committed, early_now)) =
                self.try_admit_committed_locked(state, bytes, early_used, cap, &mut drain_sweeps)
            else {
                return false;
            };
            state.committed_reserved_bytes = next_committed;
            let peak_total = next_committed.saturating_add(early_now).min(cap);
            self.record_peak_total(peak_total);
            #[cfg(all(test, feature = "host_harness"))]
            notify_publish_point(PublishPoint::BeforeCommittedStore {
                total: peak_total,
                next_committed,
            });
            self.committed_reserved_atomic
                .store(next_committed, Ordering::Release);
            true
        })
    }

    /// Reserve capacity for an uncommitted large (`> SLAB_CPU_CREDIT_CHUNK`)
    /// allocation into `pending_large_bytes`. Excluded from `live_bytes()` and
    /// `peak_reserved_bytes` until [`Self::commit_pending_large`].
    fn reserve_pending_large(&self, bytes: usize, early_used: &AtomicUsize) -> bool {
        debug_assert!(bytes > SLAB_CPU_CREDIT_CHUNK);
        with_accounting_lock(&self.accounting, |state| {
            #[cfg(all(test, feature = "host_harness"))]
            self.diagnostic_global_reserves
                .fetch_add(1, Ordering::Relaxed);

            let cap = self.config.capacity_bytes.load(Ordering::Acquire);
            let fits = |s: &GlobalAccountingState| -> bool {
                let early_now = early_used.load(Ordering::Acquire);
                s.committed_reserved_bytes
                    .checked_add(s.pending_large_bytes)
                    .and_then(|v| v.checked_add(bytes))
                    .and_then(|v| v.checked_add(early_now))
                    .is_some_and(|total| total <= cap)
            };
            if !fits(state) {
                let mut admitted = false;
                let mut drain_sweeps = 0usize;
                while drain_sweeps < SLAB_MAX_CAP_DRAIN_SWEEPS {
                    self.drain_sweep_locked(state, &mut drain_sweeps);
                    if fits(state) {
                        admitted = true;
                        break;
                    }
                }
                if !admitted {
                    return false;
                }
            }
            state.pending_large_bytes += bytes;
            true
        })
    }

    /// Roll back an uncommitted large (`> SLAB_CPU_CREDIT_CHUNK`) reservation
    /// after `backend.alloc_pages` returns `None`.
    fn abort_pending_large(&self, bytes: usize) {
        with_accounting_lock(&self.accounting, |state| {
            assert!(
                state.pending_large_bytes >= bytes,
                "N3.1b slab pending_large_bytes underflow: prev={} sub={}",
                state.pending_large_bytes,
                bytes
            );
            state.pending_large_bytes -= bytes;
            #[cfg(all(test, feature = "host_harness"))]
            notify_publish_point(PublishPoint::AfterLargeRollback { bytes });
        });
    }

    /// Commit a large (`> SLAB_CPU_CREDIT_CHUNK`) allocation after
    /// `backend.alloc_pages` succeeds, refreshing `early_used` inside
    /// `accounting`, draining idle CPU credits atomically before raising
    /// `peak_reserved_bytes`, and publishing `committed_reserved_atomic`.
    fn commit_pending_large(&self, bytes: usize, early_used: &AtomicUsize) {
        with_accounting_lock(&self.accounting, |state| {
            assert!(
                state.pending_large_bytes >= bytes,
                "N3.1b slab pending_large_bytes underflow on commit: prev={} sub={}",
                state.pending_large_bytes,
                bytes
            );
            state.pending_large_bytes -= bytes;

            let cap = self.config.capacity_bytes.load(Ordering::Acquire);
            let mut early_now = early_used.load(Ordering::Acquire);
            let projected_peak = state
                .committed_reserved_bytes
                .saturating_add(bytes)
                .saturating_add(early_now);
            let current_peak = self.load_peak_reserved_bytes();
            if projected_peak > current_peak {
                let crossing_boot_ceiling = projected_peak
                    > crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                    && current_peak <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES;
                let max_sweeps = if crossing_boot_ceiling {
                    SLAB_MAX_CAP_DRAIN_SWEEPS
                } else {
                    1
                };
                let mut drain_sweeps = 0usize;
                while drain_sweeps < max_sweeps {
                    self.drain_sweep_locked(state, &mut drain_sweeps);
                    early_now = early_used.load(Ordering::Acquire);
                    if !crossing_boot_ceiling
                        || state
                            .committed_reserved_bytes
                            .saturating_add(bytes)
                            .saturating_add(early_now)
                            <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
                    {
                        break;
                    }
                }
            }

            let next_committed = state
                .committed_reserved_bytes
                .checked_add(bytes)
                .expect("N3.1b slab committed_reserved_bytes overflow on commit");
            state.committed_reserved_bytes = next_committed;
            let peak_total = next_committed.saturating_add(early_now).min(cap);
            self.record_peak_total(peak_total);
            #[cfg(all(test, feature = "host_harness"))]
            notify_publish_point(PublishPoint::BeforeCommittedStore {
                total: peak_total,
                next_committed,
            });
            self.committed_reserved_atomic
                .store(next_committed, Ordering::Release);
        });
    }

    fn release_live(&self, bytes: usize) {
        if bytes <= SLAB_CPU_CREDIT_CHUNK {
            enum LocalRelease {
                Done,
                FlushExcess(usize),
                BankFrozen(usize),
            }
            let outcome = self.with_local_credit_bank(|cpu, credit| {
                let mut cur = credit.load(Ordering::Acquire);
                loop {
                    if (cur & SLAB_CREDIT_FROZEN_BIT) != 0 {
                        return LocalRelease::BankFrozen(cpu);
                    }
                    let next = cur.saturating_add(bytes);
                    debug_assert_eq!(next & SLAB_CREDIT_FROZEN_BIT, 0);
                    match credit.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            return if next > SLAB_CPU_CREDIT_MAX {
                                LocalRelease::FlushExcess(cpu)
                            } else {
                                LocalRelease::Done
                            };
                        }
                        Err(observed) => cur = observed,
                    }
                }
            });
            match outcome {
                LocalRelease::Done => return,
                LocalRelease::FlushExcess(cpu) => {
                    with_accounting_lock(&self.accounting, |state| {
                        self.flush_excess_cpu_credit_locked(cpu, state);
                    });
                    return;
                }
                LocalRelease::BankFrozen(cpu) => {
                    // Bank is frozen during a quiescent drain: serialize on
                    // `accounting` and subtract directly from committed bytes.
                    #[cfg(all(test, feature = "host_harness"))]
                    notify_publish_point(PublishPoint::ReleaseSawFrozenBank { cpu });
                    #[cfg(not(all(test, feature = "host_harness")))]
                    let _ = cpu;
                }
            }
        }
        with_accounting_lock(&self.accounting, |state| {
            assert!(
                state.committed_reserved_bytes >= bytes,
                "N3.1b slab live_bytes underflow: prev={} sub={}",
                state.committed_reserved_bytes,
                bytes
            );
            state.committed_reserved_bytes -= bytes;
            self.committed_reserved_atomic
                .store(state.committed_reserved_bytes, Ordering::Release);
        });
    }

    #[inline]
    fn set_cpu_active_bit(&self, class_idx: usize, cpu: usize, present: bool) {
        let bit = 1u64 << cpu;
        if present {
            if (self.per_cpu_active_mask[class_idx].load(Ordering::Relaxed) & bit) == 0 {
                self.per_cpu_active_mask[class_idx].fetch_or(bit, Ordering::Release);
            }
        } else {
            self.per_cpu_active_mask[class_idx].fetch_and(!bit, Ordering::Release);
        }
    }

    /// Try to satisfy a `class_idx` allocation from the local CPU's active slab
    /// or the global `SlabBin` (strict lock order `CpuSlab -> SlabBin`).
    fn try_alloc_from_cpu_or_bin(&self, class_idx: usize) -> Option<NonNull<u8>> {
        let spec = SLAB_CLASSES[class_idx];
        let (maybe_ptr, fast_hit, reclaim_page) =
            with_local_cpu_slab_lock(&self.per_cpu, class_idx, |cpu, cs| unsafe {
                if let Some(page) = cs.active {
                    if (*page).in_use < (*page).capacity {
                        return (Some(alloc_slot_from_page(page)), true, None);
                    }
                }
                // Active slab is absent or full: swap against global bin
                // preserving strict lock order `CpuSlab -> SlabBin`.
                let mut bin = self.bins[class_idx].0.lock();
                let mut reclaimed = None;
                if let Some(old) = cs.active.take() {
                    self.set_cpu_active_bit(class_idx, cpu, false);
                    reclaimed = bin.return_cpu_slab(old, class_idx);
                }
                if let Some(new_page) = bin.pop_for_cpu(cpu as u16) {
                    cs.active = Some(new_page);
                    self.set_cpu_active_bit(class_idx, cpu, true);
                    let ptr = alloc_slot_from_page(new_page);
                    (Some(ptr), false, reclaimed)
                } else {
                    (None, false, reclaimed)
                }
            });

        if let Some(page) = reclaim_page {
            unsafe {
                self.backend.free_pages(page, spec.pages_per_slab);
            }
            self.backing_pages
                .fetch_sub(spec.pages_per_slab, Ordering::Relaxed);
            self.reclaimed_pages
                .fetch_add(spec.pages_per_slab, Ordering::Relaxed);
        }

        if let Some(ptr) = maybe_ptr {
            let bank = &self.per_cpu[current_slab_cpu()];
            bank.class_live_delta[class_idx].fetch_add(1, Ordering::Relaxed);
            if fast_hit {
                bank.alloc_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Some(ptr);
        }
        None
    }

    /// Return any per-CPU active slabs of `class_idx` that still have free
    /// slots back to `bins[class_idx]` so a miss on another CPU can reuse them
    /// before escalating a page refill to the OOM-capable backend.
    fn recover_class_slabs_from_other_cpus(&self, class_idx: usize) {
        let pages = SLAB_CLASSES[class_idx].pages_per_slab;
        let mut mask = self.per_cpu_active_mask[class_idx].load(Ordering::Acquire);
        while mask != 0 {
            let cpu = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if cpu >= MAX_SLAB_CPUS {
                break;
            }
            let maybe_page =
                with_cpu_slab_lock(&self.per_cpu[cpu].classes[class_idx], |cs| unsafe {
                    let header = cs.active?;
                    if (*header).in_use >= (*header).capacity {
                        return None;
                    }
                    cs.active = None;
                    self.set_cpu_active_bit(class_idx, cpu, false);
                    let mut bin = self.bins[class_idx].0.lock();
                    bin.return_cpu_slab(header, class_idx)
                });
            if let Some(page) = maybe_page {
                unsafe {
                    self.backend.free_pages(page, pages);
                }
                self.backing_pages.fetch_sub(pages, Ordering::Relaxed);
                self.reclaimed_pages.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }

    fn alloc_large(&self, layout: Layout, buddy_pages: usize) -> Option<NonNull<u8>> {
        let base = self.backend.alloc_pages(buddy_pages)?;
        let align = layout.align();
        if align <= SLAB_PAGE_SIZE {
            return Some(base);
        }
        // The direct-map offset preserves every supported physical alignment.
        const _: () = assert!(
            crate::page_table::PHYSICAL_MEMORY_OFFSET
                % (MAX_LARGE_BUDDY_PAGES * SLAB_PAGE_SIZE) as u64
                == 0
        );
        let offset = align - (base.as_ptr().addr() & (align - 1));
        // SAFETY: base is page-aligned, so the prefix is at least one page
        // and at most align bytes. large_alloc_pages reserved that prefix
        // plus the full payload. The header is outside the caller's layout.
        unsafe {
            let ptr = base.add(offset);
            ptr.cast::<NonNull<u8>>().sub(1).write(base);
            Some(ptr)
        }
    }

    /// Allocate `layout` from either a slab class (per-CPU active slab fast
    /// path -> global bin -> buddy refill) or the large-page buddy path,
    /// refreshing `early_used` inside the serialized slow accounting path.
    pub fn alloc_with_early(
        &self,
        layout: Layout,
        early_used: &AtomicUsize,
    ) -> Option<NonNull<u8>> {
        if layout.size() == 0 {
            return NonNull::new(layout.align() as *mut u8);
        }
        if !self.is_active() {
            return None;
        }

        if let Some(class_idx) = slab_class_index(layout) {
            let spec = SLAB_CLASSES[class_idx];
            // Small reservations survive a failed refill as local credit and
            // publish their peak inside `try_reserve_small_or_chunk` before any
            // surplus credit or committed total is exposed.
            if !self.try_reserve_small_or_chunk(spec.slot_size, early_used) {
                return None;
            }

            // Fast + medium path under `CpuSlab[cpu][class]` (and `SlabBin` only
            // when the active slab is missing or full).
            if let Some(ptr) = self.try_alloc_from_cpu_or_bin(class_idx) {
                return Some(ptr);
            }

            // Cold path: allocate a fresh slab page OUTSIDE both locks so
            // CpuSlab/SlabBin and BuddyAllocator locks never nest. Try non-OOM
            // refill first; if frames are tight, recover same-class partial/empty
            // slabs from other CPUs and retry before escalating to OOM.
            let raw_page = match self.backend.alloc_pages_no_oom(spec.pages_per_slab) {
                Some(page) => page,
                None => {
                    self.recover_class_slabs_from_other_cpus(class_idx);
                    if let Some(ptr) = self.try_alloc_from_cpu_or_bin(class_idx) {
                        return Some(ptr);
                    }
                    match self.backend.alloc_pages(spec.pages_per_slab) {
                        Some(page) => page,
                        None => {
                            // OOM/reclaim callbacks may have returned a partially
                            // occupied slab of this class to `bin.partial` while
                            // reporting zero reclaimed frames; retry once before
                            // failing the allocation.
                            if let Some(ptr) = self.try_alloc_from_cpu_or_bin(class_idx) {
                                return Some(ptr);
                            }
                            self.release_live(spec.slot_size);
                            return None;
                        }
                    }
                }
            };
            self.backing_pages
                .fetch_add(spec.pages_per_slab, Ordering::Relaxed);
            let header = unsafe { init_slab_page(raw_page, class_idx) };

            let ptr = with_local_cpu_slab_lock(&self.per_cpu, class_idx, |cpu, cs| unsafe {
                let mut bin = self.bins[class_idx].0.lock();
                if cs.active.is_none() {
                    bin.total_slabs += 1;
                    (*header).list_state = LIST_CPU_ACTIVE;
                    (*header).owner_cpu.store(cpu as u16, Ordering::Release);
                    cs.active = Some(header);
                    self.set_cpu_active_bit(class_idx, cpu, true);
                    alloc_slot_from_page(header)
                } else {
                    bin.insert_and_alloc(header)
                }
            });
            self.per_cpu[current_slab_cpu()].class_live_delta[class_idx]
                .fetch_add(1, Ordering::Relaxed);
            Some(ptr)
        } else {
            let (raw_pages, buddy_pages) = large_alloc_pages(layout)?;
            let logical_bytes = raw_pages * SLAB_PAGE_SIZE;
            if logical_bytes <= SLAB_CPU_CREDIT_CHUNK {
                if !self.try_reserve_small_or_chunk(logical_bytes, early_used) {
                    return None;
                }
                let Some(ptr) = self.alloc_large(layout, buddy_pages) else {
                    self.release_live(logical_bytes);
                    return None;
                };
                self.backing_pages.fetch_add(buddy_pages, Ordering::Relaxed);
                self.large_live_bytes
                    .fetch_add(logical_bytes, Ordering::Relaxed);
                return Some(ptr);
            }

            if !self.reserve_pending_large(logical_bytes, early_used) {
                return None;
            }
            let Some(ptr) = self.alloc_large(layout, buddy_pages) else {
                // Roll back the uncommitted pending reservation so failed
                // >16 KiB requests never raise `peak_reserved_bytes` or surface
                // in `live_bytes()`, even when overlapping with concurrent
                // reservations on other CPUs.
                self.abort_pending_large(logical_bytes);
                return None;
            };
            self.commit_pending_large(logical_bytes, early_used);
            self.backing_pages.fetch_add(buddy_pages, Ordering::Relaxed);
            self.large_live_bytes
                .fetch_add(logical_bytes, Ordering::Relaxed);
            Some(ptr)
        }
    }

    /// Allocate `layout` using a fixed `early_used_bytes` snapshot.
    #[inline]
    pub fn alloc(&self, layout: Layout, early_used_bytes: usize) -> Option<NonNull<u8>> {
        let early = AtomicUsize::new(early_used_bytes);
        self.alloc_with_early(layout, &early)
    }

    /// Free `ptr` previously returned by [`Self::alloc`] with identical `layout`.
    pub unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        if let Some(class_idx) = slab_class_index(layout) {
            let spec = SLAB_CLASSES[class_idx];
            let slab_mask = !(spec.slab_bytes() - 1);
            let page_addr = (ptr as usize) & slab_mask;
            let header = page_addr as *mut SlabPageHeader;

            assert_eq!(
                (*header).magic,
                SLAB_MAGIC,
                "N3.1b slab corruption: invalid page magic on dealloc (ptr={:p})",
                ptr
            );
            assert_eq!(
                (*header).class_idx as usize,
                class_idx,
                "N3.1b slab corruption: cross-class dealloc (expected class {}, header class {})",
                class_idx,
                (*header).class_idx
            );

            // Fast path: check local CPU's active slab first (zero global bin lock).
            let freed_local = with_local_cpu_slab_lock(&self.per_cpu, class_idx, |_cpu, cs| {
                if cs.active == Some(header) {
                    free_slot_in_header(header, ptr, class_idx);
                    true
                } else {
                    false
                }
            });
            if freed_local {
                let bank = &self.per_cpu[current_slab_cpu()];
                bank.class_live_delta[class_idx].fetch_sub(1, Ordering::Relaxed);
                bank.free_hits.fetch_add(1, Ordering::Relaxed);
                self.release_live(spec.slot_size);
                return;
            }

            // Remote CPU active slab or global SlabBin slow path.
            let mut reclaim_page = None;
            loop {
                let owner = (*header).owner_cpu.load(Ordering::Acquire);
                if (owner as usize) < MAX_SLAB_CPUS {
                    let freed = with_cpu_slab_lock(
                        &self.per_cpu[owner as usize].classes[class_idx],
                        |cs| {
                            if cs.active == Some(header) {
                                free_slot_in_header(header, ptr, class_idx);
                                true
                            } else {
                                false
                            }
                        },
                    );
                    if freed {
                        break;
                    }
                    core::hint::spin_loop();
                    continue;
                }

                let bin_done = with_bin_lock(&self.bins[class_idx], |bin| {
                    if (*header).owner_cpu.load(Ordering::Acquire) != NO_CPU {
                        return false;
                    }
                    reclaim_page = bin.free_slot(ptr, class_idx);
                    true
                });
                if bin_done {
                    break;
                }
                core::hint::spin_loop();
            }

            self.per_cpu[current_slab_cpu()].class_live_delta[class_idx]
                .fetch_sub(1, Ordering::Relaxed);
            self.release_live(spec.slot_size);
            if let Some(page) = reclaim_page {
                self.backend.free_pages(page, spec.pages_per_slab);
                self.backing_pages
                    .fetch_sub(spec.pages_per_slab, Ordering::Relaxed);
                self.reclaimed_pages
                    .fetch_add(spec.pages_per_slab, Ordering::Relaxed);
            }
        } else {
            let (raw_pages, buddy_pages) =
                large_alloc_pages(layout).expect("N3.1b slab: invalid large layout on dealloc");
            let logical_bytes = raw_pages * SLAB_PAGE_SIZE;
            let nn = NonNull::new(ptr).expect("N3.1b slab: null pointer on large dealloc");
            let base = if layout.align() > SLAB_PAGE_SIZE {
                // SAFETY: the matching layout selects exactly the allocations
                // for which alloc_large stored the original block in the prefix.
                unsafe { nn.cast::<NonNull<u8>>().sub(1).read() }
            } else {
                nn
            };
            self.backend.free_pages(base, buddy_pages);
            self.backing_pages.fetch_sub(buddy_pages, Ordering::Relaxed);
            self.large_live_bytes
                .fetch_sub(logical_bytes, Ordering::Relaxed);
            self.release_live(logical_bytes);
        }
    }

    /// Return all per-CPU active slabs back to their global `SlabBin`s (and free
    /// any excess empty slabs outside all locks). Returns pages freed immediately.
    pub fn drain_per_cpu_caches(&self) -> usize {
        if !self.is_active() {
            return 0;
        }
        let mut reclaimed = 0usize;
        for (class_idx, spec) in SLAB_CLASSES.iter().enumerate() {
            let pages = spec.pages_per_slab;
            let mut mask = self.per_cpu_active_mask[class_idx].load(Ordering::Acquire);
            while mask != 0 {
                let cpu = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if cpu >= MAX_SLAB_CPUS {
                    break;
                }
                let maybe_page = with_cpu_slab_lock(&self.per_cpu[cpu].classes[class_idx], |cs| {
                    let header = cs.active.take()?;
                    self.set_cpu_active_bit(class_idx, cpu, false);
                    let mut bin = self.bins[class_idx].0.lock();
                    unsafe { bin.return_cpu_slab(header, class_idx) }
                });
                if let Some(page) = maybe_page {
                    unsafe {
                        self.backend.free_pages(page, pages);
                    }
                    self.backing_pages.fetch_sub(pages, Ordering::Relaxed);
                    self.reclaimed_pages.fetch_add(pages, Ordering::Relaxed);
                    reclaimed += pages;
                }
            }
        }
        reclaimed
    }

    /// Drain all per-CPU active slabs and return all cached empty slabs across
    /// all classes back to the page backend. Returns the number of 4 KiB pages reclaimed.
    pub fn reclaim_empty_slabs(&self) -> usize {
        if !self.is_active() {
            return 0;
        }
        let mut reclaimed = self.drain_per_cpu_caches();
        for (class_idx, bin) in self.bins.iter().enumerate() {
            let pages = SLAB_CLASSES[class_idx].pages_per_slab;
            loop {
                let maybe_page = with_bin_lock(bin, |b| unsafe { b.pop_empty_slab() });
                match maybe_page {
                    Some(page) => {
                        unsafe {
                            self.backend.free_pages(page, pages);
                        }
                        self.backing_pages.fetch_sub(pages, Ordering::Relaxed);
                        self.reclaimed_pages.fetch_add(pages, Ordering::Relaxed);
                        reclaimed += pages;
                    }
                    None => break,
                }
            }
        }
        reclaimed
    }

    /// Budgeted slab reclaim for `kswapd0` / direct reclaim: frees already-cached
    /// empty slabs first, then reclaims genuinely empty per-CPU active slabs
    /// (`in_use == 0`) without disturbing partially occupied per-CPU caches,
    /// stopping as soon as `reclaimed >= max_pages`.
    pub fn reclaim_empty_slabs_budgeted(&self, max_pages: usize) -> usize {
        if max_pages == 0 || !self.is_active() {
            return 0;
        }
        let mut reclaimed = 0usize;
        // Phase 1: pop already-cached empty slabs from global bins first.
        for (class_idx, bin) in self.bins.iter().enumerate() {
            let pages = SLAB_CLASSES[class_idx].pages_per_slab;
            while reclaimed < max_pages {
                let maybe_page = with_bin_lock(bin, |b| unsafe { b.pop_empty_slab() });
                match maybe_page {
                    Some(page) => {
                        unsafe {
                            self.backend.free_pages(page, pages);
                        }
                        self.backing_pages.fetch_sub(pages, Ordering::Relaxed);
                        self.reclaimed_pages.fetch_add(pages, Ordering::Relaxed);
                        reclaimed += pages;
                    }
                    None => break,
                }
            }
            if reclaimed >= max_pages {
                return reclaimed;
            }
        }
        // Phase 2: only if the remaining deficit is still unmet, reclaim
        // empty (`in_use == 0`) per-CPU active slabs one slot at a time.
        for (class_idx, spec) in SLAB_CLASSES.iter().enumerate() {
            let pages = spec.pages_per_slab;
            let mut mask = self.per_cpu_active_mask[class_idx].load(Ordering::Acquire);
            while mask != 0 && reclaimed < max_pages {
                let cpu = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if cpu >= MAX_SLAB_CPUS {
                    break;
                }
                let maybe_page = with_cpu_slab_lock(&self.per_cpu[cpu].classes[class_idx], |cs| {
                    let header = cs.active?;
                    if unsafe { (*header).in_use } != 0 {
                        return None;
                    }
                    cs.active = None;
                    self.set_cpu_active_bit(class_idx, cpu, false);
                    let mut bin = self.bins[class_idx].0.lock();
                    unsafe {
                        bin.return_cpu_slab(header, class_idx)
                            .or_else(|| bin.pop_empty_slab())
                    }
                });
                if let Some(page) = maybe_page {
                    unsafe {
                        self.backend.free_pages(page, pages);
                    }
                    self.backing_pages.fetch_sub(pages, Ordering::Relaxed);
                    self.reclaimed_pages.fetch_add(pages, Ordering::Relaxed);
                    reclaimed += pages;
                }
            }
            if reclaimed >= max_pages {
                break;
            }
        }
        reclaimed
    }

    /// Capture a lock-bounded snapshot of slab usage across all classes.
    pub fn stats(&self) -> SlabStats {
        let mut class_live_objects = [0usize; SLAB_CLASS_COUNT];
        let mut class_pages = [0usize; SLAB_CLASS_COUNT];
        for (i, bin) in self.bins.iter().enumerate() {
            let pages_per_slab = SLAB_CLASSES[i].pages_per_slab;
            let slabs = with_bin_lock(bin, |b| b.total_slabs);
            let mut live_sum = 0isize;
            for bank in &self.per_cpu {
                live_sum =
                    live_sum.saturating_add(bank.class_live_delta[i].load(Ordering::Acquire));
            }
            class_live_objects[i] = live_sum.max(0) as usize;
            class_pages[i] = slabs * pages_per_slab;
        }
        SlabStats {
            active: self.is_active(),
            capacity_bytes: self.capacity_bytes(),
            live_bytes: self.live_bytes(),
            large_live_bytes: self.large_live_bytes.load(Ordering::Acquire),
            backing_pages: self.backing_pages(),
            reclaimed_pages: self.reclaimed_pages.load(Ordering::Acquire),
            class_live_objects,
            class_pages,
        }
    }

    /// Capture per-CPU SLUB cache hit statistics and active CPU slab counts.
    pub fn per_cpu_stats(&self) -> SlabPerCpuStats {
        let mut active_cpu_slabs = [0usize; SLAB_CLASS_COUNT];
        for (i, mask) in self.per_cpu_active_mask.iter().enumerate() {
            active_cpu_slabs[i] = mask.load(Ordering::Acquire).count_ones() as usize;
        }
        let mut alloc_hits = 0usize;
        let mut free_hits = 0usize;
        for bank in &self.per_cpu {
            alloc_hits = alloc_hits.saturating_add(bank.alloc_hits.load(Ordering::Relaxed));
            free_hits = free_hits.saturating_add(bank.free_hits.load(Ordering::Relaxed));
        }
        SlabPerCpuStats {
            alloc_hits,
            free_hits,
            active_cpu_slabs,
        }
    }
}

/// Global production buddy-backed kernel slab heap.
static KERNEL_SLAB: SlabHeap<BuddyPageBackend> = SlabHeap::new(BuddyPageBackend);

/// Activate the global buddy-backed slab heap with runtime capacity `capacity_bytes`.
pub fn activate(capacity_bytes: usize) {
    KERNEL_SLAB.activate(capacity_bytes);
}

#[inline]
pub fn is_active() -> bool {
    KERNEL_SLAB.is_active()
}

#[inline]
pub fn live_bytes() -> usize {
    #[cfg(all(test, feature = "host_harness"))]
    TEST_KERNEL_SLAB_LIVE_SCANS.with(|cell| cell.set(cell.get().saturating_add(1)));
    KERNEL_SLAB.live_bytes()
}

#[inline]
pub(crate) fn kernel_slab() -> &'static SlabHeap<BuddyPageBackend> {
    &KERNEL_SLAB
}

#[inline]
pub(crate) fn peak_reserved_bytes() -> usize {
    KERNEL_SLAB.peak_reserved_bytes()
}

#[inline]
pub fn backing_pages() -> usize {
    KERNEL_SLAB.backing_pages()
}

#[inline]
pub fn alloc(layout: Layout, early_used_bytes: usize) -> Option<NonNull<u8>> {
    KERNEL_SLAB.alloc(layout, early_used_bytes)
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
    KERNEL_SLAB.dealloc(ptr, layout);
}

pub fn drain_per_cpu_caches() -> usize {
    KERNEL_SLAB.drain_per_cpu_caches()
}

pub fn reclaim_empty_slabs() -> usize {
    KERNEL_SLAB.reclaim_empty_slabs()
}

pub fn reclaim_empty_slabs_budgeted(max_pages: usize) -> usize {
    KERNEL_SLAB.reclaim_empty_slabs_budgeted(max_pages)
}

pub fn stats() -> SlabStats {
    KERNEL_SLAB.stats()
}

pub fn per_cpu_stats() -> SlabPerCpuStats {
    KERNEL_SLAB.per_cpu_stats()
}

#[cfg(all(test, feature = "host_harness"))]
pub(crate) struct HostPageBackend {
    pub(crate) allocated_pages: AtomicUsize,
    pub(crate) fail_alloc: AtomicBool,
    pub(crate) no_oom_calls: AtomicUsize,
    pub(crate) oom_calls: AtomicUsize,
}

#[cfg(all(test, feature = "host_harness"))]
impl HostPageBackend {
    pub(crate) const fn new() -> Self {
        Self {
            allocated_pages: AtomicUsize::new(0),
            fail_alloc: AtomicBool::new(false),
            no_oom_calls: AtomicUsize::new(0),
            oom_calls: AtomicUsize::new(0),
        }
    }

    fn alloc_pages_inner(&self, pages: usize) -> Option<NonNull<u8>> {
        if self.fail_alloc.load(Ordering::Acquire) {
            return None;
        }
        let bytes = pages * SLAB_PAGE_SIZE;
        let layout = Layout::from_size_align(bytes, bytes).ok()?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let nn = NonNull::new(ptr)?;
        self.allocated_pages.fetch_add(pages, Ordering::AcqRel);
        Some(nn)
    }
}

// SAFETY: `HostPageBackend` allocates `pages * SLAB_PAGE_SIZE` bytes via
// `std::alloc::alloc` with alignment `pages * SLAB_PAGE_SIZE >= SLAB_PAGE_SIZE`,
// remaining exclusively owned until freed with the identical layout.
#[cfg(all(test, feature = "host_harness"))]
unsafe impl PageBackend for HostPageBackend {
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
        self.oom_calls.fetch_add(1, Ordering::Relaxed);
        self.alloc_pages_inner(pages)
    }

    fn alloc_pages_no_oom(&self, pages: usize) -> Option<NonNull<u8>> {
        self.no_oom_calls.fetch_add(1, Ordering::Relaxed);
        self.alloc_pages_inner(pages)
    }

    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
        let bytes = pages * SLAB_PAGE_SIZE;
        let layout = Layout::from_size_align(bytes, bytes).expect("host page layout");
        std::alloc::dealloc(ptr.as_ptr(), layout);
        let prev = self.allocated_pages.fetch_sub(pages, Ordering::AcqRel);
        assert!(prev >= pages, "host page backend underflow");
    }
}

#[cfg(all(test, feature = "host_harness"))]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicPtr;
    use std::boxed::Box;
    use std::vec::Vec;

    type HookFn = Box<dyn FnMut(&SlabHeap<HookPageBackend>, usize) -> bool + Send>;

    struct HookPageBackend {
        inner: HostPageBackend,
        heap_ptr: AtomicPtr<SlabHeap<HookPageBackend>>,
        hook: Mutex<Option<HookFn>>,
    }

    impl HookPageBackend {
        const fn new() -> Self {
            Self {
                inner: HostPageBackend::new(),
                heap_ptr: AtomicPtr::new(core::ptr::null_mut()),
                hook: Mutex::new(None),
            }
        }
    }

    // SAFETY: `HookPageBackend` delegates all allocations and frees directly to
    // `HostPageBackend`, preserving its alignment, extent, and exclusivity contract.
    unsafe impl PageBackend for HookPageBackend {
        fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
            let maybe_hook = self.hook.lock().take();
            if let Some(mut f) = maybe_hook {
                let ptr = self.heap_ptr.load(Ordering::Acquire);
                assert!(!ptr.is_null());
                // SAFETY: `heap` is owned by an `Arc<SlabHeap<HookPageBackend>>`
                // constructed via `new_hook_heap()` with a stable heap address
                // that outlives all synchronous hook invocations; `heap_ptr`
                // was derived from a shared reference `&SlabHeap<_>` and is
                // dereferenced only as a shared reference.
                let allow = f(unsafe { &*ptr }, pages);
                if !allow {
                    return None;
                }
            }
            self.inner.alloc_pages(pages)
        }

        fn alloc_pages_no_oom(&self, pages: usize) -> Option<NonNull<u8>> {
            self.inner.alloc_pages_no_oom(pages)
        }

        unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
            self.inner.free_pages(ptr, pages);
        }
    }

    fn new_hook_heap(cap: usize) -> std::sync::Arc<SlabHeap<HookPageBackend>> {
        let heap = std::sync::Arc::new(SlabHeap::new(HookPageBackend::new()));
        let ptr = std::sync::Arc::as_ptr(&heap) as *mut SlabHeap<HookPageBackend>;
        heap.backend.heap_ptr.store(ptr, Ordering::Release);
        heap.activate(cap);
        heap
    }

    struct MovingCreditDrainFixture {
        _pub_guard: PublishHookGuard,
        moved: std::sync::Arc<AtomicBool>,
        cpu3_alloc: std::rc::Rc<std::cell::Cell<Option<NonNull<u8>>>>,
    }

    fn install_moving_credit_drain_hook<B: PageBackend + 'static>(
        heap: std::sync::Arc<SlabHeap<B>>,
        cpu0_ptr: NonNull<u8>,
        cpu0_layout: Layout,
        cpu3_layout: Layout,
        early: usize,
    ) -> MovingCreditDrainFixture {
        let moved = std::sync::Arc::new(AtomicBool::new(false));
        let moved_hook = std::sync::Arc::clone(&moved);
        let cpu3_alloc = std::rc::Rc::new(std::cell::Cell::new(None));
        let cpu3_hook = std::rc::Rc::clone(&cpu3_alloc);
        let mut cpu0_ptr_slot = Some(cpu0_ptr);
        let pub_guard = PublishHookGuard::install(move |point| {
            if let PublishPoint::BeforeDrainBankSwap { cpu: 1 } = point {
                if !moved_hook.swap(true, Ordering::AcqRel) {
                    // Assert pre-hook credit balances immediately so a credit-path
                    // regression fails fast before attempting nested operations
                    // while `accounting` is held (`with_accounting_lock` also
                    // enforces test-only recursion fail-fast). Both nested
                    // operations still invoke `PageBackend` independently of
                    // `accounting` to release/allocate backing pages.
                    let layout_logical_bytes = |layout: Layout| -> usize {
                        if let Some(class_idx) = slab_class_index(layout) {
                            SLAB_CLASSES[class_idx].slot_size
                        } else {
                            let (raw_pages, _) = large_alloc_pages(layout)
                                .expect("test layout must fit slab or large buddy");
                            raw_pages * SLAB_PAGE_SIZE
                        }
                    };
                    let cpu0_bytes = layout_logical_bytes(cpu0_layout);
                    let cpu3_bytes = layout_logical_bytes(cpu3_layout);
                    assert!(
                        heap.cpu_credit_bytes(0).saturating_add(cpu0_bytes) <= SLAB_CPU_CREDIT_MAX,
                        "CPU 0 free must stay within local credit cap to avoid re-entering accounting"
                    );
                    assert!(
                        heap.cpu_credit_bytes(3) >= cpu3_bytes,
                        "CPU 3 alloc must be satisfied from local credit to avoid re-entering accounting"
                    );
                    let ptr0 = cpu0_ptr_slot
                        .take()
                        .expect("moving-credit fixture must fire at most once");
                    {
                        let _cpu0 = TestCpuGuard::new(0);
                        // SAFETY: `ptr0` was allocated on `heap` with `cpu0_layout`
                        // and `take()` guarantees single-free ownership.
                        unsafe { heap.dealloc(ptr0.as_ptr(), cpu0_layout) };
                    }
                    {
                        let _cpu3 = TestCpuGuard::new(3);
                        let p = heap
                            .alloc(cpu3_layout, early)
                            .expect("cpu3 consumes local credit without entering accounting");
                        cpu3_hook.set(Some(p));
                    }
                }
            }
        });
        MovingCreditDrainFixture {
            _pub_guard: pub_guard,
            moved,
            cpu3_alloc,
        }
    }

    #[test]
    fn slab_alloc_free_all_classes_alignment_and_reclaim() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(16 * 1024 * 1024);

        for (class_idx, spec) in SLAB_CLASSES.iter().enumerate() {
            let layout = Layout::from_size_align(spec.slot_size, spec.slot_align).unwrap();
            assert_eq!(slab_class_index(layout), Some(class_idx));

            // Allocate across `cache_limit + 2` full slabs so partial -> full -> empty
            // and hysteresis eviction (> max_cached_empty_slabs) are all exercised.
            let cache_limit = max_cached_empty_slabs(class_idx);
            let slab_count = cache_limit + 2;
            let total_objs = spec.capacity * slab_count;
            let mut ptrs = Vec::with_capacity(total_objs);
            for i in 0..total_objs {
                let p = heap.alloc(layout, 0).expect("slab alloc must succeed");
                assert_eq!(
                    (p.as_ptr() as usize) % spec.slot_align,
                    0,
                    "class {} alignment violated",
                    class_idx
                );
                // Stamp unique byte pattern into first & last byte to prove no overlap.
                unsafe {
                    let tag = ((i ^ class_idx) & 0xff) as u8;
                    p.as_ptr().write(tag);
                    p.as_ptr().add(spec.slot_size - 1).write(!tag);
                }
                ptrs.push((p, ((i ^ class_idx) & 0xff) as u8));
            }
            assert_eq!(heap.live_bytes(), total_objs * spec.slot_size);
            let snap = heap.stats();
            assert_eq!(snap.class_live_objects[class_idx], total_objs);
            assert_eq!(
                snap.class_pages[class_idx],
                slab_count * spec.pages_per_slab
            );

            // Verify every object remained intact and free them all.
            for (p, tag) in ptrs {
                unsafe {
                    assert_eq!(p.as_ptr().read(), tag);
                    assert_eq!(p.as_ptr().add(spec.slot_size - 1).read(), !tag);
                    heap.dealloc(p.as_ptr(), layout);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            // Drain per-CPU active slab back to SlabBin so hysteresis check observes
            // exact empty-slab retention (`cache_limit`).
            let _ = heap.drain_per_cpu_caches();
            let after_free = heap.stats();
            assert_eq!(after_free.class_live_objects[class_idx], 0);
            assert_eq!(
                after_free.class_pages[class_idx],
                cache_limit * spec.pages_per_slab
            );
            assert!(after_free.reclaimed_pages > 0);
        }

        // Flushing cached empty slabs returns 100% of backing pages (zero leak).
        let flushed = heap.reclaim_empty_slabs();
        assert!(flushed > 0);
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slab_overaligned_layouts_round_trip_on_zone_relative_buddy_blocks() {
        use crate::buddy_allocator::BuddyAllocator;
        use x86_64::{structures::paging::PhysFrame, PhysAddr};

        struct Zone(Mutex<BuddyAllocator>);

        // SAFETY: `Zone` allocates power-of-two page-aligned spans from an
        // owned heap-backed `BuddyAllocator` region and frees the exact
        // returned `(frame, order)` without aliasing.
        unsafe impl PageBackend for Zone {
            fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
                let frame = self.0.lock().alloc_pages(pages.ilog2() as usize)?;
                NonNull::new(frame.start_address().as_u64() as *mut u8)
            }

            unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
                let frame = PhysFrame::from_start_address(PhysAddr::new(ptr.as_ptr() as u64))
                    .expect("page-aligned block");
                self.0
                    .lock()
                    .try_free_pages(frame, pages.ilog2() as usize)
                    .expect("exact buddy-relative base and order");
            }
        }

        const MIB: usize = 1024 * 1024;
        const ZONE_SIZE: usize = 8 * MIB;
        // Use real buddy metadata over a live hosted allocation. Offset the
        // zone from a known boundary so host malloc cannot mask the bug.
        let mut arena = Vec::<u8>::with_capacity(ZONE_SIZE + 8 * MIB);
        let start = (arena.as_mut_ptr() as usize).next_multiple_of(4 * MIB);
        for (skew, zone_size) in [
            (SLAB_PAGE_SIZE, 3 * MIB),
            (SLAB_PAGE_SIZE, ZONE_SIZE),
            (2 * MIB, ZONE_SIZE),
            (0, ZONE_SIZE),
        ] {
            let base = PhysAddr::new((start + skew) as u64);
            let zone = BuddyAllocator::new(base, zone_size).unwrap();
            let heap = SlabHeap::new(Zone(Mutex::new(zone)));
            heap.activate(zone_size);
            for align in [8192, 65536, 2 * MIB, 4 * MIB] {
                for size in [1, 4096, 12289, align - 1, align] {
                    let layout = Layout::from_size_align(size, align).unwrap();
                    if 2 * align > zone_size {
                        // The small zone cannot satisfy the padded order.
                        assert!(heap.alloc(layout, 0).is_none());
                        assert_eq!(heap.live_bytes(), 0);
                        assert_eq!(heap.backend.0.lock().stats().used_pages, 0);
                        continue;
                    }
                    let ptr = heap.alloc(layout, 0).expect("over-aligned layout");
                    assert_eq!(ptr.as_ptr().addr() % align, 0);
                    assert!(ptr.as_ptr().addr() >= start + skew);
                    assert!(ptr.as_ptr().addr() + size <= start + skew + zone_size);
                    assert_eq!(
                        heap.backend.0.lock().stats().used_pages,
                        heap.backing_pages()
                    );
                    // SAFETY: the entire layout is live and exclusively owned,
                    // and deallocation uses the exact original layout.
                    unsafe {
                        ptr.as_ptr().write_bytes(0xab, size);
                        heap.dealloc(ptr.as_ptr(), layout);
                    }
                    assert_eq!(heap.backend.0.lock().stats().used_pages, 0);
                    assert_eq!(heap.backing_pages(), 0);
                    assert_eq!(heap.live_bytes(), 0);
                }
            }
            let oversized = Layout::from_size_align(1, 8 * MIB).unwrap();
            assert!(heap.alloc(oversized, 0).is_none());
            assert_eq!(heap.backend.0.lock().stats().used_pages, 0);
        }
    }

    #[test]
    fn slab_large_page_alloc_free_and_cap_enforcement() {
        let heap = SlabHeap::new(HostPageBackend::new());
        // 2 MiB capacity with 512 KiB already accounted in early boot arena.
        heap.activate(2 * 1024 * 1024);
        let early_used = 512 * 1024;

        // 1 MiB contiguous allocation succeeds and aligns to 4 KiB+.
        let one_mib = Layout::from_size_align(1024 * 1024, 4096).unwrap();
        assert_eq!(slab_class_index(one_mib), None);
        assert_eq!(large_alloc_pages(one_mib), Some((256, 256)));
        let p1 = heap.alloc(one_mib, early_used).expect("1 MiB alloc");
        assert_eq!((p1.as_ptr() as usize) % 4096, 0);
        assert_eq!(heap.live_bytes(), 1024 * 1024);
        assert_eq!(heap.backing_pages(), 256);

        // Second 1 MiB allocation exceeds 2 MiB - 512 KiB = 1.5 MiB cap -> None.
        assert!(heap.alloc(one_mib, early_used).is_none());
        assert_eq!(heap.live_bytes(), 1024 * 1024);
        assert_eq!(heap.backing_pages(), 256);

        // 10 KiB allocation needs 3 logical pages (12 KiB) backed by 4 buddy pages (16 KiB).
        let ten_k = Layout::from_size_align(10 * 1024, 16).unwrap();
        assert_eq!(slab_class_index(ten_k), None);
        assert_eq!(large_alloc_pages(ten_k), Some((3, 4)));
        let p2 = heap.alloc(ten_k, early_used).expect("10 KiB alloc");
        assert_eq!(heap.live_bytes(), 1024 * 1024 + 12 * 1024);
        assert_eq!(heap.backing_pages(), 256 + 4);

        // Backend OOM rolls back live_bytes cleanly.
        heap.backend.fail_alloc.store(true, Ordering::Release);
        let four_k = Layout::from_size_align(4096, 4096).unwrap();
        assert!(heap.alloc(four_k, early_used).is_none());
        assert_eq!(heap.live_bytes(), 1024 * 1024 + 12 * 1024);
        heap.backend.fail_alloc.store(false, Ordering::Release);

        unsafe {
            heap.dealloc(p2.as_ptr(), ten_k);
            heap.dealloc(p1.as_ptr(), one_mib);
        }
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    #[should_panic(expected = "double free")]
    fn slab_rejects_double_free() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(4 * 1024 * 1024);
        let layout = Layout::from_size_align(64, 64).unwrap();
        let p = heap.alloc(layout, 0).expect("alloc 64B");
        unsafe {
            heap.dealloc(p.as_ptr(), layout);
            heap.dealloc(p.as_ptr(), layout);
        }
    }

    #[test]
    fn slab_per_cpu_active_slabs_isolate_cpus_and_support_remote_free() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(8 * 1024 * 1024);
        let layout = Layout::from_size_align(64, 64).unwrap();
        let class_idx = slab_class_index(layout).unwrap();

        // Allocate on CPU 0 -> installs CPU 0 active slab, then hits per-CPU fast path.
        let _cpu0 = TestCpuGuard::new(0);
        let a0 = heap.alloc(layout, 0).expect("cpu0 alloc 0");
        let a1 = heap.alloc(layout, 0).expect("cpu0 alloc 1");
        let pcpu1 = heap.per_cpu_stats();
        assert_eq!(pcpu1.active_cpu_slabs[class_idx], 1);
        assert!(pcpu1.alloc_hits >= 1);

        // Allocate on CPU 1 -> gets its own independent active slab page.
        let _cpu1 = TestCpuGuard::new(1);
        let b0 = heap.alloc(layout, 0).expect("cpu1 alloc 0");
        let b1 = heap.alloc(layout, 0).expect("cpu1 alloc 1");
        assert_ne!(
            (a0.as_ptr() as usize) & !0xFFF,
            (b0.as_ptr() as usize) & !0xFFF,
            "distinct CPUs must own distinct active slabs"
        );
        let pcpu2 = heap.per_cpu_stats();
        assert_eq!(pcpu2.active_cpu_slabs[class_idx], 2);

        // Same-CPU free on CPU 1 hits per-CPU free fast path.
        let free_hits_before = pcpu2.free_hits;
        unsafe {
            heap.dealloc(b0.as_ptr(), layout);
        }
        assert_eq!(heap.per_cpu_stats().free_hits, free_hits_before + 1);

        // Remote free: CPU 1 frees an object allocated from CPU 0's active slab!
        unsafe {
            heap.dealloc(a0.as_ptr(), layout);
            heap.dealloc(a1.as_ptr(), layout);
            heap.dealloc(b1.as_ptr(), layout);
        }
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(heap.stats().class_live_objects[class_idx], 0);

        // Reclaim drains all per-CPU active slabs and returns 100% of backing pages.
        let reclaimed = heap.reclaim_empty_slabs();
        assert_eq!(reclaimed, 2);
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.per_cpu_stats().active_cpu_slabs[class_idx], 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slab_single_object_4032b_reuses_cpu_active_slab_without_global_bin() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(8 * 1024 * 1024);
        let layout = Layout::from_size_align(4032, 64).unwrap();
        let class_idx = slab_class_index(layout).unwrap();
        assert_eq!(SLAB_CLASSES[class_idx].capacity, 1);

        let _cpu2 = TestCpuGuard::new(2);
        let p1 = heap.alloc(layout, 0).expect("alloc 4032B #1");
        let addr1 = p1.as_ptr() as usize;
        unsafe {
            heap.dealloc(p1.as_ptr(), layout);
        }
        let p2 = heap.alloc(layout, 0).expect("alloc 4032B #2");
        assert_eq!(
            p2.as_ptr() as usize,
            addr1,
            "single-object slab must stay hot in local CPU active slot across free+alloc"
        );
        assert!(heap.per_cpu_stats().alloc_hits >= 1);
        assert!(heap.per_cpu_stats().free_hits >= 1);

        unsafe {
            heap.dealloc(p2.as_ptr(), layout);
        }
        assert_eq!(heap.reclaim_empty_slabs(), 1);
        assert_eq!(heap.backing_pages(), 0);
    }

    #[test]
    #[should_panic(expected = "double free")]
    fn slab_rejects_cross_cpu_double_free() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(4 * 1024 * 1024);
        let layout = Layout::from_size_align(64, 64).unwrap();
        let _cpu0 = TestCpuGuard::new(0);
        let p = heap.alloc(layout, 0).expect("alloc 64B on cpu0");
        let _cpu3 = TestCpuGuard::new(3);
        unsafe {
            heap.dealloc(p.as_ptr(), layout);
            heap.dealloc(p.as_ptr(), layout);
        }
    }

    #[test]
    #[should_panic(expected = "cross-class dealloc")]
    fn slab_rejects_cross_class_dealloc_on_cpu_active_slab() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(4 * 1024 * 1024);
        let layout64 = Layout::from_size_align(64, 64).unwrap();
        let layout128 = Layout::from_size_align(128, 128).unwrap();
        let _cpu0 = TestCpuGuard::new(0);
        let p = heap.alloc(layout64, 0).expect("alloc 64B on cpu0");
        let _cpu1 = TestCpuGuard::new(1);
        unsafe {
            heap.dealloc(p.as_ptr(), layout128);
        }
    }

    #[test]
    fn slab_multithread_concurrent_per_cpu_alloc_remote_free_and_drain() {
        use std::sync::{Arc, Mutex as StdMutex};
        use std::thread;

        let heap = Arc::new(SlabHeap::new(HostPageBackend::new()));
        heap.activate(32 * 1024 * 1024);

        let shared_pool: Arc<StdMutex<Vec<(usize, Layout)>>> = Arc::new(StdMutex::new(Vec::new()));
        let mut handles = Vec::new();
        let layouts = [
            Layout::from_size_align(32, 32).unwrap(),
            Layout::from_size_align(64, 64).unwrap(),
            Layout::from_size_align(256, 256).unwrap(),
            Layout::from_size_align(4032, 64).unwrap(),
        ];

        for tid in 0..4usize {
            let heap = Arc::clone(&heap);
            let pool = Arc::clone(&shared_pool);
            handles.push(thread::spawn(move || {
                let _cpu = TestCpuGuard::new(tid);
                let mut local = Vec::new();
                for iter in 0..200usize {
                    let layout = layouts[(tid + iter) % layouts.len()];
                    let p = heap.alloc(layout, 0).expect("concurrent slab alloc");
                    unsafe {
                        p.as_ptr().write((tid as u8) ^ (iter as u8));
                    }
                    if iter % 3 == 0 {
                        pool.lock().unwrap().push((p.as_ptr() as usize, layout));
                    } else {
                        local.push((p, layout));
                    }
                    if iter % 5 == 0 {
                        if let Some((addr, remote_layout)) = pool.lock().unwrap().pop() {
                            unsafe {
                                heap.dealloc(addr as *mut u8, remote_layout);
                            }
                        }
                    }
                    if iter % 40 == 0 && tid == 0 {
                        let _ = heap.drain_per_cpu_caches();
                    }
                }
                for (p, layout) in local {
                    unsafe {
                        heap.dealloc(p.as_ptr(), layout);
                    }
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread must not panic");
        }
        let peak_after_workers = heap.test_peek_peak_reserved_bytes();
        let live_after_workers = heap.live_bytes();
        let reserved_after_workers = heap.committed_reserved_atomic.load(Ordering::Acquire);
        assert!(
            peak_after_workers >= SLAB_CPU_CREDIT_CHUNK,
            "concurrent allocations must advance peak_reserved_bytes"
        );
        assert!(
            peak_after_workers >= live_after_workers,
            "quiescent post-worker peak {} must cover live_bytes {}",
            peak_after_workers,
            live_after_workers
        );
        assert!(
            peak_after_workers >= reserved_after_workers,
            "quiescent post-worker peak {} must cover committed_reserved {}",
            peak_after_workers,
            reserved_after_workers
        );
        assert!(
            peak_after_workers <= heap.capacity_bytes(),
            "peak {} must stay within capacity {}",
            peak_after_workers,
            heap.capacity_bytes()
        );
        let leftover: Vec<_> = shared_pool.lock().unwrap().drain(..).collect();
        for (addr, layout) in leftover {
            unsafe {
                heap.dealloc(addr as *mut u8, layout);
            }
        }

        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(
            heap.test_peek_peak_reserved_bytes(),
            peak_after_workers,
            "deallocating all objects must preserve peak monotonicity"
        );
        let _ = heap.reclaim_empty_slabs();
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slab_refill_recovers_remote_cpu_partial_slab_before_oom() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(4 * 1024 * 1024);
        let layout = Layout::from_size_align(64, 64).unwrap();

        // CPU 0 allocates 1 slot, leaving dozens of free slots on CPU 0's active slab.
        let _cpu0 = TestCpuGuard::new(0);
        let p0 = heap.alloc(layout, 0).expect("cpu0 initial alloc");
        assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 0);

        // Simulate frame exhaustion: backend refuses new pages.
        heap.backend.fail_alloc.store(true, Ordering::Release);

        // CPU 1 misses its own active slot and global bin, attempts non-OOM
        // refill, recovers CPU 0's partial slab, and allocates a slot WITHOUT
        // ever invoking the OOM-capable `alloc_pages()` path.
        let _cpu1 = TestCpuGuard::new(1);
        let p1 = heap
            .alloc(layout, 0)
            .expect("cpu1 must recover cpu0 partial slab before OOM");
        assert_eq!(
            (p0.as_ptr() as usize) & !0xFFF,
            (p1.as_ptr() as usize) & !0xFFF,
            "cpu1 must reuse cpu0's recovered partial slab page"
        );
        assert_eq!(
            heap.backend.oom_calls.load(Ordering::Relaxed),
            0,
            "OOM-capable backend must not be invoked while same-class slots are recoverable"
        );
        assert!(heap.backend.no_oom_calls.load(Ordering::Relaxed) >= 2);

        unsafe {
            heap.dealloc(p0.as_ptr(), layout);
            heap.dealloc(p1.as_ptr(), layout);
        }
        assert_eq!(heap.reclaim_empty_slabs(), 1);
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slab_peak_does_not_scan_other_cpus_on_credit_hits() {
        let heap = SlabHeap::new(HostPageBackend::new());
        let early = 8192;
        let cap = early + 8 * SLAB_CPU_CREDIT_CHUNK;
        heap.activate(cap);
        let layout = Layout::from_size_align(64, 64).unwrap();
        let class_idx = slab_class_index(layout).unwrap();
        // A 64 B class has 63 slots per 4 KiB slab page: 1 warm-up + 62 hits
        // exercises strictly the active-slab + local-credit fast path with zero
        // slab-page transitions.
        let fast_hits = SLAB_CLASSES[class_idx].capacity - 1;
        assert_eq!(fast_hits, 62);
        let mut ptrs = Vec::new();
        for cpu in 0..2 {
            let _guard = TestCpuGuard::new(cpu);
            let (_, _, _, peak_ops_before_warmup, global_before_warmup) =
                heap.diagnostic_counters();
            ptrs.push(heap.alloc(layout, early).unwrap());
            // Positive control: the cold refill MUST exercise global reserve and
            // peak instrumentation.
            let (_, _, _, peak_ops_after_warmup, global_after_warmup) = heap.diagnostic_counters();
            assert!(global_after_warmup > global_before_warmup);
            assert!(peak_ops_after_warmup > peak_ops_before_warmup);

            let (reads_before, remote_before, drains_before, peak_ops_before, global_before) =
                heap.diagnostic_counters();
            let hits_before = heap.per_cpu_stats().alloc_hits;
            let no_oom_before = heap.backend.no_oom_calls.load(Ordering::Relaxed);
            let oom_before = heap.backend.oom_calls.load(Ordering::Relaxed);
            let credit_before = heap.cpu_credit_bytes(cpu);
            for _ in 0..fast_hits {
                ptrs.push(heap.alloc(layout, early).unwrap());
            }
            let (reads_after, remote_after, drains_after, peak_ops_after, global_after) =
                heap.diagnostic_counters();
            assert_eq!(
                reads_after - reads_before,
                0,
                "credit-bank reads on local hits"
            );
            assert_eq!(
                remote_after - remote_before,
                0,
                "remote credit bank accesses on local hits"
            );
            assert_eq!(
                drains_after - drains_before,
                0,
                "credit drains on local hits"
            );
            assert_eq!(
                peak_ops_after - peak_ops_before,
                0,
                "peak atomic loads or updates on local hits"
            );
            assert_eq!(
                global_after - global_before,
                0,
                "global reserves on local hits"
            );
            assert_eq!(
                heap.backend.no_oom_calls.load(Ordering::Relaxed) - no_oom_before,
                0,
                "no_oom backend calls on warmed active-slab hits"
            );
            assert_eq!(
                heap.backend.oom_calls.load(Ordering::Relaxed) - oom_before,
                0,
                "oom backend calls on warmed active-slab hits"
            );
            assert_eq!(heap.per_cpu_stats().alloc_hits - hits_before, fast_hits);
            assert_eq!(
                credit_before - heap.cpu_credit_bytes(cpu),
                fast_hits * layout.size()
            );
        }

        // Deterministic exact peak: `early` + two 16 KiB per-CPU credit refills.
        // Also positive-control `peak_reserved_bytes()` read instrumentation.
        let (_, _, _, peak_ops_before_read, _) = heap.diagnostic_counters();
        let peak_after_refills = early + 2 * SLAB_CPU_CREDIT_CHUNK;
        assert_eq!(heap.peak_reserved_bytes(), peak_after_refills);
        assert_eq!(heap.diagnostic_counters().3, peak_ops_before_read + 1);

        // Positive control for explicit diagnostic `live_bytes()` scan.
        let live_small = ptrs.len() * layout.size();
        assert_eq!(heap.live_bytes(), live_small);
        assert_eq!(
            heap.diagnostic_credit_reads.load(Ordering::Relaxed),
            MAX_SLAB_CPUS
        );
        assert_eq!(
            heap.diagnostic_remote_credit_ops.load(Ordering::Relaxed),
            MAX_SLAB_CPUS - 1
        );

        // Failed >16 KiB large allocation does not raise peak or leak pending bytes.
        let large = Layout::from_size_align(64 * 1024, 4096).unwrap();
        heap.backend.fail_alloc.store(true, Ordering::Release);
        assert!(heap.alloc(large, early).is_none());
        assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_after_refills);
        assert_eq!(heap.test_pending_large_bytes(), 0);
        assert_eq!(heap.live_bytes(), live_small);
        heap.backend.fail_alloc.store(false, Ordering::Release);

        // Successful >16 KiB large allocation drains idle credits before setting a
        // new peak, so the recorded peak equals exact `early + live_small + 64 KiB`.
        let (_, _, drains_before_large, _, _) = heap.diagnostic_counters();
        let data = heap.alloc(large, early).unwrap();
        // Positive control: peak-raising large commit must record a credit drain.
        assert!(heap.diagnostic_counters().2 > drains_before_large);
        let high = early + live_small + large.size();
        assert_eq!(heap.test_peek_peak_reserved_bytes(), high);
        assert!(high <= cap);
        assert_eq!(heap.test_pending_large_bytes(), 0);

        // Capacity-rejected large allocation preserves peak without invoking backend.
        let oom_before_cap = heap.backend.oom_calls.load(Ordering::Relaxed);
        assert!(heap.alloc(large, early).is_none());
        assert_eq!(heap.test_peek_peak_reserved_bytes(), high);
        assert_eq!(
            heap.backend.oom_calls.load(Ordering::Relaxed),
            oom_before_cap,
            "capacity rejection must not call backend"
        );

        // Free 64 KiB and perform a smaller successful global reservation (20 KiB)
        // to prove peak tracking is monotone max (not overwrite).
        unsafe {
            heap.dealloc(data.as_ptr(), large);
        }
        let smaller_large = Layout::from_size_align(20 * 1024, 4096).unwrap();
        let smaller = heap.alloc(smaller_large, early).unwrap();
        assert_eq!(
            heap.test_peek_peak_reserved_bytes(),
            high,
            "smaller subsequent global reservation must not decrease peak"
        );

        unsafe {
            heap.dealloc(smaller.as_ptr(), smaller_large);
            for ptr in ptrs {
                heap.dealloc(ptr.as_ptr(), layout);
            }
        }
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(heap.test_peek_peak_reserved_bytes(), high);
        heap.reclaim_empty_slabs();
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slab_peak_oom_and_capacity_rejection_matrix() {
        let early = 8192usize;

        // 1) Cold small-object slab refill OOM: retains 16 KiB local credit & peak.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 8 * SLAB_CPU_CREDIT_CHUNK);
            heap.backend.fail_alloc.store(true, Ordering::Release);
            let layout = Layout::from_size_align(64, 64).unwrap();

            assert!(heap.alloc(layout, early).is_none());
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                early + SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_CHUNK);
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
            assert!(heap.backend.no_oom_calls.load(Ordering::Relaxed) >= 1);
            assert!(heap.backend.oom_calls.load(Ordering::Relaxed) >= 1);

            // Retry after backend recovery reuses retained local credit with 0
            // new global reserves or peak updates.
            heap.backend.fail_alloc.store(false, Ordering::Release);
            let (_, _, _, peak_ops_before, global_before) = heap.diagnostic_counters();
            let p = heap
                .alloc(layout, early)
                .expect("retry must reuse retained credit");
            let (_, _, _, peak_ops_after, global_after) = heap.diagnostic_counters();
            assert_eq!(global_after, global_before);
            assert_eq!(peak_ops_after, peak_ops_before);
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                early + SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(heap.live_bytes(), 64);
            unsafe { heap.dealloc(p.as_ptr(), layout) };
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
        }

        // 2) Cold 4 KiB large-page OOM (< SLAB_CPU_CREDIT_CHUNK): retains 16 KiB credit & peak.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 8 * SLAB_CPU_CREDIT_CHUNK);
            heap.backend.fail_alloc.store(true, Ordering::Release);
            let layout = Layout::from_size_align(4096, 4096).unwrap();
            assert_eq!(slab_class_index(layout), None);

            assert!(heap.alloc(layout, early).is_none());
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                early + SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_CHUNK);
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 1);

            heap.backend.fail_alloc.store(false, Ordering::Release);
            let (_, _, _, peak_ops_before, global_before) = heap.diagnostic_counters();
            let p = heap
                .alloc(layout, early)
                .expect("4 KiB retry reuses retained credit");
            let (_, _, _, peak_ops_after, global_after) = heap.diagnostic_counters();
            assert_eq!(global_after, global_before);
            assert_eq!(peak_ops_after, peak_ops_before);
            assert_eq!(heap.live_bytes(), 4096);
            unsafe { heap.dealloc(p.as_ptr(), layout) };
            assert_eq!(heap.backing_pages(), 0);
        }

        // 3) Cold 16 KiB large-page OOM (== SLAB_CPU_CREDIT_CHUNK): retains 16 KiB credit & peak.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 8 * SLAB_CPU_CREDIT_CHUNK);
            heap.backend.fail_alloc.store(true, Ordering::Release);
            let layout = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();

            assert!(heap.alloc(layout, early).is_none());
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                early + SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                SLAB_CPU_CREDIT_CHUNK
            );
            assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_CHUNK);
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 1);

            heap.backend.fail_alloc.store(false, Ordering::Release);
            let (_, _, _, peak_ops_before, global_before) = heap.diagnostic_counters();
            let p = heap
                .alloc(layout, early)
                .expect("16 KiB retry reuses retained credit");
            let (_, _, _, peak_ops_after, global_after) = heap.diagnostic_counters();
            assert_eq!(global_after, global_before);
            assert_eq!(peak_ops_after, peak_ops_before);
            assert_eq!(heap.live_bytes(), SLAB_CPU_CREDIT_CHUNK);
            unsafe { heap.dealloc(p.as_ptr(), layout) };
            assert_eq!(heap.backing_pages(), 0);
        }

        // 4) 20 KiB large-page OOM (`SLAB_CPU_CREDIT_CHUNK < bytes <= SLAB_CPU_CREDIT_MAX`)
        // with 32 KiB seeded local credit on CPU 0: uses pending-large path so
        // failure leaves peak, raw committed bytes, and 32 KiB credit intact,
        // pending == 0, live == 0, and retry succeeds cleanly.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 8 * SLAB_CPU_CREDIT_CHUNK);
            let chunk = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();
            let c1 = heap.alloc(chunk, early).unwrap();
            let c2 = heap.alloc(chunk, early).unwrap();
            unsafe {
                heap.dealloc(c1.as_ptr(), chunk);
                heap.dealloc(c2.as_ptr(), chunk);
            }
            assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_MAX);
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                SLAB_CPU_CREDIT_MAX
            );
            let peak_seeded = early + SLAB_CPU_CREDIT_MAX;
            assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_seeded);

            let twenty_k = Layout::from_size_align(20 * 1024, 4096).unwrap();
            heap.backend.fail_alloc.store(true, Ordering::Release);
            assert!(heap.alloc(twenty_k, early).is_none());
            assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_seeded);
            assert_eq!(heap.test_pending_large_bytes(), 0);
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_MAX);
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                SLAB_CPU_CREDIT_MAX
            );
            assert_eq!(heap.backing_pages(), 0);

            heap.backend.fail_alloc.store(false, Ordering::Release);
            let p20 = heap.alloc(twenty_k, early).expect("20 KiB retry succeeds");
            assert_eq!(heap.live_bytes(), 20 * 1024);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_seeded);
            unsafe { heap.dealloc(p20.as_ptr(), twenty_k) };
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
        }

        // 5) Cold 64 KiB large-page OOM (> SLAB_CPU_CREDIT_CHUNK): rolls back globally, peak stays 0.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 8 * SLAB_CPU_CREDIT_CHUNK);
            heap.backend.fail_alloc.store(true, Ordering::Release);
            let layout = Layout::from_size_align(64 * 1024, 4096).unwrap();

            assert!(heap.alloc(layout, early).is_none());
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 0);
            assert_eq!(heap.committed_reserved_atomic.load(Ordering::Acquire), 0);
            assert_eq!(heap.cpu_credit_bytes(0), 0);
            assert_eq!(heap.test_pending_large_bytes(), 0);
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 1);

            heap.backend.fail_alloc.store(false, Ordering::Release);
            let p = heap.alloc(layout, early).expect("64 KiB retry succeeds");
            assert_eq!(heap.test_peek_peak_reserved_bytes(), early + 64 * 1024);
            assert_eq!(heap.live_bytes(), 64 * 1024);
            unsafe { heap.dealloc(p.as_ptr(), layout) };
            assert_eq!(heap.backing_pages(), 0);
        }

        // 6) Capacity rejection: preserves peak and avoids backend invocation.
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(early + 32 * 1024);
            let too_big = Layout::from_size_align(64 * 1024, 4096).unwrap();

            assert!(heap.alloc(too_big, early).is_none());
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 0);
            assert_eq!(heap.committed_reserved_atomic.load(Ordering::Acquire), 0);
            assert_eq!(heap.test_pending_large_bytes(), 0);
            assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 0);
            assert_eq!(heap.backend.no_oom_calls.load(Ordering::Relaxed), 0);
        }

        // 7) Allocation after near-cap credit drain succeeds and records exact peak.
        {
            let cap = early + SLAB_CPU_CREDIT_CHUNK + 4096;
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(cap);
            let small = Layout::from_size_align(64, 64).unwrap();
            let page = Layout::from_size_align(4096, 4096).unwrap();

            // CPU 0 refills a 16 KiB credit chunk, uses 64 B, and frees it (16 KiB idle credit).
            {
                let _cpu0 = TestCpuGuard::new(0);
                let p = heap.alloc(small, early).unwrap();
                unsafe { heap.dealloc(p.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(0), SLAB_CPU_CREDIT_CHUNK);
            }
            // CPU 1 requests 4096 B then 16 KiB: drains CPU 0's and CPU 1's
            // idle credits under the accounting lock to fit up to exact `cap`.
            {
                let _cpu1 = TestCpuGuard::new(1);
                let p = heap.alloc(page, early).unwrap();
                assert_eq!(heap.cpu_credit_bytes(0), 0);
                let big = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();
                let p2 = heap
                    .alloc(big, early)
                    .expect("drain of idle credits frees room up to exact cap");
                assert_eq!(heap.cpu_credit_bytes(1), 0);
                assert_eq!(heap.live_bytes(), 4096 + SLAB_CPU_CREDIT_CHUNK);
                assert_eq!(heap.test_peek_peak_reserved_bytes(), cap);
                unsafe {
                    heap.dealloc(p2.as_ptr(), big);
                    heap.dealloc(p.as_ptr(), page);
                }
            }
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
        }
    }

    #[test]
    fn slab_peak_published_before_surplus_credit_and_pending_large_hidden_during_backend() {
        use std::sync::Arc;

        let _cpu0 = TestCpuGuard::new(0);
        let early = 4096usize;
        let heap = new_hook_heap(crate::memory::NORMAL_HEAP_SIZE_BYTES);
        let heap_for_pub = Arc::clone(&heap);

        // Install a publication-boundary observer that fires AT the exact
        // instant BEFORE surplus credit is published, BEFORE
        // `committed_reserved_atomic` is raised, and AFTER large OOM rollback.
        // Reversing `record_peak_total` and `credit.fetch_add` (or
        // `committed_reserved_atomic.store`) immediately trips these assertions.
        let saw_surplus_point = Arc::new(AtomicUsize::new(0));
        let saw_committed_point = Arc::new(AtomicUsize::new(0));
        let saw_rollback_point = Arc::new(AtomicUsize::new(0));
        let s_surplus = Arc::clone(&saw_surplus_point);
        let s_committed = Arc::clone(&saw_committed_point);
        let s_rollback = Arc::clone(&saw_rollback_point);
        let _pub_guard = PublishHookGuard::install(move |point| {
            let h = &*heap_for_pub;
            match point {
                PublishPoint::BeforeSurplusCreditPublish { total, surplus } => {
                    assert!(surplus > 0);
                    assert!(
                        h.test_peek_peak_reserved_bytes() >= total,
                        "peak {} must already cover {} BEFORE surplus credit {} is published",
                        h.test_peek_peak_reserved_bytes(),
                        total,
                        surplus
                    );
                    s_surplus.fetch_add(1, Ordering::Relaxed);
                }
                PublishPoint::BeforeCommittedStore {
                    total,
                    next_committed,
                } => {
                    assert!(next_committed > 0);
                    assert!(
                        h.test_peek_peak_reserved_bytes() >= total,
                        "peak {} must already cover {} BEFORE committed_reserved_atomic becomes {}",
                        h.test_peek_peak_reserved_bytes(),
                        total,
                        next_committed
                    );
                    s_committed.fetch_add(1, Ordering::Relaxed);
                }
                PublishPoint::AfterLargeRollback { bytes } => {
                    assert!(bytes > SLAB_CPU_CREDIT_CHUNK);
                    s_rollback.fetch_add(1, Ordering::Relaxed);
                }
                PublishPoint::BeforeDrainBankSwap { .. }
                | PublishPoint::AllocSawFrozenBank { .. }
                | PublishPoint::ReleaseSawFrozenBank { .. } => {}
            }
        });

        // Subcase 1: 4 KiB refill (< 16 KiB) exercises `BeforeSurplusCreditPublish`
        // + `BeforeCommittedStore`, plus a nested IRQ-style 64 B alloc inside
        // `backend.alloc_pages` consuming the published surplus credit.
        let small = Layout::from_size_align(64, 64).unwrap();
        let page4k = Layout::from_size_align(4096, 4096).unwrap();
        *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
            assert_eq!(pages, 1);
            assert_eq!(
                h.test_peek_peak_reserved_bytes(),
                early + SLAB_CPU_CREDIT_CHUNK
            );
            let (_, _, _, peak_ops_before, global_before) = h.diagnostic_counters();
            let irq_ptr = h
                .alloc(small, early)
                .expect("nested IRQ allocation must consume published local credit");
            let (_, _, _, peak_ops_after, global_after) = h.diagnostic_counters();
            assert_eq!(global_after, global_before);
            assert_eq!(peak_ops_after, peak_ops_before);
            assert!(h.test_peek_peak_reserved_bytes() >= early + h.live_bytes());
            unsafe { h.dealloc(irq_ptr.as_ptr(), small) };
            true
        }));
        let p4k = heap.alloc(page4k, early).expect("4 KiB alloc succeeds");
        assert_eq!(saw_surplus_point.load(Ordering::Relaxed), 1);
        assert!(saw_committed_point.load(Ordering::Relaxed) >= 1);
        assert_eq!(
            heap.test_peek_peak_reserved_bytes(),
            early + SLAB_CPU_CREDIT_CHUNK
        );
        assert_eq!(heap.live_bytes(), 4096);

        // Subcase 2: Overlapping fresh CPU 1 refill while CPU 0 has a 64 KiB
        // pending large allocation in `backend.alloc_pages` that SUCCEEDS.
        // Mid-backend: uncommitted 64 KiB is hidden from `live_bytes()` AND
        // excluded from CPU 1's refill peak. On commit: peak advances to cover
        // BOTH CPU 0's 64 KiB and CPU 1's committed object.
        let large64k = Layout::from_size_align(64 * 1024, 4096).unwrap();
        let cpu1_ptr_slot = Arc::new(AtomicUsize::new(0));
        let cpu1_ptr_hook = Arc::clone(&cpu1_ptr_slot);
        *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
            assert_eq!(pages, 16);
            assert_eq!(h.test_pending_large_bytes(), 64 * 1024);
            assert_eq!(h.live_bytes(), 4096);
            let _cpu1 = TestCpuGuard::new(1);
            let p1 = h.alloc(small, early).expect("overlapping cpu1 refill");
            cpu1_ptr_hook.store(p1.as_ptr() as usize, Ordering::Release);
            // CPU 1's refill peak must NOT include CPU 0's uncommitted 64 KiB!
            assert_eq!(
                h.test_peek_peak_reserved_bytes(),
                early + 2 * SLAB_CPU_CREDIT_CHUNK
            );
            true
        }));
        let p64k = heap.alloc(large64k, early).expect("64 KiB alloc succeeds");
        let p_cpu1 = cpu1_ptr_slot.load(Ordering::Acquire) as *mut u8;
        assert!(!p_cpu1.is_null());
        assert_eq!(heap.test_pending_large_bytes(), 0);
        assert_eq!(heap.live_bytes(), 4096 + 64 + 64 * 1024);
        let peak_after_64k = early + 4096 + 64 + 64 * 1024;
        assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_after_64k);
        unsafe { heap.dealloc(p_cpu1, small) };

        // Subcase 3: Overlapping fresh CPU 2 refill while CPU 0 has a 1,280 KiB
        // pending large allocation in `backend.alloc_pages` that FAILS (OOM).
        // CPU 0's failed 1,280 KiB must NEVER pollute CPU 2's refill peak!
        let large1280k = Layout::from_size_align(1280 * 1024, 4096).unwrap();
        let cpu2_ptr_slot = Arc::new(AtomicUsize::new(0));
        let cpu2_ptr_hook = Arc::clone(&cpu2_ptr_slot);
        *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
            // 1,280 KiB = 320 raw 4 KiB pages -> 512 power-of-two buddy pages.
            assert_eq!(pages, 512);
            assert_eq!(h.test_pending_large_bytes(), 1280 * 1024);
            let _cpu2 = TestCpuGuard::new(2);
            let p2 = h
                .alloc(small, early)
                .expect("overlapping cpu2 refill during failing 1280 KiB");
            cpu2_ptr_hook.store(p2.as_ptr() as usize, Ordering::Release);
            // Peak reflects committed reservations only (`early + 4096 + 64 KiB
            // + 64 B credit + 16 KiB cpu2 refill`), NEVER `+ 1280 KiB`.
            assert_eq!(
                h.test_peek_peak_reserved_bytes(),
                early + 4096 + 64 * 1024 + 64 + SLAB_CPU_CREDIT_CHUNK
            );
            false
        }));
        assert!(heap.alloc(large1280k, early).is_none());
        let p_cpu2 = cpu2_ptr_slot.load(Ordering::Acquire) as *mut u8;
        assert!(!p_cpu2.is_null());
        assert_eq!(saw_rollback_point.load(Ordering::Relaxed), 1);
        assert_eq!(heap.test_pending_large_bytes(), 0);
        let peak_after_failed_1280k = early + 4096 + 64 * 1024 + 64 + SLAB_CPU_CREDIT_CHUNK;
        assert_eq!(
            heap.test_peek_peak_reserved_bytes(),
            peak_after_failed_1280k
        );
        assert!(peak_after_failed_1280k < 1280 * 1024);

        unsafe {
            heap.dealloc(p_cpu2, small);
            heap.dealloc(p64k.as_ptr(), large64k);
            heap.dealloc(p4k.as_ptr(), page4k);
        }

        // Subcase 4: Interleaving where 17 CPUs accumulate 272 KiB of idle
        // credits AFTER CPU 0 reserved a 1 MiB pending probe and BEFORE CPU 0
        // commits it. Atomic drain inside `commit_pending_large` prevents the
        // peak from jumping to `peak + 272 KiB`.
        let probe_1m = Layout::from_size_align(1024 * 1024, 4096).unwrap();
        let p_probe1 = heap.alloc(probe_1m, early).unwrap();
        let peak_1m = early + 1024 * 1024;
        assert_eq!(heap.test_peek_peak_reserved_bytes(), peak_1m);
        unsafe { heap.dealloc(p_probe1.as_ptr(), probe_1m) };

        *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
            assert_eq!(pages, 256);
            for cpu in 1..18 {
                let _g = TestCpuGuard::new(cpu);
                let p = h.alloc(small, early).unwrap();
                unsafe { h.dealloc(p.as_ptr(), small) };
            }
            true
        }));
        let p_probe2 = heap.alloc(probe_1m, early).unwrap();
        assert_eq!(
            heap.test_peek_peak_reserved_bytes(),
            peak_1m,
            "commit_pending_large must drain interleaved 17-CPU idle credits atomically"
        );
        unsafe { heap.dealloc(p_probe2.as_ptr(), probe_1m) };

        drop(_pub_guard);
        heap.reclaim_empty_slabs();
        assert_eq!(heap.backing_pages(), 0);
        assert_eq!(
            heap.backend.inner.allocated_pages.load(Ordering::Acquire),
            0
        );
    }

    #[test]
    fn slab_pending_large_refreshes_early_used_and_enforces_capacity_rejection() {
        use std::sync::Arc;

        // Subcase 1: Concurrent early deallocation + new slab allocation while a
        // 64 KiB pending large allocation is inside `backend.alloc_pages`.
        // `commit_pending_large` must refresh `early_used` inside `accounting`
        // so peak stays exact `112 KiB <= 128 KiB` (never stale `144 KiB`).
        {
            let _cpu0 = TestCpuGuard::new(0);
            let cap = 128 * 1024usize;
            let early_used = Arc::new(AtomicUsize::new(64 * 1024));
            let heap = new_hook_heap(cap);

            let large64k = Layout::from_size_align(64 * 1024, 4096).unwrap();
            let chunk16k = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();
            let early_hook = Arc::clone(&early_used);
            let cpu1_ptr = Arc::new(AtomicUsize::new(0));
            let cpu1_ptr_hook = Arc::clone(&cpu1_ptr);

            *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
                assert_eq!(pages, 16);
                assert_eq!(h.test_pending_large_bytes(), 64 * 1024);
                // Early allocator frees 32 KiB (64 KiB -> 32 KiB).
                early_hook.store(32 * 1024, Ordering::Release);
                // CPU 1 allocates 16 KiB using the newly freed headroom.
                let _cpu1 = TestCpuGuard::new(1);
                let p16 = h
                    .alloc_with_early(chunk16k, &early_hook)
                    .expect("cpu1 16 KiB fits after early free");
                cpu1_ptr_hook.store(p16.as_ptr() as usize, Ordering::Release);
                true
            }));

            let p64 = heap
                .alloc_with_early(large64k, &early_used)
                .expect("cpu0 64 KiB commits");
            let p16 = cpu1_ptr.load(Ordering::Acquire) as *mut u8;
            assert!(!p16.is_null());
            assert_eq!(heap.test_pending_large_bytes(), 0);
            assert_eq!(heap.live_bytes(), 80 * 1024);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 112 * 1024);
            assert!(heap.test_peek_peak_reserved_bytes() <= cap);

            unsafe {
                heap.dealloc(p16, chunk16k);
                heap.dealloc(p64.as_ptr(), large64k);
            }
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(
                heap.backend.inner.allocated_pages.load(Ordering::Acquire),
                0
            );
        }

        // Subcase 2: Pending large reservation is the DECISIVE reason for
        // capacity rejection of BOTH a fresh small allocation and a second
        // large allocation on another CPU (0 backend calls, clean recovery).
        {
            let _cpu0 = TestCpuGuard::new(0);
            let early_used = AtomicUsize::new(8 * 1024);
            let cap = 8 * 1024 + 64 * 1024;
            let heap = new_hook_heap(cap);

            let small = Layout::from_size_align(64, 64).unwrap();
            let large64k = Layout::from_size_align(64 * 1024, 4096).unwrap();
            let large32k = Layout::from_size_align(32 * 1024, 4096).unwrap();

            *heap.backend.hook.lock() = Some(Box::new(move |h, pages| {
                assert_eq!(pages, 16);
                assert_eq!(h.test_pending_large_bytes(), 64 * 1024);
                let no_oom_before = h.backend.inner.no_oom_calls.load(Ordering::Relaxed);
                let oom_before = h.backend.inner.oom_calls.load(Ordering::Relaxed);
                let _cpu1 = TestCpuGuard::new(1);
                // 1) Small allocation rejected decisively by `pending_large_bytes`.
                assert!(h.alloc(small, 8 * 1024).is_none());
                // 2) Additional large allocation rejected decisively by `pending_large_bytes`.
                assert!(h.alloc(large32k, 8 * 1024).is_none());
                // 3) Neither rejected allocation invoked the backend.
                assert_eq!(
                    h.backend.inner.no_oom_calls.load(Ordering::Relaxed),
                    no_oom_before
                );
                assert_eq!(
                    h.backend.inner.oom_calls.load(Ordering::Relaxed),
                    oom_before
                );
                // 4) Pending, committed, and peak state remain intact.
                assert_eq!(h.test_pending_large_bytes(), 64 * 1024);
                assert_eq!(h.committed_reserved_atomic.load(Ordering::Acquire), 0);
                assert_eq!(h.test_peek_peak_reserved_bytes(), 0);
                // Abort CPU 0's pending allocation so capacity becomes available.
                false
            }));

            assert!(heap.alloc_with_early(large64k, &early_used).is_none());
            assert_eq!(heap.test_pending_large_bytes(), 0);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 0);

            // 5) Once aborted, both small and 64 KiB large requests succeed.
            {
                let _cpu1 = TestCpuGuard::new(1);
                let ps = heap
                    .alloc_with_early(small, &early_used)
                    .expect("small alloc succeeds after pending abort");
                unsafe { heap.dealloc(ps.as_ptr(), small) };
            }
            let pl = heap
                .alloc_with_early(large64k, &early_used)
                .expect("64 KiB large alloc succeeds after pending abort");
            assert_eq!(heap.live_bytes(), 64 * 1024);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), cap);
            unsafe { heap.dealloc(pl.as_ptr(), large64k) };
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(
                heap.backend.inner.allocated_pages.load(Ordering::Acquire),
                0
            );
        }
    }

    #[test]
    fn slab_near_cap_drain_second_sweep_reclaims_moved_credits_and_hysteresis_avoids_ping_pong() {
        use std::boxed::Box;
        use std::sync::Arc;

        // Subcase 1: Moving-credit interleaving during a near-cap drain.
        // Capacity = 64 KiB, committed = 64 KiB, live = 48 KiB:
        //   CPU 0 holds live 16 KiB (credit 0), CPU 1 holds live 32 KiB,
        //   CPU 63 holds 16 KiB idle credit.
        // During CPU 2's first drain sweep, right after scanning CPU 0 and
        // before scanning CPU 63, CPU 0 frees its 16 KiB (lock-free into
        // CPU 0 credit) and CPU 63 consumes its 16 KiB credit (lock-free CAS).
        // Sweep 1 reclaims 0; sweep 2 reclaims CPU 0's 16 KiB so CPU 2 succeeds.
        {
            let heap = Box::new(SlabHeap::new(HostPageBackend::new()));
            let heap_addr = (&*heap as *const SlabHeap<HostPageBackend>) as usize;
            heap.activate(64 * 1024);
            let chunk16k = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();

            let p0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, 0).unwrap()
            };
            let p0_addr = p0.as_ptr() as usize;
            let (p1a, p1b) = {
                let _cpu1 = TestCpuGuard::new(1);
                (
                    heap.alloc(chunk16k, 0).unwrap(),
                    heap.alloc(chunk16k, 0).unwrap(),
                )
            };
            {
                let _cpu63 = TestCpuGuard::new(63);
                let p63 = heap.alloc(chunk16k, 0).unwrap();
                unsafe { heap.dealloc(p63.as_ptr(), chunk16k) };
                assert_eq!(heap.cpu_credit_bytes(63), SLAB_CPU_CREDIT_CHUNK);
            }
            assert_eq!(heap.live_bytes(), 48 * 1024);
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                64 * 1024
            );

            let moved_once = Arc::new(AtomicBool::new(false));
            let moved_hook = Arc::clone(&moved_once);
            let p63_reconsumed = Arc::new(AtomicUsize::new(0));
            let p63_hook = Arc::clone(&p63_reconsumed);
            let _pub_guard = PublishHookGuard::install(move |point| {
                if let PublishPoint::BeforeDrainBankSwap { cpu: 1 } = point {
                    if !moved_hook.swap(true, Ordering::AcqRel) {
                        // SAFETY: `heap` (`Box`) outlives `_pub_guard` on this
                        // thread and we perform only lock-free local credit ops
                        // (`dealloc` into CPU 0 credit and local CAS on CPU 63)
                        // which never re-enter `accounting`.
                        let h = unsafe { &*(heap_addr as *const SlabHeap<HostPageBackend>) };
                        {
                            let _cpu0 = TestCpuGuard::new(0);
                            unsafe { h.dealloc(p0_addr as *mut u8, chunk16k) };
                        }
                        {
                            let _cpu63 = TestCpuGuard::new(63);
                            let p = h
                                .alloc(chunk16k, 0)
                                .expect("cpu63 consumes its own local credit lock-free");
                            p63_hook.store(p.as_ptr() as usize, Ordering::Release);
                        }
                    }
                }
            });

            let (_, _, drains_before, _, _) = heap.diagnostic_counters();
            let p2 = {
                let _cpu2 = TestCpuGuard::new(2);
                heap.alloc(chunk16k, 0)
                    .expect("bounded second drain sweep must reclaim moved credit without OOM")
            };
            drop(_pub_guard);
            assert!(moved_once.load(Ordering::Acquire));
            assert_eq!(heap.diagnostic_counters().2 - drains_before, 2);
            assert_eq!(heap.live_bytes(), 64 * 1024);
            let p63_new = p63_reconsumed.load(Ordering::Acquire) as *mut u8;
            assert!(!p63_new.is_null());

            unsafe {
                heap.dealloc(p2.as_ptr(), chunk16k);
                heap.dealloc(p63_new, chunk16k);
                heap.dealloc(p1a.as_ptr(), chunk16k);
                heap.dealloc(p1b.as_ptr(), chunk16k);
            }
            assert_eq!(heap.live_bytes(), 0);
            assert_eq!(heap.backing_pages(), 0);
        }

        // Subcase 2: Alternating-CPU allocations above `cap / 2` retain local
        // credit locality thanks to proactive drain hysteresis (no drain
        // ping-pong).
        {
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(128 * 1024);
            let base64k = Layout::from_size_align(64 * 1024, 4096).unwrap();
            let p_base = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(base64k, 0).unwrap()
            };
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 64 * 1024);

            let small = Layout::from_size_align(64, 64).unwrap();
            let (_, _, drains_before, _, global_before) = heap.diagnostic_counters();
            let hits_before = heap.per_cpu_stats().alloc_hits;
            let mut ptrs = Vec::with_capacity(126);
            for i in 0..126usize {
                let _cpu = TestCpuGuard::new(i % 2);
                ptrs.push(heap.alloc(small, 0).unwrap());
            }
            let (_, _, drains_after, _, global_after) = heap.diagnostic_counters();
            assert!(
                drains_after - drains_before <= 1,
                "hysteresis must avoid drain ping-pong above cap/2 (saw {} drains)",
                drains_after - drains_before
            );
            assert_eq!(
                global_after - global_before,
                2,
                "only one refill per alternating CPU across 126 allocations"
            );
            assert_eq!(
                heap.per_cpu_stats().alloc_hits - hits_before,
                124,
                "all 124 post-warmup alternating allocations must hit local active slab & credit"
            );

            unsafe {
                for p in ptrs {
                    heap.dealloc(p.as_ptr(), small);
                }
                heap.dealloc(p_base.as_ptr(), base64k);
            }
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
        }

        // Subcase 3: Near-cap exact fallback must NOT perform a redundant 3rd
        // credit-bank sweep after the 16 KiB batch attempt already exhausted
        // `SLAB_MAX_CAP_DRAIN_SWEEPS` (2).
        {
            let _cpu0 = TestCpuGuard::new(0);
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(64 * 1024);
            let large56k = Layout::from_size_align(56 * 1024, 4096).unwrap();
            let p56 = heap.alloc(large56k, 0).unwrap();
            assert_eq!(heap.live_bytes(), 56 * 1024);

            let small = Layout::from_size_align(64, 64).unwrap();
            let (_, _, drains_before, _, _) = heap.diagnostic_counters();
            let p64 = heap
                .alloc(small, 0)
                .expect("exact 64 B fallback fits in 8 KiB headroom");
            let (_, _, drains_after, _, _) = heap.diagnostic_counters();
            assert_eq!(
                drains_after - drains_before,
                SLAB_MAX_CAP_DRAIN_SWEEPS,
                "exact fallback after batch capacity sweeps must not trigger a 3rd sweep"
            );
            assert_eq!(heap.test_peek_peak_reserved_bytes(), 56 * 1024 + 64);

            unsafe {
                heap.dealloc(p64.as_ptr(), small);
                heap.dealloc(p56.as_ptr(), large56k);
            }
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
        }
    }

    #[test]
    fn slab_large_peak_drains_idle_cpu_credits_preserving_boot_ceiling() {
        let early = 64 * 1024usize;
        let baseline_chunk = Layout::from_size_align(64 * 1024, 4096).unwrap();
        let small = Layout::from_size_align(64, 64).unwrap();
        let chunk16k = Layout::from_size_align(SLAB_CPU_CREDIT_CHUNK, 4096).unwrap();
        let probe_layout = Layout::from_size_align(1024 * 1024, 4096).unwrap();
        let expected_probe_peak = 256 * 1024 + 1024 * 1024;

        // Scenario A (isolated fresh heap at 1x scale): exact 17-CPU 272 KiB
        // pre-probe idle credit balance + 1 MiB boot contiguity probe.
        {
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let mut baseline = Vec::new();
            {
                let _cpu0 = TestCpuGuard::new(0);
                for _ in 0..3 {
                    baseline.push(heap.alloc(baseline_chunk, early).unwrap());
                }
            }
            assert_eq!(heap.live_bytes(), 192 * 1024);

            // 17 CPUs each allocate & free one 64 B object, leaving an exact
            // 17 × 16 KiB = 272 KiB aggregate idle-credit balance immediately
            // before the 1 MiB contiguity probe (no premature watermark drain).
            for cpu in 0..17 {
                let _guard = TestCpuGuard::new(cpu);
                let p = heap.alloc(small, early).unwrap();
                unsafe { heap.dealloc(p.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(cpu), SLAB_CPU_CREDIT_CHUNK);
            }
            let total_idle_credits: usize =
                (0..MAX_SLAB_CPUS).map(|c| heap.cpu_credit_bytes(c)).sum();
            assert_eq!(
                total_idle_credits,
                17 * SLAB_CPU_CREDIT_CHUNK,
                "pre-probe fixture must hold exact 272 KiB aggregate idle credit"
            );
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                early + 192 * 1024 + 17 * SLAB_CPU_CREDIT_CHUNK
            );

            // 1 MiB probe drains all 272 KiB atomically at commit: 1,280 KiB
            // (NOT 1,552 KiB), strictly under BOOT_PEAK_USED_MAX_BYTES (1,536 KiB).
            // Stationary credits must exit after a single drain sweep.
            let (_, _, drains_before_probe, _, _) = heap.diagnostic_counters();
            let probe = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(probe_layout, early)
                    .expect("1 MiB contiguity probe")
            };
            assert_eq!(
                heap.diagnostic_counters().2 - drains_before_probe,
                1,
                "stationary boot-ceiling large commit must exit after 1 sweep"
            );
            assert_eq!(heap.test_peek_peak_reserved_bytes(), expected_probe_peak);
            assert!(
                heap.test_peek_peak_reserved_bytes()
                    <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            // Because CPU 1's idle credit was genuinely drained, allocating 64 B
            // on CPU 1 while the 1 MiB probe is live forces a global refill and
            // advances peak above true live usage.
            let p_while_probe_live = {
                let _cpu1 = TestCpuGuard::new(1);
                heap.alloc(small, early).unwrap()
            };
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                expected_probe_peak + SLAB_CPU_CREDIT_CHUNK
            );
            assert!(heap.test_peek_peak_reserved_bytes() >= early + heap.live_bytes());

            unsafe {
                heap.dealloc(p_while_probe_live.as_ptr(), small);
                heap.dealloc(probe.as_ptr(), probe_layout);
                for p in baseline {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario B (independent fresh heaps across 1x, 2x, and 3x RAM scales):
        // 41-CPU × 32 KiB accumulated historical idle-credit churn followed by
        // the 1 MiB boot contiguity probe must stay under the fixed
        // BOOT_PEAK_USED_MAX_BYTES ceiling at every heap scale.
        for scale in [1usize, 2, 3] {
            let scaled_normal_cap =
                scale * crate::memory::HEAP_SIZE_BYTES - crate::memory::EMERGENCY_HEAP_SIZE_BYTES;
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(scaled_normal_cap);

            let mut baseline = Vec::new();
            {
                let _cpu0 = TestCpuGuard::new(0);
                for _ in 0..3 {
                    baseline.push(heap.alloc(baseline_chunk, early).unwrap());
                }
            }
            assert_eq!(heap.live_bytes(), 192 * 1024);

            for cpu in 0..41 {
                let _guard = TestCpuGuard::new(cpu);
                let a = heap.alloc(chunk16k, early).unwrap();
                let b = heap.alloc(chunk16k, early).unwrap();
                unsafe {
                    heap.dealloc(a.as_ptr(), chunk16k);
                    heap.dealloc(b.as_ptr(), chunk16k);
                }
            }
            assert!(
                heap.test_peek_peak_reserved_bytes()
                    <= SLAB_PROACTIVE_DRAIN_WATERMARK + SLAB_CPU_CREDIT_MAX,
                "scale={}x: scale-independent proactive drain must bound pre-probe peak ({} <= {})",
                scale,
                heap.test_peek_peak_reserved_bytes(),
                SLAB_PROACTIVE_DRAIN_WATERMARK + SLAB_CPU_CREDIT_MAX
            );

            let probe = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(probe_layout, early)
                    .expect("1 MiB contiguity probe")
            };
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                expected_probe_peak,
                "scale={}x: post-probe peak must equal exact 1,280 KiB",
                scale
            );
            assert!(
                heap.test_peek_peak_reserved_bytes()
                    <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                "scale={}x: peak {} exceeds BOOT_PEAK_USED_MAX_BYTES {}",
                scale,
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            unsafe {
                heap.dealloc(probe.as_ptr(), probe_layout);
                for p in baseline {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario C (fresh 1x heap): 4-CPU sequential 32 KiB churn starting
        // from 1,440 KiB genuine live usage constructed exclusively from early
        // usage (96 KiB) + large 64 KiB allocations (so `last_proactive_drain_baseline`
        // starts at 0 and CPU 0's first 16 KiB alloc sets it to 1,456 KiB;
        // CPU 3's crossing at 1,552 KiB is only +96 KiB < 128 KiB hysteresis,
        // making `crossing_boot_ceiling` strictly decisive).
        {
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let high_base_live = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 96 * 1024;
            let early_high = 96 * 1024usize;
            let slab_live_target = high_base_live - early_high;
            assert_eq!(slab_live_target % (64 * 1024), 0);
            let mut base_ptrs = Vec::new();
            {
                let _cpu0 = TestCpuGuard::new(0);
                for _ in 0..(slab_live_target / (64 * 1024)) {
                    base_ptrs.push(heap.alloc(baseline_chunk, early_high).unwrap());
                }
            }
            assert_eq!(early_high + heap.live_bytes(), high_base_live);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), high_base_live);

            for cpu in 0..4 {
                let _guard = TestCpuGuard::new(cpu);
                let drains_before_cpu = heap.diagnostic_counters().2;
                let a = heap.alloc(chunk16k, early_high).unwrap();
                if cpu == 3 {
                    assert_eq!(
                        heap.diagnostic_counters().2 - drains_before_cpu,
                        1,
                        "stationary boot-ceiling crossing refill must exit after 1 sweep"
                    );
                }
                let b = heap.alloc(chunk16k, early_high).unwrap();
                unsafe {
                    heap.dealloc(a.as_ptr(), chunk16k);
                    heap.dealloc(b.as_ptr(), chunk16k);
                }
                if cpu < 3 {
                    assert_eq!(
                        heap.test_peek_peak_reserved_bytes(),
                        high_base_live + (cpu + 1) * SLAB_CPU_CREDIT_MAX
                    );
                }
            }
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                "boot-ceiling crossing must bypass drain hysteresis and stay at BOOT_PEAK_USED_MAX_BYTES"
            );

            unsafe {
                for p in base_ptrs {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario D (fresh 1x heap): at 1,528 KiB genuine live usage (8 KiB
        // below BOOT_PEAK_USED_MAX_BYTES) with zero idle credits, a 64 B
        // allocation must fall back from a 16 KiB batch refill (which would
        // jump to 1,544 KiB) to an exact 64 B reservation (1,528 KiB + 64 B).
        {
            let heap = SlabHeap::new(HostPageBackend::new());
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_d = 96 * 1024usize;
            let live_target = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 8 * 1024;
            let slab_target = live_target - early_d;
            let mut base_ptrs = Vec::new();
            let large24k = Layout::from_size_align(24 * 1024, 4096).unwrap();
            {
                let _cpu0 = TestCpuGuard::new(0);
                let mut rem = slab_target;
                while rem >= 64 * 1024 {
                    base_ptrs.push((heap.alloc(baseline_chunk, early_d).unwrap(), baseline_chunk));
                    rem -= 64 * 1024;
                }
                assert_eq!(rem, 24 * 1024);
                base_ptrs.push((heap.alloc(large24k, early_d).unwrap(), large24k));
            }
            assert_eq!(early_d + heap.live_bytes(), live_target);
            assert_eq!(heap.test_peek_peak_reserved_bytes(), live_target);

            let p_small = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(small, early_d).unwrap()
            };
            assert_eq!(heap.test_peek_peak_reserved_bytes(), live_target + 64);
            assert!(
                heap.test_peek_peak_reserved_bytes()
                    <= crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            unsafe {
                heap.dealloc(p_small.as_ptr(), small);
                for (p, l) in base_ptrs {
                    heap.dealloc(p.as_ptr(), l);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario E (fresh 1x heap): moving-credit interleaving during a first
        // boot-ceiling crossing drain in `try_admit_committed_locked`.
        // 1,504 KiB baseline + CPU 0 16 KiB live + CPU 3 16 KiB idle credit =
        // 1,536 KiB peak. CPU 2 requests 64 B -> mid-sweep CPU 0 frees 16 KiB
        // behind the cursor while CPU 3 consumes its 16 KiB credit ahead of it.
        // Sweep 1 reclaims 0; bounded Sweep 2 reclaims CPU 0's 16 KiB so peak
        // stays at exact 1,536 KiB (`BOOT_PEAK_USED_MAX_BYTES`).
        {
            let heap = std::sync::Arc::new(SlabHeap::new(HostPageBackend::new()));
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_e = 96 * 1024usize;
            let live_base = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 32 * 1024;
            let slab_base = live_base - early_e;
            assert_eq!(slab_base % (64 * 1024), 0);
            let mut base_ptrs = Vec::new();
            {
                let _cpu1 = TestCpuGuard::new(1);
                for _ in 0..(slab_base / (64 * 1024)) {
                    base_ptrs.push(heap.alloc(baseline_chunk, early_e).unwrap());
                }
            }
            let p_cpu0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, early_e).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_e).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            let fixture = install_moving_credit_drain_hook(
                std::sync::Arc::clone(&heap),
                p_cpu0,
                chunk16k,
                chunk16k,
                early_e,
            );
            let (_, remote_before, drains_before, _, _) = heap.diagnostic_counters();
            let p_cpu2 = {
                let _cpu2 = TestCpuGuard::new(2);
                heap.alloc(small, early_e).unwrap()
            };
            let moved = fixture.moved.load(Ordering::Acquire);
            let p_cpu3_new = fixture
                .cpu3_alloc
                .get()
                .expect("cpu3 hook must allocate during sweep");
            drop(fixture);
            assert!(moved);
            assert_eq!(
                heap.diagnostic_counters().2 - drains_before,
                SLAB_MAX_CAP_DRAIN_SWEEPS
            );
            assert_eq!(
                heap.diagnostic_counters().1 - remote_before,
                3 * (MAX_SLAB_CPUS - 1),
                "Sweep 1 non-freezing (63) + Sweep 2 freeze (63) + unfreeze (63) must record 189 remote swaps"
            );
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                "second bounded sweep on boot-ceiling crossing must prevent moving-credit overrun"
            );

            unsafe {
                heap.dealloc(p_cpu2.as_ptr(), small);
                heap.dealloc(p_cpu3_new.as_ptr(), chunk16k);
                for p in base_ptrs {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario F (fresh 1x heap): same moving-credit interleaving on
        // `commit_pending_large` when a large (> 16 KiB) allocation would
        // first cross `BOOT_PEAK_USED_MAX_BYTES`.
        {
            let heap = std::sync::Arc::new(SlabHeap::new(HostPageBackend::new()));
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_f = 96 * 1024usize;
            let large24k = Layout::from_size_align(24 * 1024, 4096).unwrap();
            let large32k = Layout::from_size_align(32 * 1024, 4096).unwrap();
            let live_base = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 48 * 1024;
            let slab_base = live_base - early_f;
            let mut base_ptrs = Vec::new();
            {
                let _cpu1 = TestCpuGuard::new(1);
                let mut rem = slab_base;
                while rem >= 64 * 1024 {
                    base_ptrs.push((heap.alloc(baseline_chunk, early_f).unwrap(), baseline_chunk));
                    rem -= 64 * 1024;
                }
                assert_eq!(rem, 48 * 1024);
                base_ptrs.push((heap.alloc(large24k, early_f).unwrap(), large24k));
                base_ptrs.push((heap.alloc(large24k, early_f).unwrap(), large24k));
            }
            let p_cpu0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, early_f).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_f).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 16 * 1024
            );

            let fixture = install_moving_credit_drain_hook(
                std::sync::Arc::clone(&heap),
                p_cpu0,
                chunk16k,
                chunk16k,
                early_f,
            );
            let (_, _, drains_before, _, _) = heap.diagnostic_counters();
            let p_large = {
                let _cpu2 = TestCpuGuard::new(2);
                heap.alloc(large32k, early_f).unwrap()
            };
            let moved = fixture.moved.load(Ordering::Acquire);
            let p_cpu3_new = fixture
                .cpu3_alloc
                .get()
                .expect("cpu3 hook must allocate during sweep");
            drop(fixture);
            assert!(moved);
            assert_eq!(
                heap.diagnostic_counters().2 - drains_before,
                SLAB_MAX_CAP_DRAIN_SWEEPS
            );
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                "commit_pending_large second bounded sweep must prevent moving-credit boot-ceiling overrun"
            );

            unsafe {
                heap.dealloc(p_large.as_ptr(), large32k);
                heap.dealloc(p_cpu3_new.as_ptr(), chunk16k);
                for (p, l) in base_ptrs {
                    heap.dealloc(p.as_ptr(), l);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario G (near-capacity recovery crossing boot ceiling):
        // cap = 1,984 KiB, committed+early = 1,536 KiB, pending_large = 440 KiB.
        // CPU 2 requests 16 KiB (initially 8 KiB over cap -> enters near-capacity
        // loop). Mid-sweep 1, CPU 0 frees 16 KiB behind cursor while CPU 3
        // consumes 8 KiB of its 16 KiB idle credit ahead of cursor. Sweep 1
        // recovers 8 KiB (enough for cap, projected peak 1,544 KiB > 1,536 KiB),
        // then consumes the second bounded sweep to reclaim CPU 0's 16 KiB and
        // preserve the exact 1,536 KiB peak.
        {
            let cap_g = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES + 448 * 1024;
            let heap = new_hook_heap(cap_g);
            let early_g = 96 * 1024usize;
            let chunk8k = Layout::from_size_align(8 * 1024, 4096).unwrap();
            let large440k = Layout::from_size_align(440 * 1024, 4096).unwrap();
            let live_base = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 32 * 1024;
            let slab_base = live_base - early_g;
            assert_eq!(slab_base % (64 * 1024), 0);
            let mut base_ptrs = Vec::new();
            {
                let _cpu1 = TestCpuGuard::new(1);
                for _ in 0..(slab_base / (64 * 1024)) {
                    base_ptrs.push(heap.alloc(baseline_chunk, early_g).unwrap());
                }
            }
            let p_cpu0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, early_g).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_g).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            struct SendNonNull(NonNull<u8>);
            impl SendNonNull {
                fn into_inner(self) -> NonNull<u8> {
                    self.0
                }
            }
            // SAFETY: `p_cpu0` is an owned heap allocation on `heap` transferred
            // exclusively into this one-shot synchronous backend hook.
            unsafe impl Send for SendNonNull {}

            let scenario_g_ran = std::sync::Arc::new(AtomicBool::new(false));
            let scenario_g_flag = std::sync::Arc::clone(&scenario_g_ran);
            let heap_for_hook = std::sync::Arc::clone(&heap);
            let mut p_cpu0_slot = Some(SendNonNull(p_cpu0));
            *heap.backend.hook.lock() = Some(Box::new(move |_h, pages| {
                assert_eq!(pages, 128);
                assert_eq!(
                    heap_for_hook.test_pending_large_bytes(),
                    440 * 1024,
                    "Scenario G requires exact 440 KiB pending reservation before CPU 2 alloc"
                );
                let fixture = install_moving_credit_drain_hook(
                    std::sync::Arc::clone(&heap_for_hook),
                    p_cpu0_slot
                        .take()
                        .expect("Scenario G backend hook fires once")
                        .into_inner(),
                    chunk16k,
                    chunk8k,
                    early_g,
                );
                let (_, _, drains_before, _, _) = heap_for_hook.diagnostic_counters();
                let p_cpu2 = {
                    let _cpu2 = TestCpuGuard::new(2);
                    heap_for_hook
                        .alloc(chunk16k, early_g)
                        .expect("near-capacity recovery must admit CPU 2 16 KiB alloc")
                };
                let moved = fixture.moved.load(Ordering::Acquire);
                let p_cpu3_new = fixture
                    .cpu3_alloc
                    .get()
                    .expect("cpu3 hook must consume 8 KiB during sweep");
                drop(fixture);
                assert!(moved);
                assert_eq!(
                    heap_for_hook.test_pending_large_bytes(),
                    440 * 1024,
                    "CPU 2 alloc must preserve outer 440 KiB pending reservation"
                );
                assert_eq!(
                    heap_for_hook.diagnostic_counters().2 - drains_before,
                    SLAB_MAX_CAP_DRAIN_SWEEPS,
                    "near-capacity boot-ceiling recovery must consume second bounded sweep"
                );
                assert_eq!(
                    heap_for_hook.test_peek_peak_reserved_bytes(),
                    crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                    "near-capacity recovery second sweep must preserve 1,536 KiB boot ceiling"
                );
                unsafe {
                    heap_for_hook.dealloc(p_cpu2.as_ptr(), chunk16k);
                    heap_for_hook.dealloc(p_cpu3_new.as_ptr(), chunk8k);
                }
                scenario_g_flag.store(true, Ordering::Release);
                false
            }));

            {
                let _cpu1 = TestCpuGuard::new(1);
                assert!(
                    heap.alloc(large440k, early_g).is_none(),
                    "hook returns false to roll back 440 KiB pending reservation cleanly"
                );
            }
            assert!(scenario_g_ran.load(Ordering::Acquire));
            assert_eq!(
                heap.test_pending_large_bytes(),
                0,
                "failed outer 440 KiB allocation must roll back pending reservation to 0"
            );
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES
            );

            unsafe {
                for p in base_ptrs {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(
                heap.backend.inner.allocated_pages.load(Ordering::Acquire),
                0
            );
        }

        // Scenario H (multi-threaded deterministic frozen-free verification):
        // Reproduces moving credits across Sweep 1 and a concurrent free attempt
        // against a frozen CPU bank during Sweep 2 on `commit_pending_large`:
        // - Start: 1,504 KiB live (96 KiB early + 1,376 KiB baseline + CPU 0
        //   16 KiB + CPU 1 16 KiB) + 16 KiB idle on CPU 3 = 1,520 KiB peak.
        // - Sweep 1 (non-freezing): at cpu=2, CPU 1 frees 16 KiB behind cursor
        //   while CPU 3 consumes 16 KiB ahead -> Sweep 1 reclaims 0.
        // - Sweep 2 (quiescent frozen drain): at cpu=1 (CPU 0 already frozen),
        //   a spawned worker on CPU 0 attempts `dealloc(16 KiB)` and notifies
        //   deterministically from `PublishPoint::ReleaseSawFrozenBank { cpu: 0 }`
        //   immediately before blocking on `accounting`. We also verify sentinel
        //   masking on `cpu_credit_bytes(0)` and `live_bytes()` at the frozen
        //   boundary, then Sweep 2 reclaims CPU 1's 16 KiB, preserves exact
        //   `1,536 KiB == BOOT_PEAK_USED_MAX_BYTES`, unfreezes all banks, and
        //   the worker finishes via direct global subtraction (`credit[0] == 0`,
        //   `committed == 1,424 KiB`, NOT `credit[0] == 16 KiB` / `1,440 KiB`).
        {
            use std::sync::{mpsc, Arc};
            use std::time::Duration;

            struct SendNonNull(NonNull<u8>);
            impl SendNonNull {
                fn into_inner(self) -> NonNull<u8> {
                    self.0
                }
            }
            // SAFETY: owned allocation on `heap` transferred exclusively to the
            // spawned worker thread (which captures `Arc<SlabHeap<_>>` and is
            // explicitly joined before test teardown; if the channel drops on
            // panic, the worker exits cleanly).
            unsafe impl Send for SendNonNull {}

            let heap = Arc::new(SlabHeap::new(HostPageBackend::new()));
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_h = 96 * 1024usize;
            let large32k = Layout::from_size_align(32 * 1024, 4096).unwrap();
            let slab_base = (crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 64 * 1024) - early_h;
            let mut base_ptrs = Vec::new();
            {
                let _cpu2 = TestCpuGuard::new(2);
                let mut rem = slab_base;
                while rem >= 64 * 1024 {
                    base_ptrs.push((heap.alloc(baseline_chunk, early_h).unwrap(), baseline_chunk));
                    rem -= 64 * 1024;
                }
                assert_eq!(rem, 32 * 1024);
                base_ptrs.push((heap.alloc(large32k, early_h).unwrap(), large32k));
            }
            let p_cpu0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, early_h).unwrap()
            };
            let p_cpu1 = {
                let _cpu1 = TestCpuGuard::new(1);
                heap.alloc(chunk16k, early_h).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_h).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 16 * 1024
            );

            let (go_tx, go_rx) = mpsc::channel::<()>();
            let (frozen_free_tx, frozen_free_rx) = mpsc::channel::<()>();
            let cpu0_done = Arc::new(AtomicBool::new(false));
            let cpu0_done_worker = Arc::clone(&cpu0_done);
            let heap_worker = Arc::clone(&heap);
            let p_cpu0_send = SendNonNull(p_cpu0);

            let worker = std::thread::spawn(move || {
                let _cpu0 = TestCpuGuard::new(0);
                let mut saw_tx = Some(frozen_free_tx);
                let _worker_hook = PublishHookGuard::install(move |point| {
                    if let PublishPoint::ReleaseSawFrozenBank { cpu: 0 } = point {
                        if let Some(tx) = saw_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                });
                if go_rx.recv().is_err() {
                    return;
                }
                unsafe { heap_worker.dealloc(p_cpu0_send.into_inner().as_ptr(), chunk16k) };
                cpu0_done_worker.store(true, Ordering::Release);
            });

            let sweep_idx = Arc::new(AtomicUsize::new(0));
            let sweep_idx_hook = Arc::clone(&sweep_idx);
            let saw_frozen_block = Arc::new(AtomicBool::new(false));
            let saw_frozen_hook = Arc::clone(&saw_frozen_block);
            let cpu0_done_hook = Arc::clone(&cpu0_done);
            let heap_hook = Arc::clone(&heap);
            let cpu3_alloc = std::rc::Rc::new(std::cell::Cell::new(None));
            let cpu3_hook = std::rc::Rc::clone(&cpu3_alloc);
            let mut p_cpu1_slot = Some(p_cpu1);
            let mut go_tx_slot = Some(go_tx);

            let _pub_guard = PublishHookGuard::install(move |point| {
                if let PublishPoint::BeforeDrainBankSwap { cpu } = point {
                    if cpu == 0 {
                        sweep_idx_hook.fetch_add(1, Ordering::AcqRel);
                        return;
                    }
                    let sweep = sweep_idx_hook.load(Ordering::Acquire);
                    if sweep == 1 && cpu == 2 {
                        assert!(!heap_hook.test_is_credit_frozen(0));
                        assert!(!heap_hook.test_is_credit_frozen(1));
                        assert_eq!(heap_hook.cpu_credit_bytes(1), 0);
                        assert_eq!(heap_hook.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
                        let ptr1 = p_cpu1_slot.take().expect("sweep 1 fires once");
                        {
                            let _cpu1 = TestCpuGuard::new(1);
                            unsafe { heap_hook.dealloc(ptr1.as_ptr(), chunk16k) };
                        }
                        {
                            let _cpu3 = TestCpuGuard::new(3);
                            let p = heap_hook
                                .alloc(chunk16k, early_h)
                                .expect("cpu3 consumes local credit during sweep 1");
                            cpu3_hook.set(Some(p));
                        }
                    } else if sweep == 2 && cpu == 1 {
                        assert!(heap_hook.test_is_credit_frozen(0));
                        assert!(!heap_hook.test_is_credit_frozen(1));
                        assert_eq!(heap_hook.cpu_credit_bytes(0), 0);
                        assert_eq!(heap_hook.cpu_credit_bytes(1), SLAB_CPU_CREDIT_CHUNK);
                        assert_eq!(
                            heap_hook.live_bytes(),
                            slab_base + 2 * SLAB_CPU_CREDIT_CHUNK,
                            "live_bytes() must mask SLAB_CREDIT_FROZEN_BIT on frozen CPU 0"
                        );
                        if let Some(tx) = go_tx_slot.take() {
                            tx.send(()).expect("signal cpu0 worker");
                            frozen_free_rx.recv_timeout(Duration::from_secs(5)).expect(
                                "cpu0 worker must deterministically hit ReleaseSawFrozenBank",
                            );
                            assert!(
                                !cpu0_done_hook.load(Ordering::Acquire),
                                "CPU 0 free must block on accounting after ReleaseSawFrozenBank"
                            );
                            assert!(heap_hook.test_is_credit_frozen(0));
                            assert_eq!(heap_hook.cpu_credit_bytes(0), 0);
                            saw_frozen_hook.store(true, Ordering::Release);
                        }
                    }
                }
            });

            let (_, _, drains_before, _, _) = heap.diagnostic_counters();
            let p_large = {
                let _cpu2 = TestCpuGuard::new(2);
                heap.alloc(large32k, early_h).unwrap()
            };
            drop(_pub_guard);
            worker.join().expect("cpu0 worker thread joins cleanly");

            assert!(cpu0_done.load(Ordering::Acquire));
            assert!(saw_frozen_block.load(Ordering::Acquire));
            assert_eq!(
                heap.diagnostic_counters().2 - drains_before,
                SLAB_MAX_CAP_DRAIN_SWEEPS
            );
            assert_eq!(
                heap.test_peek_peak_reserved_bytes(),
                crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES,
                "quiescent frozen Sweep 2 must block second transfer and preserve exact 1,536 KiB peak"
            );
            assert_eq!(
                heap.cpu_credit_bytes(0),
                0,
                "frozen-bank free must subtract directly from committed bytes, leaving CPU 0 credit at 0"
            );
            let expected_post_join = slab_base + 3 * SLAB_CPU_CREDIT_CHUNK;
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                expected_post_join,
                "post-join committed bytes must reflect direct 16 KiB global subtraction"
            );
            assert_eq!(heap.live_bytes(), expected_post_join);
            for cpu in 0..MAX_SLAB_CPUS {
                assert!(
                    !heap.test_is_credit_frozen(cpu),
                    "bank {} must be unfrozen after frozen drain",
                    cpu
                );
            }
            let p_cpu3_new = cpu3_alloc
                .get()
                .expect("cpu3 must have consumed credit in sweep 1");

            unsafe {
                heap.dealloc(p_large.as_ptr(), large32k);
                heap.dealloc(p_cpu3_new.as_ptr(), chunk16k);
                for (p, l) in base_ptrs {
                    heap.dealloc(p.as_ptr(), l);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario I (multi-threaded deterministic frozen-alloc verification):
        // Verifies that `try_reserve_small_or_chunk` rejects an already-frozen
        // CPU bank (`SLAB_CREDIT_FROZEN_BIT` has raw value `1 << 63 >= bytes`),
        // fires `PublishPoint::AllocSawFrozenBank { cpu: 1 }`, leaves the frozen
        // bank untouched, and completes through global accounting after unfreeze.
        {
            use std::sync::{mpsc, Arc};
            use std::time::Duration;

            let heap = Arc::new(SlabHeap::new(HostPageBackend::new()));
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_i = 96 * 1024usize;
            let large32k = Layout::from_size_align(32 * 1024, 4096).unwrap();
            let slab_base = (crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 48 * 1024) - early_i;
            let mut base_ptrs = Vec::new();
            {
                let _cpu2 = TestCpuGuard::new(2);
                let mut rem = slab_base;
                while rem >= 64 * 1024 {
                    base_ptrs.push((heap.alloc(baseline_chunk, early_i).unwrap(), baseline_chunk));
                    rem -= 64 * 1024;
                }
                assert_eq!(rem, 48 * 1024);
                let large24k = Layout::from_size_align(24 * 1024, 4096).unwrap();
                base_ptrs.push((heap.alloc(large24k, early_i).unwrap(), large24k));
                base_ptrs.push((heap.alloc(large24k, early_i).unwrap(), large24k));
            }
            let p_cpu1 = {
                let _cpu1 = TestCpuGuard::new(1);
                heap.alloc(chunk16k, early_i).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_i).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }

            let (go_tx, go_rx) = mpsc::channel::<()>();
            let (frozen_alloc_tx, frozen_alloc_rx) = mpsc::channel::<()>();
            let cpu1_alloc_done = Arc::new(AtomicBool::new(false));
            let cpu1_done_worker = Arc::clone(&cpu1_alloc_done);
            let heap_worker = Arc::clone(&heap);

            let worker = std::thread::spawn(move || {
                let _cpu1 = TestCpuGuard::new(1);
                let mut saw_tx = Some(frozen_alloc_tx);
                let _worker_hook = PublishHookGuard::install(move |point| {
                    if let PublishPoint::AllocSawFrozenBank { cpu: 1 } = point {
                        if let Some(tx) = saw_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                });
                if go_rx.recv().is_err() {
                    return;
                }
                let p = heap_worker
                    .alloc(small, early_i)
                    .expect("worker alloc on frozen CPU 1 must succeed after unfreeze");
                cpu1_done_worker.store(true, Ordering::Release);
                unsafe { heap_worker.dealloc(p.as_ptr(), small) };
            });

            let sweep_idx = Arc::new(AtomicUsize::new(0));
            let sweep_idx_hook = Arc::clone(&sweep_idx);
            let saw_frozen_alloc = Arc::new(AtomicBool::new(false));
            let saw_frozen_hook = Arc::clone(&saw_frozen_alloc);
            let cpu1_done_hook = Arc::clone(&cpu1_alloc_done);
            let heap_hook = Arc::clone(&heap);
            let cpu3_alloc = std::rc::Rc::new(std::cell::Cell::new(None));
            let cpu3_hook = std::rc::Rc::clone(&cpu3_alloc);
            let mut p_cpu1_slot = Some(p_cpu1);
            let mut go_tx_slot = Some(go_tx);

            let _pub_guard = PublishHookGuard::install(move |point| {
                if let PublishPoint::BeforeDrainBankSwap { cpu } = point {
                    if cpu == 0 {
                        sweep_idx_hook.fetch_add(1, Ordering::AcqRel);
                        return;
                    }
                    let sweep = sweep_idx_hook.load(Ordering::Acquire);
                    if sweep == 1 && cpu == 2 {
                        let ptr1 = p_cpu1_slot.take().expect("sweep 1 fires once");
                        {
                            let _cpu1 = TestCpuGuard::new(1);
                            unsafe { heap_hook.dealloc(ptr1.as_ptr(), chunk16k) };
                        }
                        {
                            let _cpu3 = TestCpuGuard::new(3);
                            let p = heap_hook
                                .alloc(chunk16k, early_i)
                                .expect("cpu3 consumes local credit during sweep 1");
                            cpu3_hook.set(Some(p));
                        }
                    } else if sweep == 2 && cpu == 2 {
                        // CPU 1 was just frozen and its 16 KiB reclaimed.
                        assert!(heap_hook.test_is_credit_frozen(1));
                        assert_eq!(heap_hook.cpu_credit_bytes(1), 0);
                        if let Some(tx) = go_tx_slot.take() {
                            tx.send(()).expect("signal cpu1 alloc worker");
                            frozen_alloc_rx.recv_timeout(Duration::from_secs(5)).expect(
                                "cpu1 worker must deterministically hit AllocSawFrozenBank",
                            );
                            assert!(
                                !cpu1_done_hook.load(Ordering::Acquire),
                                "CPU 1 alloc must block on accounting after AllocSawFrozenBank"
                            );
                            assert!(heap_hook.test_is_credit_frozen(1));
                            assert_eq!(heap_hook.cpu_credit_bytes(1), 0);
                            saw_frozen_hook.store(true, Ordering::Release);
                        }
                    }
                }
            });

            let p_large = {
                let _cpu2 = TestCpuGuard::new(2);
                heap.alloc(large32k, early_i).unwrap()
            };
            drop(_pub_guard);
            worker.join().expect("cpu1 alloc worker joins cleanly");

            assert!(cpu1_alloc_done.load(Ordering::Acquire));
            assert!(saw_frozen_alloc.load(Ordering::Acquire));
            // Worker 1 ran after unfreeze: allocated via global 16 KiB refill
            // and freed 64 B back into CPU 1's bank -> exact 16 KiB credit.
            assert_eq!(heap.cpu_credit_bytes(1), SLAB_CPU_CREDIT_CHUNK);
            for cpu in 0..MAX_SLAB_CPUS {
                assert!(!heap.test_is_credit_frozen(cpu));
            }
            let p_cpu3_new = cpu3_alloc
                .get()
                .expect("cpu3 must have consumed credit in sweep 1");

            unsafe {
                heap.dealloc(p_large.as_ptr(), large32k);
                heap.dealloc(p_cpu3_new.as_ptr(), chunk16k);
                for (p, l) in base_ptrs {
                    heap.dealloc(p.as_ptr(), l);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }

        // Scenario J (panic unwind mid-frozen-sweep):
        // Inject a panic at `BeforeDrainBankSwap { cpu: 2 }` during Sweep 2
        // after CPU 0 (holding 16 KiB idle credit from Sweep 1's transfer) and
        // CPU 1 have been frozen. `UnfreezeCreditsGuard::drop` must debit CPU 0's
        // 16 KiB from committed accounting AND unfreeze CPUs 0..2 so zero frozen
        // banks or inflated committed bytes remain after catching the panic.
        {
            let heap = std::sync::Arc::new(SlabHeap::new(HostPageBackend::new()));
            heap.activate(crate::memory::NORMAL_HEAP_SIZE_BYTES);
            let early_j = 96 * 1024usize;
            let live_base = crate::heap_admission::BOOT_PEAK_USED_MAX_BYTES - 32 * 1024;
            let slab_base = live_base - early_j;
            let mut base_ptrs = Vec::new();
            {
                let _cpu1 = TestCpuGuard::new(1);
                for _ in 0..(slab_base / (64 * 1024)) {
                    base_ptrs.push(heap.alloc(baseline_chunk, early_j).unwrap());
                }
            }
            let p_cpu0 = {
                let _cpu0 = TestCpuGuard::new(0);
                heap.alloc(chunk16k, early_j).unwrap()
            };
            {
                let _cpu3 = TestCpuGuard::new(3);
                let p3 = heap.alloc(small, early_j).unwrap();
                unsafe { heap.dealloc(p3.as_ptr(), small) };
                assert_eq!(heap.cpu_credit_bytes(3), SLAB_CPU_CREDIT_CHUNK);
            }

            struct IntentionalFrozenSweepPanic;

            let sweep_idx = std::sync::Arc::new(AtomicUsize::new(0));
            let sweep_idx_hook = std::sync::Arc::clone(&sweep_idx);
            let reached_intentional_panic = std::sync::Arc::new(AtomicBool::new(false));
            let reached_hook = std::sync::Arc::clone(&reached_intentional_panic);
            let heap_hook = std::sync::Arc::clone(&heap);
            let mut p_cpu0_slot = Some(p_cpu0);
            let cpu3_alloc = std::rc::Rc::new(std::cell::Cell::new(None));
            let cpu3_hook = std::rc::Rc::clone(&cpu3_alloc);

            let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _pub_guard = PublishHookGuard::install(move |point| {
                    if let PublishPoint::BeforeDrainBankSwap { cpu } = point {
                        if cpu == 0 {
                            sweep_idx_hook.fetch_add(1, Ordering::AcqRel);
                            return;
                        }
                        let sweep = sweep_idx_hook.load(Ordering::Acquire);
                        if sweep == 1 && cpu == 1 {
                            let ptr0 = p_cpu0_slot.take().expect("sweep 1 fires once");
                            {
                                let _cpu0 = TestCpuGuard::new(0);
                                unsafe { heap_hook.dealloc(ptr0.as_ptr(), chunk16k) };
                            }
                            {
                                let _cpu3 = TestCpuGuard::new(3);
                                let p = heap_hook
                                    .alloc(chunk16k, early_j)
                                    .expect("cpu3 consumes credit in sweep 1");
                                cpu3_hook.set(Some(p));
                            }
                        } else if sweep == 2 && cpu == 2 {
                            // CPUs 0 and 1 are frozen; CPU 0 had 16 KiB reclaimed.
                            assert!(heap_hook.test_is_credit_frozen(0));
                            assert!(heap_hook.test_is_credit_frozen(1));
                            assert!(!heap_hook.test_is_credit_frozen(2));
                            reached_hook.store(true, Ordering::Release);
                            std::panic::panic_any(IntentionalFrozenSweepPanic);
                        }
                    }
                });
                let _cpu2 = TestCpuGuard::new(2);
                let _ = heap.alloc(small, early_j);
            }));
            match unwind_res {
                Ok(()) => panic!("mid-frozen-sweep panic must propagate to catch_unwind"),
                Err(payload) => {
                    if payload
                        .downcast_ref::<IntentionalFrozenSweepPanic>()
                        .is_none()
                    {
                        std::panic::resume_unwind(payload);
                    }
                }
            }
            assert!(
                reached_intentional_panic.load(Ordering::Acquire),
                "Scenario J must reach intentional panic after all freeze-state assertions"
            );

            for cpu in 0..MAX_SLAB_CPUS {
                assert!(
                    !heap.test_is_credit_frozen(cpu),
                    "UnfreezeCreditsGuard must unfreeze bank {} on panic unwind",
                    cpu
                );
            }
            assert_eq!(heap.cpu_credit_bytes(0), 0);
            // Committed bytes must have debited CPU 0's 16 KiB during unwind
            // (exact live = slab_base + 16 KiB on cpu3 = 1,424 KiB).
            assert_eq!(
                heap.committed_reserved_atomic.load(Ordering::Acquire),
                slab_base + SLAB_CPU_CREDIT_CHUNK,
                "UnfreezeCreditsGuard must debit partial reclaimed credits on panic unwind"
            );
            assert_eq!(heap.live_bytes(), slab_base + SLAB_CPU_CREDIT_CHUNK);

            let p_cpu3_new = cpu3_alloc.get().expect("cpu3 allocated in sweep 1");
            unsafe {
                heap.dealloc(p_cpu3_new.as_ptr(), chunk16k);
                for p in base_ptrs {
                    heap.dealloc(p.as_ptr(), baseline_chunk);
                }
            }
            assert_eq!(heap.live_bytes(), 0);
            heap.reclaim_empty_slabs();
            assert_eq!(heap.backing_pages(), 0);
            assert_eq!(heap.backend.allocated_pages.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn slab_per_cpu_credit_preserves_exact_live_bytes_and_cap() {
        let heap = SlabHeap::new(HostPageBackend::new());
        // Tight cap: 1280 bytes across two CPUs (below SLAB_CPU_CREDIT_CHUNK).
        heap.activate(1280);
        let layout = Layout::from_size_align(64, 64).unwrap();

        let mut cpu0_ptrs = Vec::new();
        {
            let _cpu0 = TestCpuGuard::new(0);
            for _ in 0..10 {
                cpu0_ptrs.push(heap.alloc(layout, 0).expect("cpu0 alloc"));
            }
        }
        assert_eq!(heap.live_bytes(), 640);

        let mut cpu1_ptrs = Vec::new();
        {
            let _cpu1 = TestCpuGuard::new(1);
            for _ in 0..10 {
                cpu1_ptrs.push(heap.alloc(layout, 0).expect("cpu1 alloc up to cap"));
            }
            assert_eq!(heap.live_bytes(), 1280);
            // Must enforce exact cap across CPUs even with per-CPU credits.
            assert!(heap.alloc(layout, 0).is_none());

            for p in cpu1_ptrs {
                unsafe { heap.dealloc(p.as_ptr(), layout) };
            }
        }
        {
            let _cpu0 = TestCpuGuard::new(0);
            for p in cpu0_ptrs {
                unsafe { heap.dealloc(p.as_ptr(), layout) };
            }
        }
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(
            heap.stats().class_live_objects[slab_class_index(layout).unwrap()],
            0
        );
    }
}
