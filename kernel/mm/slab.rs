//! Buddy-backed slab + large-page kernel heap allocator.
//!
//! Replaces the fixed 2 MiB early `linked_list_allocator` after the multi-zone
//! buddy allocator is published. Small allocations (`<= 4032 B`) are served
//! from 15 per-size-class 4 KiB slabs backed by buddy pages mapped via the
//! `PML4[273]` linear direct map; larger allocations route directly to
//! power-of-two buddy blocks (up to 4 MiB, order 10).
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
//! 3. `PageBackend` / `BuddyAllocator` (ALWAYS called outside both locks)
//!
//! # Memory Safety Invariants
//!
//! - Every slab page carries a 64-byte [`SlabPageHeader`] at page offset 0 with
//!   a 256-bit allocation bitmap (`[u64; 4]`) and magic/class tag.
//! - `dealloc` validates the magic, class index, slot alignment, slot bounds,
//!   and bitmap occupancy bit (fail-closed double-free and cross-class guard).
//! - Live allocations are bounded by a runtime RAM-scaled capacity ceiling
//!   (`capacity_bytes`), enforced lock-free before allocating backing pages.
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

/// Maximum contiguous buddy block order supported by the large-page path
/// (`2^10 * 4 KiB = 4 MiB`, matching `buddy_allocator::ORDER_COUNT - 1`).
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

/// Compute `(requested_pages, buddy_pages)` for a large allocation (`> 2016 B`
/// or alignment exceeding slab classes), returning `None` if it exceeds buddy
/// `MAX_ORDER`.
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
    let buddy_pages = raw_pages.next_power_of_two();
    if buddy_pages > MAX_LARGE_BUDDY_PAGES {
        return None;
    }
    Some((raw_pages, buddy_pages))
}

/// Backing page allocator abstraction (buddy in production, `std::alloc` in host tests).
pub trait PageBackend: Sync {
    /// Allocate `pages` (power of two) contiguous pages aligned to `pages * 4096`.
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

impl PageBackend for BuddyPageBackend {
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
        debug_assert!(pages > 0 && pages.is_power_of_two());
        let frame = crate::buddy_allocator::alloc_physical_pages(pages)?;
        let len = (pages * SLAB_PAGE_SIZE) as u64;
        let virt = crate::page_table::try_phys_to_virt(frame.start_address(), len)?;
        NonNull::new(virt.as_mut_ptr())
    }

    fn alloc_pages_no_oom(&self, pages: usize) -> Option<NonNull<u8>> {
        debug_assert!(pages > 0 && pages.is_power_of_two());
        let frame = crate::buddy_allocator::alloc_physical_pages_no_oom(pages)?;
        let len = (pages * SLAB_PAGE_SIZE) as u64;
        let virt = crate::page_table::try_phys_to_virt(frame.start_address(), len)?;
        NonNull::new(virt.as_mut_ptr())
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
std::thread_local! {
    static TEST_SLAB_CPU_ID: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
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
/// cache line without bouncing global `SlabHeap::live_bytes` on SMP.
const SLAB_CPU_CREDIT_CHUNK: usize = 16 * 1024;
const SLAB_CPU_CREDIT_MAX: usize = 32 * 1024;

/// Diagnostics can read a credit without invalidating the local hit counters.
#[repr(align(64))]
struct SlabCredit(AtomicUsize);

enum LiveReservation {
    Local,
    Global(usize),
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
    active: AtomicBool,
    capacity_bytes: AtomicUsize,
    /// Total bytes reserved against `capacity_bytes` (live allocations + unspent
    /// per-CPU `credit_bytes`). `live_bytes()` subtracts unspent credits so
    /// external reporting remains exact while fast-path alloc/dealloc stays local.
    live_bytes: AtomicUsize,
    /// High-water mark including early boot allocations and outstanding
    /// CPU credits. Only global reservations can increase it.
    peak_reserved_bytes: AtomicUsize,
    #[cfg(all(test, feature = "host_harness"))]
    diagnostic_credit_reads: AtomicUsize,
    large_live_bytes: AtomicUsize,
    backing_pages: AtomicUsize,
    reclaimed_pages: AtomicUsize,
    /// Exact bitmask of CPUs holding an active slab for each class (bit `c`
    /// updated strictly while holding `per_cpu[c].classes[class]`).
    per_cpu_active_mask: [AtomicU64; SLAB_CLASS_COUNT],
    bins: [AlignedSlabBin; SLAB_CLASS_COUNT],
    per_cpu: [PerCpuSlabBank; MAX_SLAB_CPUS],
}

impl<B: PageBackend> SlabHeap<B> {
    pub const fn new(backend: B) -> Self {
        Self {
            backend,
            active: AtomicBool::new(false),
            capacity_bytes: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            peak_reserved_bytes: AtomicUsize::new(0),
            #[cfg(all(test, feature = "host_harness"))]
            diagnostic_credit_reads: AtomicUsize::new(0),
            large_live_bytes: AtomicUsize::new(0),
            backing_pages: AtomicUsize::new(0),
            reclaimed_pages: AtomicUsize::new(0),
            per_cpu_active_mask: [const { AtomicU64::new(0) }; SLAB_CLASS_COUNT],
            bins: [const { AlignedSlabBin::new() }; SLAB_CLASS_COUNT],
            per_cpu: [const { PerCpuSlabBank::new() }; MAX_SLAB_CPUS],
        }
    }

    /// Activate the slab heap with `capacity_bytes` total normal-arena ceiling.
    pub fn activate(&self, capacity_bytes: usize) {
        assert!(capacity_bytes > 0, "N3.1b slab capacity must be non-zero");
        self.capacity_bytes.store(capacity_bytes, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn live_bytes(&self) -> usize {
        let reserved = self.live_bytes.load(Ordering::Acquire);
        let mut credits = 0usize;
        for bank in &self.per_cpu {
            #[cfg(all(test, feature = "host_harness"))]
            self.diagnostic_credit_reads.fetch_add(1, Ordering::Relaxed);
            credits = credits.saturating_add(bank.credit_bytes.0.load(Ordering::Acquire));
        }
        reserved.saturating_sub(credits)
    }

    #[inline]
    pub fn backing_pages(&self) -> usize {
        self.backing_pages.load(Ordering::Acquire)
    }

    /// Reclaim all unspent per-CPU byte credits back into global `live_bytes`
    /// when approaching `capacity_bytes`.
    fn drain_all_cpu_credits(&self) {
        let mut reclaimed = 0usize;
        for bank in &self.per_cpu {
            let c = bank.credit_bytes.0.swap(0, Ordering::AcqRel);
            reclaimed = reclaimed.saturating_add(c);
        }
        if reclaimed > 0 {
            let prev = self.live_bytes.fetch_sub(reclaimed, Ordering::AcqRel);
            assert!(
                prev >= reclaimed,
                "N3.1b slab live_bytes credit drain underflow: prev={} sub={}",
                prev,
                reclaimed
            );
        }
    }

    fn try_reserve_global(&self, bytes: usize, early_used_bytes: usize) -> Option<LiveReservation> {
        let cap = self.capacity_bytes.load(Ordering::Acquire);
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            let total = next.checked_add(early_used_bytes)?;
            if total > cap {
                return None;
            }
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(LiveReservation::Global(total)),
                Err(observed) => cur = observed,
            }
        }
    }

    #[inline]
    fn record_peak(&self, reservation: LiveReservation) {
        if let LiveReservation::Global(total) = reservation {
            if total > self.peak_reserved_bytes.load(Ordering::Relaxed) {
                self.peak_reserved_bytes.fetch_max(total, Ordering::Relaxed);
            }
        }
    }

    /// Reserve `bytes` against the runtime normal-heap cap (accounting for
    /// `early_used_bytes` still live in the boot `linked_list_allocator`),
    /// drawing from this CPU's local pre-reserved credit on the fast path.
    fn try_reserve_live(&self, bytes: usize, early_used_bytes: usize) -> Option<LiveReservation> {
        let cpu = current_slab_cpu();
        let credit = &self.per_cpu[cpu].credit_bytes.0;

        if bytes <= SLAB_CPU_CREDIT_MAX {
            let mut cur = credit.load(Ordering::Acquire);
            while cur >= bytes {
                match credit.compare_exchange_weak(
                    cur,
                    cur - bytes,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Some(LiveReservation::Local),
                    Err(observed) => cur = observed,
                }
            }
            // Refill a batch credit chunk from global `live_bytes` when possible.
            if bytes < SLAB_CPU_CREDIT_CHUNK {
                if let Some(reservation) =
                    self.try_reserve_global(SLAB_CPU_CREDIT_CHUNK, early_used_bytes)
                {
                    credit.fetch_add(SLAB_CPU_CREDIT_CHUNK - bytes, Ordering::AcqRel);
                    return Some(reservation);
                }
            }
        }

        if let Some(reservation) = self.try_reserve_global(bytes, early_used_bytes) {
            return Some(reservation);
        }
        // Near cap: reclaim unspent credits from all CPUs and retry exact bytes.
        self.drain_all_cpu_credits();
        self.try_reserve_global(bytes, early_used_bytes)
    }

    fn release_live(&self, bytes: usize) {
        if bytes <= SLAB_CPU_CREDIT_CHUNK {
            let cpu = current_slab_cpu();
            let credit = &self.per_cpu[cpu].credit_bytes.0;
            let prev = credit.fetch_add(bytes, Ordering::AcqRel);
            if prev.saturating_add(bytes) > SLAB_CPU_CREDIT_MAX {
                // Flush one chunk back to global `live_bytes`.
                let mut cur = credit.load(Ordering::Acquire);
                while cur >= SLAB_CPU_CREDIT_CHUNK {
                    match credit.compare_exchange_weak(
                        cur,
                        cur - SLAB_CPU_CREDIT_CHUNK,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            let prev_global = self
                                .live_bytes
                                .fetch_sub(SLAB_CPU_CREDIT_CHUNK, Ordering::AcqRel);
                            assert!(
                                prev_global >= SLAB_CPU_CREDIT_CHUNK,
                                "N3.1b slab live_bytes underflow: prev={} sub={}",
                                prev_global,
                                SLAB_CPU_CREDIT_CHUNK
                            );
                            break;
                        }
                        Err(observed) => cur = observed,
                    }
                }
            }
            return;
        }
        let prev = self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
        assert!(
            prev >= bytes,
            "N3.1b slab live_bytes underflow: prev={} sub={}",
            prev,
            bytes
        );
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

    /// Allocate `layout` from either a slab class (per-CPU active slab fast
    /// path -> global bin -> buddy refill) or the large-page buddy path.
    pub fn alloc(&self, layout: Layout, early_used_bytes: usize) -> Option<NonNull<u8>> {
        if layout.size() == 0 {
            return NonNull::new(layout.align() as *mut u8);
        }
        if !self.is_active() {
            return None;
        }

        if let Some(class_idx) = slab_class_index(layout) {
            let spec = SLAB_CLASSES[class_idx];
            let reservation = self.try_reserve_live(spec.slot_size, early_used_bytes)?;
            // Small reservations survive a failed refill as local credit.
            self.record_peak(reservation);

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
            let reservation = self.try_reserve_live(logical_bytes, early_used_bytes)?;
            let page = self.backend.alloc_pages(buddy_pages);
            // Larger failed reservations go straight back to the global pool.
            // Do not turn such a failed request into a new usage peak.
            if page.is_some() || logical_bytes <= SLAB_CPU_CREDIT_CHUNK {
                self.record_peak(reservation);
            }
            let Some(ptr) = page else {
                self.release_live(logical_bytes);
                return None;
            };
            self.backing_pages.fetch_add(buddy_pages, Ordering::Relaxed);
            self.large_live_bytes
                .fetch_add(logical_bytes, Ordering::Relaxed);
            Some(ptr)
        }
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
            self.backend.free_pages(nn, buddy_pages);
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
    KERNEL_SLAB.live_bytes()
}

#[inline]
pub(crate) fn peak_reserved_bytes() -> usize {
    KERNEL_SLAB.peak_reserved_bytes.load(Ordering::Relaxed)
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
mod tests {
    use super::*;
    use std::vec::Vec;

    struct HostPageBackend {
        allocated_pages: AtomicUsize,
        fail_alloc: AtomicBool,
        no_oom_calls: AtomicUsize,
        oom_calls: AtomicUsize,
    }

    impl HostPageBackend {
        const fn new() -> Self {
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

    impl PageBackend for HostPageBackend {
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
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        let a0 = heap.alloc(layout, 0).expect("cpu0 alloc 0");
        let a1 = heap.alloc(layout, 0).expect("cpu0 alloc 1");
        let pcpu1 = heap.per_cpu_stats();
        assert_eq!(pcpu1.active_cpu_slabs[class_idx], 1);
        assert!(pcpu1.alloc_hits >= 1);

        // Allocate on CPU 1 -> gets its own independent active slab page.
        TEST_SLAB_CPU_ID.with(|c| c.set(1));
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

        TEST_SLAB_CPU_ID.with(|c| c.set(0));
    }

    #[test]
    fn slab_single_object_4032b_reuses_cpu_active_slab_without_global_bin() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(8 * 1024 * 1024);
        let layout = Layout::from_size_align(4032, 64).unwrap();
        let class_idx = slab_class_index(layout).unwrap();
        assert_eq!(SLAB_CLASSES[class_idx].capacity, 1);

        TEST_SLAB_CPU_ID.with(|c| c.set(2));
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
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
    }

    #[test]
    #[should_panic(expected = "double free")]
    fn slab_rejects_cross_cpu_double_free() {
        let heap = SlabHeap::new(HostPageBackend::new());
        heap.activate(4 * 1024 * 1024);
        let layout = Layout::from_size_align(64, 64).unwrap();
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        let p = heap.alloc(layout, 0).expect("alloc 64B on cpu0");
        TEST_SLAB_CPU_ID.with(|c| c.set(3));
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
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        let p = heap.alloc(layout64, 0).expect("alloc 64B on cpu0");
        TEST_SLAB_CPU_ID.with(|c| c.set(1));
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
                TEST_SLAB_CPU_ID.with(|c| c.set(tid));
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
        let leftover: Vec<_> = shared_pool.lock().unwrap().drain(..).collect();
        for (addr, layout) in leftover {
            unsafe {
                heap.dealloc(addr as *mut u8, layout);
            }
        }

        assert_eq!(heap.live_bytes(), 0);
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
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        let p0 = heap.alloc(layout, 0).expect("cpu0 initial alloc");
        assert_eq!(heap.backend.oom_calls.load(Ordering::Relaxed), 0);

        // Simulate frame exhaustion: backend refuses new pages.
        heap.backend.fail_alloc.store(true, Ordering::Release);

        // CPU 1 misses its own active slot and global bin, attempts non-OOM
        // refill, recovers CPU 0's partial slab, and allocates a slot WITHOUT
        // ever invoking the OOM-capable `alloc_pages()` path.
        TEST_SLAB_CPU_ID.with(|c| c.set(1));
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
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
    }

    #[test]
    fn slab_peak_does_not_scan_other_cpus_on_credit_hits() {
        let heap = SlabHeap::new(HostPageBackend::new());
        let early = 8192;
        let cap = early + 8 * SLAB_CPU_CREDIT_CHUNK;
        heap.activate(cap);
        let layout = Layout::from_size_align(64, 64).unwrap();
        let mut ptrs = Vec::new();
        for cpu in 0..2 {
            TEST_SLAB_CPU_ID.with(|c| c.set(cpu));
            ptrs.push(heap.alloc(layout, early).unwrap());
            let before = heap.diagnostic_credit_reads.load(Ordering::Relaxed);
            for _ in 0..64 {
                ptrs.push(heap.alloc(layout, early).unwrap());
            }
            let reads = heap.diagnostic_credit_reads.load(Ordering::Relaxed) - before;
            assert_eq!(reads, 0, "credit-bank reads on 64 local hits");
        }
        let peak = heap.peak_reserved_bytes.load(Ordering::Relaxed);
        let expected = early + ptrs.len() * layout.size();
        assert!((expected..=expected + 2 * SLAB_CPU_CREDIT_MAX).contains(&peak));
        assert_eq!(heap.live_bytes(), expected - early);
        assert_eq!(
            heap.diagnostic_credit_reads.load(Ordering::Relaxed),
            MAX_SLAB_CPUS
        );
        let large = Layout::from_size_align(64 * 1024, 4096).unwrap();
        heap.backend.fail_alloc.store(true, Ordering::Release);
        assert!(heap.alloc(large, early).is_none());
        assert_eq!(heap.peak_reserved_bytes.load(Ordering::Relaxed), peak);
        heap.backend.fail_alloc.store(false, Ordering::Release);
        let data = heap.alloc(large, early).unwrap();
        let high = heap.peak_reserved_bytes.load(Ordering::Relaxed);
        assert!(high >= expected + large.size() && high <= cap);
        assert!(heap.alloc(large, early).is_none());
        assert_eq!(heap.peak_reserved_bytes.load(Ordering::Relaxed), high);
        unsafe {
            heap.dealloc(data.as_ptr(), large);
            for ptr in ptrs {
                heap.dealloc(ptr.as_ptr(), layout);
            }
        }
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(heap.peak_reserved_bytes.load(Ordering::Relaxed), high);
        heap.reclaim_empty_slabs();
    }

    #[test]
    fn slab_per_cpu_credit_preserves_exact_live_bytes_and_cap() {
        let heap = SlabHeap::new(HostPageBackend::new());
        // Tight cap: 1280 bytes across two CPUs (below SLAB_CPU_CREDIT_CHUNK).
        heap.activate(1280);
        let layout = Layout::from_size_align(64, 64).unwrap();

        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        let mut cpu0_ptrs = Vec::new();
        for _ in 0..10 {
            cpu0_ptrs.push(heap.alloc(layout, 0).expect("cpu0 alloc"));
        }
        assert_eq!(heap.live_bytes(), 640);

        TEST_SLAB_CPU_ID.with(|c| c.set(1));
        let mut cpu1_ptrs = Vec::new();
        for _ in 0..10 {
            cpu1_ptrs.push(heap.alloc(layout, 0).expect("cpu1 alloc up to cap"));
        }
        assert_eq!(heap.live_bytes(), 1280);
        // Must enforce exact cap across CPUs even with per-CPU credits.
        assert!(heap.alloc(layout, 0).is_none());

        for p in cpu1_ptrs {
            unsafe { heap.dealloc(p.as_ptr(), layout) };
        }
        TEST_SLAB_CPU_ID.with(|c| c.set(0));
        for p in cpu0_ptrs {
            unsafe { heap.dealloc(p.as_ptr(), layout) };
        }
        assert_eq!(heap.live_bytes(), 0);
        assert_eq!(
            heap.stats().class_live_objects[slab_class_index(layout).unwrap()],
            0
        );
    }
}
