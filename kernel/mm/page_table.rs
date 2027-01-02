//! 页表管理器
//!
//! 提供对x86_64页表的完整管理功能

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;
use x86_64::{
    instructions::interrupts,
    structures::paging::{
        page_table::PageTableEntry, FrameAllocator, Mapper, OffsetPageTable, Page, PageTable,
        PageTableFlags, PhysFrame, Size4KiB, Translate,
    },
    PhysAddr, VirtAddr,
};

/// Kernel image high-half virtual base (`PML4[511]/PDPT[510]`, maps 0..1 GiB
/// for kernel `.text`/`.rodata`/`.data`/`.bss`, early heap, and low boot alias).
pub const KERNEL_VIRT_BASE: u64 = 0xffff_ffff_8000_0000;

/// Dedicated high-half linear physical direct map (`PML4[273]`),
/// decoupled from the 1 GiB kernel image slot so physical RAM above 1 GiB is
/// directly addressable without colliding with `PML4[511]` MMIO or KPTI entry islands.
pub const DIRECT_MAP_PML4_INDEX: usize = 273;
pub const PHYSICAL_MEMORY_OFFSET: u64 = 0xffff_8880_0000_0000;

/// Default/fallback direct-map physical ceiling before BootInfo publication (1 GiB).
pub const DEFAULT_DIRECT_MAP_LIMIT: u64 = 1 << 30;
/// Maximum physical address mapped into `PML4[273]` (64 GiB).
pub const MAX_DIRECT_MAP_LIMIT: u64 = 64 * (1 << 30);

/// Runtime physical upper bound (exclusive) covered by `PML4[273]` (`>= 1 GiB`).
static DIRECT_MAP_LIMIT_BYTES: AtomicU64 = AtomicU64::new(DEFAULT_DIRECT_MAP_LIMIT);

/// Publish the bootloader-established physical limit for `PML4[273]`.
pub fn set_direct_map_limit(limit: u64) {
    assert!(
        limit >= DEFAULT_DIRECT_MAP_LIMIT
            && limit <= MAX_DIRECT_MAP_LIMIT
            && limit % DEFAULT_DIRECT_MAP_LIMIT == 0,
        "N3.1a: invalid direct_map_limit 0x{:x}",
        limit
    );
    DIRECT_MAP_LIMIT_BYTES.store(limit, Ordering::Release);
}

/// Exclusive physical upper bound currently covered by `PHYSICAL_MEMORY_OFFSET`.
#[inline]
pub fn direct_map_limit() -> u64 {
    DIRECT_MAP_LIMIT_BYTES.load(Ordering::Acquire)
}

/// VGA text buffer (phys 0xB8000) high-half alias in `PML4[511]/PDPT[510]`.
pub const VGA_PHYS_ADDR: u64 = 0x000b_8000;
pub const VGA_VIRT_ADDR: u64 = KERNEL_VIRT_BASE + VGA_PHYS_ADDR;

/// Local APIC MMIO window (4 KiB at phys 0xFEE0_0000) dedicated high-half alias
pub const APIC_PHYS_ADDR: u64 = 0xfee0_0000;
pub const APIC_MMIO_SIZE: usize = 0x1000;
pub const APIC_VIRT_ADDR: u64 = 0xffff_ffff_fee0_0000; // PML4[511] unused slot

/// Dedicated high-half virtual window for W^X-sealed eBPF JIT images
/// (`PML4[511]/PDPT[505]`, strictly below `KSTACK_REGION_BASE` and absent from
/// user KPTI entry islands).
pub const BPF_JIT_REGION_BASE: u64 = 0xffff_fffe_4000_0000;
pub const BPF_JIT_REGION_PAGES: usize = 1024;
pub const BPF_JIT_REGION_END: u64 = BPF_JIT_REGION_BASE + (BPF_JIT_REGION_PAGES as u64) * 4096;
pub const MAX_BPF_JIT_PAGES: usize = 8;
const _: () = assert!(PHYSICAL_MEMORY_OFFSET + MAX_DIRECT_MAP_LIMIT <= BPF_JIT_REGION_BASE);
const _: () = assert!(BPF_JIT_REGION_END <= KSTACK_REGION_BASE);

/// Dedicated high-half virtual window for W^X-sealed livepatch handler blobs
/// (`PML4[511]/PDPT[505]`, disjoint from `BPF_JIT_REGION` and strictly below
/// `KSTACK_REGION_BASE`, absent from user KPTI entry islands).
pub const KPATCH_EXEC_REGION_BASE: u64 = 0xffff_fffe_4100_0000;
pub const KPATCH_EXEC_REGION_PAGES: usize = 1024;
pub const KPATCH_EXEC_REGION_END: u64 =
    KPATCH_EXEC_REGION_BASE + (KPATCH_EXEC_REGION_PAGES as u64) * 4096;
pub const MAX_KPATCH_EXEC_PAGES: usize = 16;
const _: () = assert!(BPF_JIT_REGION_END <= KPATCH_EXEC_REGION_BASE);
const _: () = assert!(KPATCH_EXEC_REGION_END <= KSTACK_REGION_BASE);

/// Dedicated 4 KiB high-half temporary `RW+NX` window for atomic kernel `.text`
/// byte patching (`PML4[511]/PDPT[505]`, disjoint from `KPATCH_EXEC_REGION` and
/// strictly below `KSTACK_REGION_BASE`). Mapped only for the duration of one
/// serialized text-poke under `TEXT_POKE_LOCK` and unmapped + TLB-flushed
/// immediately afterward so kernel `.text` stays `R-X` and its direct-map alias
/// stays `RO+NX`.
pub const TEXT_POKE_WINDOW_VA: u64 = 0xffff_fffe_4200_0000;
const _: () = assert!(KPATCH_EXEC_REGION_END <= TEXT_POKE_WINDOW_VA);
const _: () = assert!(TEXT_POKE_WINDOW_VA + 4096 <= KSTACK_REGION_BASE);

/// LEAD-KSTACK-WINDOW-1: the per-PID kernel-stack region, PML4[511]
/// PDPT[506..=507]: `[KSTACK_REGION_BASE, KSTACK_REGION_END)`. The fixed
/// high-half windows (MMIO, framebuffer, boot and per-CPU stacks, kernel image,
/// early heap, HPET, APIC, firmware) all start at or above
/// `KSTACK_REGION_END` (PDPT[508] onwards); each asserts it where it is defined.
pub const KSTACK_REGION_BASE: u64 = 0xffff_fffe_8000_0000;
pub const KSTACK_REGION_END: u64 = 0xffff_ffff_0000_0000;
const _: () = assert!(PHYSICAL_MEMORY_OFFSET + MAX_DIRECT_MAP_LIMIT <= KSTACK_REGION_BASE);
const _: () = assert!(KSTACK_REGION_END <= KERNEL_VIRT_BASE);
const _: () = assert!(KSTACK_REGION_END <= APIC_VIRT_ADDR);

/// Issue #109 §1.1: Cache-line-isolated page-table lock slot.
///
/// Each slot holds its spin mutex and holding CPU ID on a dedicated 64-byte
/// cache line so concurrent operations on disjoint address spaces never false-share.
#[repr(align(64))]
struct PtLockSlot {
    lock: Mutex<()>,
    owner_cpu: AtomicUsize,
}

const _: () = assert!(core::mem::size_of::<PtLockSlot>() == 64);
const _: () = assert!(core::mem::align_of::<PtLockSlot>() == 64);

const NO_PT_LOCK_OWNER: usize = usize::MAX;

impl PtLockSlot {
    const fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            owner_cpu: AtomicUsize::new(NO_PT_LOCK_OWNER),
        }
    }
}

/// Issue #109 §1.1: Number of per-address-space page-table lock shards (8 KiB in `.bss`).
const AS_PT_LOCK_SHARD_BITS: u32 = 7;
pub const AS_PT_LOCK_SHARDS: usize = 1 << AS_PT_LOCK_SHARD_BITS;

/// Issue #109 §1.1: Dedicated lock for shared kernel high-half page tables
/// (`PML4[256..512]`, `KSTACK_REGION`, MMIO, firmware window, IST guards, and
/// boot-root identity-map/trampoline edits).
///
/// Strict lock order: `AS_PT_LOCKS[shard]` → `KERNEL_PT_LOCK` (never reverse).
static KERNEL_PT_LOCK: PtLockSlot = PtLockSlot::new();

/// Issue #109 §1.1: Striped per-address-space page-table lock table indexed by
/// the canonical kernel CR3 root PFN (`as_pt_lock_shard(root)`).
///
/// Immortal static storage eliminates teardown/reclaim lock UAF windows and
/// preserves lock-free `#PF` CoW entry even when `current_pid() == None`.
static AS_PT_LOCKS: [PtLockSlot; AS_PT_LOCK_SHARDS] =
    [const { PtLockSlot::new() }; AS_PT_LOCK_SHARDS];

/// Physical address of the boot PML4 root (registered by `process::init()`).
/// Zero until registered (early boot and hosted unit tests); roots matching
/// `BOOT_ROOT_PHYS` route to `KERNEL_PT_LOCK`.
static BOOT_ROOT_PHYS: AtomicU64 = AtomicU64::new(0);

/// Register the canonical physical address of the boot PML4 root so
/// `with_current_manager` / `try_with_current_manager` distinguish shared
/// boot-root operations from per-address-space user operations.
#[inline]
pub fn register_boot_root(boot_root_phys: u64) {
    BOOT_ROOT_PHYS.store(boot_root_phys & PTE_ADDR_MASK, Ordering::Release);
}

#[inline]
fn is_boot_or_unregistered_root(root_phys: u64) -> bool {
    let boot = BOOT_ROOT_PHYS.load(Ordering::Acquire);
    boot == 0 || (root_phys & PTE_ADDR_MASK) == boot || root_phys == 0
}

/// Issue #109 §1.1: Map a canonical kernel CR3 physical address to its shard
/// index in `0..AS_PT_LOCK_SHARDS` using mixed Fibonacci hashing on the PFN
/// so both consecutive and power-of-2-strided buddy PFNs distribute uniformly.
#[inline]
pub const fn as_pt_lock_shard(root_phys: u64) -> usize {
    let pfn = (root_phys & PTE_ADDR_MASK) >> 12;
    let mixed = (pfn ^ (pfn >> 16)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let folded = mixed ^ (mixed >> 32);
    ((folded >> (32 - AS_PT_LOCK_SHARD_BITS)) as usize) & (AS_PT_LOCK_SHARDS - 1)
}

/// OS-available PTE bit marking a present `userfaultfd` write-protected page.
/// Uses bit 52 (distinct from `BIT_9` CoW and `BIT_10` CoW-RO).
pub const PTE_UFFD_WP: PageTableFlags = PageTableFlags::BIT_52;

/// Software PTE marker indicating a writable-intent private page is temporarily
/// write-protected while `swap_out_user_range` snapshots and commits a Swap PTE.
/// Uses bit 53 (distinct from `BIT_9` CoW, `BIT_10` CoW-RO, and `BIT_52` UFFD-WP).
pub const PTE_SWAP_WP: PageTableFlags = PageTableFlags::BIT_53;

/// A temporary mremap slot. Nonpresent, zero address, no swap signature.
/// Only visible in a PENDING_MAP VMA while the source is PENDING_UNMAP.
const MOVE_RESERVATION: u64 = 1 << 54;
const _: () =
    assert!(MOVE_RESERVATION & (PTE_ADDR_MASK | 1) == 0 && !is_swap_pte(MOVE_RESERVATION));

fn movable_user_leaf(raw: u64) -> bool {
    let flags = PageTableFlags::from_bits_truncate(raw);
    flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) || is_swap_pte(raw)
}

/// Non-present Swap PTE signature bit (bit 11, with `PRESENT=0` and `USER=0`).
///
/// Layout of a 64-bit Swap PTE:
/// - Bit 0 (`PRESENT`): `0`
/// - Bit 2 (`USER_ACCESSIBLE`): `0` (distinguishes from non-present `PROT_NONE` frames)
/// - Bit 11 (`PTE_SWAP_SIGNATURE`): `1`
/// - Bits `[15:12]` + Bit 51 (`PTE_SWAP_TYPE_HI`): `swap_type` (`0..32`, Linux `MAX_SWAPFILES`)
/// - Bits `[47:16]`: `swap_slot` (`1..u32::MAX`)
/// - Bit 48: saved `PROT_WRITE`
/// - Bit 49: saved `PROT_EXEC`
/// - Bit 50: saved `PROT_READ`
pub const PTE_SWAP_SIGNATURE: u64 = 1 << 11;
pub const PTE_SWAP_PROT_WRITE: u64 = 1 << 48;
pub const PTE_SWAP_PROT_EXEC: u64 = 1 << 49;
pub const PTE_SWAP_PROT_READ: u64 = 1 << 50;
pub const PTE_SWAP_TYPE_HI: u64 = 1 << 51;
const PTE_SWAP_PRESENT_BIT: u64 = 1 << 0;
const PTE_SWAP_USER_BIT: u64 = 1 << 2;

/// Returns `true` if a raw 64-bit leaf PTE encodes a swapped-out page entry.
#[inline]
pub const fn is_swap_pte(raw: u64) -> bool {
    (raw & (PTE_SWAP_PRESENT_BIT | PTE_SWAP_USER_BIT | PTE_SWAP_SIGNATURE)) == PTE_SWAP_SIGNATURE
}

/// Encode `(swap_type, swap_slot, prot_r, prot_w, prot_x)` into a raw Swap PTE.
///
/// `swap_type` must be `< 32` and `swap_slot` must be `>= 1`.
#[inline]
pub const fn encode_swap_pte(
    swap_type: u8,
    swap_slot: u32,
    prot_r: bool,
    prot_w: bool,
    prot_x: bool,
) -> u64 {
    let mut raw =
        PTE_SWAP_SIGNATURE | (((swap_type as u64) & 0xf) << 12) | ((swap_slot as u64) << 16);
    if (swap_type & 0x10) != 0 {
        raw |= PTE_SWAP_TYPE_HI;
    }
    if prot_w {
        raw |= PTE_SWAP_PROT_WRITE;
    }
    if prot_x {
        raw |= PTE_SWAP_PROT_EXEC;
    }
    if prot_r {
        raw |= PTE_SWAP_PROT_READ;
    }
    raw
}

/// Decode a raw Swap PTE into `(swap_type, swap_slot, prot_r, prot_w, prot_x)`.
#[inline]
pub const fn decode_swap_pte(raw: u64) -> Option<(u8, u32, bool, bool, bool)> {
    if !is_swap_pte(raw) {
        return None;
    }
    let swap_type = (((raw >> 12) & 0xf) as u8)
        | if (raw & PTE_SWAP_TYPE_HI) != 0 {
            0x10
        } else {
            0
        };
    let swap_slot = ((raw >> 16) & 0xffff_ffff) as u32;
    if swap_slot == 0 {
        return None;
    }
    let prot_w = (raw & PTE_SWAP_PROT_WRITE) != 0;
    let prot_x = (raw & PTE_SWAP_PROT_EXEC) != 0;
    let prot_r = (raw & PTE_SWAP_PROT_READ) != 0;
    Some((swap_type, swap_slot, prot_r, prot_w, prot_x))
}

/// Update the saved protection bits on an existing raw Swap PTE.
#[inline]
pub const fn update_swap_pte_prot(raw: u64, prot_r: bool, prot_w: bool, prot_x: bool) -> u64 {
    let mut cleared = raw & !(PTE_SWAP_PROT_READ | PTE_SWAP_PROT_WRITE | PTE_SWAP_PROT_EXEC);
    if prot_r {
        cleared |= PTE_SWAP_PROT_READ;
    }
    if prot_w {
        cleared |= PTE_SWAP_PROT_WRITE;
    }
    if prot_x {
        cleared |= PTE_SWAP_PROT_EXEC;
    }
    cleared
}

static SWAP_PTE_DROP_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the kernel-core hook invoked whenever a Swap PTE is cleared during
/// `munmap`, `madvise(MADV_DONTNEED)`, or `mprotect(PROT_NONE)`.
///
/// The registered callback MUST be a leaf operation (never acquiring page-table,
/// process, or VFS locks and never allocating).
pub fn register_swap_pte_drop_hook(hook: fn(u64)) {
    SWAP_PTE_DROP_HOOK.store(hook as usize, Ordering::Release);
}

/// Notify the swap subsystem that a Swap PTE was cleared from a leaf page table.
#[inline]
pub fn notify_swap_pte_freed(raw: u64) {
    let fp = SWAP_PTE_DROP_HOOK.load(Ordering::Acquire);
    if fp != 0 {
        let hook: fn(u64) = unsafe { core::mem::transmute(fp) };
        hook(raw);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtLockKind {
    UserAs,
    KernelShared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtDomain {
    /// Holds `AS_PT_LOCKS[shard(root)]`: permitted to mutate lower-half user
    /// entries (`< USER_HALF_END`) only.
    UserAddressSpace,
    /// Holds `KERNEL_PT_LOCK`: permitted to mutate shared kernel high-half
    /// entries (and lower-half entries on the boot root).
    KernelShared,
}

/// Per-CPU `PT_LOCK` observability accumulators and lock-hierarchy hold depth (#109).
///
/// Each CPU writes only to its own 64-byte cache line on lock acquire/drop,
/// eliminating cross-CPU false sharing between contented waiters, `#PF` busy
/// probes, and lock holders. `as_lock_held` and `kernel_lock_held` occupy the
/// final 8 bytes of the same cache line (zero extra memory).
#[repr(align(64))]
struct PtLockCpuCounters {
    acquired: AtomicU64,
    contended: AtomicU64,
    busy: AtomicU64,
    wait_tsc: AtomicU64,
    wait_tsc_max: AtomicU64,
    hold_tsc: AtomicU64,
    hold_tsc_max: AtomicU64,
    #[cfg_attr(test, allow(dead_code))]
    as_lock_held: AtomicU32,
    #[cfg_attr(test, allow(dead_code))]
    kernel_lock_held: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<PtLockCpuCounters>() == 64);
const _: () = assert!(core::mem::align_of::<PtLockCpuCounters>() == 64);

impl PtLockCpuCounters {
    const fn new() -> Self {
        Self {
            acquired: AtomicU64::new(0),
            contended: AtomicU64::new(0),
            busy: AtomicU64::new(0),
            wait_tsc: AtomicU64::new(0),
            wait_tsc_max: AtomicU64::new(0),
            hold_tsc: AtomicU64::new(0),
            hold_tsc_max: AtomicU64::new(0),
            as_lock_held: AtomicU32::new(0),
            kernel_lock_held: AtomicU32::new(0),
        }
    }
}

/// C3 E1 (#90) + #109: per-CPU `PT_LOCK` statistics for `/proc/schedstat`.
static PT_LOCK_COUNTERS: [PtLockCpuCounters; cpu_local::max_cpus()] =
    [const { PtLockCpuCounters::new() }; cpu_local::max_cpus()];

#[inline]
fn pt_lock_counters_for(cpu: usize) -> &'static PtLockCpuCounters {
    PT_LOCK_COUNTERS.get(cpu).unwrap_or(&PT_LOCK_COUNTERS[0])
}

fn aggregate_pt_lock_stats(per_cpu: &[PtLockCpuCounters]) -> PtLockStats {
    let mut stats = PtLockStats {
        acquired: 0,
        contended: 0,
        busy: 0,
        wait_tsc: 0,
        wait_tsc_max: 0,
        hold_tsc: 0,
        hold_tsc_max: 0,
    };
    for counters in per_cpu {
        stats.acquired = stats
            .acquired
            .wrapping_add(counters.acquired.load(Ordering::Relaxed));
        stats.contended = stats
            .contended
            .wrapping_add(counters.contended.load(Ordering::Relaxed));
        stats.busy = stats
            .busy
            .wrapping_add(counters.busy.load(Ordering::Relaxed));
        stats.wait_tsc = stats
            .wait_tsc
            .wrapping_add(counters.wait_tsc.load(Ordering::Relaxed));
        stats.wait_tsc_max = stats
            .wait_tsc_max
            .max(counters.wait_tsc_max.load(Ordering::Relaxed));
        stats.hold_tsc = stats
            .hold_tsc
            .wrapping_add(counters.hold_tsc.load(Ordering::Relaxed));
        stats.hold_tsc_max = stats
            .hold_tsc_max
            .max(counters.hold_tsc_max.load(Ordering::Relaxed));
    }
    stats
}

/// Snapshot of the `PT_LOCK` statistics (see [`pt_lock_stats`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtLockStats {
    /// Acquisitions by blocking and non-blocking PT lock entrypoints.
    pub acquired: u64,
    /// Blocking lock calls that found the target slot held (counted before spinning).
    pub contended: u64,
    /// Non-blocking `try_lock` calls that found the target slot held (the #PF Busy path).
    pub busy: u64,
    /// Sum and maximum of contended wait time, in TSC cycles.
    pub wait_tsc: u64,
    pub wait_tsc_max: u64,
    /// Sum and maximum of hold time, in TSC cycles.
    pub hold_tsc: u64,
    pub hold_tsc_max: u64,
}

/// Current `PT_LOCK` statistics aggregated across CPUs; each field is read
/// independently.
pub fn pt_lock_stats() -> PtLockStats {
    aggregate_pt_lock_stats(&PT_LOCK_COUNTERS)
}

#[inline]
fn read_tsc() -> u64 {
    // SAFETY: RDTSC only reads the time-stamp counter.
    unsafe { core::arch::x86_64::_rdtsc() }
}

struct PtLockGuard {
    slot: &'static PtLockSlot,
    _guard: spin::MutexGuard<'static, ()>,
    kind: PtLockKind,
    owner_cpu: usize,
    since_tsc: u64,
}

#[cfg(test)]
std::thread_local! {
    static TEST_AS_LOCK_HELD: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
    static TEST_KERNEL_LOCK_HELD: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

#[inline]
fn pt_hold_depths(cpu: usize) -> (u32, u32) {
    #[cfg(not(test))]
    {
        let counters = pt_lock_counters_for(cpu);
        (
            counters.as_lock_held.load(Ordering::Relaxed),
            counters.kernel_lock_held.load(Ordering::Relaxed),
        )
    }
    #[cfg(test)]
    {
        let _ = cpu;
        (
            TEST_AS_LOCK_HELD.with(|c| c.get()),
            TEST_KERNEL_LOCK_HELD.with(|c| c.get()),
        )
    }
}

/// Returns `true` if the current CPU currently holds any page-table lock shard
/// (`AS_PT_LOCKS` or `KERNEL_PT_LOCK`). Used to guard buddy/page-cache reclaim
/// against lock-order inversions and `IF=0` deadlocks.
#[inline]
pub fn pt_lock_held_by_current_cpu() -> bool {
    let (as_depth, kernel_depth) = pt_hold_depths(cpu_local::current_cpu_id());
    as_depth != 0 || kernel_depth != 0
}

#[inline]
fn inc_pt_hold_depth(kind: PtLockKind, cpu: usize) {
    #[cfg(not(test))]
    {
        let counters = pt_lock_counters_for(cpu);
        match kind {
            PtLockKind::UserAs => {
                counters.as_lock_held.fetch_add(1, Ordering::Relaxed);
            }
            PtLockKind::KernelShared => {
                counters.kernel_lock_held.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    #[cfg(test)]
    {
        let _ = cpu;
        match kind {
            PtLockKind::UserAs => TEST_AS_LOCK_HELD.with(|c| c.set(c.get() + 1)),
            PtLockKind::KernelShared => TEST_KERNEL_LOCK_HELD.with(|c| c.set(c.get() + 1)),
        }
    }
}

#[inline]
fn dec_pt_hold_depth(kind: PtLockKind, cpu: usize) {
    #[cfg(not(test))]
    {
        let counters = pt_lock_counters_for(cpu);
        match kind {
            PtLockKind::UserAs => {
                let prev = counters.as_lock_held.fetch_sub(1, Ordering::Relaxed);
                debug_assert!(prev > 0, "as_lock_held underflow");
            }
            PtLockKind::KernelShared => {
                let prev = counters.kernel_lock_held.fetch_sub(1, Ordering::Relaxed);
                debug_assert!(prev > 0, "kernel_lock_held underflow");
            }
        }
    }
    #[cfg(test)]
    {
        let _ = cpu;
        match kind {
            PtLockKind::UserAs => TEST_AS_LOCK_HELD.with(|c| {
                let prev = c.get();
                debug_assert!(prev > 0, "as_lock_held underflow");
                c.set(prev.saturating_sub(1));
            }),
            PtLockKind::KernelShared => TEST_KERNEL_LOCK_HELD.with(|c| {
                let prev = c.get();
                debug_assert!(prev > 0, "kernel_lock_held underflow");
                c.set(prev.saturating_sub(1));
            }),
        }
    }
}

impl PtLockGuard {
    #[inline]
    fn new_on_cpu(
        slot: &'static PtLockSlot,
        guard: spin::MutexGuard<'static, ()>,
        kind: PtLockKind,
        cpu: usize,
    ) -> Self {
        slot.owner_cpu.store(cpu, Ordering::Release);
        inc_pt_hold_depth(kind, cpu);
        pt_lock_counters_for(cpu)
            .acquired
            .fetch_add(1, Ordering::Relaxed);
        Self {
            slot,
            _guard: guard,
            kind,
            owner_cpu: cpu,
            since_tsc: read_tsc(),
        }
    }
}

impl Drop for PtLockGuard {
    fn drop(&mut self) {
        // Still the holder: `_guard` is released after this body.
        let held = read_tsc().saturating_sub(self.since_tsc);
        let counters = pt_lock_counters_for(self.owner_cpu);
        counters.hold_tsc.fetch_add(held, Ordering::Relaxed);
        counters.hold_tsc_max.fetch_max(held, Ordering::Relaxed);
        dec_pt_hold_depth(self.kind, self.owner_cpu);
        self.slot
            .owner_cpu
            .store(NO_PT_LOCK_OWNER, Ordering::Release);
    }
}

#[inline]
fn assert_lock_order_before_acquire(kind: PtLockKind, cpu: usize) {
    let (as_held, kernel_held) = pt_hold_depths(cpu);
    match kind {
        PtLockKind::UserAs => {
            assert_eq!(
                as_held, 0,
                "Issue #109 §1.1: nested AS_PT_LOCKS acquisition forbidden on CPU {}",
                cpu
            );
            assert_eq!(
                kernel_held, 0,
                "Issue #109 §1.1: lock-order violation KERNEL_PT_LOCK -> AS_PT_LOCKS on CPU {}",
                cpu
            );
        }
        PtLockKind::KernelShared => {
            // AS_PT_LOCKS -> KERNEL_PT_LOCK is permitted (e.g. fork high-half copy);
            // KERNEL_PT_LOCK -> KERNEL_PT_LOCK is forbidden.
            assert_eq!(
                kernel_held, 0,
                "Issue #109 §1.1: nested KERNEL_PT_LOCK acquisition forbidden on CPU {}",
                cpu
            );
        }
    }
}

#[inline]
fn lock_slot(slot: &'static PtLockSlot, kind: PtLockKind) -> PtLockGuard {
    let cpu = cpu_local::current_cpu_id();
    assert_lock_order_before_acquire(kind, cpu);
    if let Some(guard) = slot.lock.try_lock() {
        return PtLockGuard::new_on_cpu(slot, guard, kind, cpu);
    }
    let counters = pt_lock_counters_for(cpu);
    counters.contended.fetch_add(1, Ordering::Relaxed);
    let start = read_tsc();
    // Poll local TLB shootdown mailbox when spinning with IF == 0 so a peer
    // CPU holding this PT lock (or another lock waiting on us) while waiting
    // for our shootdown ACK cannot deadlock.
    let guard = loop {
        if let Some(guard) = slot.lock.try_lock() {
            break guard;
        }
        #[cfg(not(feature = "host_harness"))]
        if !interrupts::are_enabled() {
            crate::tlb_shootdown::drain_local_mailbox_while_waiting();
        }
        core::hint::spin_loop();
    };
    let waited = read_tsc().saturating_sub(start);
    counters.wait_tsc.fetch_add(waited, Ordering::Relaxed);
    counters.wait_tsc_max.fetch_max(waited, Ordering::Relaxed);
    PtLockGuard::new_on_cpu(slot, guard, kind, cpu)
}

#[inline]
fn try_lock_slot(slot: &'static PtLockSlot, kind: PtLockKind) -> Option<PtLockGuard> {
    let cpu = cpu_local::current_cpu_id();
    let counters = pt_lock_counters_for(cpu);
    // Reject same-CPU reentry fail-closed before touching the mutex (also guards
    // against KERNEL_PT_LOCK -> try_lock(AS) or cross-shard reentry in #PF).
    let (as_held, kernel_held) = pt_hold_depths(cpu);
    let already_held = match kind {
        PtLockKind::UserAs => as_held != 0 || kernel_held != 0,
        PtLockKind::KernelShared => kernel_held != 0,
    };
    if already_held {
        counters.busy.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(guard) = slot.lock.try_lock() else {
        counters.busy.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    Some(PtLockGuard::new_on_cpu(slot, guard, kind, cpu))
}

#[inline]
fn lock_kernel_pt() -> PtLockGuard {
    lock_slot(&KERNEL_PT_LOCK, PtLockKind::KernelShared)
}

#[inline]
fn try_lock_kernel_pt() -> Option<PtLockGuard> {
    try_lock_slot(&KERNEL_PT_LOCK, PtLockKind::KernelShared)
}

#[inline]
fn lock_as_pt(root_phys: u64) -> PtLockGuard {
    if is_boot_or_unregistered_root(root_phys) {
        lock_kernel_pt()
    } else {
        let slot = &AS_PT_LOCKS[as_pt_lock_shard(root_phys)];
        lock_slot(slot, PtLockKind::UserAs)
    }
}

#[inline]
fn try_lock_as_pt(root_phys: u64) -> Option<PtLockGuard> {
    if is_boot_or_unregistered_root(root_phys) {
        try_lock_kernel_pt()
    } else {
        let slot = &AS_PT_LOCKS[as_pt_lock_shard(root_phys)];
        try_lock_slot(slot, PtLockKind::UserAs)
    }
}

/// Kept as an internal alias for `lock_kernel_pt()` for `mmio_access.rs` and tests.
#[inline]
fn lock_pt() -> PtLockGuard {
    lock_kernel_pt()
}

#[cfg(test)]
#[inline]
fn try_lock_pt() -> Option<PtLockGuard> {
    try_lock_kernel_pt()
}

#[inline]
fn current_cpu_holds_any_pt_lock(cpu: usize) -> bool {
    let (as_held, kernel_held) = pt_hold_depths(cpu);
    as_held != 0 || kernel_held != 0
}

/// CPU that currently owns the relevant page-table lock, if any.
///
/// 1. If the executing CPU holds **any** page-table lock (`AS_PT_LOCKS` or
///    `KERNEL_PT_LOCK`), returns `Some(self_cpu)` immediately — preserving
///    RF186-6, ST-K2-P2(a), and `usercopy` same-CPU reentry assertions.
/// 2. Otherwise returns the owner of the active address space's lock shard
///    (preserving ST-K2-P2(b) cross-CPU remote-holder detection in `#PF`).
#[inline]
pub fn pt_lock_owner_cpu() -> Option<usize> {
    let self_cpu = cpu_local::current_cpu_id();
    if current_cpu_holds_any_pt_lock(self_cpu) {
        return Some(self_cpu);
    }
    #[cfg(not(test))]
    let slot = {
        let root = interrupts::without_interrupts(|| edit_root(kpti_root_pair()));
        if is_boot_or_unregistered_root(root) {
            &KERNEL_PT_LOCK
        } else {
            &AS_PT_LOCKS[as_pt_lock_shard(root)]
        }
    };
    #[cfg(test)]
    let slot = &KERNEL_PT_LOCK;
    match slot.owner_cpu.load(Ordering::Acquire) {
        NO_PT_LOCK_OWNER => None,
        cpu => Some(cpu),
    }
}

/// Issue #109 §1.1: Acquire the dedicated shared kernel page-table lock
/// (`KERNEL_PT_LOCK`) for high-half or boot-root page-table mutations.
#[inline]
pub fn with_kernel_pt_lock<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    let _guard = lock_kernel_pt();
    f()
}

/// Compatibility alias for [`with_kernel_pt_lock`].
#[inline]
pub fn with_pt_lock<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    with_kernel_pt_lock(f)
}

/// Issue #109 §1.1: Acquire the per-address-space page-table lock shard for an
/// explicit canonical kernel CR3 physical root `root_phys` (e.g., `fork` CoW
/// cloning of `parent_page_table`).
#[inline]
pub fn with_as_pt_lock<T, F>(root_phys: u64, f: F) -> T
where
    F: FnOnce() -> T,
{
    let _guard = lock_as_pt(root_phys);
    f()
}

#[inline]
fn get_phys_offset() -> VirtAddr {
    VirtAddr::new(PHYSICAL_MEMORY_OFFSET)
}

/// 将物理地址转换为可访问的虚拟地址（通过高半区直映 `PML4[273]`）
///
/// # Safety
///
/// 调用者必须确保物理地址在 `[0, direct_map_limit())` 范围内。
#[inline]
pub fn phys_to_virt(phys: PhysAddr) -> VirtAddr {
    VirtAddr::new(phys.as_u64() + PHYSICAL_MEMORY_OFFSET)
}

/// Checked physical-to-virtual conversion bounded by `direct_map_limit()`.
#[inline]
pub fn try_phys_to_virt(phys: PhysAddr, len: u64) -> Option<VirtAddr> {
    let start = phys.as_u64();
    let end = start.checked_add(len)?;
    if end > direct_map_limit() {
        return None;
    }
    let virt = start.checked_add(PHYSICAL_MEMORY_OFFSET)?;
    VirtAddr::try_new(virt).ok()
}

/// Checked virtual-to-physical conversion for addresses inside `PML4[273]`
/// (`[PHYSICAL_MEMORY_OFFSET, PHYSICAL_MEMORY_OFFSET + direct_map_limit())`).
#[inline]
pub fn virt_to_phys_direct(virt: VirtAddr, len: u64) -> Option<PhysAddr> {
    if len == 0 {
        return None;
    }
    let v = virt.as_u64();
    let phys = v.checked_sub(PHYSICAL_MEMORY_OFFSET)?;
    let end = phys.checked_add(len)?;
    if end > direct_map_limit() {
        return None;
    }
    PhysAddr::try_new(phys).ok()
}

/// Default physical direct-map limit used in unit tests that do not boot via BootInfo.
#[cfg(test)]
const DIRECT_MAP_LIMIT: u64 = DEFAULT_DIRECT_MAP_LIMIT;

#[path = "mmio_access.rs"]
mod mmio_access;
pub use mmio_access::{with_kernel_mmio_mapping, MmioAccessError};
/// Physical-address field of a page-table entry (bits 12..=51).
const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
/// End of the lower canonical half, the user half of every address space.
const USER_HALF_END: u64 = 0x0000_8000_0000_0000;

/// Who owns the translation of a lower-half page.
///
/// User address spaces used to keep the boot identity map of physical 0-4 GiB
/// as supervisor-only entries in the lower half; since D0-ISO-1 Approach A only
/// the boot page table has it, and this check stays as defense in depth. Ring 0
/// may use a supervisor leaf whatever its U/S bit. An address below
/// the user-space top therefore proves nothing; only the U/S bit of every present
/// entry on the walk does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserPageAccess {
    /// No present translation: an access faults and the #PF path decides.
    NotPresent,
    /// Present with `USER_ACCESSIBLE` at every level; the leaf's `WRITABLE`
    /// and copy-on-write (`BIT_9`) flags.
    User { writable: bool, copy_on_write: bool },
    /// Reached through a present entry without `USER_ACCESSIBLE` (the identity
    /// map and the MMIO leaves split out of it), outside the user half, or not
    /// walkable through the direct map. No user request may read, write, map,
    /// remap, reprotect or unmap it.
    Kernel,
}

/// Classify `addr` in the hierarchy rooted at the PML4 frame `root`, reading
/// entry `index` of the table at physical `table` with `read`. Also returns
/// the end of the span the deciding entry covers, so a range walk skips an
/// absent or kernel-owned subtree in one step.
fn classify_user_page<R>(root: u64, addr: u64, read: &R) -> (UserPageAccess, u64)
where
    R: Fn(u64, usize) -> Option<u64>,
{
    let page_end = (addr & !0xfff).saturating_add(0x1000);
    if addr >= USER_HALF_END {
        return (UserPageAccess::Kernel, page_end);
    }
    let mut table = root;
    for (level, shift) in [(4u8, 39u32), (3, 30), (2, 21), (1, 12)] {
        let span_end = (addr | ((1u64 << shift) - 1)).saturating_add(1);
        let Some(raw) = read(table, ((addr >> shift) & 0x1ff) as usize) else {
            return (UserPageAccess::Kernel, page_end);
        };
        let flags = PageTableFlags::from_bits_truncate(raw);
        if !flags.contains(PageTableFlags::PRESENT) {
            return (UserPageAccess::NotPresent, span_end);
        }
        if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
            return (UserPageAccess::Kernel, span_end);
        }
        if level == 1 || (level < 4 && flags.contains(PageTableFlags::HUGE_PAGE)) {
            let access = UserPageAccess::User {
                writable: flags.contains(PageTableFlags::WRITABLE),
                copy_on_write: flags.contains(PageTableFlags::BIT_9),
            };
            return (access, span_end);
        }
        table = raw & PTE_ADDR_MASK;
    }
    (UserPageAccess::Kernel, page_end)
}

/// First page of `[start, start + len)` whose classification `stop` accepts,
/// skipping each deciding span in one step.
fn first_page_in<R, S>(root: u64, start: u64, len: u64, read: &R, stop: S) -> Option<u64>
where
    R: Fn(u64, usize) -> Option<u64>,
    S: Fn(UserPageAccess) -> bool,
{
    let end = start.saturating_add(len);
    let mut cursor = start & !0xfff;
    while cursor < end {
        let (access, next) = classify_user_page(root, cursor, read);
        if stop(access) || next <= cursor {
            return Some(cursor);
        }
        cursor = next;
    }
    None
}

/// First page of `[start, start + len)` that `classify_user_page` reports as
/// kernel-owned, skipping absent and user subtrees span by span.
fn first_kernel_owned_in<R>(root: u64, start: u64, len: u64, read: &R) -> Option<u64>
where
    R: Fn(u64, usize) -> Option<u64>,
{
    first_page_in(root, start, len, read, |access| {
        access == UserPageAccess::Kernel
    })
}

/// First page of `[start, start + len)` with any translation (user or kernel),
/// skipping absent subtrees span by span.
fn first_occupied_in<R>(root: u64, start: u64, len: u64, read: &R) -> Option<u64>
where
    R: Fn(u64, usize) -> Option<u64>,
{
    first_page_in(root, start, len, read, |access| {
        access != UserPageAccess::NotPresent
    })
}

/// Entry `index` of the page table at physical `table`, read through an offset
/// map at `phys_offset`; `None` (fail closed) for a frame outside the direct map.
#[inline]
fn read_offset_map_entry(phys_offset: u64, table: u64, index: usize) -> Option<u64> {
    if table >= direct_map_limit() || index >= 512 {
        return None;
    }
    let entry = (phys_offset
        .wrapping_add(table)
        .wrapping_add(index as u64 * 8)) as *const u64;
    // SAFETY: `table` is a 4 KiB-aligned frame below the direct-map limit, so
    // the entry is mapped kernel memory. Another CPU may rewrite it; a volatile
    // word load observes one value (see `user_page_access`).
    Some(unsafe { core::ptr::read_volatile(entry) })
}

/// Entry `index` of the page table at physical `table`, read through the
/// direct map; `None` (fail closed) for a frame the direct map does not cover.
fn read_direct_map_entry(table: u64, index: usize) -> Option<u64> {
    read_offset_map_entry(PHYSICAL_MEMORY_OFFSET, table, index)
}

fn active_root() -> u64 {
    use x86_64::registers::control::Cr3;
    Cr3::read().0.start_address().as_u64()
}

/// PML4 entries of the lower (user) half.
const USER_PML4_ENTRIES: usize = 256;

/// LEAD-KPTI-PML4-1 FIX: the (kernel root, user root) pair this CPU registered
/// for the address space it runs, when KPTI gave that space two roots.
///
/// `activate_memory_space` writes the pair on this CPU only, with interrupts
/// off, so a reader with interrupts off never races the writer; a write in
/// progress means this CPU interrupted it, and the pair is unusable.
fn kpti_root_pair() -> Option<(u64, u64)> {
    let pcpu = cpu_local::current_cpu();
    let seq = pcpu.kpti_seq.load(Ordering::Acquire);
    let user = pcpu.kpti_user_cr3.load(Ordering::Acquire) & PTE_ADDR_MASK;
    let kernel = pcpu.kpti_kernel_cr3.load(Ordering::Acquire) & PTE_ADDR_MASK;
    if seq & 1 != 0 || pcpu.kpti_seq.load(Ordering::Acquire) != seq {
        return None;
    }
    let limit = direct_map_limit();
    let usable = |root: u64| root != 0 && root < limit;
    (usable(kernel) && usable(user) && kernel != user).then_some((kernel, user))
}

/// LEAD-KPTI-PML4-1 FIX: the root an edit of the running address space goes
/// to. The kernel root is the master copy of the lower half: munmap, fork and
/// teardown walk it. A ring-3 page fault runs on the user root, and tables it
/// built there were invisible to all of them.
fn edit_root(pair: Option<(u64, u64)>) -> u64 {
    let cr3 = active_root();
    match pair {
        Some((kernel, user)) if cr3 == user => kernel,
        _ => cr3,
    }
}

/// The PML4 at physical `root`, through the direct map.
///
/// # Safety
///
/// `root` must be a live PML4 below [`DIRECT_MAP_LIMIT`], and the caller must
/// hold `PT_LOCK` for as long as it edits the table.
unsafe fn table_at(root: u64) -> &'static mut PageTable {
    &mut *((PHYSICAL_MEMORY_OFFSET + root) as *mut PageTable)
}

/// What [`mirror_user_half`] changed in a user root.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct MirrorOutcome {
    /// Entries the user root lacked: a PDPT created after it was built.
    linked: usize,
    /// Same PDPT, new permission bits.
    updated: usize,
    /// Entries that pointed elsewhere or vanished from the kernel root.
    diverged: usize,
}

/// The bits of a PML4 entry that decide a translation; the accessed bit the
/// hardware sets in each copy, and the software bits, do not.
fn link_bits(entry: &PageTableEntry) -> (PhysAddr, PageTableFlags) {
    let decisive = PageTableFlags::PRESENT
        | PageTableFlags::WRITABLE
        | PageTableFlags::USER_ACCESSIBLE
        | PageTableFlags::WRITE_THROUGH
        | PageTableFlags::NO_CACHE
        | PageTableFlags::NO_EXECUTE;
    (entry.addr(), entry.flags() & decisive)
}

/// LEAD-KPTI-PML4-1 FIX: make the user root's lower half match the kernel
/// root's.
///
/// Both roots share every lower-half PDPT; only their PML4 entries are copies,
/// taken when the user root was built (`create_kpti_user_pml4`). An entry an
/// edit created afterwards existed in the kernel root alone, so ring 3 faulted
/// (err=0x6) on every page under it, e.g. a mapping past PML4[0]. A changed or
/// vanished entry would mean a lower-half PDPT was replaced while the space is
/// live, which nothing does; the kernel root still wins, and it is reported.
fn mirror_user_half(kernel: &PageTable, user: &mut PageTable) -> MirrorOutcome {
    let mut outcome = MirrorOutcome::default();
    for index in 0..USER_PML4_ENTRIES {
        let (want_addr, want_flags) = link_bits(&kernel[index]);
        let (have_addr, have_flags) = link_bits(&user[index]);
        if (want_addr, want_flags) == (have_addr, have_flags) {
            continue;
        }
        let present = PageTableFlags::PRESENT;
        if user[index].is_unused() && want_flags.contains(present) {
            outcome.linked += 1;
        } else if want_addr == have_addr
            && want_flags.contains(present)
            && have_flags.contains(present)
        {
            outcome.updated += 1;
        } else {
            outcome.diverged += 1;
        }
        user[index] = kernel[index].clone();
    }
    outcome
}

/// LEAD-KPTI-PML4-1 FIX: after an edit of `edited`, bring the KPTI user root
/// of the running address space in line, if `edited` is its kernel root.
///
/// No shootdown is needed for a new entry: no CPU caches a non-present one.
/// Lower-half user parents are created final (`map_page`), so a rights change
/// means a regression, and is reported like a replaced or vanished entry; it
/// only ever adds rights, so a CPU holding the old entry takes one more fault.
///
/// # Safety
///
/// The caller holds `PT_LOCK` with interrupts off.
unsafe fn sync_kpti_user_root(edited: u64, pair: Option<(u64, u64)>) {
    let Some((kernel, user)) = pair else {
        return;
    };
    if edited != kernel {
        return;
    }
    let outcome = mirror_user_half(table_at(kernel), table_at(user));
    if outcome.updated != 0 || outcome.diverged != 0 {
        klog_always!(
            "[MM] KPTI user root 0x{:x} diverged from kernel root 0x{:x}: {} rights changes, {} replaced or vanished lower-half PML4 entries; resynced",
            user,
            kernel,
            outcome.updated,
            outcome.diverged
        );
    }
}

/// lock-free classification of the lower-half page at
/// `addr` in the active address space, for the user-memory primitives.
///
/// It takes no lock, so it is usable under any lock and with interrupts off. A
/// concurrent unmap may free and reuse a *user* page-table frame this walk is
/// reading, which can misreport a user translation but cannot hide a
/// kernel-owned one: every entry on the path to a kernel-owned translation is in
/// tables built with the address space (the identity map), which the guards
/// below keep any user request from changing or freeing, and runtime MMIO is
/// mapped in the higher half. The caller's access still goes through the MMU
/// and the exception table.
pub fn user_page_access(addr: VirtAddr) -> UserPageAccess {
    classify_user_page(active_root(), addr.as_u64(), &read_direct_map_entry).0
}

/// The address of the first kernel-owned page of
/// `[start, start + len)` in the active address space, or `None`. A user
/// mapping, heap or remap target must not contain one. Lock-free, with the same
/// argument as [`user_page_access`].
pub fn first_kernel_owned_user_page(start: u64, len: u64) -> Option<u64> {
    first_kernel_owned_in(active_root(), start, len, &read_direct_map_entry)
}

/// The address of the first page of
/// `[start, start + len)` that has any translation in the active address
/// space, or `None`. A new mapping, heap grow or remap target is checked
/// against the VMA records first; a translation the records do not cover is
/// the ELF image, the committed heap, the stack or the kernel's identity map,
/// none of which a new VMA may claim (`munmap` would then remove it). Lock-free,
/// with the same argument as [`user_page_access`]: a stale walk can only
/// misreport pages of user tables, and the caller holds the VMA lock that
/// orders user mappings of this range.
pub fn first_occupied_user_page(start: u64, len: u64) -> Option<u64> {
    first_occupied_in(active_root(), start, len, &read_direct_map_entry)
}

/// Boot self-test of the `PageTableManager` guards on the boot root,
/// whose whole lower half is the supervisor identity map. Probes are chosen so
/// a kernel without the guards fails with a different, harmless error instead
/// of changing the map: `map_page` with `PRESENT` alone at a present identity
/// page (no flag to OR in; `PageAlreadyMapped` or `ParentEntryHugePage`), and
/// `unmap_page`/`update_flags` at 64 GiB, which the boot root does not map.
/// Returns `false` without probing when the boot root has no lower-half map
/// (an identity-unmap hardening profile); panics on failure.
///
/// # Safety
///
/// Call on the BSP during boot, with the boot root active and no user address
/// space loaded.
pub unsafe fn run_kernel_owned_guard_self_test() -> bool {
    const IDENTITY: u64 = 0x60_0000;
    const UNMAPPED_LOW: u64 = 0x10_0000_0000;
    if user_page_access(VirtAddr::new(IDENTITY)) == UserPageAccess::NotPresent {
        return false;
    }
    assert_eq!(
        user_page_access(VirtAddr::new(IDENTITY)),
        UserPageAccess::Kernel,
        "R192: the boot identity map must classify as kernel-owned"
    );
    assert_eq!(
        user_page_access(VirtAddr::new(UNMAPPED_LOW)),
        UserPageAccess::Kernel,
        "R192: the boot root's supervisor PML4[0] must own its whole span"
    );
    assert_eq!(
        first_kernel_owned_user_page(0x40_0000, 0x40_0000),
        Some(0x40_0000)
    );
    // The probes allocate no table: the guard refuses first, and without it
    // every parent of the identity page already exists.
    struct NoFrames;
    unsafe impl FrameAllocator<Size4KiB> for NoFrames {
        fn allocate_frame(&mut self) -> Option<PhysFrame> {
            None
        }
    }
    let (mapped, unmapped, updated) = with_kernel_manager(VirtAddr::new(0), |manager| {
        let mapped = manager.map_page(
            Page::containing_address(VirtAddr::new(IDENTITY)),
            PhysFrame::containing_address(PhysAddr::new(IDENTITY)),
            PageTableFlags::PRESENT,
            &mut NoFrames,
        );
        let low = Page::containing_address(VirtAddr::new(UNMAPPED_LOW));
        let unmapped = manager.unmap_page(low).map(|_| ());
        let updated = manager.update_flags(low, PageTableFlags::PRESENT);
        (mapped, unmapped, updated)
    });
    assert!(
        matches!(mapped, Err(MapError::KernelOwned)),
        "R192: map_page under the identity map returned {mapped:?}"
    );
    assert!(
        matches!(unmapped, Err(UnmapError::KernelOwned)),
        "R192: unmap_page in a supervisor span returned {unmapped:?}"
    );
    assert!(
        matches!(updated, Err(UpdateFlagsError::KernelOwned)),
        "R192: update_flags in a supervisor span returned {updated:?}"
    );
    true
}

/// 页表管理器
pub struct PageTableManager {
    mapper: OffsetPageTable<'static>,
    domain: PtDomain,
    root_phys: u64,
}

/// LEAD-PT-ZERO-LINK-1: the page-table frame source `map_page` hands to
/// `map_to`. x86_64's `create_next_table` links a new table into its parent
/// entry and only then zeroes it, and buddy frames are not zeroed, so in that
/// window another CPU walking the same address space could load whatever the
/// frame last held as live entries and keep them in its TLB. Each frame is
/// zeroed here, before it can be linked.
struct ZeroedTableFrames<'a, A> {
    inner: &'a mut A,
    phys_offset: VirtAddr,
}

unsafe impl<A: FrameAllocator<Size4KiB>> FrameAllocator<Size4KiB> for ZeroedTableFrames<'_, A> {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        let frame = self.inner.allocate_frame()?;
        // SAFETY: the allocator handed out a free frame that no table links
        // yet; page tables are reached through this same offset map.
        unsafe {
            let ptr = self
                .phys_offset
                .as_u64()
                .wrapping_add(frame.start_address().as_u64()) as *mut u8;
            core::ptr::write_bytes(ptr, 0, 4096);
        }
        Some(frame)
    }
}

/// Result of allocation-free rollback accounting for page-table frames that a
/// failed `map_to` operation allocated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrackedTableRollback {
    /// Empty leaf page tables detached and safe to return after this method's
    /// synchronous paging-structure flush.
    pub reclaimed_count: usize,
    /// Empty upper tables deliberately left reachable for reuse.  Kernel KPTI
    /// roots copy upper entry-island entries by value, so detaching those tables
    /// without a global root registry would leave stale aliases.
    pub retained_count: usize,
    /// Every tracked allocation was either reclaimed or proven reachable with
    /// no data leaves, including retained child tables. `false` requires
    /// fail-closed quarantine by the caller.
    pub all_accounted: bool,
}

/// 基于当前活动的 CR3 构建临时页表管理器（用户地址空间分片锁）。
///
/// Issue #109 §1.1: Resolves the canonical kernel CR3 root via `edit_root(kpti_root_pair())`,
/// acquires `AS_PT_LOCKS[as_pt_lock_shard(root)]` (or `KERNEL_PT_LOCK` for the boot root)
/// with the caller's original interrupt state intact (so incoming TLB shootdown IPIs from
/// the current holder are serviced while spinning), and executes `f` with interrupts disabled.
pub unsafe fn with_current_manager<T, F>(physical_memory_offset: VirtAddr, f: F) -> T
where
    F: FnOnce(&mut PageTableManager) -> T,
{
    // Sample canonical kernel root coherently before spinning on the lock with
    // the caller's original IF state (preserving shootdown IPI responsiveness).
    let root = interrupts::without_interrupts(|| edit_root(kpti_root_pair()));
    let _pt_guard = lock_as_pt(root);
    let domain = if is_boot_or_unregistered_root(root) {
        PtDomain::KernelShared
    } else {
        PtDomain::UserAddressSpace
    };

    // Disable interrupts to prevent CR3 switch during page table operations
    interrupts::without_interrupts(|| {
        let _ = physical_memory_offset;
        // LEAD-KPTI-PML4-1 FIX: edit the kernel root, then mirror it.
        let pair = kpti_root_pair();
        let live_root = edit_root(pair);
        debug_assert_eq!(
            live_root, root,
            "Issue #109 §1.1: CR3 changed while non-preemptible Ring-0 acquired AS PT lock"
        );
        let mapper = OffsetPageTable::new(table_at(live_root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain,
            root_phys: live_root,
        };
        let result = f(&mut manager);
        sync_kpti_user_root(live_root, pair);
        result
    })
}

/// Build a temporary [`PageTableManager`] for an explicit non-boot user PML4
/// physical root (`root_phys`) under its per-address-space page-table lock shard.
///
/// # Safety
///
/// The caller must keep the target address space alive and pinned (e.g., by
/// holding its `Process`/`MmState` lock in canonical `Process -> MmState -> PT`
/// order), and must only read or update existing 4 KiB leaf entries (never
/// lower-half PML4 entries `pml4[0..256]` without KPTI mirroring).
pub unsafe fn with_user_root_manager<T, F>(root_phys: u64, f: F) -> Option<T>
where
    F: FnOnce(&mut PageTableManager) -> T,
{
    let root = root_phys & PTE_ADDR_MASK;
    if root == 0 || root != root_phys || is_boot_or_unregistered_root(root) {
        return None;
    }
    let _pt_guard = lock_as_pt(root);
    interrupts::without_interrupts(|| {
        let mapper = OffsetPageTable::new(table_at(root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain: PtDomain::UserAddressSpace,
            root_phys: root,
        };
        Some(f(&mut manager))
    })
}

/// Like [`with_user_root_manager`], additionally syncing `pml4[0..256]` into
/// `user_root_phys` whenever the closure returns `pml4_modified == true`
/// (e.g., when `PTRACE_POKEDATA` materializes a demand-paged anonymous page
/// inside a stopped tracee's address space).
pub unsafe fn with_user_root_manager_sync<T, F>(
    root_phys: u64,
    user_root_phys: u64,
    f: F,
) -> Option<T>
where
    F: FnOnce(&mut PageTableManager) -> (T, bool),
{
    let root = root_phys & PTE_ADDR_MASK;
    if root == 0 || root != root_phys || is_boot_or_unregistered_root(root) {
        return None;
    }
    let user_root = user_root_phys & PTE_ADDR_MASK;
    let _pt_guard = lock_as_pt(root);
    interrupts::without_interrupts(|| {
        let mapper = OffsetPageTable::new(table_at(root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain: PtDomain::UserAddressSpace,
            root_phys: root,
        };
        let (result, pml4_modified) = f(&mut manager);
        if pml4_modified && user_root != 0 && user_root != root {
            sync_kpti_user_root(root, Some((root, user_root)));
        }
        Some(result)
    })
}

/// Variant of [`with_current_manager`] where the closure returns `(T, pml4_modified)`
/// and `sync_kpti_user_root` is skipped when `pml4_modified == false` (e.g.,
/// single-page leaf unmap/prune that never writes `pml4[0..256]`).
///
/// # Safety
///
/// Same as [`with_current_manager`], plus the caller MUST return `pml4_modified = true`
/// if any lower-half PML4 entry (`pml4[0..USER_PML4_ENTRIES]`) was written.
pub unsafe fn with_current_manager_opt_sync<T, F>(physical_memory_offset: VirtAddr, f: F) -> T
where
    F: FnOnce(&mut PageTableManager) -> (T, bool),
{
    let root = interrupts::without_interrupts(|| edit_root(kpti_root_pair()));
    let _pt_guard = lock_as_pt(root);
    let domain = if is_boot_or_unregistered_root(root) {
        PtDomain::KernelShared
    } else {
        PtDomain::UserAddressSpace
    };

    interrupts::without_interrupts(|| {
        let _ = physical_memory_offset;
        let pair = kpti_root_pair();
        let live_root = edit_root(pair);
        debug_assert_eq!(
            live_root, root,
            "Issue #109 §1.1: CR3 changed while non-preemptible Ring-0 acquired AS PT lock"
        );
        let mapper = OffsetPageTable::new(table_at(live_root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain,
            root_phys: live_root,
        };
        let (result, pml4_modified) = f(&mut manager);
        if pml4_modified {
            sync_kpti_user_root(live_root, pair);
        }
        result
    })
}

/// Issue #109 §1.1 (H3): Build a [`PageTableManager`] under the dedicated shared
/// kernel high-half lock (`KERNEL_PT_LOCK`), regardless of which user CR3 is
/// currently loaded on this CPU.
///
/// Mandatory for all shared high-half mutations (`KSTACK_REGION`, MMIO, firmware
/// window, IST guard pages, boot probes).
pub unsafe fn with_kernel_manager<T, F>(physical_memory_offset: VirtAddr, f: F) -> T
where
    F: FnOnce(&mut PageTableManager) -> T,
{
    let _pt_guard = lock_kernel_pt();
    interrupts::without_interrupts(|| {
        let _ = physical_memory_offset;
        let pair = kpti_root_pair();
        let root = edit_root(pair);
        let mapper = OffsetPageTable::new(table_at(root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain: PtDomain::KernelShared,
            root_phys: root,
        };
        f(&mut manager)
    })
}

/// Nonblocking `with_current_manager` variant for synchronous #PF.
///
/// # Safety
///
/// Caller must ensure `physical_memory_offset` is valid. A contended PT lock—
/// including same-CPU re-entry on any shard or `KERNEL_PT_LOCK`—returns `None`;
/// the exception dispatcher distinguishes proven same-CPU ownership from
/// ordinary cross-CPU contention via [`pt_lock_owner_cpu`].
pub unsafe fn try_with_current_manager<T, F>(physical_memory_offset: VirtAddr, f: F) -> Option<T>
where
    F: FnOnce(&mut PageTableManager) -> T,
{
    let self_cpu = cpu_local::current_cpu_id();
    // Fail closed before touching CR3 if this CPU already holds any PT lock
    // (preserves hosted reentry tests and forbids cross-shard/#PF self-reentry).
    if current_cpu_holds_any_pt_lock(self_cpu) {
        pt_lock_counters_for(self_cpu)
            .busy
            .fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let root = interrupts::without_interrupts(|| edit_root(kpti_root_pair()));
    let _pt_guard = try_lock_as_pt(root)?;
    let domain = if is_boot_or_unregistered_root(root) {
        PtDomain::KernelShared
    } else {
        PtDomain::UserAddressSpace
    };
    Some(interrupts::without_interrupts(|| {
        let _ = physical_memory_offset;
        // LEAD-KPTI-PML4-1 FIX: a ring-3 fault runs on the user root; edit the
        // kernel root, then mirror it.
        let pair = kpti_root_pair();
        let live_root = edit_root(pair);
        let mapper = OffsetPageTable::new(table_at(live_root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain,
            root_phys: live_root,
        };
        let result = f(&mut manager);
        sync_kpti_user_root(live_root, pair);
        result
    }))
}

/// Nonblocking variant of [`with_current_manager_opt_sync`] for synchronous `#PF`.
///
/// # Safety
///
/// Same as [`try_with_current_manager`], plus the closure MUST return
/// `pml4_modified = true` if any lower-half PML4 entry was written.
pub unsafe fn try_with_current_manager_opt_sync<T, F>(
    physical_memory_offset: VirtAddr,
    f: F,
) -> Option<T>
where
    F: FnOnce(&mut PageTableManager) -> (T, bool),
{
    let self_cpu = cpu_local::current_cpu_id();
    if current_cpu_holds_any_pt_lock(self_cpu) {
        pt_lock_counters_for(self_cpu)
            .busy
            .fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let root = interrupts::without_interrupts(|| edit_root(kpti_root_pair()));
    let _pt_guard = try_lock_as_pt(root)?;
    let domain = if is_boot_or_unregistered_root(root) {
        PtDomain::KernelShared
    } else {
        PtDomain::UserAddressSpace
    };
    Some(interrupts::without_interrupts(|| {
        let _ = physical_memory_offset;
        let pair = kpti_root_pair();
        let live_root = edit_root(pair);
        let mapper = OffsetPageTable::new(table_at(live_root), get_phys_offset());
        let mut manager = PageTableManager {
            mapper,
            domain,
            root_phys: live_root,
        };
        let (result, pml4_modified) = f(&mut manager);
        if pml4_modified {
            sync_kpti_user_root(live_root, pair);
        }
        result
    }))
}

/// Outcome of [`PageTableManager::map_single_user_page_existing_pt_no_flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleMapExistingError {
    /// `1..=3` intermediate page-table levels (PT, PD+PT, or PDPT+PD+PT) do not exist yet.
    NeedTables(u8),
    /// A present leaf PTE already exists at this virtual page.
    PageAlreadyMapped,
    /// Virtual address, flags, or parent table entry is invalid or kernel-owned.
    Invalid,
}

impl PageTableManager {
    /// 创建新的页表管理器
    ///
    /// # Safety
    ///
    /// 调用者必须确保物理内存偏移量是正确的
    pub unsafe fn new(physical_memory_offset: VirtAddr) -> Self {
        let _ = physical_memory_offset; // 保持接口兼容
        let phys_offset = get_phys_offset();
        let root_phys = active_root();
        let level_4_table = active_level_4_table(phys_offset);
        let mapper = OffsetPageTable::new(level_4_table, phys_offset);

        PageTableManager {
            mapper,
            domain: PtDomain::KernelShared,
            root_phys,
        }
    }

    /// Issue #109 §1.1 (H3): Enforce lock-domain isolation on every page-table
    /// mutation so a caller holding only a per-AS shard can never mutate shared
    /// kernel high-half mappings (and a `KERNEL_PT_LOCK`-only holder cannot
    /// mutate a live user address space's private lower half).
    #[inline]
    fn assert_domain_allows_mutation(&self, page: Page) {
        let addr = page.start_address().as_u64();
        if addr >= USER_HALF_END {
            assert_eq!(
                self.domain,
                PtDomain::KernelShared,
                "Issue #109 §1.1: high-half page-table mutation ({:#x}) requires KERNEL_PT_LOCK (use with_kernel_manager)",
                addr
            );
        } else if self.domain == PtDomain::KernelShared
            && !is_boot_or_unregistered_root(self.root_phys)
        {
            panic!(
                "Issue #109 §1.1: lower-half user page-table mutation ({:#x}) on root {:#x} requires per-AS lock (use with_current_manager)",
                addr, self.root_phys
            );
        }
    }

    /// Whether `page` is in the lower half and owned by
    /// the kernel in this manager's hierarchy. The user-range operations below
    /// refuse such a page: no syscall may map a user page under, reprotect,
    /// unmap or reclaim the identity map shared with the kernel.
    #[inline]
    fn lower_half_kernel_owned(&mut self, page: Page) -> bool {
        let addr = page.start_address().as_u64();
        let phys_offset = self.mapper.phys_offset().as_u64();
        // The mapper reaches its PML4 through its offset map (`active_level_4_table`).
        let root =
            (self.mapper.level_4_table_mut() as *mut PageTable as u64).wrapping_sub(phys_offset);
        addr < USER_HALF_END
            && classify_user_page(root, addr, &|table, index| {
                read_offset_map_entry(phys_offset, table, index)
            })
            .0 == UserPageAccess::Kernel
    }

    /// How many page tables `map_page` would create for `page` (0-3): `map_to`
    /// allocates one for each empty entry on the walk below the PML4. A huge
    /// leaf, a non-present but used entry or an unreachable table counts as
    /// none, since `map_page` then refuses the page without allocating.
    pub fn missing_tables(&mut self, page: Page) -> usize {
        const PRESENT: u64 = 1;
        const HUGE: u64 = 1 << 7;
        let addr = page.start_address().as_u64();
        let mut table = (self.mapper.level_4_table_mut() as *mut PageTable as u64)
            .wrapping_sub(PHYSICAL_MEMORY_OFFSET);
        for (missing, shift) in [(3usize, 39u32), (2, 30), (1, 21)] {
            let index = ((addr >> shift) & 0x1ff) as usize;
            let Some(entry) = read_direct_map_entry(table, index) else {
                return 0;
            };
            if entry == 0 {
                return missing;
            }
            if entry & PRESENT == 0 || (missing < 3 && entry & HUGE != 0) {
                return 0;
            }
            table = entry & PTE_ADDR_MASK;
        }
        0
    }

    /// Whether a present 1 GiB or 2 MiB leaf maps `page`. A table the direct
    /// map cannot reach counts as one (fail closed).
    fn under_huge_leaf(&mut self, page: Page) -> bool {
        const PRESENT: u64 = 1;
        const HUGE: u64 = 1 << 7;
        let addr = page.start_address().as_u64();
        let mut table = (self.mapper.level_4_table_mut() as *mut PageTable as u64)
            .wrapping_sub(PHYSICAL_MEMORY_OFFSET);
        for (level, shift) in [(4u8, 39u32), (3, 30), (2, 21)] {
            let index = ((addr >> shift) & 0x1ff) as usize;
            let Some(entry) = read_direct_map_entry(table, index) else {
                return true;
            };
            if entry & PRESENT == 0 {
                return false;
            }
            if level < 4 && entry & HUGE != 0 {
                return true;
            }
            table = entry & PTE_ADDR_MASK;
        }
        false
    }

    /// 映射虚拟页到物理帧
    /// Return whether every 4 KiB leaf slot in `[start_page, start_page + count)`
    /// is structurally unused, walking each 2 MiB leaf PT at most once.
    ///
    /// Preserves the exact fail-closed semantics of [`Self::page_slot_is_unused`]:
    /// non-present entries retaining metadata, huge-page parents, invalid frame
    /// addresses, or virtual address overflow return `false`.
    pub fn page_range_slots_unused(&mut self, start_page: Page<Size4KiB>, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        let start_u = start_page.start_address().as_u64();
        let Some(span_bytes) = (count as u64)
            .checked_sub(1)
            .and_then(|n| n.checked_mul(4096))
        else {
            return false;
        };
        if start_u.checked_add(span_bytes).is_none() {
            return false;
        }

        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table_mut();
        let mut remaining = count;
        let mut cur = start_u;

        while remaining > 0 {
            let addr = VirtAddr::new(cur);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());

            let pml4e = &pml4[p4];
            if pml4e.is_unused() {
                let pages_in_p4 = ((512 - p3) * 512 - p2) * 512 - p1;
                let step = remaining.min(pages_in_p4);
                remaining -= step;
                cur = cur.wrapping_add((step as u64) * 4096);
                continue;
            }
            if !pml4e.flags().contains(PageTableFlags::PRESENT)
                || !page_table_frame_address_valid(pml4e.addr().as_u64())
            {
                return false;
            }

            let pdpt =
                unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
            let pdpte = &pdpt[p3];
            if pdpte.is_unused() {
                let pages_in_p3 = (512 - p2) * 512 - p1;
                let step = remaining.min(pages_in_p3);
                remaining -= step;
                cur = cur.wrapping_add((step as u64) * 4096);
                continue;
            }
            let pdpte_flags = pdpte.flags();
            if !pdpte_flags.contains(PageTableFlags::PRESENT)
                || pdpte_flags.contains(PageTableFlags::HUGE_PAGE)
                || !page_table_frame_address_valid(pdpte.addr().as_u64())
            {
                return false;
            }

            let pd =
                unsafe { &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
            let pde = &pd[p2];
            let chunk = remaining.min(512 - p1);
            if pde.is_unused() {
                remaining -= chunk;
                cur = cur.wrapping_add((chunk as u64) * 4096);
                continue;
            }
            let pde_flags = pde.flags();
            if !pde_flags.contains(PageTableFlags::PRESENT)
                || pde_flags.contains(PageTableFlags::HUGE_PAGE)
                || !page_table_frame_address_valid(pde.addr().as_u64())
            {
                return false;
            }

            let pt =
                unsafe { &*(phys_offset.wrapping_add(pde.addr().as_u64()) as *const PageTable) };
            for idx in p1..p1 + chunk {
                if !pt[idx].is_unused() {
                    return false;
                }
            }
            remaining -= chunk;
            cur = cur.wrapping_add((chunk as u64) * 4096);
        }

        true
    }

    /// Map a contiguous range of supervisor-only 4 KiB pages into previously-unused
    /// leaf slots without per-page `invlpg`.
    ///
    /// Walks PML4 -> PDPT -> PD -> PT once per 2 MiB PT chunk instead of once per page.
    /// Newly allocated intermediate tables are zeroed before linking (LEAD-PT-ZERO-LINK-1).
    /// Because every target leaf is verified `is_unused()` (non-present) prior to
    /// writing, x86_64 hardware cannot hold a stale TLB entry for it (Intel SDM Vol. 3A
    /// §4.10.2.3).
    ///
    /// On failure, returns `Err((mapped_pages, err))` where `mapped_pages` is the exact
    /// prefix already installed so callers can run deterministic rollback.
    pub fn map_contiguous_kernel_pages_no_flush(
        &mut self,
        start_page: Page<Size4KiB>,
        start_frame: PhysFrame<Size4KiB>,
        count: usize,
        flags: PageTableFlags,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), (usize, MapError)> {
        if count == 0 {
            return Ok(());
        }
        if !flags.contains(PageTableFlags::PRESENT)
            || flags.contains(PageTableFlags::USER_ACCESSIBLE)
            || flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return Err((0, MapError::InvalidRange));
        }

        let start_u = start_page.start_address().as_u64();
        let phys_start_u = start_frame.start_address().as_u64();
        let Some(span_bytes) = (count as u64)
            .checked_sub(1)
            .and_then(|n| n.checked_mul(4096))
        else {
            return Err((0, MapError::InvalidRange));
        };
        let Some(last_u) = start_u.checked_add(span_bytes) else {
            return Err((0, MapError::InvalidRange));
        };
        if phys_start_u.checked_add(span_bytes).is_none() {
            return Err((0, MapError::InvalidRange));
        }
        let last_page = Page::containing_address(VirtAddr::new(last_u));
        self.assert_domain_allows_mutation(start_page);
        self.assert_domain_allows_mutation(last_page);
        if start_u < USER_HALF_END || last_u < USER_HALF_END {
            return Err((0, MapError::KernelOwned));
        }

        let parent_flags = flags & (PageTableFlags::PRESENT | PageTableFlags::WRITABLE);
        let phys_offset = self.mapper.phys_offset();
        let mut zeroed_alloc = ZeroedTableFrames {
            inner: frame_allocator,
            phys_offset,
        };
        let pml4 = self.mapper.level_4_table_mut();

        #[inline]
        fn ensure_child_table<'a, A: FrameAllocator<Size4KiB>>(
            entry: &mut PageTableEntry,
            parent_flags: PageTableFlags,
            alloc: &mut ZeroedTableFrames<'_, A>,
        ) -> Result<&'a mut PageTable, MapError> {
            let phys_offset = alloc.phys_offset.as_u64();
            if entry.is_unused() {
                let frame = alloc
                    .allocate_frame()
                    .ok_or(MapError::FrameAllocationFailed)?;
                entry.set_frame(frame, parent_flags);
                // SAFETY: `ZeroedTableFrames` zeroed the fresh offset-mapped frame.
                return Ok(unsafe {
                    &mut *(phys_offset.wrapping_add(frame.start_address().as_u64())
                        as *mut PageTable)
                });
            }
            let ef = entry.flags();
            if !ef.contains(PageTableFlags::PRESENT) {
                return Err(MapError::PageAlreadyMapped);
            }
            if ef.contains(PageTableFlags::HUGE_PAGE) {
                return Err(MapError::ParentEntryHugePage);
            }
            if !page_table_frame_address_valid(entry.addr().as_u64()) {
                return Err(MapError::InvalidRange);
            }
            if !ef.contains(parent_flags) {
                entry.set_addr(entry.addr(), ef | parent_flags);
            }
            // SAFETY: caller holds `KERNEL_PT_LOCK`; address validated above.
            Ok(
                unsafe {
                    &mut *(phys_offset.wrapping_add(entry.addr().as_u64()) as *mut PageTable)
                },
            )
        }

        let mut mapped = 0usize;
        let mut cur_v = start_u;
        let mut cur_p = phys_start_u;
        let leaf_bits = flags.bits();

        while mapped < count {
            let addr = VirtAddr::new(cur_v);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());

            let pdpt = ensure_child_table(&mut pml4[p4], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, e))?;
            let pd = ensure_child_table(&mut pdpt[p3], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, e))?;
            let pt = ensure_child_table(&mut pd[p2], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, e))?;

            let chunk = (count - mapped).min(512 - p1);
            for offset in 0..chunk {
                let slot = &mut pt[p1 + offset];
                if !slot.is_unused() {
                    return Err((mapped, MapError::PageAlreadyMapped));
                }
                const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
                const _: () = assert!(core::mem::align_of::<PageTableEntry>() >= 8);
                let atomic_slot = unsafe { &*(slot as *mut PageTableEntry).cast::<AtomicU64>() };
                atomic_slot.store(cur_p | leaf_bits, Ordering::Release);
                mapped += 1;
                cur_v = cur_v.wrapping_add(4096);
                cur_p = cur_p.wrapping_add(4096);
            }
        }

        Ok(())
    }

    /// Map `count` contiguous 4 KiB user pages starting at `start_page` into fresh
    /// unused PTEs in a single 4-level walk per 2 MiB PT without local `invlpg`.
    ///
    /// Designed for populating a newly-created, private user address space during
    /// `execve` ELF segment and initial-stack loading:
    /// - Enforces lower-half user bounds (`< USER_HALF_END`), rejects supervisor
    ///   (identity-map) intermediate entries (`MapError::KernelOwned`), rejects huge
    ///   leaves (`MapError::ParentEntryHugePage`), installs final `P|W|U` parent
    ///   flags (LEAD-KPTI-PML4-1), and zero-initializes new table frames
    ///   (LEAD-PT-ZERO-LINK-1).
    /// - Calls `next_leaf(index)` ONLY after confirming the target PT slot is unused
    ///   so mapping errors never leak a callback-allocated frame.
    /// - Returns `Err((mapped, err))` with the exact installed prefix length on any
    ///   error so callers can run deterministic rollback.
    pub fn map_user_pages_with_fn_no_flush<E>(
        &mut self,
        start_page: Page<Size4KiB>,
        count: usize,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
        mut next_leaf: impl FnMut(usize) -> Result<(PhysFrame<Size4KiB>, PageTableFlags), E>,
    ) -> Result<(), (usize, Result<MapError, E>)> {
        self.map_user_pages_with_fn_rmap_no_flush(start_page, count, frame_allocator, |idx| {
            next_leaf(idx).map(|(frame, flags)| (frame, flags, crate::rmap::RMAP_FLAG_ANON))
        })
    }

    /// Per-leaf `rmap`-aware counterpart to [`Self::map_user_pages_with_fn_no_flush`].
    ///
    /// Each callback result supplies `(frame, leaf_flags, rmap_flags)`. When
    /// `rmap_flags != 0`, the leaf is registered in the global physical reverse
    /// map with that exact classification (e.g. `RMAP_FLAG_FILE` for borrowed
    /// `SharedExecFrames` text pages vs `RMAP_FLAG_ANON` for private/stack pages).
    pub fn map_user_pages_with_fn_rmap_no_flush<E>(
        &mut self,
        start_page: Page<Size4KiB>,
        count: usize,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
        mut next_leaf: impl FnMut(usize) -> Result<(PhysFrame<Size4KiB>, PageTableFlags, u8), E>,
    ) -> Result<(), (usize, Result<MapError, E>)> {
        if count == 0 {
            return Ok(());
        }
        let start_u = start_page.start_address().as_u64();
        let Some(span_bytes) = (count as u64)
            .checked_sub(1)
            .and_then(|n| n.checked_mul(4096))
        else {
            return Err((0, Ok(MapError::InvalidRange)));
        };
        let Some(last_u) = start_u.checked_add(span_bytes) else {
            return Err((0, Ok(MapError::InvalidRange)));
        };
        if start_u >= USER_HALF_END || last_u >= USER_HALF_END {
            return Err((0, Ok(MapError::KernelOwned)));
        }
        let last_page = Page::containing_address(VirtAddr::new(last_u));
        self.assert_domain_allows_mutation(start_page);
        self.assert_domain_allows_mutation(last_page);

        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let phys_offset = self.mapper.phys_offset();
        let mut zeroed_alloc = ZeroedTableFrames {
            inner: frame_allocator,
            phys_offset,
        };
        let pml4 = self.mapper.level_4_table_mut();

        #[inline]
        fn ensure_user_child_table<'a, A: FrameAllocator<Size4KiB>>(
            entry: &mut PageTableEntry,
            parent_flags: PageTableFlags,
            alloc: &mut ZeroedTableFrames<'_, A>,
        ) -> Result<&'a mut PageTable, MapError> {
            let phys_offset = alloc.phys_offset.as_u64();
            if entry.is_unused() {
                let frame = alloc
                    .allocate_frame()
                    .ok_or(MapError::FrameAllocationFailed)?;
                entry.set_frame(frame, parent_flags);
                // SAFETY: `ZeroedTableFrames` zeroed the fresh offset-mapped frame.
                return Ok(unsafe {
                    &mut *(phys_offset.wrapping_add(frame.start_address().as_u64())
                        as *mut PageTable)
                });
            }
            let ef = entry.flags();
            if !ef.contains(PageTableFlags::PRESENT) {
                return Err(MapError::PageAlreadyMapped);
            }
            if !ef.contains(PageTableFlags::USER_ACCESSIBLE) {
                return Err(MapError::KernelOwned);
            }
            if ef.contains(PageTableFlags::HUGE_PAGE) {
                return Err(MapError::ParentEntryHugePage);
            }
            if !page_table_frame_address_valid(entry.addr().as_u64()) {
                return Err(MapError::InvalidRange);
            }
            if !ef.contains(parent_flags) {
                entry.set_addr(entry.addr(), ef | parent_flags);
            }
            // SAFETY: address validated above and caller holds AS PT lock.
            Ok(
                unsafe {
                    &mut *(phys_offset.wrapping_add(entry.addr().as_u64()) as *mut PageTable)
                },
            )
        }

        let mut mapped = 0usize;
        let mut cur_v = start_u;

        while mapped < count {
            let addr = VirtAddr::new(cur_v);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());

            let pdpt = ensure_user_child_table(&mut pml4[p4], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, Ok(e)))?;
            let pd = ensure_user_child_table(&mut pdpt[p3], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, Ok(e)))?;
            let pt = ensure_user_child_table(&mut pd[p2], parent_flags, &mut zeroed_alloc)
                .map_err(|e| (mapped, Ok(e)))?;

            let chunk = (count - mapped).min(512 - p1);
            for offset in 0..chunk {
                let slot = &mut pt[p1 + offset];
                if !slot.is_unused() {
                    return Err((mapped, Ok(MapError::PageAlreadyMapped)));
                }
                let (frame, leaf_flags, rmap_flags) =
                    next_leaf(mapped).map_err(|e| (mapped, Err(e)))?;
                debug_assert!(
                    leaf_flags.contains(PageTableFlags::PRESENT)
                        && leaf_flags.contains(PageTableFlags::USER_ACCESSIBLE)
                        && !leaf_flags.contains(PageTableFlags::HUGE_PAGE)
                );
                const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
                const _: () = assert!(core::mem::align_of::<PageTableEntry>() >= 8);
                let atomic_slot = unsafe { &*(slot as *mut PageTableEntry).cast::<AtomicU64>() };
                atomic_slot.store(
                    frame.start_address().as_u64() | leaf_flags.bits(),
                    Ordering::Release,
                );
                if rmap_flags != 0 {
                    let _ = crate::rmap::rmap_add(
                        frame.start_address().as_u64(),
                        self.root_phys,
                        cur_v as usize,
                        rmap_flags,
                    );
                }
                mapped += 1;
                cur_v = cur_v.wrapping_add(4096);
            }
        }

        Ok(())
    }

    /// Prevalidate and clear a contiguous range of 4 KiB leaves in one walk per 2 MiB PT,
    /// without local `invlpg` (caller must ensure cross-CPU TLB invalidation before reuse).
    ///
    /// Phase 1 validates every leaf against `expected_start_frame + i * 4 KiB` without
    /// modifying any PTE. Phase 2 clears the validated leaves in reverse order.
    pub fn verify_and_unmap_contiguous_4k_no_flush(
        &mut self,
        start_page: Page<Size4KiB>,
        expected_start_frame: PhysFrame<Size4KiB>,
        count: usize,
    ) -> ContiguousUnmapOutcome {
        if count == 0 {
            return ContiguousUnmapOutcome::Verified;
        }
        let start_u = start_page.start_address().as_u64();
        let phys_start_u = expected_start_frame.start_address().as_u64();
        let Some(span_bytes) = (count as u64)
            .checked_sub(1)
            .and_then(|n| n.checked_mul(4096))
        else {
            return ContiguousUnmapOutcome::PrecheckFailed;
        };
        let Some(last_u) = start_u.checked_add(span_bytes) else {
            return ContiguousUnmapOutcome::PrecheckFailed;
        };
        if phys_start_u.checked_add(span_bytes).is_none() {
            return ContiguousUnmapOutcome::PrecheckFailed;
        }
        let last_page = Page::containing_address(VirtAddr::new(last_u));
        self.assert_domain_allows_mutation(start_page);
        self.assert_domain_allows_mutation(last_page);
        if self.lower_half_kernel_owned(start_page) || self.lower_half_kernel_owned(last_page) {
            return ContiguousUnmapOutcome::PrecheckFailed;
        }

        // Fast path covers any range spanning at most 2 leaf PTs (up to 2 MiB, e.g. all
        // kernel stacks even when straddling a 2 MiB boundary) with zero heap allocation.
        #[derive(Clone, Copy)]
        struct PtSpan {
            pt: *mut PageTable,
            p1_start: usize,
            len: usize,
            phys_start: u64,
            va_start: u64,
        }
        let mut spans = [PtSpan {
            pt: core::ptr::null_mut(),
            p1_start: 0,
            len: 0,
            phys_start: 0,
            va_start: 0,
        }; 2];
        let mut span_count = 0usize;

        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table_mut();
        let mut checked = 0usize;
        let mut cur_v = start_u;
        let mut cur_p = phys_start_u;

        // Phase 1: read-only prevalidation across all `count` leaves.
        while checked < count {
            let addr = VirtAddr::new(cur_v);
            let pml4e = &pml4[usize::from(addr.p4_index())];
            if !pml4e.flags().contains(PageTableFlags::PRESENT)
                || !page_table_frame_address_valid(pml4e.addr().as_u64())
            {
                return ContiguousUnmapOutcome::PrecheckFailed;
            }
            let pdpt =
                unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
            let pdpte = &pdpt[usize::from(addr.p3_index())];
            let pdpte_flags = pdpte.flags();
            if !pdpte_flags.contains(PageTableFlags::PRESENT)
                || pdpte_flags.contains(PageTableFlags::HUGE_PAGE)
                || !page_table_frame_address_valid(pdpte.addr().as_u64())
            {
                return ContiguousUnmapOutcome::PrecheckFailed;
            }
            let pd =
                unsafe { &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
            let pde = &pd[usize::from(addr.p2_index())];
            let pde_flags = pde.flags();
            if !pde_flags.contains(PageTableFlags::PRESENT)
                || pde_flags.contains(PageTableFlags::HUGE_PAGE)
                || !page_table_frame_address_valid(pde.addr().as_u64())
            {
                return ContiguousUnmapOutcome::PrecheckFailed;
            }
            let pt_ptr = phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable;
            let pt = unsafe { &*pt_ptr };
            let p1 = usize::from(addr.p1_index());
            let chunk = (count - checked).min(512 - p1);
            let chunk_phys_start = cur_p;

            for offset in 0..chunk {
                let entry = &pt[p1 + offset];
                if !entry.flags().contains(PageTableFlags::PRESENT)
                    || entry.addr().as_u64() != cur_p
                {
                    return ContiguousUnmapOutcome::PrecheckFailed;
                }
                cur_p = cur_p.wrapping_add(4096);
            }

            if span_count < spans.len() {
                spans[span_count] = PtSpan {
                    pt: pt_ptr,
                    p1_start: p1,
                    len: chunk,
                    phys_start: chunk_phys_start,
                    va_start: cur_v,
                };
            }
            span_count += 1;
            checked += chunk;
            cur_v = cur_v.wrapping_add((chunk as u64) * 4096);
        }

        // Phase 2: clear validated leaves in reverse order with zero local invlpg.
        let mut cleared = 0usize;
        let mut matched = 0usize;
        if span_count <= spans.len() {
            for s in (0..span_count).rev() {
                let span = spans[s];
                let pt = unsafe { &mut *span.pt };
                for offset in (0..span.len).rev() {
                    let expected = span.phys_start + (offset as u64) * 4096;
                    let entry = &mut pt[span.p1_start + offset];
                    let actual_flags = entry.flags();
                    let actual_phys = entry.addr().as_u64();
                    if !actual_flags.contains(PageTableFlags::PRESENT) {
                        return ContiguousUnmapOutcome::PartialMismatch { cleared, matched };
                    }
                    const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
                    const _: () = assert!(core::mem::align_of::<PageTableEntry>() >= 8);
                    let atomic_slot =
                        unsafe { &*(entry as *mut PageTableEntry).cast::<AtomicU64>() };
                    atomic_slot.store(0, Ordering::Release);
                    if start_u < USER_HALF_END
                        && actual_flags.contains(PageTableFlags::USER_ACCESSIBLE)
                    {
                        let va = span.va_start + (offset as u64) * 4096;
                        let _ =
                            crate::rmap::rmap_remove_pte(actual_phys, self.root_phys, va as usize);
                    }
                    cleared += 1;
                    if actual_phys == expected {
                        matched += 1;
                    } else {
                        return ContiguousUnmapOutcome::PartialMismatch { cleared, matched };
                    }
                }
            }
        } else {
            // General fallback for ranges spanning >2 leaf PTs (>2 MiB).
            for index in (0..count).rev() {
                let page = Page::containing_address(VirtAddr::new(start_u + (index as u64) * 4096));
                let expected = PhysFrame::containing_address(PhysAddr::new(
                    phys_start_u + (index as u64) * 4096,
                ));
                match self.unmap_page(page) {
                    Ok(actual) => {
                        cleared += 1;
                        if actual == expected {
                            matched += 1;
                        } else {
                            return ContiguousUnmapOutcome::PartialMismatch { cleared, matched };
                        }
                    }
                    Err(_) => {
                        return ContiguousUnmapOutcome::PartialMismatch { cleared, matched };
                    }
                }
            }
        }

        debug_assert_eq!(cleared, count);
        debug_assert_eq!(matched, count);
        ContiguousUnmapOutcome::Verified
    }

    /// Resolve one present 4 KiB leaf in a single 4-level walk for atomic in-place
    /// inspection and replacement (e.g. CoW page fault handling).
    ///
    /// Enforces domain mutation checks and rejects lower-half kernel-owned mappings,
    /// huge parents, and invalid intermediate frame addresses.
    /// Physical address of this address space's root PML4 frame.
    #[inline]
    pub fn root_phys(&self) -> u64 {
        self.root_phys
    }

    pub fn lookup_present_leaf_mut(
        &mut self,
        page: Page<Size4KiB>,
    ) -> Result<PresentLeafMut<'_>, ReplacePageError> {
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(ReplacePageError::KernelOwned);
        }
        let addr = page.start_address();
        let phys_offset = self.mapper.phys_offset().as_u64();
        let mut table = self.mapper.level_4_table_mut();
        for index in [addr.p4_index(), addr.p3_index(), addr.p2_index()] {
            let entry = &table[index];
            if !entry.flags().contains(PageTableFlags::PRESENT) {
                return Err(ReplacePageError::PageNotMapped);
            }
            if entry.flags().contains(PageTableFlags::HUGE_PAGE) {
                return Err(ReplacePageError::ParentEntryHugePage);
            }
            if !page_table_frame_address_valid(entry.addr().as_u64()) {
                return Err(ReplacePageError::InvalidFrameAddress);
            }
            // SAFETY: AS PT lock protects this present, offset-mapped table.
            table = unsafe {
                &mut *(phys_offset.wrapping_add(entry.addr().as_u64()) as *mut PageTable)
            };
        }
        let entry = &mut table[addr.p1_index()];
        if !entry.flags().contains(PageTableFlags::PRESENT) {
            return Err(ReplacePageError::PageNotMapped);
        }
        Ok(PresentLeafMut {
            entry,
            root_phys: self.root_phys,
            virt_addr: addr.as_u64(),
        })
    }

    /// Atomically set `PageTableFlags::DIRTY` on an already-present 4 KiB or
    /// 2 MiB user leaf covering `page_va` after writing to its physical frame
    /// through the kernel direct map (preserving `msync`/unmap writeback
    /// dirty-tracking without disturbing hardware `ACCESSED` updates).
    pub fn mark_present_leaf_dirty(&mut self, page_va: VirtAddr) -> bool {
        let addr = page_va.as_u64();
        if addr >= USER_HALF_END {
            return false;
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let mut table = self.mapper.level_4_table_mut();
        for (level, index) in [
            (4u8, page_va.p4_index()),
            (3u8, page_va.p3_index()),
            (2u8, page_va.p2_index()),
        ] {
            let entry = &mut table[index];
            let flags = entry.flags();
            if !flags.contains(PageTableFlags::PRESENT) {
                return false;
            }
            if flags.contains(PageTableFlags::HUGE_PAGE) {
                if level == 2 && flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                    let slot = unsafe { &*(entry as *mut PageTableEntry).cast::<AtomicU64>() };
                    slot.fetch_or(PageTableFlags::DIRTY.bits(), Ordering::Release);
                    return true;
                }
                return false;
            }
            if !page_table_frame_address_valid(entry.addr().as_u64()) {
                return false;
            }
            // SAFETY: AS PT lock protects this present, offset-mapped table.
            table = unsafe {
                &mut *(phys_offset.wrapping_add(entry.addr().as_u64()) as *mut PageTable)
            };
        }
        let entry = &mut table[page_va.p1_index()];
        let flags = entry.flags();
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
            return false;
        }
        let slot = unsafe { &*(entry as *mut PageTableEntry).cast::<AtomicU64>() };
        slot.fetch_or(PageTableFlags::DIRTY.bits(), Ordering::Release);
        true
    }

    /// Return whether the exact 4 KiB leaf slot is structurally unused.
    ///
    /// Unlike `translate_addr`, this treats a non-present PTE that still
    /// contains flags or a physical address as occupied. Mapping over such an
    /// entry would discard hidden ownership metadata or make rollback reason
    /// about a leaf it did not create.
    pub fn page_slot_is_unused(&mut self, page: Page<Size4KiB>) -> bool {
        let addr = page.start_address();
        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[usize::from(addr.p4_index())];
        if pml4e.is_unused() {
            return true;
        }
        if !pml4e.flags().contains(PageTableFlags::PRESENT) {
            return false;
        }

        let pdpt = unsafe { &*phys_to_virt(pml4e.addr()).as_ptr::<PageTable>() };
        let pdpte = &pdpt[usize::from(addr.p3_index())];
        if pdpte.is_unused() {
            return true;
        }
        let pdpte_flags = pdpte.flags();
        if !pdpte_flags.contains(PageTableFlags::PRESENT)
            || pdpte_flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return false;
        }

        let pd = unsafe { &*phys_to_virt(pdpte.addr()).as_ptr::<PageTable>() };
        let pde = &pd[usize::from(addr.p2_index())];
        if pde.is_unused() {
            return true;
        }
        let pde_flags = pde.flags();
        if !pde_flags.contains(PageTableFlags::PRESENT)
            || pde_flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return false;
        }

        let pt = unsafe { &*phys_to_virt(pde.addr()).as_ptr::<PageTable>() };
        pt[usize::from(addr.p1_index())].is_unused()
    }

    /// Return whether the complete 512 GiB PML4 slot containing `addr` is
    /// structurally unused.
    ///
    /// This is stronger than [`Self::page_slot_is_unused`]: a vacant leaf in an
    /// already-populated hierarchy is not sufficient for tests or transactions
    /// that need a deterministic number of intermediate-table allocations.
    /// `PageTableEntry::is_unused` also rejects non-present entries that retain
    /// flags or an address, so callers never overwrite hidden ownership state.
    pub fn pml4_slot_is_unused(&mut self, addr: VirtAddr) -> bool {
        let pml4 = self.mapper.level_4_table_mut();
        pml4[usize::from(addr.p4_index())].is_unused()
    }

    /// Translate one exact 4 KiB page. Huge-parent mappings are rejected.
    #[inline]
    pub fn translate_page_4k(&self, page: Page<Size4KiB>) -> Option<PhysFrame<Size4KiB>> {
        let frame = self.mapper.translate_page(page).ok()?;
        if frame.start_address().as_u64() == 0
            && self.read_raw_user_pte(page.start_address()) == Some(MOVE_RESERVATION)
        {
            return None;
        }
        Some(frame)
    }

    pub fn map_page(
        &mut self,
        page: Page,
        frame: PhysFrame,
        flags: PageTableFlags,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), MapError> {
        self.map_page_with_rmap_flags(
            page,
            frame,
            flags,
            crate::rmap::RMAP_FLAG_ANON,
            frame_allocator,
        )
    }

    /// Map a single 4 KiB page while recording explicit reverse-mapping
    /// classification flags (`RMAP_FLAG_ANON`, `RMAP_FLAG_FILE`, `RMAP_FLAG_SHARED`)
    /// for lower-half user mappings.
    pub fn map_page_with_rmap_flags(
        &mut self,
        page: Page,
        frame: PhysFrame,
        flags: PageTableFlags,
        rmap_flags: u8,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), MapError> {
        use x86_64::structures::paging::mapper::MapToError;

        self.assert_domain_allows_mutation(page);

        // `map_to` ORs the leaf's flags into every existing parent
        // entry before it checks for a huge page, so a map under the identity
        // map would make its supervisor entries (or a 2 MiB leaf) user-accessible
        // or writable, and could install the leaf into a page table shared with
        // the kernel. Every legitimate caller maps user pages outside it or
        // kernel pages in the higher half; the hardening code edits the
        // identity map's entries directly.
        if self.lower_half_kernel_owned(page) {
            return Err(MapError::KernelOwned);
        }

        // LEAD-KPTI-PML4-1 FIX: a lower-half user page's parents are created
        // final (P|W|U; the leaf decides access, as on Linux). `map_to` ORs the
        // leaf's W/U into an existing parent instead, and a read-only page
        // followed by a writable one in the same 512 GiB slot then changed a
        // PML4 entry the KPTI user root holds a copy of, and that other CPUs
        // may cache.
        let mut parent_flags = flags
            & (PageTableFlags::PRESENT
                | PageTableFlags::WRITABLE
                | PageTableFlags::USER_ACCESSIBLE);
        if page.start_address().as_u64() < USER_HALF_END
            && flags.contains(PageTableFlags::USER_ACCESSIBLE)
        {
            // `map_to` ORs the parent flags into a huge leaf before it reports
            // `ParentEntryHugePage`; with W forced, that would make a read-only
            // huge leaf writable. Refuse first.
            if self.under_huge_leaf(page) {
                return Err(MapError::ParentEntryHugePage);
            }
            parent_flags = PageTableFlags::PRESENT
                | PageTableFlags::WRITABLE
                | PageTableFlags::USER_ACCESSIBLE;
        }

        // LEAD-PT-ZERO-LINK-1 FIX: tables are zeroed before `map_to` links them.
        let mut frame_allocator = ZeroedTableFrames {
            inner: frame_allocator,
            phys_offset: self.mapper.phys_offset(),
        };
        unsafe {
            self.mapper
                .map_to_with_table_flags(page, frame, flags, parent_flags, &mut frame_allocator)
                .map_err(|e| match e {
                    MapToError::FrameAllocationFailed => MapError::FrameAllocationFailed,
                    MapToError::ParentEntryHugePage => MapError::ParentEntryHugePage,
                    MapToError::PageAlreadyMapped(_) => MapError::PageAlreadyMapped,
                })?
                .ignore();
            crate::tlb_shootdown::flush_page_local(page.start_address());
        }

        if rmap_flags != 0
            && page.start_address().as_u64() < USER_HALF_END
            && flags.contains(PageTableFlags::USER_ACCESSIBLE)
        {
            let _ = crate::rmap::rmap_add(
                frame.start_address().as_u64(),
                self.root_phys,
                page.start_address().as_u64() as usize,
                rmap_flags,
            );
        }

        Ok(())
    }

    /// Fast single-pass 4-level walk mapping ONE user 4 KiB page into an
    /// already-existing leaf PT without allocating intermediate tables or
    /// issuing `invlpg` (non-present PTEs are never cached in TLB).
    ///
    /// Designed for the 511/512 common case of demand anonymous `#PF`.
    /// Returns `Ok(pml4_modified)` where `pml4_modified` is `true` only if the
    /// lower-half PML4 entry's permission bits were upgraded.
    #[inline]
    pub fn map_single_user_page_existing_pt_no_flush(
        &mut self,
        page: Page<Size4KiB>,
        frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
    ) -> Result<bool, SingleMapExistingError> {
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return Err(SingleMapExistingError::Invalid);
        }
        let virt_u = page.start_address().as_u64();
        if virt_u >= USER_HALF_END {
            return Err(SingleMapExistingError::Invalid);
        }
        self.assert_domain_allows_mutation(page);

        let phys_offset_u = self.mapper.phys_offset().as_u64();
        let addr = VirtAddr::new(virt_u);
        let p4 = usize::from(addr.p4_index());
        let p3 = usize::from(addr.p3_index());
        let p2 = usize::from(addr.p2_index());
        let p1 = usize::from(addr.p1_index());

        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &mut pml4[p4];
        if pml4e.is_unused() {
            return Err(SingleMapExistingError::NeedTables(3));
        }
        let f4 = pml4e.flags();
        if !f4.contains(PageTableFlags::PRESENT) {
            return Err(SingleMapExistingError::PageAlreadyMapped);
        }
        if !f4.contains(PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return Err(SingleMapExistingError::Invalid);
        }
        let mut pml4_modified = false;
        if !f4.contains(parent_flags) {
            pml4e.set_addr(pml4e.addr(), f4 | parent_flags);
            pml4_modified = true;
        }

        // SAFETY: caller holds AS PT_LOCK; parent presence/address validated above.
        let pdpt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable) };
        let pdpte = &mut pdpt[p3];
        if pdpte.is_unused() {
            return Err(SingleMapExistingError::NeedTables(2));
        }
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT) || f3.contains(PageTableFlags::HUGE_PAGE) {
            return Err(SingleMapExistingError::PageAlreadyMapped);
        }
        if !f3.contains(PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return Err(SingleMapExistingError::Invalid);
        }
        if !f3.contains(parent_flags) {
            pdpte.set_addr(pdpte.addr(), f3 | parent_flags);
        }

        // SAFETY: caller holds AS PT_LOCK; parent presence/address validated above.
        let pd =
            unsafe { &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable) };
        let pde = &mut pd[p2];
        if pde.is_unused() {
            return Err(SingleMapExistingError::NeedTables(1));
        }
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT) || f2.contains(PageTableFlags::HUGE_PAGE) {
            return Err(SingleMapExistingError::PageAlreadyMapped);
        }
        if !f2.contains(PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return Err(SingleMapExistingError::Invalid);
        }
        if !f2.contains(parent_flags) {
            pde.set_addr(pde.addr(), f2 | parent_flags);
        }

        // SAFETY: caller holds AS PT_LOCK; parent presence/address validated above.
        let pt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pde.addr().as_u64()) as *mut PageTable) };
        let pte = &mut pt[p1];
        if !pte.is_unused() {
            return Err(SingleMapExistingError::PageAlreadyMapped);
        }
        pte.set_addr(frame.start_address(), flags);
        let _ = crate::rmap::rmap_add(
            frame.start_address().as_u64(),
            self.root_phys,
            virt_u as usize,
            crate::rmap::RMAP_FLAG_ANON,
        );
        Ok(pml4_modified)
    }

    /// Map ONE user 4 KiB page using caller-supplied **pre-zeroed** intermediate
    /// table frames (from `try_alloc_zeroed_order0_nonblocking()`) without
    /// re-zeroing those frames or taking the global buddy lock.
    ///
    /// # Safety
    /// Every `Some(frame)` in `table_pool` MUST be an exclusively owned, 100%
    /// zero-filled 4 KiB physical frame.
    ///
    /// On success, records each linked table frame in `used_out` (consuming it
    /// from `table_pool`) and returns the number of table frames linked (`0..=3`).
    /// On failure, no intermediate table frame is left linked (atomic pre-check).
    pub unsafe fn map_single_user_page_with_prezeroed_tables_no_flush(
        &mut self,
        page: Page<Size4KiB>,
        frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
        table_pool: &mut [Option<PhysFrame<Size4KiB>>; 3],
        used_out: &mut [Option<PhysFrame<Size4KiB>>; 3],
    ) -> Result<(usize, bool), MapError> {
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return Err(MapError::InvalidRange);
        }
        let virt_u = page.start_address().as_u64();
        if virt_u >= USER_HALF_END {
            return Err(MapError::KernelOwned);
        }
        self.assert_domain_allows_mutation(page);

        let phys_offset_u = self.mapper.phys_offset().as_u64();
        let addr = VirtAddr::new(virt_u);
        let p4 = usize::from(addr.p4_index());
        let p3 = usize::from(addr.p3_index());
        let p2 = usize::from(addr.p2_index());
        let p1 = usize::from(addr.p1_index());

        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        let pml4 = self.mapper.level_4_table_mut();

        // Pre-validate existing parents and exact missing table count BEFORE
        // linking any table frame, so failure never leaves a partial table linked.
        let missing = {
            let pml4e = &pml4[p4];
            if pml4e.is_unused() {
                3usize
            } else {
                let f4 = pml4e.flags();
                if !f4.contains(PageTableFlags::PRESENT) {
                    return Err(MapError::PageAlreadyMapped);
                }
                if !f4.contains(PageTableFlags::USER_ACCESSIBLE) {
                    return Err(MapError::KernelOwned);
                }
                if !page_table_frame_address_valid(pml4e.addr().as_u64()) {
                    return Err(MapError::InvalidRange);
                }
                let pdpt =
                    &*(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *const PageTable);
                let pdpte = &pdpt[p3];
                if pdpte.is_unused() {
                    2usize
                } else {
                    let f3 = pdpte.flags();
                    if !f3.contains(PageTableFlags::PRESENT)
                        || f3.contains(PageTableFlags::HUGE_PAGE)
                    {
                        return Err(MapError::PageAlreadyMapped);
                    }
                    if !f3.contains(PageTableFlags::USER_ACCESSIBLE) {
                        return Err(MapError::KernelOwned);
                    }
                    if !page_table_frame_address_valid(pdpte.addr().as_u64()) {
                        return Err(MapError::InvalidRange);
                    }
                    let pd =
                        &*(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *const PageTable);
                    let pde = &pd[p2];
                    if pde.is_unused() {
                        1usize
                    } else {
                        let f2 = pde.flags();
                        if !f2.contains(PageTableFlags::PRESENT)
                            || f2.contains(PageTableFlags::HUGE_PAGE)
                        {
                            return Err(MapError::PageAlreadyMapped);
                        }
                        if !f2.contains(PageTableFlags::USER_ACCESSIBLE) {
                            return Err(MapError::KernelOwned);
                        }
                        if !page_table_frame_address_valid(pde.addr().as_u64()) {
                            return Err(MapError::InvalidRange);
                        }
                        let pt =
                            &*(phys_offset_u.wrapping_add(pde.addr().as_u64()) as *const PageTable);
                        if !pt[p1].is_unused() {
                            return Err(MapError::PageAlreadyMapped);
                        }
                        0usize
                    }
                }
            }
        };

        let avail = table_pool.iter().filter(|f| f.is_some()).count();
        if missing > avail {
            return Err(MapError::FrameAllocationFailed);
        }

        let mut used = 0usize;
        let mut take_table = || -> PhysFrame<Size4KiB> {
            for slot in table_pool.iter_mut() {
                if let Some(f) = slot.take() {
                    debug_assert!({
                        let ptr =
                            phys_offset_u.wrapping_add(f.start_address().as_u64()) as *const u64;
                        (0..512).all(|i| *ptr.add(i) == 0)
                    });
                    used_out[used] = Some(f);
                    used += 1;
                    return f;
                }
            }
            unreachable!("pre-validated table_pool count")
        };

        let mut pml4_modified = false;
        let pml4e = &mut pml4[p4];
        let pdpt = if pml4e.is_unused() {
            let f = take_table();
            pml4e.set_frame(f, parent_flags);
            pml4_modified = true;
            &mut *(phys_offset_u.wrapping_add(f.start_address().as_u64()) as *mut PageTable)
        } else {
            let ef = pml4e.flags();
            if !ef.contains(parent_flags) {
                pml4e.set_addr(pml4e.addr(), ef | parent_flags);
                pml4_modified = true;
            }
            &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable)
        };

        let pdpte = &mut pdpt[p3];
        let pd = if pdpte.is_unused() {
            let f = take_table();
            pdpte.set_frame(f, parent_flags);
            &mut *(phys_offset_u.wrapping_add(f.start_address().as_u64()) as *mut PageTable)
        } else {
            let ef = pdpte.flags();
            if !ef.contains(parent_flags) {
                pdpte.set_addr(pdpte.addr(), ef | parent_flags);
            }
            &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable)
        };

        let pde = &mut pd[p2];
        let pt = if pde.is_unused() {
            let f = take_table();
            pde.set_frame(f, parent_flags);
            &mut *(phys_offset_u.wrapping_add(f.start_address().as_u64()) as *mut PageTable)
        } else {
            let ef = pde.flags();
            if !ef.contains(parent_flags) {
                pde.set_addr(pde.addr(), ef | parent_flags);
            }
            &mut *(phys_offset_u.wrapping_add(pde.addr().as_u64()) as *mut PageTable)
        };

        pt[p1].set_addr(frame.start_address(), flags);
        let _ = crate::rmap::rmap_add(
            frame.start_address().as_u64(),
            self.root_phys,
            virt_u as usize,
            crate::rmap::RMAP_FLAG_ANON,
        );
        Ok((used, pml4_modified))
    }

    /// Map a contiguous range of fresh lower-half user 4 KiB pages to `frames`
    /// in a single 4-level walk per 2 MiB PT, without per-page `invlpg`.
    ///
    /// Preserves every security and rollback invariant of [`Self::map_page`]:
    /// - R192-2: refuses any supervisor-owned lower-half entry (`KernelOwned`)
    ///   and any 1 GiB / 2 MiB huge-page parent (`ParentEntryHugePage`).
    /// - LEAD-KPTI-PML4-1: creates lower-half parent entries with final
    ///   `PRESENT | WRITABLE | USER_ACCESSIBLE` flags.
    /// - LEAD-PT-ZERO-LINK-1: zeroes every newly allocated table frame before
    ///   linking it (`ZeroedTableFrames`).
    /// - R192-RES-2: checks missing table count against `available_tables`
    ///   before linking any table for a 2 MiB span, returning
    ///   `BatchMapUserError::Starved` with zero partially linked empty tables.
    /// - Skips per-page `invlpg` because x86_64 never caches non-present PTEs
    ///   in the TLB (Intel SDM Vol. 3A §4.10.2.3) and every target slot is
    ///   verified unused before publishing with an atomic `Release` store.
    pub fn map_user_pages_no_flush(
        &mut self,
        start_page: Page<Size4KiB>,
        frames: &[PhysFrame<Size4KiB>],
        flags: PageTableFlags,
        available_tables: usize,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), BatchMapUserError> {
        if frames.is_empty() {
            return Ok(());
        }
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || flags.contains(PageTableFlags::HUGE_PAGE)
        {
            return Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::InvalidRange,
            });
        }

        let start_u = start_page.start_address().as_u64();
        let Some(span_bytes) = (frames.len() as u64)
            .checked_sub(1)
            .and_then(|n| n.checked_mul(4096))
        else {
            return Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::InvalidRange,
            });
        };
        let Some(last_u) = start_u.checked_add(span_bytes) else {
            return Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::InvalidRange,
            });
        };
        if start_u >= USER_HALF_END || last_u >= USER_HALF_END {
            return Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::KernelOwned,
            });
        }
        let last_page = Page::containing_address(VirtAddr::new(last_u));
        self.assert_domain_allows_mutation(start_page);
        self.assert_domain_allows_mutation(last_page);

        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let phys_offset = self.mapper.phys_offset();
        let phys_offset_u = phys_offset.as_u64();
        let mut zeroed_alloc = ZeroedTableFrames {
            inner: frame_allocator,
            phys_offset,
        };
        let pml4 = self.mapper.level_4_table_mut();

        #[inline]
        fn ensure_user_child_table<'a, A: FrameAllocator<Size4KiB>>(
            entry: &mut PageTableEntry,
            parent_flags: PageTableFlags,
            alloc: &mut ZeroedTableFrames<'_, A>,
        ) -> Result<&'a mut PageTable, MapError> {
            let phys_offset = alloc.phys_offset.as_u64();
            if entry.is_unused() {
                let frame = alloc
                    .allocate_frame()
                    .ok_or(MapError::FrameAllocationFailed)?;
                entry.set_frame(frame, parent_flags);
                // SAFETY: `ZeroedTableFrames` zeroed the fresh offset-mapped frame.
                return Ok(unsafe {
                    &mut *(phys_offset.wrapping_add(frame.start_address().as_u64())
                        as *mut PageTable)
                });
            }
            let ef = entry.flags();
            if !ef.contains(parent_flags) {
                entry.set_addr(entry.addr(), ef | parent_flags);
            }
            // SAFETY: caller holds AS PT_LOCK; parent presence/address already validated.
            Ok(
                unsafe {
                    &mut *(phys_offset.wrapping_add(entry.addr().as_u64()) as *mut PageTable)
                },
            )
        }

        let mut mapped = 0usize;
        let mut cur_v = start_u;
        let mut remaining_tables = available_tables;
        let leaf_bits = flags.bits();

        while mapped < frames.len() {
            let addr = VirtAddr::new(cur_v);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());

            // Pre-validate existing parents and count exact missing tables
            // before allocating or linking any intermediate table.
            let missing = {
                let pml4e = &pml4[p4];
                if pml4e.is_unused() {
                    3usize
                } else {
                    let f4 = pml4e.flags();
                    if !f4.contains(PageTableFlags::PRESENT) {
                        return Err(BatchMapUserError::Failed {
                            mapped,
                            error: MapError::PageAlreadyMapped,
                        });
                    }
                    if !f4.contains(PageTableFlags::USER_ACCESSIBLE) {
                        return Err(BatchMapUserError::Failed {
                            mapped,
                            error: MapError::KernelOwned,
                        });
                    }
                    if !page_table_frame_address_valid(pml4e.addr().as_u64()) {
                        return Err(BatchMapUserError::Failed {
                            mapped,
                            error: MapError::InvalidRange,
                        });
                    }
                    let pdpt = unsafe {
                        &*(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *const PageTable)
                    };
                    let pdpte = &pdpt[p3];
                    if pdpte.is_unused() {
                        2usize
                    } else {
                        let f3 = pdpte.flags();
                        if !f3.contains(PageTableFlags::PRESENT) {
                            return Err(BatchMapUserError::Failed {
                                mapped,
                                error: MapError::PageAlreadyMapped,
                            });
                        }
                        if !f3.contains(PageTableFlags::USER_ACCESSIBLE) {
                            return Err(BatchMapUserError::Failed {
                                mapped,
                                error: MapError::KernelOwned,
                            });
                        }
                        if f3.contains(PageTableFlags::HUGE_PAGE) {
                            return Err(BatchMapUserError::Failed {
                                mapped,
                                error: MapError::ParentEntryHugePage,
                            });
                        }
                        if !page_table_frame_address_valid(pdpte.addr().as_u64()) {
                            return Err(BatchMapUserError::Failed {
                                mapped,
                                error: MapError::InvalidRange,
                            });
                        }
                        let pd = unsafe {
                            &*(phys_offset_u.wrapping_add(pdpte.addr().as_u64())
                                as *const PageTable)
                        };
                        let pde = &pd[p2];
                        if pde.is_unused() {
                            1usize
                        } else {
                            let f2 = pde.flags();
                            if !f2.contains(PageTableFlags::PRESENT) {
                                return Err(BatchMapUserError::Failed {
                                    mapped,
                                    error: MapError::PageAlreadyMapped,
                                });
                            }
                            if !f2.contains(PageTableFlags::USER_ACCESSIBLE) {
                                return Err(BatchMapUserError::Failed {
                                    mapped,
                                    error: MapError::KernelOwned,
                                });
                            }
                            if f2.contains(PageTableFlags::HUGE_PAGE) {
                                return Err(BatchMapUserError::Failed {
                                    mapped,
                                    error: MapError::ParentEntryHugePage,
                                });
                            }
                            if !page_table_frame_address_valid(pde.addr().as_u64()) {
                                return Err(BatchMapUserError::Failed {
                                    mapped,
                                    error: MapError::InvalidRange,
                                });
                            }
                            0usize
                        }
                    }
                }
            };

            if missing > remaining_tables {
                return Err(BatchMapUserError::Starved {
                    mapped,
                    shortfall: missing - remaining_tables,
                });
            }

            let pdpt = ensure_user_child_table(&mut pml4[p4], parent_flags, &mut zeroed_alloc)
                .map_err(|error| BatchMapUserError::Failed { mapped, error })?;
            let pd = ensure_user_child_table(&mut pdpt[p3], parent_flags, &mut zeroed_alloc)
                .map_err(|error| BatchMapUserError::Failed { mapped, error })?;
            let pt = ensure_user_child_table(&mut pd[p2], parent_flags, &mut zeroed_alloc)
                .map_err(|error| BatchMapUserError::Failed { mapped, error })?;
            remaining_tables -= missing;

            let chunk = (frames.len() - mapped).min(512 - p1);
            for offset in 0..chunk {
                let slot = &mut pt[p1 + offset];
                if !slot.is_unused() {
                    return Err(BatchMapUserError::Failed {
                        mapped,
                        error: MapError::PageAlreadyMapped,
                    });
                }
                const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
                const _: () = assert!(core::mem::align_of::<PageTableEntry>() >= 8);
                let phys = frames[mapped].start_address().as_u64();
                let atomic_slot = unsafe { &*(slot as *mut PageTableEntry).cast::<AtomicU64>() };
                atomic_slot.store(phys | leaf_bits, Ordering::Release);
                let _ = crate::rmap::rmap_add(
                    phys,
                    self.root_phys,
                    cur_v as usize,
                    crate::rmap::RMAP_FLAG_ANON,
                );
                mapped += 1;
                cur_v = cur_v.wrapping_add(4096);
            }
        }

        Ok(())
    }

    /// Clear all present user 4 KiB leaves and R141-9 non-present `PROT_NONE`
    /// leaves in `[start, start + len)` in one walk per 2 MiB PT, without
    /// per-page `invlpg`.
    ///
    /// Invokes `on_frame(page, frame)` for every reclaimed leaf frame. Callers
    /// MUST issue a cross-CPU TLB shootdown before decrementing refcounts or
    /// freeing any returned frame. Skips any supervisor-owned or huge-page
    /// subtree.
    /// Unmap all user leaf entries in `[start, start + len)` without flushing TLB,
    /// invoking `on_frame(page, frame)` for each removed physical frame.
    /// Returns the number of Swap PTEs removed (separate from leaf frames).
    pub fn unmap_user_range_no_flush<F>(
        &mut self,
        start: VirtAddr,
        len: usize,
        mut on_frame: F,
    ) -> usize
    where
        F: FnMut(Page<Size4KiB>, PhysFrame<Size4KiB>),
    {
        self.unmap_user_range_with_flags_no_flush(start, len, |page, frame, _flags| {
            on_frame(page, frame);
        })
    }

    /// Unmap all user leaf entries in `[start, start + len)` without flushing TLB,
    /// atomically clearing each present user leaf via `AtomicU64::swap(0, AcqRel)`
    /// and passing the cleared entry's final [`PageTableFlags`] (including any
    /// hardware `DIRTY` bit set before clear) to `on_frame`.
    /// Returns the number of Swap PTEs removed. The slot hook releases
    /// references here. Owners settle cgroup charges after leaving AS_PT_LOCK.
    pub fn unmap_user_range_with_flags_no_flush<F>(
        &mut self,
        start: VirtAddr,
        len: usize,
        mut on_frame: F,
    ) -> usize
    where
        F: FnMut(Page<Size4KiB>, PhysFrame<Size4KiB>, PageTableFlags),
    {
        if len == 0 || (start.as_u64() & 0xfff) != 0 || (len & 0xfff) != 0 {
            return 0;
        }
        let start_u = start.as_u64();
        let Some(end_u) = start_u.checked_add(len as u64) else {
            return 0;
        };
        if end_u > USER_HALF_END {
            return 0;
        }
        let first_page = Page::containing_address(start);
        let last_page = Page::containing_address(VirtAddr::new(end_u - 4096));
        self.assert_domain_allows_mutation(first_page);
        self.assert_domain_allows_mutation(last_page);

        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }

        const PT_SPAN: u64 = 0x20_0000;
        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table_mut();

        let mut swapped = 0;
        let mut cur_v = start_u;
        while cur_v < end_u {
            let addr = VirtAddr::new(cur_v);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());
            let pt_end = ((cur_v & !(PT_SPAN - 1)).saturating_add(PT_SPAN)).min(end_u);
            let chunk = ((pt_end - cur_v) / 4096) as usize;

            let pml4e = &pml4[p4];
            if user_parent(pml4e.flags()) && page_table_frame_address_valid(pml4e.addr().as_u64()) {
                let pdpt = unsafe {
                    &mut *(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable)
                };
                let pdpte = &pdpt[p3];
                let f3 = pdpte.flags();
                if user_parent(f3)
                    && !f3.contains(PageTableFlags::HUGE_PAGE)
                    && page_table_frame_address_valid(pdpte.addr().as_u64())
                {
                    let pd = unsafe {
                        &mut *(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable)
                    };
                    let pde = &mut pd[p2];
                    let f2 = pde.flags();
                    if user_parent(f2)
                        && f2.contains(PageTableFlags::HUGE_PAGE)
                        && p1 == 0
                        && chunk == 512
                        && page_table_frame_address_valid(pde.addr().as_u64())
                    {
                        let base_phys = pde.addr().as_u64() & !0x1f_ffff;
                        let old_raw = unsafe {
                            &*(pde as *mut PageTableEntry as *const core::sync::atomic::AtomicU64)
                        }
                        .swap(0, core::sync::atomic::Ordering::AcqRel);
                        let cleared_flags = PageTableFlags::from_bits_truncate(old_raw);
                        let _ = crate::rmap::rmap_remove_pte_huge_2m(
                            base_phys,
                            self.root_phys,
                            cur_v as usize,
                        );
                        for offset in 0..512usize {
                            let frame = PhysFrame::containing_address(PhysAddr::new(
                                base_phys + (offset as u64) * 4096,
                            ));
                            let page = Page::containing_address(VirtAddr::new(
                                cur_v + (offset as u64) * 4096,
                            ));
                            on_frame(page, frame, cleared_flags);
                        }
                    } else if user_parent(f2)
                        && !f2.contains(PageTableFlags::HUGE_PAGE)
                        && page_table_frame_address_valid(pde.addr().as_u64())
                    {
                        let pt = unsafe {
                            &mut *(phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable)
                        };
                        for offset in 0..chunk {
                            let pte = &mut pt[p1 + offset];
                            let flags = pte.flags();
                            if flags.contains(PageTableFlags::PRESENT) {
                                if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                                    continue;
                                }
                                let frame = PhysFrame::containing_address(pte.addr());
                                // Atomically clear the leaf PTE so any hardware DIRTY bit set
                                // by a concurrent sibling thread up to the moment of unmap is
                                // captured without a harvest-before-clear race window.
                                let old_raw = unsafe {
                                    &*(pte as *mut PageTableEntry
                                        as *const core::sync::atomic::AtomicU64)
                                }
                                .swap(0, core::sync::atomic::Ordering::AcqRel);
                                let cleared_flags = PageTableFlags::from_bits_truncate(old_raw);
                                let va = cur_v + (offset as u64) * 4096;
                                let _ = crate::rmap::rmap_remove_pte(
                                    frame.start_address().as_u64(),
                                    self.root_phys,
                                    va as usize,
                                );
                                let page = Page::containing_address(VirtAddr::new(va));
                                on_frame(page, frame, cleared_flags);
                            } else {
                                let raw_pte =
                                    unsafe { *(pte as *const PageTableEntry as *const u64) };
                                if is_swap_pte(raw_pte) {
                                    pte.set_unused();
                                    notify_swap_pte_freed(raw_pte);
                                    swapped += 1;
                                } else {
                                    let phys = pte.addr();
                                    if phys.as_u64() != 0 {
                                        let frame = PhysFrame::containing_address(phys);
                                        pte.set_unused();
                                        let va = cur_v + (offset as u64) * 4096;
                                        let _ = crate::rmap::rmap_remove_pte(
                                            phys.as_u64(),
                                            self.root_phys,
                                            va as usize,
                                        );
                                        let page = Page::containing_address(VirtAddr::new(va));
                                        on_frame(page, frame, PageTableFlags::empty());
                                    }
                                }
                            }
                        }
                    }
                }
            }

            cur_v = pt_end;
        }
        swapped
    }

    /// Read the raw 64-bit leaf PTE for a user-half virtual address, including
    /// non-present entries such as Swap PTEs. Returns `None` if an intermediate
    /// table is absent or maps a 2 MiB / 1 GiB huge page.
    pub fn read_raw_user_pte(&self, addr: VirtAddr) -> Option<u64> {
        let slot = self.user_pte_slot(addr)?;
        // SAFETY: a checked user PT under the caller's page-table lock.
        Some(unsafe { core::ptr::read_volatile(slot) })
    }

    // Derive the pointer from the direct map, never from a shared leaf
    // reference. It is valid only while this page-table lock remains held.
    fn user_pte_slot(&self, addr: VirtAddr) -> Option<*mut u64> {
        let addr_u = addr.as_u64();
        if addr_u >= USER_HALF_END {
            return None;
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table();
        let pml4e = &pml4[addr.p4_index()];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return None;
        }
        let pdpt =
            unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
        let pdpte = &pdpt[addr.p3_index()];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return None;
        }
        let pd = unsafe { &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
        let pde = &pd[addr.p2_index()];
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return None;
        }
        let pt = phys_offset.wrapping_add(pde.addr().as_u64()) as *mut u64;
        Some(pt.wrapping_add(usize::from(addr.p1_index())))
    }

    /// Reserve an empty leaf without granting access or acquiring a second
    /// frame / swap reference. The nonzero slot keeps its parents live even
    /// when a sibling prunes the last mapping next to the destination.
    ///
    /// # Safety
    /// Hold the AS page-table lock. The caller owns disjoint transient VMAs
    /// through commit or cancellation and supplies preallocated table frames.
    pub unsafe fn reserve_user_move_no_flush<A: FrameAllocator<Size4KiB>>(
        &mut self,
        src: VirtAddr,
        dst: VirtAddr,
        lazy: bool,
        tables: &mut A,
    ) -> Result<(), MapError> {
        let raw = self.read_raw_user_pte(src).ok_or(MapError::InvalidRange)?;
        if raw == 0 && lazy {
            return Ok(());
        }
        if !movable_user_leaf(raw) {
            return Err(MapError::InvalidRange);
        }
        if self.read_raw_user_pte(dst).is_some_and(|p| p != 0) {
            return Err(MapError::PageAlreadyMapped);
        }
        self.write_raw_user_pte_alloc_no_flush(dst, MOVE_RESERVATION, tables)
    }

    /// Undo only our own nonpresent reservation. No positive translation
    /// or reverse mapping ever existed for it.
    ///
    /// # Safety
    /// Caller holds the AS page-table lock and owns the pending destination.
    pub unsafe fn cancel_user_move_no_flush(&mut self, dst: VirtAddr) -> bool {
        self.assert_domain_allows_mutation(Page::containing_address(dst));
        let Some(slot) = self.user_pte_slot(dst) else {
            return false;
        };
        if core::ptr::read_volatile(slot) != MOVE_RESERVATION {
            return false;
        }
        core::ptr::write_volatile(slot, 0);
        true
    }

    /// Commit one reserved slot. A hole has no marker and needs no work.
    /// COW can replace a present source between the two passes, so transfer
    /// its *current* value under this lock. A swap slot changes owners without
    /// ever incrementing or dropping its reference.
    ///
    /// # Safety
    /// Both VMAs remain claimed as in `reserve_user_move_no_flush`. No
    /// structural edits can remove or create source leaves in that interval.
    /// Hold the AS page-table lock through the source TLB shootdown.
    pub unsafe fn commit_user_move_no_flush(
        &mut self,
        src: VirtAddr,
        dst: VirtAddr,
        writable: bool,
    ) -> bool {
        self.assert_domain_allows_mutation(Page::containing_address(src));
        self.assert_domain_allows_mutation(Page::containing_address(dst));
        let Some(to) = self.user_pte_slot(dst) else {
            return false;
        };
        if core::ptr::read_volatile(to) != MOVE_RESERVATION {
            return false;
        }
        // A live source PTE and its marker each pin their entire table path.
        // Neither pointer survives this lock, including for a shared edge PT.
        let from = self.user_pte_slot(src).expect("claimed mremap source PT");
        // Only hardware A/D updates can race this transfer. Check the
        // current value before clearing the slot, retaining those updates.
        let mut raw = AtomicU64::from_ptr(from)
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |pte| {
                movable_user_leaf(pte).then_some(0)
            })
            .expect("claimed mremap source leaf");
        if !is_swap_pte(raw) {
            // The destination does not inherit the UFFD registration. Never
            // undo a concurrent COW, read-only COW or swap write barrier.
            if raw & PTE_UFFD_WP.bits() != 0 {
                raw &= !PTE_UFFD_WP.bits();
                let protected = PageTableFlags::BIT_9 | PageTableFlags::BIT_10 | PTE_SWAP_WP;
                if writable && raw & protected.bits() == 0 {
                    raw |= PageTableFlags::WRITABLE.bits();
                }
            }
            let phys = raw & PTE_ADDR_MASK;
            let root = self.root_phys;
            let va = src.as_u64() as usize;
            let kind = crate::rmap::rmap_lookup_flags(phys, root, va)
                .unwrap_or(crate::rmap::RMAP_FLAG_ANON);
            let _ = crate::rmap::rmap_remove_pte(phys, root, va);
            let _ = crate::rmap::rmap_add(phys, root, dst.as_u64() as usize, kind);
        }
        core::ptr::write_volatile(to, raw);
        true
    }

    /// Overwrite an existing user-half 4 KiB leaf PTE with a raw 64-bit value
    /// (for example installing or updating a Swap PTE). Does not allocate tables
    /// or flush TLBs.
    pub unsafe fn write_raw_user_pte_no_flush(
        &mut self,
        addr: VirtAddr,
        raw: u64,
    ) -> Result<(), MapError> {
        let addr_u = addr.as_u64();
        if (addr_u & 0xfff) != 0 || addr_u >= USER_HALF_END {
            return Err(MapError::KernelOwned);
        }
        let page = Page::<Size4KiB>::containing_address(addr);
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(MapError::KernelOwned);
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[addr.p4_index()];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return Err(MapError::FrameAllocationFailed);
        }
        let pdpt = &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable);
        let pdpte = &pdpt[addr.p3_index()];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return Err(MapError::FrameAllocationFailed);
        }
        let pd = &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable);
        let pde = &pd[addr.p2_index()];
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return Err(MapError::FrameAllocationFailed);
        }
        let pt = &mut *(phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable);
        let pte_slot = (&mut pt[addr.p1_index()] as *mut PageTableEntry).cast::<u64>();
        let old_raw = core::ptr::read_volatile(pte_slot);
        core::ptr::write_volatile(pte_slot, raw);
        let old_flags = PageTableFlags::from_bits_truncate(old_raw);
        let old_phys = old_raw & 0x000f_ffff_ffff_f000;
        if old_flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || (!old_flags.contains(PageTableFlags::PRESENT)
                && !is_swap_pte(old_raw)
                && old_phys != 0)
        {
            let _ = crate::rmap::rmap_remove_pte(old_phys, self.root_phys, addr_u as usize);
        }
        let new_flags = PageTableFlags::from_bits_truncate(raw);
        let new_phys = raw & 0x000f_ffff_ffff_f000;
        let new_has_frame = new_flags
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || (!new_flags.contains(PageTableFlags::PRESENT) && !is_swap_pte(raw) && new_phys != 0);
        if new_has_frame {
            let _ = crate::rmap::rmap_add(
                new_phys,
                self.root_phys,
                addr_u as usize,
                crate::rmap::RMAP_FLAG_ANON,
            );
        }
        Ok(())
    }

    /// Write a raw 64-bit non-present leaf PTE (such as a relocated Swap PTE
    /// during `mremap`), allocating missing intermediate user page-table levels
    /// from `frame_allocator` as needed.
    pub unsafe fn write_raw_user_pte_alloc_no_flush<A>(
        &mut self,
        addr: VirtAddr,
        raw: u64,
        frame_allocator: &mut A,
    ) -> Result<(), MapError>
    where
        A: FrameAllocator<Size4KiB>,
    {
        let addr_u = addr.as_u64();
        if (addr_u & 0xfff) != 0 || addr_u >= USER_HALF_END {
            return Err(MapError::KernelOwned);
        }
        let page = Page::<Size4KiB>::containing_address(addr);
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(MapError::KernelOwned);
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        let p4_idx = addr.p4_index();
        let p3_idx = addr.p3_index();
        let p2_idx = addr.p2_index();
        let p1_idx = addr.p1_index();

        let pml4 = self.mapper.level_4_table_mut();
        if pml4[p4_idx].is_unused() {
            let f = frame_allocator
                .allocate_frame()
                .ok_or(MapError::FrameAllocationFailed)?;
            if !page_table_frame_address_valid(f.start_address().as_u64()) {
                return Err(MapError::FrameAllocationFailed);
            }
            core::ptr::write_bytes(
                phys_offset.wrapping_add(f.start_address().as_u64()) as *mut u8,
                0,
                4096,
            );
            core::sync::atomic::compiler_fence(Ordering::Release);
            pml4[p4_idx].set_frame(f, parent_flags);
        } else if !pml4[p4_idx]
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4[p4_idx].addr().as_u64())
        {
            return Err(MapError::KernelOwned);
        }
        let pdpt = &mut *(phys_offset.wrapping_add(pml4[p4_idx].addr().as_u64()) as *mut PageTable);
        if pdpt[p3_idx].is_unused() {
            let f = frame_allocator
                .allocate_frame()
                .ok_or(MapError::FrameAllocationFailed)?;
            if !page_table_frame_address_valid(f.start_address().as_u64()) {
                return Err(MapError::FrameAllocationFailed);
            }
            core::ptr::write_bytes(
                phys_offset.wrapping_add(f.start_address().as_u64()) as *mut u8,
                0,
                4096,
            );
            core::sync::atomic::compiler_fence(Ordering::Release);
            pdpt[p3_idx].set_frame(f, parent_flags);
        } else if pdpt[p3_idx].flags().contains(PageTableFlags::HUGE_PAGE)
            || !pdpt[p3_idx]
                .flags()
                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pdpt[p3_idx].addr().as_u64())
        {
            return Err(MapError::ParentEntryHugePage);
        }
        let pd = &mut *(phys_offset.wrapping_add(pdpt[p3_idx].addr().as_u64()) as *mut PageTable);
        if pd[p2_idx].is_unused() {
            let f = frame_allocator
                .allocate_frame()
                .ok_or(MapError::FrameAllocationFailed)?;
            if !page_table_frame_address_valid(f.start_address().as_u64()) {
                return Err(MapError::FrameAllocationFailed);
            }
            core::ptr::write_bytes(
                phys_offset.wrapping_add(f.start_address().as_u64()) as *mut u8,
                0,
                4096,
            );
            core::sync::atomic::compiler_fence(Ordering::Release);
            pd[p2_idx].set_frame(f, parent_flags);
        } else if pd[p2_idx].flags().contains(PageTableFlags::HUGE_PAGE)
            || !pd[p2_idx]
                .flags()
                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pd[p2_idx].addr().as_u64())
        {
            return Err(MapError::ParentEntryHugePage);
        }
        let pt = &mut *(phys_offset.wrapping_add(pd[p2_idx].addr().as_u64()) as *mut PageTable);
        let pte_slot = (&mut pt[p1_idx] as *mut PageTableEntry).cast::<u64>();
        let old_raw = core::ptr::read_volatile(pte_slot);
        core::ptr::write_volatile(pte_slot, raw);
        let old_flags = PageTableFlags::from_bits_truncate(old_raw);
        let old_phys = old_raw & 0x000f_ffff_ffff_f000;
        if old_flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || (!old_flags.contains(PageTableFlags::PRESENT)
                && !is_swap_pte(old_raw)
                && old_phys != 0)
        {
            let _ = crate::rmap::rmap_remove_pte(old_phys, self.root_phys, addr_u as usize);
        }
        let new_flags = PageTableFlags::from_bits_truncate(raw);
        let new_phys = raw & 0x000f_ffff_ffff_f000;
        let new_has_frame = new_flags
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || (!new_flags.contains(PageTableFlags::PRESENT) && !is_swap_pte(raw) && new_phys != 0);
        if new_has_frame {
            let _ = crate::rmap::rmap_add(
                new_phys,
                self.root_phys,
                addr_u as usize,
                crate::rmap::RMAP_FLAG_ANON,
            );
        }
        Ok(())
    }

    /// Scan user-half page tables for Swap PTEs belonging to `swap_type`,
    /// invoking `visitor(va, raw_pte)` until `visitor` returns `false` or the
    /// scan completes.
    pub fn scan_user_swap_ptes<F>(&self, swap_type: u8, mut visitor: F)
    where
        F: FnMut(usize, u64) -> bool,
    {
        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table();
        for p4 in 0..256usize {
            let pml4e = &pml4[p4];
            if !user_parent(pml4e.flags()) || !page_table_frame_address_valid(pml4e.addr().as_u64())
            {
                continue;
            }
            let pdpt =
                unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
            for p3 in 0..512usize {
                let pdpte = &pdpt[p3];
                let f3 = pdpte.flags();
                if !user_parent(f3)
                    || f3.contains(PageTableFlags::HUGE_PAGE)
                    || !page_table_frame_address_valid(pdpte.addr().as_u64())
                {
                    continue;
                }
                let pd = unsafe {
                    &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable)
                };
                for p2 in 0..512usize {
                    let pde = &pd[p2];
                    let f2 = pde.flags();
                    if !user_parent(f2)
                        || f2.contains(PageTableFlags::HUGE_PAGE)
                        || !page_table_frame_address_valid(pde.addr().as_u64())
                    {
                        continue;
                    }
                    let pt = unsafe {
                        &*(phys_offset.wrapping_add(pde.addr().as_u64()) as *const PageTable)
                    };
                    let raw_pt = unsafe { &*(pt as *const PageTable).cast::<[u64; 512]>() };
                    let base_va = (p4 << 39) | (p3 << 30) | (p2 << 21);
                    for (p1, &raw) in raw_pt.iter().enumerate() {
                        if is_swap_pte(raw) {
                            if let Some((st, _, _, _, _)) = decode_swap_pte(raw) {
                                if st == swap_type && !visitor(base_va | (p1 << 12), raw) {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Classify one span of a user range under the caller's PT lock.
    /// The returned exclusive end skips an entire absent subtree. A live
    /// table always stops at its 2 MiB boundary, even when the first PTE is
    /// empty: later entries can contain swap slots or PROT_NONE frames.
    /// Callers must re-probe after releasing the lock. This is a walk hint
    /// for existing user mappings, never authority to install a mapping.
    pub fn user_pt_span(&self, start: usize, end: usize) -> (UserPtSpan, usize) {
        if start >= end || start >= USER_HALF_END as usize {
            return (UserPtSpan::Skip, end);
        }
        let offset = self.mapper.phys_offset().as_u64();
        let mut table = self.mapper.level_4_table();
        let user = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        for shift in [39, 30, 21] {
            let next = (((start >> shift) + 1) << shift).min(end);
            let entry = &table[(start >> shift) & 0x1ff];
            let flags = entry.flags();
            if !flags.contains(user) {
                return (UserPtSpan::Skip, next);
            }
            if flags.contains(PageTableFlags::HUGE_PAGE) {
                return if shift == 21 {
                    (UserPtSpan::Huge2M, next)
                } else {
                    (UserPtSpan::Skip, next)
                };
            }
            let phys = entry.addr().as_u64();
            if !page_table_frame_address_valid(phys) {
                return (UserPtSpan::Skip, next);
            }
            if shift == 21 {
                return (UserPtSpan::Table, next);
            }
            // SAFETY: the AS PT lock pins this reachable, present child
            // table. No reference escapes the read-only walk.
            table = unsafe { &*(offset.wrapping_add(phys) as *const PageTable) };
        }
        unreachable!()
    }
}

/// Outcome of probing at most one user page-table window for swap spill candidates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwapProbeResult {
    /// Next virtual address to resume from.
    pub next: usize,
    /// Number of eligible 4 KiB physical frames written to `out`.
    pub candidates: usize,
    /// Number of real present 4 KiB user leaf PTEs inspected.
    pub leaf_probes: usize,
    /// Bounded traversal cost charged against the scan budget (including
    /// skipped missing/huge subtrees and empty PTE slots).
    pub steps: usize,
}

impl PageTableManager {
    /// Probe at most one PT and `out.len()` leaves in a private anonymous
    /// VMA. A missing or huge subtree costs one traversal step without
    /// counting as an inspected leaf PTE. LRU membership, reverse mapping and
    /// hardware second chances are checked after dropping this PT lock.
    pub fn probe_swap_candidates(
        &self,
        start: usize,
        end: usize,
        out: &mut [u64],
    ) -> SwapProbeResult {
        if start >= end || out.is_empty() {
            return SwapProbeResult {
                next: start,
                candidates: 0,
                leaf_probes: 0,
                steps: 0,
            };
        }
        let (span, next) = self.user_pt_span(start, end);
        if span != UserPtSpan::Table {
            return SwapProbeResult {
                next,
                candidates: 0,
                leaf_probes: 0,
                steps: 1,
            };
        }
        let limit = next.min(start.saturating_add(out.len().saturating_mul(4096)));
        let mut n = 0;
        let mut leaf_probes = 0;
        for addr in (start..limit).step_by(4096) {
            if let Some(UserLeafEntry::Leaf4K { frame, flags }) =
                self.inspect_user_leaf(VirtAddr::new(addr as u64))
            {
                leaf_probes += 1;
                if flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                    && !flags.intersects(PTE_SWAP_WP | PTE_UFFD_WP)
                {
                    out[n] = frame.start_address().as_u64();
                    n += 1;
                }
            }
        }
        SwapProbeResult {
            next: limit,
            candidates: n,
            leaf_probes,
            steps: (limit - start).div_ceil(4096),
        }
    }

    /// Inspect the active leaf translation for a user-half virtual address,
    /// distinguishing 4 KiB PTE leaves from 2 MiB PDE huge-page leaves.
    pub fn inspect_user_leaf(&self, addr: VirtAddr) -> Option<UserLeafEntry> {
        let addr_u = addr.as_u64();
        if addr_u >= USER_HALF_END {
            return None;
        }
        let phys_offset = self.mapper.phys_offset().as_u64();
        let p4 = usize::from(addr.p4_index());
        let p3 = usize::from(addr.p3_index());
        let p2 = usize::from(addr.p2_index());
        let p1 = usize::from(addr.p1_index());

        let pml4 = self.mapper.level_4_table();
        let pml4e = &pml4[p4];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return None;
        }
        let pdpt =
            unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
        let pdpte = &pdpt[p3];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return None;
        }
        let pd = unsafe { &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
        let pde = &pd[p2];
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
            return None;
        }
        if f2.contains(PageTableFlags::HUGE_PAGE) {
            let base = pde.addr().as_u64() & !0x1f_ffff;
            return Some(UserLeafEntry::Huge2M {
                frame: PhysFrame::containing_address(PhysAddr::new(base)),
                flags: f2,
            });
        }
        if !page_table_frame_address_valid(pde.addr().as_u64()) {
            return None;
        }
        let pt = unsafe { &*(phys_offset.wrapping_add(pde.addr().as_u64()) as *const PageTable) };
        let pte = &pt[p1];
        let f1 = pte.flags();
        if !f1.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
            return None;
        }
        Some(UserLeafEntry::Leaf4K {
            frame: PhysFrame::containing_address(pte.addr()),
            flags: f1,
        })
    }

    /// Return true iff `addr` is backed by a present user 4 KiB or 2 MiB leaf.
    #[inline]
    pub fn is_user_page_resident(&self, addr: VirtAddr) -> bool {
        self.inspect_user_leaf(addr).is_some()
    }

    /// Sparsely walk present user leaf translations in `[start_va, end_va)` (clamped to
    /// `USER_HALF_END`), filling up to `out.len()` entries `(leaf_va, phys_addr, is_huge_2m)`
    /// and returning `(written_count, next_va)`. Unmapped PML4 (512 GiB), PDPT (1 GiB),
    /// and PD (2 MiB) subtrees are skipped in O(1).
    pub fn collect_present_user_leaves_in_range(
        &self,
        start_va: usize,
        end_va: usize,
        out: &mut [(usize, u64, bool)],
    ) -> (usize, usize) {
        let limit = (end_va as u64).min(USER_HALF_END);
        let mut cur = (start_va as u64) & !0xfff;
        if cur >= limit || out.is_empty() {
            return (0, limit as usize);
        }
        let mut count = 0usize;
        let phys_offset = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table();
        let user_present = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;

        while cur < limit && count < out.len() {
            let addr = VirtAddr::new(cur);
            let p4 = usize::from(addr.p4_index());
            let pml4e = &pml4[p4];
            if !pml4e.flags().contains(user_present)
                || !page_table_frame_address_valid(pml4e.addr().as_u64())
            {
                cur = ((cur >> 39) + 1).saturating_mul(1u64 << 39);
                continue;
            }
            let pdpt =
                unsafe { &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
            let p3 = usize::from(addr.p3_index());
            let pdpte = &pdpt[p3];
            let f3 = pdpte.flags();
            if !f3.contains(user_present)
                || f3.contains(PageTableFlags::HUGE_PAGE)
                || !page_table_frame_address_valid(pdpte.addr().as_u64())
            {
                cur = ((cur >> 30) + 1).saturating_mul(1u64 << 30);
                continue;
            }
            let pd =
                unsafe { &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
            let p2 = usize::from(addr.p2_index());
            let pde = &pd[p2];
            let f2 = pde.flags();
            if !f2.contains(user_present) {
                cur = ((cur >> 21) + 1).saturating_mul(1u64 << 21);
                continue;
            }
            if f2.contains(PageTableFlags::HUGE_PAGE) {
                let base_phys = pde.addr().as_u64() & !0x1f_ffff;
                let va_2m = cur & !0x1f_ffff;
                out[count] = (va_2m as usize, base_phys, true);
                count += 1;
                cur = ((cur >> 21) + 1).saturating_mul(1u64 << 21);
                continue;
            }
            if !page_table_frame_address_valid(pde.addr().as_u64()) {
                cur = ((cur >> 21) + 1).saturating_mul(1u64 << 21);
                continue;
            }
            let pt =
                unsafe { &*(phys_offset.wrapping_add(pde.addr().as_u64()) as *const PageTable) };
            let p1_start = usize::from(addr.p1_index());
            for p1 in p1_start..512 {
                if cur >= limit || count >= out.len() {
                    break;
                }
                let pte = &pt[p1];
                if pte.flags().contains(user_present) {
                    out[count] = (cur as usize, pte.addr().as_u64(), false);
                    count += 1;
                }
                cur = cur.saturating_add(4096);
            }
        }
        (count, cur.min(limit) as usize)
    }

    /// Map a 2 MiB-aligned user virtual span to a physically 2 MiB-aligned
    /// contiguous 512-frame span using a single PDE `HUGE_PAGE` entry, without
    /// issuing a TLB flush (new non-present mappings never require a flush).
    ///
    /// Takes caller-supplied pre-zeroed intermediate table frames
    /// (`prezeroed_tables`, allocated outside `PT_LOCK`) so no buddy/reclaim
    /// allocation ever executes under `PT_LOCK` and failure never leaks a frame.
    /// Linked table frames are recorded in `out_used[..used_count]`.
    ///
    /// Returns `Ok((pml4_modified, used_count))` where `pml4_modified` is `true`
    /// iff a fresh lower-half PML4 entry was populated (requiring KPTI user-root sync).
    pub fn map_user_huge_2m_no_flush(
        &mut self,
        virt_2m: VirtAddr,
        phys_2m: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
        prezeroed_tables: &mut [Option<PhysFrame<Size4KiB>>; 2],
        out_used: &mut [Option<PhysFrame<Size4KiB>>; 2],
    ) -> Result<(bool, usize), MapError> {
        const HUGE_2M: u64 = 0x20_0000;
        let virt_u = virt_2m.as_u64();
        let phys_u = phys_2m.start_address().as_u64();
        if (virt_u & (HUGE_2M - 1)) != 0 || (phys_u & (HUGE_2M - 1)) != 0 {
            return Err(MapError::InvalidRange);
        }
        let Some(end_u) = virt_u.checked_add(HUGE_2M) else {
            return Err(MapError::InvalidRange);
        };
        if end_u > USER_HALF_END {
            return Err(MapError::InvalidRange);
        }
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
            return Err(MapError::InvalidRange);
        }
        let first_page = Page::containing_address(virt_2m);
        let last_page = Page::containing_address(VirtAddr::new(end_u - 4096));
        self.assert_domain_allows_mutation(first_page);
        self.assert_domain_allows_mutation(last_page);
        if self.lower_half_kernel_owned(first_page) || self.lower_half_kernel_owned(last_page) {
            return Err(MapError::KernelOwned);
        }

        let phys_offset = self.mapper.phys_offset();
        let phys_offset_u = phys_offset.as_u64();
        let p4 = usize::from(virt_2m.p4_index());
        let p3 = usize::from(virt_2m.p3_index());
        let p2 = usize::from(virt_2m.p2_index());
        let parent_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        let pml4 = self.mapper.level_4_table_mut();

        // Phase 1: Validate existing ancestors and count missing tables (0..=2)
        // before mutating any entry so failure leaves the page table untouched.
        let missing = {
            let pml4e = &pml4[p4];
            if pml4e.is_unused() {
                2usize
            } else {
                let f4 = pml4e.flags();
                if !f4.contains(PageTableFlags::PRESENT) {
                    return Err(MapError::PageAlreadyMapped);
                }
                if !f4.contains(PageTableFlags::USER_ACCESSIBLE) {
                    return Err(MapError::KernelOwned);
                }
                if !page_table_frame_address_valid(pml4e.addr().as_u64()) {
                    return Err(MapError::InvalidRange);
                }
                let pdpt = unsafe {
                    &*(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *const PageTable)
                };
                let pdpte = &pdpt[p3];
                if pdpte.is_unused() {
                    1usize
                } else {
                    let f3 = pdpte.flags();
                    if !f3.contains(PageTableFlags::PRESENT) {
                        return Err(MapError::PageAlreadyMapped);
                    }
                    if f3.contains(PageTableFlags::HUGE_PAGE) {
                        return Err(MapError::ParentEntryHugePage);
                    }
                    if !f3.contains(PageTableFlags::USER_ACCESSIBLE) {
                        return Err(MapError::KernelOwned);
                    }
                    if !page_table_frame_address_valid(pdpte.addr().as_u64()) {
                        return Err(MapError::InvalidRange);
                    }
                    let pd = unsafe {
                        &*(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *const PageTable)
                    };
                    if !pd[p2].is_unused() {
                        return Err(MapError::PageAlreadyMapped);
                    }
                    0usize
                }
            }
        };

        // Phase 2: Verify the caller supplied enough pre-zeroed table frames
        // BEFORE taking any slot or mutating any page-table entry.
        let available = prezeroed_tables.iter().filter(|s| s.is_some()).count();
        if available < missing {
            return Err(MapError::FrameAllocationFailed);
        }
        let mut take_prezeroed = |out_used: &mut [Option<PhysFrame<Size4KiB>>; 2],
                                  used_count: &mut usize|
         -> PhysFrame<Size4KiB> {
            let frame = prezeroed_tables
                .iter_mut()
                .find_map(Option::take)
                .expect("prezeroed table count verified above");
            // Ensure zeroed invariant even if caller passed a non-PCP frame.
            let ptr = phys_offset_u.wrapping_add(frame.start_address().as_u64()) as *mut u8;
            unsafe {
                core::ptr::write_bytes(ptr, 0, 4096);
            }
            out_used[*used_count] = Some(frame);
            *used_count += 1;
            frame
        };

        // Phase 3: Link any fresh intermediate tables and install the 2 MiB PDE.
        let mut used_count = 0usize;
        let mut pml4_modified = false;
        let pml4e = &mut pml4[p4];
        if pml4e.is_unused() {
            let frame = take_prezeroed(out_used, &mut used_count);
            pml4e.set_frame(frame, parent_flags);
            pml4_modified = true;
        } else {
            let f4 = pml4e.flags();
            if !f4.contains(parent_flags) {
                pml4e.set_addr(pml4e.addr(), f4 | parent_flags);
                pml4_modified = true;
            }
        }
        let pdpt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable) };
        let pdpte = &mut pdpt[p3];
        if pdpte.is_unused() {
            let frame = take_prezeroed(out_used, &mut used_count);
            pdpte.set_frame(frame, parent_flags);
        } else {
            let f3 = pdpte.flags();
            if !f3.contains(parent_flags) {
                pdpte.set_addr(pdpte.addr(), f3 | parent_flags);
            }
        }
        let pd =
            unsafe { &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable) };
        pd[p2].set_addr(phys_2m.start_address(), flags | PageTableFlags::HUGE_PAGE);
        let _ = crate::rmap::rmap_add(
            phys_2m.start_address().as_u64(),
            self.root_phys,
            virt_2m.as_u64() as usize,
            crate::rmap::RMAP_FLAG_ANON | crate::rmap::RMAP_FLAG_HUGE_2M,
        );
        Ok((pml4_modified, used_count))
    }

    /// Split a present user 2 MiB PDE leaf containing `addr` into 512 equivalent
    /// 4 KiB PTEs in a freshly allocated PT frame without creating any unmapped
    /// window.
    ///
    /// Returns:
    /// - `Ok(Some(pt_frame))` if a 2 MiB leaf was split into `pt_frame` (the
    ///   caller MUST record `pt_frame` in page-table accounting and issue a
    ///   cross-CPU 2 MiB TLB shootdown before mutating/unmapping any subpage).
    /// - `Ok(None)` if `addr` is not currently mapped by a 2 MiB user huge page.
    pub fn split_user_2m_to_4k_no_flush<A>(
        &mut self,
        addr: VirtAddr,
        frame_allocator: &mut A,
    ) -> Result<Option<PhysFrame<Size4KiB>>, MapError>
    where
        A: FrameAllocator<Size4KiB>,
    {
        let addr_u = addr.as_u64();
        if addr_u >= USER_HALF_END {
            return Err(MapError::InvalidRange);
        }
        let page = Page::containing_address(VirtAddr::new(addr_u & !0xfff));
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(MapError::KernelOwned);
        }

        let phys_offset = self.mapper.phys_offset();
        let phys_offset_u = phys_offset.as_u64();
        let p4 = usize::from(addr.p4_index());
        let p3 = usize::from(addr.p3_index());
        let p2 = usize::from(addr.p2_index());

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[p4];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return Ok(None);
        }
        let pdpt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable) };
        let pdpte = &pdpt[p3];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return Ok(None);
        }
        let pd =
            unsafe { &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable) };
        let pde = &mut pd[p2];
        let f2 = pde.flags();
        if !f2.contains(
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::HUGE_PAGE,
        ) {
            return Ok(None);
        }

        let mut zeroed = ZeroedTableFrames {
            inner: frame_allocator,
            phys_offset,
        };
        let pt_frame = zeroed
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pt = unsafe {
            &mut *(phys_offset_u.wrapping_add(pt_frame.start_address().as_u64()) as *mut PageTable)
        };

        let base_phys = pde.addr().as_u64() & !0x1f_ffff;
        let leaf_flags = (f2 - PageTableFlags::HUGE_PAGE) | PageTableFlags::PRESENT;
        for i in 0..512usize {
            pt[i].set_addr(PhysAddr::new(base_phys + (i as u64) * 4096), leaf_flags);
        }

        // Publish the intermediate PDE strictly with PRESENT | WRITABLE | USER_ACCESSIBLE
        // (never leaking NO_EXECUTE, DIRTY, BIT_9/CoW, BIT_10, HUGE_PAGE, or GLOBAL)
        // in one aligned 64-bit Release store so concurrent walks never see a gap.
        let parent_bits =
            (PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE)
                .bits();
        let new_pde_raw = pt_frame.start_address().as_u64() | parent_bits;
        let pde_atomic = unsafe { &*(pde as *mut PageTableEntry as *const AtomicU64) };
        pde_atomic.store(new_pde_raw, Ordering::Release);

        // Atomically replace the single 2 MiB rmap entry with 512 4 KiB entries
        // under `split_state` protection (preserving backing classification) and
        // notify `hugetlb` that this span was split into order-0 pages.
        //
        // All current user 2 MiB PDEs installed via `map_user_huge_2m_no_flush`
        // are anonymous, so defaulting to `RMAP_FLAG_ANON` on an uncached lookup
        // miss preserves anonymous classification; if a mixed uncached 2 MiB file
        // alias ever coexists (`META_FLAG_UNTRACKED_FILE_2M`), `rmap_split_huge_2m`
        // conservatively suppresses the inferred 2 MiB anonymous debit. Any future
        // file-backed huge PDE path should pass authoritative VMA backing here.
        let va_2m = (addr_u & !0x1f_ffff) as usize;
        let sub_rflags = crate::rmap::rmap_lookup_flags(base_phys, self.root_phys, va_2m)
            .unwrap_or(crate::rmap::RMAP_FLAG_ANON)
            & !crate::rmap::RMAP_FLAG_HUGE_2M;
        crate::rmap::rmap_split_huge_2m(base_phys, self.root_phys, va_2m, sub_rflags);
        let _ = crate::hugetlb::notify_2m_hugepage_split(base_phys);

        Ok(Some(pt_frame))
    }

    /// Nonblocking `#PF`-safe counterpart to [`Self::split_user_2m_to_4k_no_flush`].
    ///
    /// Checks `hugetlb::try_notify_2m_hugepage_split_nonblocking` BEFORE consuming
    /// `pt_slot` or publishing the split PDE so pool-lock contention returns
    /// `Ok(Split2mNonblockingOutcome::Busy)` with the 2 MiB PDE and `pt_slot`
    /// completely intact.
    ///
    /// # Safety
    ///
    /// If `pt_slot` is `Some(frame)`, the caller must hold exclusive writable
    /// ownership of that physical 4 KiB frame (not mapped or referenced anywhere
    /// else); on [`Split2mNonblockingOutcome::Split`] this method overwrites all
    /// 4 KiB of `frame` through the direct map and transfers ownership into the
    /// address space's page-table hierarchy.
    pub unsafe fn try_split_user_2m_to_4k_no_flush(
        &mut self,
        addr: VirtAddr,
        pt_slot: &mut Option<PhysFrame<Size4KiB>>,
    ) -> Result<Split2mNonblockingOutcome, MapError> {
        let addr_u = addr.as_u64();
        if addr_u >= USER_HALF_END {
            return Err(MapError::KernelOwned);
        }
        let page = Page::containing_address(addr);
        self.assert_domain_allows_mutation(page);

        let phys_offset = self.mapper.phys_offset();
        let phys_offset_u = phys_offset.as_u64();
        let p4 = usize::from(addr.p4_index());
        let p3 = usize::from(addr.p3_index());
        let p2 = usize::from(addr.p2_index());

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[p4];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return Ok(Split2mNonblockingOutcome::NotHuge);
        }
        let pdpt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable) };
        let pdpte = &pdpt[p3];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return Ok(Split2mNonblockingOutcome::NotHuge);
        }
        let pd =
            unsafe { &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable) };
        let pde = &mut pd[p2];
        let f2 = pde.flags();
        if !f2.contains(
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::HUGE_PAGE,
        ) {
            return Ok(Split2mNonblockingOutcome::NotHuge);
        }
        if pt_slot.is_none() {
            return Err(MapError::FrameAllocationFailed);
        }

        let base_phys = pde.addr().as_u64() & !0x1f_ffff;
        // Acquire hugetlb split bookkeeping via try_lock BEFORE consuming the
        // preallocated PT frame or modifying the PDE so contention aborts cleanly.
        if crate::hugetlb::try_notify_2m_hugepage_split_nonblocking(base_phys).is_err() {
            return Ok(Split2mNonblockingOutcome::Busy);
        }

        let pt_frame = pt_slot.take().ok_or(MapError::FrameAllocationFailed)?;
        let pt = unsafe {
            &mut *(phys_offset_u.wrapping_add(pt_frame.start_address().as_u64()) as *mut PageTable)
        };
        let leaf_flags = (f2 - PageTableFlags::HUGE_PAGE) | PageTableFlags::PRESENT;
        for i in 0..512usize {
            pt[i].set_addr(PhysAddr::new(base_phys + (i as u64) * 4096), leaf_flags);
        }

        let parent_bits =
            (PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE)
                .bits();
        let new_pde_raw = pt_frame.start_address().as_u64() | parent_bits;
        let pde_atomic = unsafe { &*(pde as *mut PageTableEntry as *const AtomicU64) };
        pde_atomic.store(new_pde_raw, Ordering::Release);

        // Same anonymous-only huge-PDE invariant and `META_FLAG_UNTRACKED_FILE_2M`
        // conservative split safeguard as `split_user_2m_to_4k_no_flush`.
        let va_2m = (addr_u & !0x1f_ffff) as usize;
        let sub_rflags = crate::rmap::rmap_lookup_flags(base_phys, self.root_phys, va_2m)
            .unwrap_or(crate::rmap::RMAP_FLAG_ANON)
            & !crate::rmap::RMAP_FLAG_HUGE_2M;
        crate::rmap::rmap_split_huge_2m(base_phys, self.root_phys, va_2m, sub_rflags);

        Ok(Split2mNonblockingOutcome::Split(pt_frame))
    }

    /// Inspect the 512 4 KiB PTEs of a present user page table covering the
    /// 2 MiB-aligned virtual address `virt_2m`.
    ///
    /// Returns `Some(pt_frame)` when PML4/PDPT/PD all exist with `PRESENT |
    /// USER_ACCESSIBLE` and the PDE points to a 4 KiB page table (`!HUGE_PAGE`),
    /// filling `out_phys` and `out_flags` with all 512 entries. Returns `None`
    /// if the span is unmapped, already mapped as a 2 MiB/1 GiB huge page, or
    /// not user-accessible.
    pub fn inspect_user_pt_512(
        &self,
        virt_2m: VirtAddr,
        out_phys: &mut [u64; 512],
        out_flags: &mut [PageTableFlags; 512],
    ) -> Option<PhysFrame<Size4KiB>> {
        let addr_u = virt_2m.as_u64();
        let end_u = addr_u.checked_add(crate::HUGE_PAGE_2M_SIZE as u64)?;
        if (addr_u & ((crate::HUGE_PAGE_2M_SIZE as u64) - 1)) != 0 || end_u > USER_HALF_END {
            return None;
        }
        let phys_offset_u = self.mapper.phys_offset().as_u64();
        let p4 = usize::from(virt_2m.p4_index());
        let p3 = usize::from(virt_2m.p3_index());
        let p2 = usize::from(virt_2m.p2_index());

        let pml4 = self.mapper.level_4_table();
        let pml4e = &pml4[p4];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return None;
        }
        let pdpt =
            unsafe { &*(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
        let pdpte = &pdpt[p3];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return None;
        }
        let pd =
            unsafe { &*(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
        let pde = &pd[p2];
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return None;
        }
        let pt_phys = pde.addr().as_u64() & !0xfff;
        let pt = unsafe { &*(phys_offset_u.wrapping_add(pt_phys) as *const PageTable) };
        for i in 0..512usize {
            let entry = &pt[i];
            out_phys[i] = entry.addr().as_u64() & !0xfff;
            out_flags[i] = entry.flags();
        }
        Some(PhysFrame::containing_address(PhysAddr::new(pt_phys)))
    }

    /// Return `true` if the user PDE covering the 2 MiB-aligned `virt_2m`
    /// already points to a present non-huge 4 KiB page table.
    pub fn user_pde_has_table(&self, virt_2m: VirtAddr) -> bool {
        let addr_u = virt_2m.as_u64();
        let Some(end_u) = addr_u.checked_add(crate::HUGE_PAGE_2M_SIZE as u64) else {
            return false;
        };
        if (addr_u & ((crate::HUGE_PAGE_2M_SIZE as u64) - 1)) != 0 || end_u > USER_HALF_END {
            return false;
        }
        let phys_offset_u = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table();
        let pml4e = &pml4[usize::from(virt_2m.p4_index())];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return false;
        }
        let pdpt =
            unsafe { &*(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *const PageTable) };
        let pdpte = &pdpt[usize::from(virt_2m.p3_index())];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return false;
        }
        let pd =
            unsafe { &*(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *const PageTable) };
        let pde = &pd[usize::from(virt_2m.p2_index())];
        let f2 = pde.flags();
        f2.contains(PageTableFlags::PRESENT) && !f2.contains(PageTableFlags::HUGE_PAGE)
    }

    /// Atomically collapse 512 resident 4 KiB user PTEs in `expected_pt_frame`
    /// covering the 2 MiB-aligned address `virt_2m` into a single 2 MiB
    /// `HUGE_PAGE` PDE backed by `phys_2m`, without flushing the TLB.
    ///
    /// # Safety
    ///
    /// - Caller MUST hold the owning address space's `AS_PT_LOCK` (via
    ///   `with_user_root_manager_sync`) and have already quiesced all writers
    ///   and copied the byte-exact contents of all 512 `expected_4k_phys` frames
    ///   into `phys_2m`.
    /// - Caller MUST issue a cross-CPU TLB shootdown covering `[virt_2m, virt_2m + 2MiB)`
    ///   AFTER dropping `AS_PT_LOCK` and BEFORE freeing the returned old PT frame
    ///   or any of the 512 `expected_4k_phys` data frames.
    pub unsafe fn collapse_user_4k_to_2m_no_flush(
        &mut self,
        virt_2m: VirtAddr,
        phys_2m: PhysFrame<Size4KiB>,
        flags_2m: PageTableFlags,
        expected_pt_frame: PhysFrame<Size4KiB>,
        expected_4k_phys: &[u64; 512],
    ) -> Result<PhysFrame<Size4KiB>, MapError> {
        let addr_u = virt_2m.as_u64();
        let phys_u = phys_2m.start_address().as_u64();
        let align_mask = (crate::HUGE_PAGE_2M_SIZE as u64) - 1;
        if (addr_u & align_mask) != 0 || (phys_u & align_mask) != 0 {
            return Err(MapError::InvalidRange);
        }
        let end_u = addr_u
            .checked_add(crate::HUGE_PAGE_2M_SIZE as u64)
            .ok_or(MapError::InvalidRange)?;
        if end_u > USER_HALF_END {
            return Err(MapError::InvalidRange);
        }
        if !flags_2m.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
            return Err(MapError::InvalidRange);
        }
        let first_page = Page::containing_address(virt_2m);
        let last_page = Page::containing_address(VirtAddr::new(end_u - 4096));
        self.assert_domain_allows_mutation(first_page);
        self.assert_domain_allows_mutation(last_page);
        if self.lower_half_kernel_owned(first_page) || self.lower_half_kernel_owned(last_page) {
            return Err(MapError::KernelOwned);
        }

        let phys_offset_u = self.mapper.phys_offset().as_u64();
        let p4 = usize::from(virt_2m.p4_index());
        let p3 = usize::from(virt_2m.p3_index());
        let p2 = usize::from(virt_2m.p2_index());

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[p4];
        if !pml4e
            .flags()
            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(pml4e.addr().as_u64())
        {
            return Err(MapError::InvalidRange);
        }
        let pdpt =
            unsafe { &mut *(phys_offset_u.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable) };
        let pdpte = &pdpt[p3];
        let f3 = pdpte.flags();
        if !f3.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return Err(MapError::InvalidRange);
        }
        let pd =
            unsafe { &mut *(phys_offset_u.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable) };
        let pde = &mut pd[p2];
        let f2 = pde.flags();
        if !f2.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || (pde.addr().as_u64() & !0xfff) != expected_pt_frame.start_address().as_u64()
        {
            return Err(MapError::InvalidRange);
        }

        let pt_phys = expected_pt_frame.start_address().as_u64();
        let pt = unsafe { &*(phys_offset_u.wrapping_add(pt_phys) as *const PageTable) };
        for (i, &exp_phys) in expected_4k_phys.iter().enumerate() {
            let entry = &pt[i];
            let ef = entry.flags();
            if !ef.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                || (entry.addr().as_u64() & !0xfff) != exp_phys
            {
                return Err(MapError::InvalidRange);
            }
        }

        // Atomically replace the 4 KiB PT pointer with the 2 MiB leaf PDE in one
        // aligned 64-bit Release store so concurrent hardware page walks never
        // observe a non-present gap.
        let new_pde_raw = phys_u | (flags_2m | PageTableFlags::HUGE_PAGE).bits();
        let pde_atomic = unsafe { &*(pde as *mut PageTableEntry as *const AtomicU64) };
        pde_atomic.store(new_pde_raw, Ordering::Release);

        // Update reverse-mapping table: drop the 512 4 KiB entries and register
        // the single 2 MiB anonymous huge-page entry.
        let va_2m = addr_u as usize;
        for (i, &old_phys) in expected_4k_phys.iter().enumerate() {
            let _ = crate::rmap::rmap_remove_pte(old_phys, self.root_phys, va_2m + i * 4096);
        }
        let _ = crate::rmap::rmap_add(
            phys_u,
            self.root_phys,
            va_2m,
            crate::rmap::RMAP_FLAG_ANON | crate::rmap::RMAP_FLAG_HUGE_2M,
        );

        Ok(expected_pt_frame)
    }

    /// Split-aware counterpart to [`Self::unmap_user_range_no_flush`].
    ///
    /// Full 2 MiB huge pages covered by `[start, start + len)` are unmapped
    /// directly without allocating a PT; partially covered 2 MiB huge pages
    /// are split first via `frame_allocator`, reporting each newly allocated PT
    /// frame through `on_new_pt`. Returns `Ok(had_huge)` indicating whether any
    /// 2 MiB huge page was touched (either unmapped whole or split).
    pub fn unmap_user_range_splitting_no_flush<A, F, G>(
        &mut self,
        start: VirtAddr,
        len: usize,
        frame_allocator: &mut A,
        mut on_frame: F,
        mut on_new_pt: G,
    ) -> Result<bool, MapError>
    where
        A: FrameAllocator<Size4KiB>,
        F: FnMut(Page<Size4KiB>, PhysFrame<Size4KiB>),
        G: FnMut(PhysFrame<Size4KiB>),
    {
        if len == 0 || (start.as_u64() & 0xfff) != 0 || (len & 0xfff) != 0 {
            return Ok(false);
        }
        let start_u = start.as_u64();
        let Some(end_u) = start_u.checked_add(len as u64) else {
            return Err(MapError::InvalidRange);
        };
        if end_u > USER_HALF_END {
            return Err(MapError::InvalidRange);
        }
        let first_page = Page::containing_address(start);
        let last_page = Page::containing_address(VirtAddr::new(end_u - 4096));
        self.assert_domain_allows_mutation(first_page);
        self.assert_domain_allows_mutation(last_page);

        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }

        const PT_SPAN: u64 = 0x20_0000;
        let phys_offset = self.mapper.phys_offset().as_u64();
        let mut had_huge = false;
        let mut cur_v = start_u;

        while cur_v < end_u {
            let addr = VirtAddr::new(cur_v);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());
            let p1 = usize::from(addr.p1_index());
            let pt_end = ((cur_v & !(PT_SPAN - 1)).saturating_add(PT_SPAN)).min(end_u);
            let chunk = ((pt_end - cur_v) / 4096) as usize;

            let needs_split = {
                let pml4 = self.mapper.level_4_table();
                let pml4e = &pml4[p4];
                if user_parent(pml4e.flags())
                    && page_table_frame_address_valid(pml4e.addr().as_u64())
                {
                    let pdpt = unsafe {
                        &*(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *const PageTable)
                    };
                    let pdpte = &pdpt[p3];
                    let f3 = pdpte.flags();
                    if user_parent(f3)
                        && !f3.contains(PageTableFlags::HUGE_PAGE)
                        && page_table_frame_address_valid(pdpte.addr().as_u64())
                    {
                        let pd = unsafe {
                            &*(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *const PageTable)
                        };
                        let f2 = pd[p2].flags();
                        user_parent(f2)
                            && f2.contains(PageTableFlags::HUGE_PAGE)
                            && !(p1 == 0 && chunk == 512)
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if needs_split {
                if let Some(pt_frame) = self.split_user_2m_to_4k_no_flush(addr, frame_allocator)? {
                    had_huge = true;
                    on_new_pt(pt_frame);
                }
            }

            let pml4 = self.mapper.level_4_table_mut();
            let pml4e = &pml4[p4];
            if user_parent(pml4e.flags()) && page_table_frame_address_valid(pml4e.addr().as_u64()) {
                let pdpt = unsafe {
                    &mut *(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable)
                };
                let pdpte = &pdpt[p3];
                let f3 = pdpte.flags();
                if user_parent(f3)
                    && !f3.contains(PageTableFlags::HUGE_PAGE)
                    && page_table_frame_address_valid(pdpte.addr().as_u64())
                {
                    let pd = unsafe {
                        &mut *(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable)
                    };
                    let pde = &mut pd[p2];
                    let f2 = pde.flags();
                    if user_parent(f2)
                        && f2.contains(PageTableFlags::HUGE_PAGE)
                        && p1 == 0
                        && chunk == 512
                        && page_table_frame_address_valid(pde.addr().as_u64())
                    {
                        had_huge = true;
                        let base_phys = pde.addr().as_u64() & !0x1f_ffff;
                        pde.set_unused();
                        let _ = crate::rmap::rmap_remove_pte_huge_2m(
                            base_phys,
                            self.root_phys,
                            cur_v as usize,
                        );
                        for offset in 0..512usize {
                            let frame = PhysFrame::containing_address(PhysAddr::new(
                                base_phys + (offset as u64) * 4096,
                            ));
                            let page = Page::containing_address(VirtAddr::new(
                                cur_v + (offset as u64) * 4096,
                            ));
                            on_frame(page, frame);
                        }
                    } else if user_parent(f2)
                        && !f2.contains(PageTableFlags::HUGE_PAGE)
                        && page_table_frame_address_valid(pde.addr().as_u64())
                    {
                        let pt = unsafe {
                            &mut *(phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable)
                        };
                        for offset in 0..chunk {
                            let pte = &mut pt[p1 + offset];
                            let flags = pte.flags();
                            if flags.contains(PageTableFlags::PRESENT) {
                                if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                                    continue;
                                }
                                let frame = PhysFrame::containing_address(pte.addr());
                                pte.set_unused();
                                let va = cur_v + (offset as u64) * 4096;
                                let _ = crate::rmap::rmap_remove_pte(
                                    frame.start_address().as_u64(),
                                    self.root_phys,
                                    va as usize,
                                );
                                let page = Page::containing_address(VirtAddr::new(va));
                                on_frame(page, frame);
                            } else {
                                let raw_pte =
                                    unsafe { *(pte as *const PageTableEntry as *const u64) };
                                if is_swap_pte(raw_pte) {
                                    pte.set_unused();
                                    notify_swap_pte_freed(raw_pte);
                                } else {
                                    let phys = pte.addr();
                                    if phys.as_u64() != 0 {
                                        let frame = PhysFrame::containing_address(phys);
                                        pte.set_unused();
                                        let va = cur_v + (offset as u64) * 4096;
                                        let _ = crate::rmap::rmap_remove_pte(
                                            phys.as_u64(),
                                            self.root_phys,
                                            va as usize,
                                        );
                                        let page = Page::containing_address(VirtAddr::new(va));
                                        on_frame(page, frame);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            cur_v = pt_end;
        }
        Ok(had_huge)
    }

    /// Replace a present 4 KiB leaf without ever making it non-present.
    ///
    /// LEAD-G8-CHILDREN-SEGV-1: readers do not acquire PT_LOCK. An unmap/map
    /// pair therefore kills a sibling that walks the page during the gap.
    /// Validate the entire walk first, then publish frame and flags with one
    /// aligned atomic store. No allocation or fallible work follows the store.
    ///
    /// The caller holds the address-space PT lock, owns `new_frame`, and must
    /// synchronously flush all CPUs sharing this address space BEFORE releasing
    /// `expected_frame`. On error the old mapping and both frames' ownership are unchanged.
    pub fn replace_page(
        &mut self,
        page: Page<Size4KiB>,
        expected_frame: PhysFrame<Size4KiB>,
        new_frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
    ) -> Result<(), ReplacePageError> {
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(ReplacePageError::KernelOwned);
        }
        let addr = page.start_address();
        let mut table = self.mapper.level_4_table_mut();
        for index in [addr.p4_index(), addr.p3_index(), addr.p2_index()] {
            let entry = &table[index];
            if !entry.flags().contains(PageTableFlags::PRESENT) {
                return Err(ReplacePageError::PageNotMapped);
            }
            if entry.flags().contains(PageTableFlags::HUGE_PAGE) {
                return Err(ReplacePageError::ParentEntryHugePage);
            }
            if !page_table_frame_address_valid(entry.addr().as_u64()) {
                return Err(ReplacePageError::InvalidFrameAddress);
            }
            // SAFETY: AS PT lock protects this present, direct-mapped table.
            table = unsafe { &mut *phys_to_virt(entry.addr()).as_mut_ptr::<PageTable>() };
        }
        replace_present_leaf(
            &mut table[addr.p1_index()],
            expected_frame,
            new_frame,
            flags,
        )?;
        if addr.as_u64() < USER_HALF_END && expected_frame != new_frame {
            let va = addr.as_u64() as usize;
            let _ = crate::rmap::rmap_remove_pte(
                expected_frame.start_address().as_u64(),
                self.root_phys,
                va,
            );
            if flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                let _ = crate::rmap::rmap_add(
                    new_frame.start_address().as_u64(),
                    self.root_phys,
                    va,
                    crate::rmap::RMAP_FLAG_ANON,
                );
            }
        }
        Ok(())
    }

    /// 取消映射虚拟页
    pub fn unmap_page(&mut self, page: Page) -> Result<PhysFrame, UnmapError> {
        use x86_64::structures::paging::mapper::UnmapError as X64UnmapError;

        self.assert_domain_allows_mutation(page);

        // Never clear an identity-map or split-MMIO leaf.
        if self.lower_half_kernel_owned(page) {
            return Err(UnmapError::KernelOwned);
        }

        let (frame, flush) = self.mapper.unmap(page).map_err(|e| match e {
            X64UnmapError::PageNotMapped => UnmapError::PageNotMapped,
            X64UnmapError::ParentEntryHugePage => UnmapError::ParentEntryHugePage,
            X64UnmapError::InvalidFrameAddress(_) => UnmapError::InvalidFrameAddress,
        })?;

        flush.ignore();
        crate::tlb_shootdown::flush_page_local(page.start_address());
        if page.start_address().as_u64() < USER_HALF_END {
            let _ = crate::rmap::rmap_remove_pte(
                frame.start_address().as_u64(),
                self.root_phys,
                page.start_address().as_u64() as usize,
            );
        }
        Ok(frame)
    }

    /// Reclaim a physical frame referenced by a non-present leaf PTE.
    ///
    /// When `mprotect(PROT_NONE)` clears the PRESENT bit, the physical frame
    /// address remains encoded in the PTE.  Standard `unmap_page()` returns
    /// `PageNotMapped` for such entries, causing `sys_munmap` to silently skip
    /// the frame — a memory leak that also breaks cgroup charge-balance.
    ///
    /// This method walks from the manager's existing PML4 reference (avoiding
    /// a second `&mut` alias from re-reading CR3) and, if the leaf PTE is
    /// non-present but contains a non-zero physical address, extracts the
    /// frame, clears the PTE, and returns it.
    ///
    /// Must be called while the address-space PT lock is held (inside `with_current_manager`).
    pub fn take_nonpresent_leaf_frame(&mut self, page: Page) -> Option<PhysFrame> {
        self.assert_domain_allows_mutation(page);
        // A non-present entry under a supervisor parent is kernel
        // state, not a frame a user mapping left behind.
        if self.lower_half_kernel_owned(page) {
            return None;
        }
        let addr = page.start_address();
        let pml4_idx = usize::from(addr.p4_index());
        let pdpt_idx = usize::from(addr.p3_index());
        let pd_idx = usize::from(addr.p2_index());
        let pt_idx = usize::from(addr.p1_index());

        // Walk from the mapper's PML4 — no aliasing, no second CR3 read.
        let pml4 = self.mapper.level_4_table_mut();

        // PML4 → PDPT
        let pml4e = &pml4[pml4_idx];
        if !pml4e.flags().contains(PageTableFlags::PRESENT) {
            return None;
        }
        let pdpt: &mut PageTable = unsafe { &mut *phys_to_virt(pml4e.addr()).as_mut_ptr() };

        // PDPT → PD
        let pdpte = &pdpt[pdpt_idx];
        let pdpte_flags = pdpte.flags();
        if !pdpte_flags.contains(PageTableFlags::PRESENT) {
            return None;
        }
        if pdpte_flags.contains(PageTableFlags::HUGE_PAGE) {
            return None; // 1GiB huge page — not a 4KiB leaf
        }
        let pd: &mut PageTable = unsafe { &mut *phys_to_virt(pdpte.addr()).as_mut_ptr() };

        // PD → PT
        let pde = &pd[pd_idx];
        let pde_flags = pde.flags();
        if !pde_flags.contains(PageTableFlags::PRESENT) {
            return None;
        }
        if pde_flags.contains(PageTableFlags::HUGE_PAGE) {
            return None; // 2MiB huge page — not a 4KiB leaf
        }
        let pt: &mut PageTable = unsafe { &mut *phys_to_virt(pde.addr()).as_mut_ptr() };

        // Read leaf PTE
        let pte = &mut pt[pt_idx];

        // Only interested in non-present entries.
        if pte.flags().contains(PageTableFlags::PRESENT) {
            return None;
        }

        let raw = unsafe { *(pte as *const PageTableEntry as *const u64) };
        if is_swap_pte(raw) {
            // Never return encoded Swap PTE bits as a physical frame; clear and
            // release the swap slot through the registered drop hook.
            pte.set_unused();
            notify_swap_pte_freed(raw);
            return None;
        }

        let phys = pte.addr();
        if phys.as_u64() == 0 {
            return None; // Truly empty — nothing to reclaim
        }

        // Reclaim: extract frame and clear PTE
        let frame = PhysFrame::containing_address(phys);
        pte.set_unused();
        if addr.as_u64() < USER_HALF_END {
            let _ =
                crate::rmap::rmap_remove_pte(phys.as_u64(), self.root_phys, addr.as_u64() as usize);
        }
        Some(frame)
    }

    /// Reclaim now-empty intermediate page tables after a rollback
    /// has cleared this operation's leaf PTEs.
    ///
    /// `map_page`/`map_to` pulls intermediate PT/PD frames from the supplied
    /// allocator (`create_next_table`). When an mmap / mprotect-Path-A commit
    /// OOMs partway, the unwind unmaps the leaf PTEs and frees the DATA frames,
    /// but the intermediate tables it created are orphaned until address-space
    /// teardown. This walks `[start, start+len)` and, for every PT and PD table
    /// that is now **entirely empty**, clears the parent entry pointing at it and
    /// queues the freed frame into `frames_to_free`.
    ///
    /// # Scope
    ///
    /// Only the **PT** and **PD** levels are pruned. These clear a PDE / PDPTE in
    /// a PDPT/PD that is *shared by value* between the kernel root and the KPTI
    /// user root (only PML4 entries are copied per-root — see `fork.rs`), so the
    /// change is visible through both roots with no mirroring. The PDPT level is
    /// intentionally **not** pruned: freeing a PDPT means clearing a PML4E, which
    /// would have to be mirrored into the KPTI user root. A tracked PDPT that is
    /// still referenced by the exact PML4E is explicitly accounted as retained;
    /// the residual is at most one frame per fresh 512-GiB region and remains
    /// reachable for reuse/exit reclamation.
    ///
    /// # Safety invariant
    ///
    /// A table is freed **iff all 512 entries are unused**. Under `PT_LOCK` (held
    /// via `with_current_manager`) writers are serialized, so a table still
    /// reachable by any other live mapping retains at least one present entry and
    /// is never freed; an all-empty table can only be one this operation created
    /// (or one whose last mapping this rollback removed) → safe to free. HUGE_PAGE
    /// parents are leaf mappings, never walked or freed.
    ///
    /// The parent entry is cleared **only if the frame is successfully queued**;
    /// otherwise the table is left present (and reclaimed at teardown), so a frame
    /// is never orphaned by a clear-without-free.
    ///
    /// # Caller contract
    ///
    /// - Hold `PT_LOCK` (inside `with_current_manager`).
    /// - Have already cleared every leaf PTE this operation mapped in the range.
    /// - Pass the SAME `len` used for the post-rollback `flush_current_as_range`,
    ///   and free `frames_to_free` only AFTER that flush — so the paging-structure
    ///   caches referencing the freed tables are invalidated before reuse (the
    ///   freed frames ride the existing 3-phase data-frame free).
    pub unsafe fn prune_empty_tables_in_range(
        &mut self,
        start: VirtAddr,
        len: usize,
        frames_to_free: &mut Vec<PhysFrame>,
    ) {
        if self.prune_empty_tables_in_range_no_flush(start, len, frames_to_free) {
            // A collapsed PDE/PDPTE removes a paging-structure entry that
            // spans up to 2 MiB / 1 GiB — beyond the caller's leaf-range flush. Issue a
            // full TLB + paging-structure-cache shootdown (all CPUs) so no stale cached
            // parent translation can reference a freed table frame once the caller
            // returns it to the allocator.
            crate::tlb_shootdown::flush_current_as_all();
        }
    }

    /// Detach now-empty PT/PD tables in `[start, start + len)` without issuing
    /// the post-prune TLB shootdown, returning `true` iff any parent PDE/PDPTE
    /// was cleared.
    ///
    /// # Safety
    /// Same caller contract as [`Self::prune_empty_tables_in_range`], plus:
    /// whenever this returns `true`, the caller MUST invoke
    /// `flush_current_as_all()` before releasing `PT_LOCK` or freeing any
    /// frame in `frames_to_free`.
    pub unsafe fn prune_empty_tables_in_range_no_flush(
        &mut self,
        start: VirtAddr,
        len: usize,
        frames_to_free: &mut Vec<PhysFrame>,
    ) -> bool {
        if len == 0 {
            return false;
        }

        /// 2 MiB — virtual span covered by one PT (512 × 4 KiB).
        const PT_SPAN: u64 = 0x20_0000;
        /// 1 GiB — virtual span covered by one PD (512 × 2 MiB).
        const PD_SPAN: u64 = 0x4000_0000;

        #[inline]
        fn table_empty(table: &PageTable) -> bool {
            // SAFETY: `PageTable` is `#[repr(C, align(4096))]` containing 512
            // `PageTableEntry` values, each a single `u64` (`is_unused() == (raw == 0)`).
            let words = unsafe { &*(table as *const PageTable as *const [u64; 512]) };
            let mut i = 0usize;
            while i < 512 {
                let acc = words[i]
                    | words[i + 1]
                    | words[i + 2]
                    | words[i + 3]
                    | words[i + 4]
                    | words[i + 5]
                    | words[i + 6]
                    | words[i + 7];
                if acc != 0 {
                    return false;
                }
                i += 8;
            }
            true
        }

        // Every caller prunes a user range. A table
        // reached through a supervisor-only entry belongs to the kernel's
        // identity map, which other address spaces share; freeing it would
        // leave their entries pointing at a reused frame. Only tables whose
        // whole path is USER_ACCESSIBLE are candidates.
        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }

        let start_u = start.as_u64();
        let end_u = start_u.saturating_add((len as u64).saturating_sub(1));
        // Set when any parent entry is collapsed; drives the post-pass full flush.
        let mut reclaimed_any = false;
        // PML4 reference (matches take_nonpresent_leaf_frame). We only READ PML4
        // entries here (never clear them), so no per-root KPTI mirroring is needed;
        // the lower PDPT/PD/PT frames are shared by value between both roots.
        let pml4 = self.mapper.level_4_table_mut();

        // ── PT pass: free empty PTs, clear their PDEs (in the shared PD). ──
        let mut cursor = start_u & !(PT_SPAN - 1);
        loop {
            let addr = VirtAddr::new(cursor);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());
            let p2 = usize::from(addr.p2_index());

            let pml4e = &pml4[p4];
            if user_parent(pml4e.flags()) {
                let pdpt = &mut *phys_to_virt(pml4e.addr()).as_mut_ptr::<PageTable>();
                let pdpte_flags = pdpt[p3].flags();
                if user_parent(pdpte_flags) && !pdpte_flags.contains(PageTableFlags::HUGE_PAGE) {
                    let pd = &mut *phys_to_virt(pdpt[p3].addr()).as_mut_ptr::<PageTable>();
                    let pde = &mut pd[p2];
                    let pde_flags = pde.flags();
                    if user_parent(pde_flags) && !pde_flags.contains(PageTableFlags::HUGE_PAGE) {
                        let pt = &*phys_to_virt(pde.addr()).as_ptr::<PageTable>();
                        if table_empty(pt) && frames_to_free.try_reserve(1).is_ok() {
                            frames_to_free.push(PhysFrame::containing_address(pde.addr()));
                            pde.set_unused();
                            reclaimed_any = true;
                        }
                    }
                }
            }

            match cursor.checked_add(PT_SPAN) {
                Some(next) if next <= end_u => cursor = next,
                _ => break,
            }
        }

        // If no PT was collapsed, no PD can have become empty during this pass;
        // skip the 512-entry PD scan.
        if !reclaimed_any {
            return false;
        }

        // ── PD pass: free empty PDs, clear their PDPTEs (in the shared PDPT). ──
        cursor = start_u & !(PD_SPAN - 1);
        loop {
            let addr = VirtAddr::new(cursor);
            let p4 = usize::from(addr.p4_index());
            let p3 = usize::from(addr.p3_index());

            let pml4e = &pml4[p4];
            if user_parent(pml4e.flags()) {
                let pdpt = &mut *phys_to_virt(pml4e.addr()).as_mut_ptr::<PageTable>();
                let pdpte = &mut pdpt[p3];
                let pdpte_flags = pdpte.flags();
                if user_parent(pdpte_flags) && !pdpte_flags.contains(PageTableFlags::HUGE_PAGE) {
                    let pd = &*phys_to_virt(pdpte.addr()).as_ptr::<PageTable>();
                    if table_empty(pd) && frames_to_free.try_reserve(1).is_ok() {
                        frames_to_free.push(PhysFrame::containing_address(pdpte.addr()));
                        pdpte.set_unused();
                        reclaimed_any = true;
                    }
                }
            }

            match cursor.checked_add(PD_SPAN) {
                Some(next) if next <= end_u => cursor = next,
                _ => break,
            }
        }

        reclaimed_any
    }

    /// Single-page combined unmap + empty-table prune fast path for 4 KiB
    /// `sys_munmap`: walks PML4 -> PDPT -> PD -> PT ONCE, clears the user leaf
    /// (present or non-present `PROT_NONE` backing frame, preserving R192-2
    /// supervisor-leaf protection), and prunes a now-empty PT (and PD if that
    /// collapsed the last PDE) directly into a 2-slot stack array with zero
    /// heap allocation.
    ///
    /// # Safety
    ///
    /// Caller must hold `PT_LOCK` for the active user address space and MUST
    /// execute a cross-CPU TLB shootdown (`flush_current_as_range`) before
    /// releasing `PT_LOCK`, releasing `PAGE_REF_COUNT`, or freeing any returned
    /// table frame.
    pub unsafe fn unmap_single_user_page_and_prune_no_flush(
        &mut self,
        start: VirtAddr,
    ) -> (
        Option<PhysFrame<Size4KiB>>,
        [Option<PhysFrame<Size4KiB>>; 2],
        usize,
    ) {
        let (leaf, pruned, pruned_len, _) =
            self.unmap_single_user_page_with_flags_and_prune_no_flush(start);
        (leaf.map(|(f, _)| f), pruned, pruned_len)
    }

    /// Single-page leaf unmap + empty PT/PD pruning without TLB flush, atomically
    /// clearing a present user PTE via `AtomicU64::swap(0, AcqRel)` and returning
    /// its final [`PageTableFlags`] alongside the removed frame. The last
    /// return value records whether a Swap PTE was cleared.
    ///
    /// # Safety
    ///
    /// Same caller contract as [`Self::unmap_single_user_page_and_prune_no_flush`].
    pub unsafe fn unmap_single_user_page_with_flags_and_prune_no_flush(
        &mut self,
        start: VirtAddr,
    ) -> (
        Option<(PhysFrame<Size4KiB>, PageTableFlags)>,
        [Option<PhysFrame<Size4KiB>>; 2],
        usize,
        bool,
    ) {
        let start_u = start.as_u64();
        if (start_u & 0xfff) != 0
            || start_u
                .checked_add(0x1000)
                .map_or(true, |e| e > USER_HALF_END)
        {
            return (None, [None; 2], 0, false);
        }
        let page = Page::<Size4KiB>::containing_address(start);
        self.assert_domain_allows_mutation(page);

        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }

        #[inline]
        fn table_empty(table: &PageTable) -> bool {
            let words = unsafe { &*(table as *const PageTable as *const [u64; 512]) };
            let mut i = 0usize;
            while i < 512 {
                let acc = words[i]
                    | words[i + 1]
                    | words[i + 2]
                    | words[i + 3]
                    | words[i + 4]
                    | words[i + 5]
                    | words[i + 6]
                    | words[i + 7];
                if acc != 0 {
                    return false;
                }
                i += 8;
            }
            true
        }

        let phys_offset = self.mapper.phys_offset().as_u64();
        let p4 = usize::from(start.p4_index());
        let p3 = usize::from(start.p3_index());
        let p2 = usize::from(start.p2_index());
        let p1 = usize::from(start.p1_index());

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[p4];
        if !user_parent(pml4e.flags()) || !page_table_frame_address_valid(pml4e.addr().as_u64()) {
            return (None, [None; 2], 0, false);
        }
        let pdpt = &mut *(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable);
        let pdpte = &mut pdpt[p3];
        let f3 = pdpte.flags();
        if !user_parent(f3)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return (None, [None; 2], 0, false);
        }
        let pd = &mut *(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable);
        let pde = &mut pd[p2];
        let f2 = pde.flags();
        if !user_parent(f2)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return (None, [None; 2], 0, false);
        }
        let pt = &mut *(phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable);
        let pte = &mut pt[p1];
        let flags = pte.flags();
        let mut swapped = false;
        let removed_leaf = if flags.contains(PageTableFlags::PRESENT) {
            if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                None
            } else {
                let frame = PhysFrame::containing_address(pte.addr());
                let old_raw = (&*(pte as *mut PageTableEntry
                    as *const core::sync::atomic::AtomicU64))
                    .swap(0, core::sync::atomic::Ordering::AcqRel);
                let cleared_flags = PageTableFlags::from_bits_truncate(old_raw);
                Some((frame, cleared_flags))
            }
        } else {
            let raw_pte = *(pte as *const PageTableEntry as *const u64);
            if is_swap_pte(raw_pte) {
                pte.set_unused();
                notify_swap_pte_freed(raw_pte);
                swapped = true;
                None
            } else {
                let phys = pte.addr();
                if phys.as_u64() != 0 {
                    let frame = PhysFrame::containing_address(phys);
                    pte.set_unused();
                    Some((frame, PageTableFlags::empty()))
                } else {
                    None
                }
            }
        };

        if let Some((frame, _)) = removed_leaf {
            let _ = crate::rmap::rmap_remove_pte(
                frame.start_address().as_u64(),
                self.root_phys,
                start_u as usize,
            );
        }

        let mut pruned = [None; 2];
        let mut pruned_len = 0usize;
        if table_empty(pt) {
            pruned[pruned_len] = Some(PhysFrame::containing_address(pde.addr()));
            pruned_len += 1;
            pde.set_unused();
            if table_empty(pd) {
                pruned[pruned_len] = Some(PhysFrame::containing_address(pdpte.addr()));
                pruned_len += 1;
                pdpte.set_unused();
            }
        }
        (removed_leaf, pruned, pruned_len, swapped)
    }

    /// Single-page leaf unmap without scanning/pruning empty PT/PD tables
    /// (for `madvise(MADV_DONTNEED)` where the page is commonly re-faulted).
    ///
    /// # Safety
    ///
    /// Same caller contract as [`Self::unmap_single_user_page_and_prune_no_flush`].
    pub unsafe fn unmap_single_user_page_no_flush(
        &mut self,
        start: VirtAddr,
    ) -> Option<PhysFrame<Size4KiB>> {
        let start_u = start.as_u64();
        if (start_u & 0xfff) != 0
            || start_u
                .checked_add(0x1000)
                .map_or(true, |e| e > USER_HALF_END)
        {
            return None;
        }
        let page = Page::<Size4KiB>::containing_address(start);
        self.assert_domain_allows_mutation(page);

        #[inline]
        fn user_parent(flags: PageTableFlags) -> bool {
            flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
        }

        let phys_offset = self.mapper.phys_offset().as_u64();
        let p4 = usize::from(start.p4_index());
        let p3 = usize::from(start.p3_index());
        let p2 = usize::from(start.p2_index());
        let p1 = usize::from(start.p1_index());

        let pml4 = self.mapper.level_4_table_mut();
        let pml4e = &pml4[p4];
        if !user_parent(pml4e.flags()) || !page_table_frame_address_valid(pml4e.addr().as_u64()) {
            return None;
        }
        let pdpt = &mut *(phys_offset.wrapping_add(pml4e.addr().as_u64()) as *mut PageTable);
        let pdpte = &mut pdpt[p3];
        let f3 = pdpte.flags();
        if !user_parent(f3)
            || f3.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pdpte.addr().as_u64())
        {
            return None;
        }
        let pd = &mut *(phys_offset.wrapping_add(pdpte.addr().as_u64()) as *mut PageTable);
        let pde = &mut pd[p2];
        let f2 = pde.flags();
        if !user_parent(f2)
            || f2.contains(PageTableFlags::HUGE_PAGE)
            || !page_table_frame_address_valid(pde.addr().as_u64())
        {
            return None;
        }
        let pt = &mut *(phys_offset.wrapping_add(pde.addr().as_u64()) as *mut PageTable);
        let pte = &mut pt[p1];
        let flags = pte.flags();
        let removed = if flags.contains(PageTableFlags::PRESENT) {
            if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                None
            } else {
                let frame = PhysFrame::containing_address(pte.addr());
                pte.set_unused();
                Some(frame)
            }
        } else {
            let raw_pte = *(pte as *const PageTableEntry as *const u64);
            if is_swap_pte(raw_pte) {
                pte.set_unused();
                notify_swap_pte_freed(raw_pte);
                None
            } else {
                let phys = pte.addr();
                if phys.as_u64() != 0 {
                    let frame = PhysFrame::containing_address(phys);
                    pte.set_unused();
                    Some(frame)
                } else {
                    None
                }
            }
        };
        if let Some(frame) = removed {
            let _ = crate::rmap::rmap_remove_pte(
                frame.start_address().as_u64(),
                self.root_phys,
                start_u as usize,
            );
        }
        removed
    }

    /// 转换虚拟地址到物理地址
    /// allocation-free accounting for intermediate frames created
    /// by a failed fixed-size mapping transaction.
    ///
    /// After the caller clears every leaf PTE it installed, this detaches tracked
    /// empty PT frames. Runtime callers pass `detach_upper_tables = false`, so
    /// empty PD/PDPT frames remain linked: KPTI roots may copy upper entries by
    /// value. A pre-KPTI boot-exclusive caller may pass `true` only when it proves
    /// that the active PML4 is the sole root containing the transaction's entries;
    /// that mode detaches every tracked empty level bottom-up.
    ///
    /// Any detached PT is followed by a synchronous full cross-CPU flush before
    /// return. The caller may free the returned frames after dropping PT_LOCK.
    ///
    /// # Safety
    ///
    /// The caller must hold PT_LOCK, must have removed all leaves installed by
    /// this transaction, and must pass only frames allocated by the transaction's
    /// recording frame allocator. `detach_upper_tables = true` additionally
    /// requires exclusive ownership of the active root and absence of peer roots.
    pub unsafe fn rollback_tracked_leaf_tables<const TRACKED: usize, const RECLAIMED: usize>(
        &mut self,
        start: VirtAddr,
        len: usize,
        tracked: &[Option<PhysFrame<Size4KiB>>; TRACKED],
        tracked_len: usize,
        reclaimed: &mut [Option<PhysFrame<Size4KiB>>; RECLAIMED],
        detach_upper_tables: bool,
    ) -> TrackedTableRollback {
        const PT_SPAN: u64 = 0x20_0000;
        const PD_SPAN: u64 = 0x4000_0000;
        const PML4_SPAN: u64 = 0x80_0000_0000;

        #[inline]
        fn empty(table: &PageTable) -> bool {
            table.iter().all(|entry| entry.is_unused())
        }

        #[inline]
        fn tracked_index<const N: usize>(
            tracked: &[Option<PhysFrame<Size4KiB>>; N],
            tracked_len: usize,
            frame: PhysFrame<Size4KiB>,
        ) -> Option<usize> {
            (0..tracked_len).find(|index| tracked[*index] == Some(frame))
        }

        // A retained parent need not be structurally empty. Prove that
        // each occupied entry names a retained, leaf-free child from the earlier
        // pass at the correct level. Never follow or bless an unknown child,
        // huge leaf, hidden non-present ownership, or a detached frame.
        fn retained_children_only<const N: usize>(
            table: &PageTable,
            tracked: &[Option<PhysFrame<Size4KiB>>; N],
            tracked_len: usize,
            retained_levels: &[u8; N],
            child_level: u8,
        ) -> bool {
            table.iter().all(|entry| {
                entry.is_unused()
                    || (entry.flags().contains(PageTableFlags::PRESENT)
                        && !entry.flags().contains(PageTableFlags::HUGE_PAGE)
                        && tracked_index(
                            tracked,
                            tracked_len,
                            PhysFrame::containing_address(entry.addr()),
                        )
                        .is_some_and(|index| retained_levels[index] == child_level))
            })
        }

        if tracked_len > TRACKED || len == 0 || reclaimed.iter().any(Option::is_some) {
            return TrackedTableRollback {
                reclaimed_count: 0,
                retained_count: 0,
                all_accounted: tracked_len == 0 && len != 0,
            };
        }

        let mut valid = true;
        for index in 0..tracked_len {
            let Some(frame) = tracked[index] else {
                valid = false;
                continue;
            };
            if tracked[..index]
                .iter()
                .any(|candidate| *candidate == Some(frame))
            {
                valid = false;
            }
        }
        if !valid {
            return TrackedTableRollback {
                reclaimed_count: 0,
                retained_count: 0,
                all_accounted: false,
            };
        }

        let start_u = start.as_u64();
        let Some(end_u) = (len as u64)
            .checked_sub(1)
            .and_then(|tail| start_u.checked_add(tail))
        else {
            return TrackedTableRollback {
                reclaimed_count: 0,
                retained_count: 0,
                all_accounted: false,
            };
        };

        let mut accounted = [false; TRACKED];
        let mut retained_levels = [0u8; TRACKED];
        let mut reclaimed_count = 0usize;
        let mut retained_count = 0usize;
        let mut detached_any = false;
        let pml4 = self.mapper.level_4_table_mut();

        // Bottom-up PT pass. The range iterator visits each possible PT parent
        // once even when the four-page stack straddles a 2 MiB boundary.
        let mut cursor = start_u & !(PT_SPAN - 1);
        loop {
            let addr = VirtAddr::new(cursor);
            let pml4e = &pml4[usize::from(addr.p4_index())];
            if pml4e.flags().contains(PageTableFlags::PRESENT) {
                let pdpt = &mut *phys_to_virt(pml4e.addr()).as_mut_ptr::<PageTable>();
                let pdpte = &pdpt[usize::from(addr.p3_index())];
                let pdpte_flags = pdpte.flags();
                if pdpte_flags.contains(PageTableFlags::PRESENT)
                    && !pdpte_flags.contains(PageTableFlags::HUGE_PAGE)
                {
                    let pd = &mut *phys_to_virt(pdpte.addr()).as_mut_ptr::<PageTable>();
                    let pde = &mut pd[usize::from(addr.p2_index())];
                    let pde_flags = pde.flags();
                    if pde_flags.contains(PageTableFlags::PRESENT)
                        && !pde_flags.contains(PageTableFlags::HUGE_PAGE)
                    {
                        let frame = PhysFrame::containing_address(pde.addr());
                        if let Some(index) = tracked_index(tracked, tracked_len, frame) {
                            let pt = &*phys_to_virt(pde.addr()).as_ptr::<PageTable>();
                            if accounted[index] || !empty(pt) {
                                valid = false;
                            } else if let Some(output) =
                                reclaimed.iter_mut().find(|slot| slot.is_none())
                            {
                                *output = Some(frame);
                                accounted[index] = true;
                                reclaimed_count += 1;
                                pde.set_unused();
                                detached_any = true;
                            } else {
                                // Still fully accounted: it remains reachable
                                // and empty, and later stack mappings reuse it.
                                accounted[index] = true;
                                retained_levels[index] = 1;
                                retained_count += 1;
                            }
                        }
                    }
                }
            }

            match cursor.checked_add(PT_SPAN) {
                Some(next) if next <= end_u => cursor = next,
                _ => break,
            }
        }

        // Account newly created PDs after their tracked PT children have been
        // detached. Runtime callers retain them for KPTI alias safety. A
        // pre-KPTI boot-exclusive caller may prove that no peer root exists and
        // request complete bottom-up detachment.
        cursor = start_u & !(PD_SPAN - 1);
        loop {
            let addr = VirtAddr::new(cursor);
            let pml4e = &pml4[usize::from(addr.p4_index())];
            if pml4e.flags().contains(PageTableFlags::PRESENT) {
                let pdpt = &mut *phys_to_virt(pml4e.addr()).as_mut_ptr::<PageTable>();
                let pdpte = &mut pdpt[usize::from(addr.p3_index())];
                let flags = pdpte.flags();
                if flags.contains(PageTableFlags::PRESENT)
                    && !flags.contains(PageTableFlags::HUGE_PAGE)
                {
                    let frame = PhysFrame::containing_address(pdpte.addr());
                    if let Some(index) = tracked_index(tracked, tracked_len, frame) {
                        let pd = &*phys_to_virt(pdpte.addr()).as_ptr::<PageTable>();
                        if empty(pd)
                            || (!detach_upper_tables
                                && retained_children_only(
                                    pd,
                                    tracked,
                                    tracked_len,
                                    &retained_levels,
                                    1,
                                ))
                        {
                            if !accounted[index] {
                                if detach_upper_tables {
                                    if let Some(output) =
                                        reclaimed.iter_mut().find(|slot| slot.is_none())
                                    {
                                        *output = Some(frame);
                                        accounted[index] = true;
                                        reclaimed_count += 1;
                                        pdpte.set_unused();
                                        detached_any = true;
                                    } else {
                                        valid = false;
                                    }
                                } else {
                                    accounted[index] = true;
                                    retained_levels[index] = 2;
                                    retained_count += 1;
                                }
                            } else {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                    }
                }
            }

            match cursor.checked_add(PD_SPAN) {
                Some(next) if next <= end_u => cursor = next,
                _ => break,
            }
        }

        // Account newly allocated PDPTs last. Runtime callers retain them because
        // a KPTI peer root may carry the same PML4 entry by value. The guarded
        // boot-stack caller runs before peer roots exist and can detach the now-
        // empty tracked PDPT from the sole live PML4.
        cursor = start_u & !(PML4_SPAN - 1);
        loop {
            let addr = VirtAddr::new(cursor);
            let pml4e = &mut pml4[usize::from(addr.p4_index())];
            if pml4e.flags().contains(PageTableFlags::PRESENT) {
                let frame = PhysFrame::containing_address(pml4e.addr());
                if let Some(index) = tracked_index(tracked, tracked_len, frame) {
                    let pdpt = &*phys_to_virt(pml4e.addr()).as_ptr::<PageTable>();
                    if !empty(pdpt)
                        && (detach_upper_tables
                            || !retained_children_only(
                                pdpt,
                                tracked,
                                tracked_len,
                                &retained_levels,
                                2,
                            ))
                    {
                        valid = false;
                    } else if !accounted[index] {
                        if detach_upper_tables {
                            if let Some(output) = reclaimed.iter_mut().find(|slot| slot.is_none()) {
                                *output = Some(frame);
                                accounted[index] = true;
                                reclaimed_count += 1;
                                pml4e.set_unused();
                                detached_any = true;
                            } else {
                                valid = false;
                            }
                        } else {
                            accounted[index] = true;
                            retained_levels[index] = 3;
                            retained_count += 1;
                        }
                    } else {
                        valid = false;
                    }
                }
            }

            match cursor.checked_add(PML4_SPAN) {
                Some(next) if next <= end_u => cursor = next,
                _ => break,
            }
        }

        if detached_any {
            crate::tlb_shootdown::flush_all_address_spaces();
        }

        TrackedTableRollback {
            reclaimed_count,
            retained_count,
            all_accounted: valid && accounted[..tracked_len].iter().all(|entry| *entry),
        }
    }

    pub fn translate_addr(&self, addr: VirtAddr) -> Option<PhysAddr> {
        self.translate_with_flags(addr).map(|(phys, _)| phys)
    }

    /// 转换虚拟地址到物理地址并返回页表标志
    pub fn translate_with_flags(&self, addr: VirtAddr) -> Option<(PhysAddr, PageTableFlags)> {
        use x86_64::structures::paging::mapper::TranslateResult;

        match self.mapper.translate(addr) {
            // The mapper treats any nonzero final slot as mapped. A
            // reservation is never a translation to physical page zero.
            TranslateResult::Mapped { frame, flags, .. }
                if flags.bits() == MOVE_RESERVATION && frame.start_address().as_u64() == 0 =>
            {
                None
            }
            TranslateResult::Mapped {
                frame,
                offset,
                flags,
                ..
            } => Some((frame.start_address() + offset, flags)),
            TranslateResult::NotMapped | TranslateResult::InvalidFrameAddress(_) => None,
        }
    }

    /// 修改页的标志位
    /// Single-walk user-page flag update WITHOUT local TLB flush (caller MUST
    /// invoke `tlb_shootdown::flush_current_as_page` when `Ok(true)` is returned).
    ///
    /// Combines `translate_with_flags` + `update_flags` into a single 4-level walk
    /// and eliminates the duplicate `invlpg` + `invpcid` previously performed by
    /// `update_flags` followed by `flush_current_as_page` in `sys_mprotect`.
    pub fn update_user_page_flags_no_flush<F>(
        &mut self,
        page: Page,
        reconcile: F,
    ) -> Result<bool, UpdateFlagsError>
    where
        F: FnOnce(PageTableFlags) -> Option<PageTableFlags>,
    {
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(UpdateFlagsError::KernelOwned);
        }
        let vaddr = page.start_address();
        let l4_idx = vaddr.p4_index();
        let l3_idx = vaddr.p3_index();
        let l2_idx = vaddr.p2_index();
        let l1_idx = vaddr.p1_index();
        let phys_off = self.mapper.phys_offset().as_u64();

        unsafe {
            let p4_entry = &self.mapper.level_4_table()[l4_idx];
            let p4_flags = p4_entry.flags();
            if !p4_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p4_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p4_addr = p4_entry.addr().as_u64();
            if !page_table_frame_address_valid(p4_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p3 = &*((p4_addr + phys_off) as *const PageTable);
            let p3_entry = &p3[l3_idx];
            let p3_flags = p3_entry.flags();
            if !p3_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p3_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p3_addr = p3_entry.addr().as_u64();
            if !page_table_frame_address_valid(p3_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p2 = &*((p3_addr + phys_off) as *const PageTable);
            let p2_entry = &p2[l2_idx];
            let p2_flags = p2_entry.flags();
            if !p2_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p2_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p2_addr = p2_entry.addr().as_u64();
            if !page_table_frame_address_valid(p2_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p1 = &mut *((p2_addr + phys_off) as *mut PageTable);
            let p1_entry = &mut p1[l1_idx];
            let current_flags = p1_entry.flags();
            if !current_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if let Some(new_flags) = reconcile(current_flags) {
                p1_entry.set_flags(new_flags);
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }

    /// Atomically clear `PageTableFlags::WRITABLE` on a present 4 KiB user leaf
    /// PTE without flushing the TLB.
    ///
    /// Uses an atomic `fetch_and` (`lock and` on x86-64) directly on the live
    /// leaf PTE word so concurrent hardware `ACCESSED` / `DIRTY` updates from
    /// sibling CPUs are never lost between a read and a write. Returns
    /// `Ok(true)` if `WRITABLE` was previously set (caller must flush the TLB
    /// before sampling `DIRTY` or releasing frames), `Ok(false)` if already
    /// read-only, or an error if not a present 4 KiB user leaf.
    pub fn clear_user_page_writable_atomic_no_flush(
        &mut self,
        page: Page,
    ) -> Result<bool, UpdateFlagsError> {
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(UpdateFlagsError::KernelOwned);
        }
        let vaddr = page.start_address();
        let l4_idx = vaddr.p4_index();
        let l3_idx = vaddr.p3_index();
        let l2_idx = vaddr.p2_index();
        let l1_idx = vaddr.p1_index();
        let phys_off = self.mapper.phys_offset().as_u64();

        unsafe {
            let p4_entry = &self.mapper.level_4_table()[l4_idx];
            let p4_flags = p4_entry.flags();
            if !p4_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p4_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p4_addr = p4_entry.addr().as_u64();
            if !page_table_frame_address_valid(p4_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p3 = &*((p4_addr + phys_off) as *const PageTable);
            let p3_entry = &p3[l3_idx];
            let p3_flags = p3_entry.flags();
            if !p3_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p3_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p3_addr = p3_entry.addr().as_u64();
            if !page_table_frame_address_valid(p3_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p2 = &*((p3_addr + phys_off) as *const PageTable);
            let p2_entry = &p2[l2_idx];
            let p2_flags = p2_entry.flags();
            if !p2_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p2_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p2_addr = p2_entry.addr().as_u64();
            if !page_table_frame_address_valid(p2_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            const _: () = assert!(
                core::mem::size_of::<PageTableEntry>() == core::mem::size_of::<AtomicU64>()
                    && core::mem::align_of::<PageTableEntry>()
                        == core::mem::align_of::<AtomicU64>()
            );
            let p1 = &mut *((p2_addr + phys_off) as *mut PageTable);
            let atomic_pte = &*((&mut p1[l1_idx] as *mut PageTableEntry).cast::<AtomicU64>());
            let current = atomic_pte.load(Ordering::Acquire);
            if (current & PageTableFlags::PRESENT.bits()) == 0 {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if (current & PageTableFlags::WRITABLE.bits()) == 0 {
                return Ok(false);
            }
            let prev = atomic_pte.fetch_and(!PageTableFlags::WRITABLE.bits(), Ordering::AcqRel);
            Ok((prev & PageTableFlags::WRITABLE.bits()) != 0)
        }
    }

    /// Atomically update permission/software flags on a present 4 KiB user leaf
    /// PTE without flushing the TLB, preserving concurrent hardware `ACCESSED`
    /// and `DIRTY` bit updates from sibling CPUs.
    ///
    /// Returns `Ok(true)` if any non-`ACCESSED`/`DIRTY` flag bit changed (caller
    /// must flush the TLB), `Ok(false)` if the live permission bits already match
    /// (zero PTE write), or an error if not a present 4 KiB user leaf.
    pub fn update_user_page_flags_atomic_no_flush(
        &mut self,
        page: Page,
        new_flags: PageTableFlags,
    ) -> Result<bool, UpdateFlagsError> {
        self.assert_domain_allows_mutation(page);
        if self.lower_half_kernel_owned(page) {
            return Err(UpdateFlagsError::KernelOwned);
        }
        let vaddr = page.start_address();
        let l4_idx = vaddr.p4_index();
        let l3_idx = vaddr.p3_index();
        let l2_idx = vaddr.p2_index();
        let l1_idx = vaddr.p1_index();
        let phys_off = self.mapper.phys_offset().as_u64();

        unsafe {
            let p4_entry = &self.mapper.level_4_table()[l4_idx];
            let p4_flags = p4_entry.flags();
            if !p4_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p4_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p4_addr = p4_entry.addr().as_u64();
            if !page_table_frame_address_valid(p4_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p3 = &*((p4_addr + phys_off) as *const PageTable);
            let p3_entry = &p3[l3_idx];
            let p3_flags = p3_entry.flags();
            if !p3_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p3_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p3_addr = p3_entry.addr().as_u64();
            if !page_table_frame_address_valid(p3_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p2 = &*((p3_addr + phys_off) as *const PageTable);
            let p2_entry = &p2[l2_idx];
            let p2_flags = p2_entry.flags();
            if !p2_flags.contains(PageTableFlags::PRESENT) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if p2_flags.contains(PageTableFlags::HUGE_PAGE) {
                return Err(UpdateFlagsError::ParentEntryHugePage);
            }
            let p2_addr = p2_entry.addr().as_u64();
            if !page_table_frame_address_valid(p2_addr) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            const _: () = assert!(
                core::mem::size_of::<PageTableEntry>() == core::mem::size_of::<AtomicU64>()
                    && core::mem::align_of::<PageTableEntry>()
                        == core::mem::align_of::<AtomicU64>()
            );
            let p1 = &mut *((p2_addr + phys_off) as *mut PageTable);
            let atomic_pte = &*((&mut p1[l1_idx] as *mut PageTableEntry).cast::<AtomicU64>());
            let hw_bits = PageTableFlags::ACCESSED.bits() | PageTableFlags::DIRTY.bits();
            let desired_bits = new_flags.bits() & !hw_bits;
            loop {
                let cur = atomic_pte.load(Ordering::Acquire);
                if (cur & PageTableFlags::PRESENT.bits()) == 0 {
                    return Err(UpdateFlagsError::PageNotMapped);
                }
                let next = (cur & (PTE_ADDR_MASK | hw_bits)) | desired_bits;
                if next == cur {
                    return Ok(false);
                }
                if atomic_pte
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Ok(true);
                }
            }
        }
    }

    /// Update flags on a full 2 MiB user huge-page PDE in-place without splitting.
    ///
    /// Returns `Ok(true)` if the PDE flags changed (caller must flush the 2 MiB
    /// range), `Ok(false)` if unchanged, or `Err(UpdateFlagsError::PageNotMapped)`
    /// if the PDE is not a present 2 MiB huge page.
    pub fn update_user_huge_2m_flags_no_flush<F>(
        &mut self,
        virt_2m: VirtAddr,
        reconcile: F,
    ) -> Result<bool, UpdateFlagsError>
    where
        F: FnOnce(PageTableFlags) -> Option<PageTableFlags>,
    {
        let vaddr_u = virt_2m.as_u64();
        if (vaddr_u & 0x1f_ffff) != 0 || vaddr_u.saturating_add(0x20_0000) > USER_HALF_END {
            return Err(UpdateFlagsError::PageNotMapped);
        }
        let first_page = Page::containing_address(virt_2m);
        self.assert_domain_allows_mutation(first_page);
        if self.lower_half_kernel_owned(first_page) {
            return Err(UpdateFlagsError::KernelOwned);
        }
        let phys_off = self.mapper.phys_offset().as_u64();
        let l4_idx = virt_2m.p4_index();
        let l3_idx = virt_2m.p3_index();
        let l2_idx = virt_2m.p2_index();

        unsafe {
            let p4_entry = &self.mapper.level_4_table()[l4_idx];
            if p4_entry.is_unused()
                || !p4_entry.flags().contains(PageTableFlags::PRESENT)
                || p4_entry.flags().contains(PageTableFlags::HUGE_PAGE)
            {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p3 = &*((p4_entry.addr().as_u64() + phys_off) as *const PageTable);
            let p3_entry = &p3[l3_idx];
            if p3_entry.is_unused()
                || !p3_entry.flags().contains(PageTableFlags::PRESENT)
                || p3_entry.flags().contains(PageTableFlags::HUGE_PAGE)
            {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            let p2 = &mut *((p3_entry.addr().as_u64() + phys_off) as *mut PageTable);
            let p2_entry = &mut p2[l2_idx];
            let current_flags = p2_entry.flags();
            if !current_flags.contains(
                PageTableFlags::PRESENT
                    | PageTableFlags::USER_ACCESSIBLE
                    | PageTableFlags::HUGE_PAGE,
            ) {
                return Err(UpdateFlagsError::PageNotMapped);
            }
            if let Some(new_flags) = reconcile(current_flags) {
                p2_entry.set_flags(new_flags | PageTableFlags::HUGE_PAGE);
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }

    /// Split-aware counterpart to [`Self::update_user_page_flags_no_flush`].
    ///
    /// If `page` is mapped inside a 2 MiB user huge page, splits the PDE into
    /// 512 4 KiB PTEs first using `frame_allocator` and returns the newly
    /// allocated PT frame alongside the `changed` boolean.
    pub fn update_user_page_flags_splitting_no_flush<A, F>(
        &mut self,
        page: Page,
        frame_allocator: &mut A,
        reconcile: F,
    ) -> Result<(bool, Option<PhysFrame<Size4KiB>>), UpdateFlagsError>
    where
        A: FrameAllocator<Size4KiB>,
        F: FnOnce(PageTableFlags) -> Option<PageTableFlags>,
    {
        let new_pt = match self.split_user_2m_to_4k_no_flush(page.start_address(), frame_allocator)
        {
            Ok(pt) => pt,
            Err(MapError::FrameAllocationFailed) => {
                return Err(UpdateFlagsError::FrameAllocationFailed)
            }
            Err(MapError::KernelOwned) => return Err(UpdateFlagsError::KernelOwned),
            Err(_) => return Err(UpdateFlagsError::PageNotMapped),
        };
        let changed = self.update_user_page_flags_no_flush(page, reconcile)?;
        Ok((changed, new_pt))
    }

    pub fn update_flags(
        &mut self,
        page: Page,
        flags: PageTableFlags,
    ) -> Result<(), UpdateFlagsError> {
        use x86_64::structures::paging::mapper::FlagUpdateError;

        self.assert_domain_allows_mutation(page);

        // Never reprotect an identity-map or split-MMIO leaf.
        if self.lower_half_kernel_owned(page) {
            return Err(UpdateFlagsError::KernelOwned);
        }

        unsafe {
            self.mapper
                .update_flags(page, flags)
                .map_err(|e| match e {
                    FlagUpdateError::PageNotMapped => UpdateFlagsError::PageNotMapped,
                    FlagUpdateError::ParentEntryHugePage => UpdateFlagsError::ParentEntryHugePage,
                })?
                .ignore();
            #[cfg(not(feature = "host_harness"))]
            crate::tlb_shootdown::flush_page_local(page.start_address());
        }
        // Protection edits and clearing hardware A/D bits are not accesses.
        // Fault/aging callers record real references after releasing the PT lock.
        Ok(())
    }

    /// 映射一个连续的虚拟地址范围
    ///
    /// Uses checked arithmetic to prevent integer overflow
    /// Rolls back partial mappings on failure to prevent orphaned pages
    pub fn map_range(
        &mut self,
        start_virt: VirtAddr,
        start_phys: PhysAddr,
        size: usize,
        flags: PageTableFlags,
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), MapError> {
        // Use checked_add to prevent overflow when rounding up
        let page_count = size.checked_add(0xfff).ok_or(MapError::InvalidRange)? / 0x1000;

        // Track successfully mapped pages for rollback on error
        let mut mapped_pages: Vec<Page<Size4KiB>> = Vec::with_capacity(page_count);

        for i in 0..page_count {
            // Use checked arithmetic for offset calculation
            let offset = (i as u64)
                .checked_mul(0x1000)
                .ok_or(MapError::InvalidRange)?;
            let virt_u64 = start_virt
                .as_u64()
                .checked_add(offset)
                .ok_or(MapError::InvalidRange)?;
            let phys_u64 = start_phys
                .as_u64()
                .checked_add(offset)
                .ok_or(MapError::InvalidRange)?;
            let page = Page::containing_address(VirtAddr::new(virt_u64));
            let frame = PhysFrame::containing_address(PhysAddr::new(phys_u64));

            // On error, roll back all previously mapped pages in this call
            if let Err(e) = self.map_page(page, frame, flags, frame_allocator) {
                // Unmap all pages that were successfully mapped before the failure
                for rollback_page in mapped_pages.drain(..) {
                    // Best effort: ignore errors during rollback
                    let _ = self.unmap_page(rollback_page);
                }
                return Err(e);
            }
            mapped_pages.push(page);
        }

        Ok(())
    }

    /// 取消映射一个连续的虚拟地址范围
    ///
    /// Uses checked arithmetic to prevent integer overflow,
    /// mirroring the safety measures in map_range().
    pub fn unmap_range(&mut self, start_virt: VirtAddr, size: usize) -> Result<(), UnmapError> {
        // Use checked_add to prevent overflow when rounding up
        let page_count = size.checked_add(0xfff).ok_or(UnmapError::InvalidRange)? / 0x1000;

        for i in 0..page_count {
            // Use checked arithmetic for offset calculation
            let offset = (i as u64)
                .checked_mul(0x1000)
                .ok_or(UnmapError::InvalidRange)?;
            let virt_u64 = start_virt
                .as_u64()
                .checked_add(offset)
                .ok_or(UnmapError::InvalidRange)?;
            let page = Page::containing_address(VirtAddr::new(virt_u64));
            self.unmap_page(page)?;
        }

        Ok(())
    }
}

/// 获取活动的4级页表
///
/// # Safety
///
/// 调用者必须确保物理内存偏移量是正确的
unsafe fn active_level_4_table(physical_memory_offset: VirtAddr) -> &'static mut PageTable {
    use x86_64::registers::control::Cr3;

    let (level_4_table_frame, _) = Cr3::read();
    let phys = level_4_table_frame.start_address();
    let virt = physical_memory_offset + phys.as_u64();
    let page_table_ptr: *mut PageTable = virt.as_mut_ptr();

    &mut *page_table_ptr
}

/// 以闭包方式访问当前活动的 PML4 页表
///
/// 此函数用于安全模块进行页表遍历和验证。
/// 它直接读取 CR3 获取当前活动的页表根。
///
/// # Safety
///
/// - 调用者必须确保在闭包执行期间 CR3 不会被切换
/// - 物理偏移量必须正确
/// - 不应在闭包中修改会导致当前执行路径无法访问的映射
///
/// # Example
///
/// ```rust,ignore
/// unsafe {
///     with_active_level_4_table(|pml4| {
///         for entry in pml4.iter() {
///             // Process entries...
///         }
///     });
/// }
/// ```
/// NOTE: This function bypasses PT_LOCK and is restricted to single-CPU
/// early boot via the num_online_cpus() assertion. Post-SMP callers MUST use
/// with_pt_lock() or with_current_manager() instead. All current call sites
/// (memory_hardening::cleanup_identity_mapping, enforce_nx) are early-boot only.
pub unsafe fn with_active_level_4_table<T, F>(f: F) -> T
where
    F: FnOnce(&mut PageTable) -> T,
{
    // This function bypasses PT_LOCK and uses no interrupt guard.
    // It is only safe before SMP bring-up. Assert single-CPU to prevent
    // concurrent page table mutation if called post-SMP.
    assert!(
        cpu_local::num_online_cpus() <= 1,
        "with_active_level_4_table: must be called before SMP bring-up (PT_LOCK bypass)"
    );

    let phys_offset = get_phys_offset();
    let level_4_table = active_level_4_table(phys_offset);
    f(level_4_table)
}

/// 获取物理内存偏移量
///
/// 返回高半区直映的物理内存偏移量，用于安全模块访问页表。
#[inline]
pub fn get_physical_memory_offset() -> VirtAddr {
    get_phys_offset()
}

/// 页表映射错误
#[derive(Debug, PartialEq, Eq)]
pub enum MapError {
    FrameAllocationFailed,
    ParentEntryHugePage,
    PageAlreadyMapped,
    /// Invalid range (overflow in size or offset calculation)
    InvalidRange,
    /// A leaf under a kernel-owned (supervisor) lower-half entry.
    KernelOwned,
}

/// Outcome error of [`PageTableManager::map_user_pages_no_flush`].
#[derive(Debug, PartialEq, Eq)]
pub enum BatchMapUserError {
    /// Stopped at `mapped` pages because the next 2 MiB span needs `shortfall`
    /// more intermediate page-table frames than `available_tables`. Zero
    /// partial empty tables were linked for the starving span.
    Starved { mapped: usize, shortfall: usize },
    /// Mapping failed at page `mapped`.
    Failed { mapped: usize, error: MapError },
}

/// Outcome of [`PageTableManager::verify_and_unmap_contiguous_4k_no_flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContiguousUnmapOutcome {
    /// Every leaf matched its expected physical frame and was cleared.
    Verified,
    /// Prevalidation failed before any PTE was mutated.
    PrecheckFailed,
    /// A mismatch or error occurred after clearing `cleared` leaves; caller must
    /// broadcast a TLB flush and quarantine the slot.
    PartialMismatch { cleared: usize, matched: usize },
}

/// Outcome of [`PageTableManager::try_split_user_2m_to_4k_no_flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split2mNonblockingOutcome {
    /// Split the 2 MiB huge PDE into 512 4 KiB PTEs using the returned PT frame.
    Split(PhysFrame<Size4KiB>),
    /// Target PDE was not a present user 2 MiB huge page (nothing changed).
    NotHuge,
    /// `hugetlb` pool lock was contended; huge PDE and `pt_slot` left intact.
    Busy,
}

/// Exclusive handle to a present 4 KiB leaf entry resolved under PT_LOCK.
///
/// Allows reading frame/flags and performing an atomic in-place replacement
/// without a second 4-level walk or exposing raw `PageTableEntry` writes.
pub struct PresentLeafMut<'a> {
    entry: &'a mut PageTableEntry,
    root_phys: u64,
    virt_addr: u64,
}

impl PresentLeafMut<'_> {
    #[inline]
    pub fn frame(&self) -> PhysFrame<Size4KiB> {
        PhysFrame::containing_address(self.entry.addr())
    }

    #[inline]
    pub fn flags(&self) -> PageTableFlags {
        self.entry.flags()
    }

    /// Publish a store made through the kernel mapping of this user page.
    /// Only set D: hardware may have set A since the walk read the flags.
    /// The caller holds the address-space PT lock throughout the copy.
    #[inline]
    pub fn mark_dirty(self) {
        // Same repr(transparent) and alignment contract as replace_present_leaf.
        let slot = unsafe { &*(self.entry as *mut PageTableEntry).cast::<AtomicU64>() };
        slot.fetch_or(PageTableFlags::DIRTY.bits(), Ordering::Release);
    }

    #[inline]
    pub fn replace(
        self,
        expected_frame: PhysFrame<Size4KiB>,
        new_frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
    ) -> Result<(), ReplacePageError> {
        replace_present_leaf(self.entry, expected_frame, new_frame, flags)?;
        if self.virt_addr < USER_HALF_END && expected_frame != new_frame {
            let va = self.virt_addr as usize;
            let _ = crate::rmap::rmap_remove_pte(
                expected_frame.start_address().as_u64(),
                self.root_phys,
                va,
            );
            if flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                let _ = crate::rmap::rmap_add(
                    new_frame.start_address().as_u64(),
                    self.root_phys,
                    va,
                    crate::rmap::RMAP_FLAG_ANON,
                );
            }
        }
        Ok(())
    }
}

/// Errors from replacing a present leaf; none changes the mapping.
#[derive(Debug, PartialEq, Eq)]
pub enum ReplacePageError {
    PageNotMapped,
    ParentEntryHugePage,
    InvalidFrameAddress,
    FrameMismatch,
    InvalidFlags,
    KernelOwned,
}

/// A page-table frame must be nonzero and wholly reachable by the direct map.
pub fn page_table_frame_address_valid(addr: u64) -> bool {
    addr != 0 && addr & 0xfff == 0 && addr < direct_map_limit()
}

fn replace_present_leaf(
    entry: &mut PageTableEntry,
    expected_frame: PhysFrame<Size4KiB>,
    new_frame: PhysFrame<Size4KiB>,
    flags: PageTableFlags,
) -> Result<(), ReplacePageError> {
    if !flags.contains(PageTableFlags::PRESENT) || flags.contains(PageTableFlags::HUGE_PAGE) {
        return Err(ReplacePageError::InvalidFlags);
    }
    if !entry.flags().contains(PageTableFlags::PRESENT) {
        return Err(ReplacePageError::PageNotMapped);
    }
    if entry.addr() != expected_frame.start_address() {
        return Err(ReplacePageError::FrameMismatch);
    }
    // PageTableEntry is repr(transparent) over u64. The Release store also
    // publishes the copied data before a hardware walk can reach the new frame.
    const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
    const _: () = assert!(core::mem::align_of::<PageTableEntry>() >= 8);
    let slot = unsafe { &*(entry as *mut PageTableEntry).cast::<AtomicU64>() };
    slot.store(
        new_frame.start_address().as_u64() | flags.bits(),
        Ordering::Release,
    );
    Ok(())
}

/// 页表取消映射错误
#[derive(Debug)]
pub enum UnmapError {
    PageNotMapped,
    ParentEntryHugePage,
    InvalidFrameAddress,
    /// Overflow or invalid range in unmap_range offset calculation
    InvalidRange,
    /// A kernel-owned (supervisor) lower-half translation.
    KernelOwned,
}

/// Subtree visible to user leaf walkers at a given virtual address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserPtSpan {
    /// Absent, inaccessible or unsupported subtree.
    Skip,
    /// A user PDE mapping a 2 MiB frame.
    Huge2M,
    /// A user PDE pointing to a 4 KiB-leaf page table.
    Table,
}

/// Leaf entry kind returned by [`PageTableManager::inspect_user_leaf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserLeafEntry {
    Leaf4K {
        frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
    },
    Huge2M {
        frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
    },
}

/// 更新标志位错误
#[derive(Debug)]
pub enum UpdateFlagsError {
    PageNotMapped,
    ParentEntryHugePage,
    /// A kernel-owned (supervisor) lower-half translation.
    KernelOwned,
    /// Splitting a 2 MiB huge page into 4 KiB PTEs failed to allocate a PT frame.
    FrameAllocationFailed,
}

lazy_static::lazy_static! {
    pub static ref PAGE_TABLE_MANAGER: Mutex<Option<PageTableManager>> = Mutex::new(None);
}

/// 初始化页表管理器
///
/// # Safety
///
/// 只能调用一次，且必须在内核初始化早期调用
pub unsafe fn init(physical_memory_offset: VirtAddr) {
    let _ = physical_memory_offset; // 保持接口兼容
    let manager = PageTableManager::new(get_phys_offset());
    *PAGE_TABLE_MANAGER.lock() = Some(manager);

    klog!(
        Info,
        "Page table manager initialized (PHYS_OFFSET: 0x{:x})",
        PHYSICAL_MEMORY_OFFSET
    );
}

/// 获取全局页表管理器
pub fn get_manager() -> Option<spin::MutexGuard<'static, Option<PageTableManager>>> {
    let guard = PAGE_TABLE_MANAGER.lock();
    if guard.is_some() {
        Some(guard)
    } else {
        None
    }
}

// ============================================================================
// 递归页表访问 - 用于访问任意物理地址的页表帧
// ============================================================================

/// 递归页表槽索引 (PML4[510] 指向 PML4 自身)
pub const RECURSIVE_INDEX: usize = 510;

/// 通过递归映射计算的 PML4 虚拟地址
/// 地址计算: sign_extend(510 << 39 | 510 << 30 | 510 << 21 | 510 << 12)
pub const RECURSIVE_PML4_ADDR: u64 = 0xFFFF_FF7F_BFDF_E000;

/// 通过递归映射计算的 PDPT 基地址
/// 地址计算: sign_extend(510 << 39 | 510 << 30 | 510 << 21)
pub const RECURSIVE_PDPT_BASE: u64 = 0xFFFF_FF7F_BFC0_0000;

/// 通过递归映射计算的 PD 基地址
/// 地址计算: sign_extend(510 << 39 | 510 << 30)
pub const RECURSIVE_PD_BASE: u64 = 0xFFFF_FF7F_8000_0000;

/// 通过递归映射计算的 PT 基地址
/// 地址计算: sign_extend(510 << 39)
pub const RECURSIVE_PT_BASE: u64 = 0xFFFF_FF00_0000_0000;

/// 获取当前活动的 PML4 表（通过递归映射）
///
/// # Safety
///
/// 需要递归页表槽已正确设置
#[inline]
pub unsafe fn recursive_pml4() -> &'static mut PageTable {
    &mut *(RECURSIVE_PML4_ADDR as *mut PageTable)
}

/// 获取指定 PML4 索引的 PDPT（通过递归映射）
///
/// # Safety
///
/// 调用者必须确保该 PML4 条目存在且指向有效的 PDPT
#[inline]
pub unsafe fn recursive_pdpt(pml4_idx: usize) -> &'static mut PageTable {
    if pml4_idx >= 512 {
        panic!("recursive_pdpt index outside page-table bounds");
    }
    let addr = RECURSIVE_PDPT_BASE
        .checked_add((pml4_idx as u64) * 0x1000)
        .expect("recursive_pdpt address overflow");
    &mut *(addr as *mut PageTable)
}

/// 获取指定索引的 PD（通过递归映射）
///
/// # Safety
///
/// 调用者必须确保对应的页表条目存在且有效
#[inline]
pub unsafe fn recursive_pd(pml4_idx: usize, pdpt_idx: usize) -> &'static mut PageTable {
    if pml4_idx >= 512 || pdpt_idx >= 512 {
        panic!("recursive_pd index outside page-table bounds");
    }
    let addr = RECURSIVE_PD_BASE
        .checked_add((pml4_idx as u64) * 0x20_0000)
        .and_then(|addr| addr.checked_add((pdpt_idx as u64) * 0x1000))
        .expect("recursive_pd address overflow");
    &mut *(addr as *mut PageTable)
}

/// 获取指定索引的 PT（通过递归映射）
///
/// # Safety
///
/// 调用者必须确保对应的页表条目存在且有效
#[inline]
pub unsafe fn recursive_pt(
    pml4_idx: usize,
    pdpt_idx: usize,
    pd_idx: usize,
) -> &'static mut PageTable {
    if pml4_idx >= 512 || pdpt_idx >= 512 || pd_idx >= 512 {
        panic!("recursive_pt index outside page-table bounds");
    }
    let addr = RECURSIVE_PT_BASE
        .checked_add((pml4_idx as u64) * 0x4000_0000)
        .and_then(|addr| addr.checked_add((pdpt_idx as u64) * 0x20_0000))
        .and_then(|addr| addr.checked_add((pd_idx as u64) * 0x1000))
        .expect("recursive_pt address overflow");
    &mut *(addr as *mut PageTable)
}

// ============================================================================
// 4KB 页粒度支持 - 用于 MMIO 隔离和 W^X/NX 强制
// ============================================================================

/// Default flags for device MMIO mappings: RW, NX, uncached, write-through
#[inline]
pub fn mmio_flags() -> PageTableFlags {
    PageTableFlags::PRESENT
        | PageTableFlags::WRITABLE
        | PageTableFlags::NO_EXECUTE
        | PageTableFlags::NO_CACHE
        | PageTableFlags::WRITE_THROUGH
}

/// Demote a 2 MB PD huge page into a 4 KB page table, cloning flags.
///
/// This function splits a 2MB huge page entry into 512 4KB page entries,
/// preserving the original flags (minus HUGE_PAGE).
///
/// # Safety
///
/// - Caller must flush TLB after this operation if mappings are in use
/// - The pd_entry must point to a valid huge page entry
///
/// # Arguments
///
/// * `pd_entry` - Mutable reference to the PD entry to split
/// * `frame_allocator` - Allocator for the new page table frame
pub unsafe fn split_2m_entry(
    pd_entry: &mut PageTableEntry,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<&'static mut PageTable, MapError> {
    // Only split huge pages
    if !pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
        // Already a PT pointer, get the table
        let pt_virt = get_phys_offset() + pd_entry.addr().as_u64();
        return Ok(&mut *(pt_virt.as_mut_ptr::<PageTable>()));
    }

    // Allocate a new page table frame
    let pt_frame = frame_allocator
        .allocate_frame()
        .ok_or(MapError::FrameAllocationFailed)?;
    let pt_virt = get_phys_offset() + pt_frame.start_address().as_u64();
    let pt_ptr: *mut PageTable = pt_virt.as_mut_ptr();

    // Zero the new page table
    core::ptr::write_bytes(pt_ptr as *mut u8, 0, 4096);

    // Mask off the 2 MiB offset bits including bit 12 (the 2 MiB PSE PAT bit) so
    // PAT=1 never shifts every split 4 KiB frame by +4 KiB, and translate 2 MiB
    // PAT (bit 12) onto 4 KiB PTE PAT (bit 7 = PageTableFlags::HUGE_PAGE).
    let raw_addr = pd_entry.addr().as_u64();
    let pat_set = (raw_addr & 0x1000) != 0;
    let base = raw_addr & !0x1f_ffffu64;

    // Prepare 4 KiB leaf flags: remove HUGE_PAGE (bit 7), re-apply PAT at bit 7
    // if the 2 MiB leaf carried PAT bit 12, and ensure PRESENT.
    let orig_flags = pd_entry.flags();
    let mut flags = orig_flags;
    flags.remove(PageTableFlags::HUGE_PAGE);
    if pat_set {
        flags.insert(PageTableFlags::HUGE_PAGE);
    }
    flags.insert(PageTableFlags::PRESENT);

    // Fill 512 PTEs, each mapping a 4KB page
    let pt = &mut *pt_ptr;
    for i in 0..512usize {
        let phys = PhysAddr::new(base + (i as u64) * 0x1000);
        pt[i].set_addr(phys, flags);
    }

    // Publish the non-leaf PDE strictly with PRESENT | WRITABLE (+ USER_ACCESSIBLE
    // if originally set), stripping leaf-only HUGE_PAGE, DIRTY, GLOBAL, ACCESSED,
    // and NO_EXECUTE (a non-leaf PDE carrying NX would force all 512 child 4 KiB
    // pages non-executable), using a single Release store so concurrent walkers
    // observe all 512 initialized PTEs before the new PDE.
    let mut pd_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    if orig_flags.contains(PageTableFlags::USER_ACCESSIBLE) {
        pd_flags.insert(PageTableFlags::USER_ACCESSIBLE);
    }
    let new_pde_raw = pt_frame.start_address().as_u64() | pd_flags.bits();
    let pde_atomic = &*(pd_entry as *mut PageTableEntry as *const AtomicU64);
    pde_atomic.store(new_pde_raw, Ordering::Release);

    Ok(&mut *pt_ptr)
}

/// Create the two kernel-stack page directories transactionally, before
/// any user root copies these PDPT entries into its KPTI entry island.
/// On error no entry is changed and every newly allocated frame is returned.
///
/// # Safety
/// Runs on the boot root before any user root exists; CR3 must not change.
pub unsafe fn ensure_kernel_stack_directories(
    frame_allocator: &mut (impl FrameAllocator<Size4KiB>
              + x86_64::structures::paging::FrameDeallocator<Size4KiB>),
) -> Result<usize, MapError> {
    let _pt_guard = lock_pt();
    let pml4 = active_level_4_table(get_phys_offset());
    let entry = &pml4[VirtAddr::new(KSTACK_REGION_BASE).p4_index()];
    let flags = entry.flags();
    if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
        || flags.intersects(PageTableFlags::USER_ACCESSIBLE | PageTableFlags::HUGE_PAGE)
        || !page_table_frame_address_valid(entry.addr().as_u64())
    {
        return Err(MapError::InvalidRange);
    }
    let pdpt = &mut *phys_to_virt(entry.addr()).as_mut_ptr::<PageTable>();
    stage_kernel_stack_directories(pdpt, frame_allocator, |frame| {
        core::ptr::write_bytes(
            phys_to_virt(frame.start_address()).as_mut_ptr::<u8>(),
            0,
            4096,
        );
    })
}

/// Validate first, allocate all missing directories, zero all of them, then
/// publish. Keeping the staging fixed to the stack region bounds boot-stack
/// usage and avoids a heap allocation while PT_LOCK is held.
fn stage_kernel_stack_directories(
    pdpt: &mut PageTable,
    allocator: &mut (impl FrameAllocator<Size4KiB>
              + x86_64::structures::paging::FrameDeallocator<Size4KiB>),
    mut zero: impl FnMut(PhysFrame<Size4KiB>),
) -> Result<usize, MapError> {
    const FIRST: usize = ((KSTACK_REGION_BASE >> 30) & 0x1ff) as usize;
    const COUNT: usize = ((KSTACK_REGION_END - KSTACK_REGION_BASE) >> 30) as usize;
    const _: () = assert!(COUNT == 2 && FIRST + COUNT <= 512);
    for entry in pdpt
        .iter()
        .skip(FIRST)
        .take(COUNT)
        .filter(|entry| !entry.is_unused())
    {
        let flags = entry.flags();
        if flags.contains(PageTableFlags::HUGE_PAGE) {
            return Err(MapError::ParentEntryHugePage);
        }
        if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
            || flags.contains(PageTableFlags::USER_ACCESSIBLE)
            || !page_table_frame_address_valid(entry.addr().as_u64())
        {
            return Err(MapError::PageAlreadyMapped);
        }
    }
    let mut staged = [None; COUNT];
    for (entry, slot) in pdpt.iter().skip(FIRST).take(COUNT).zip(staged.iter_mut()) {
        if entry.is_unused() {
            *slot = allocator.allocate_frame();
            if slot.is_none() {
                for frame in staged.into_iter().flatten() {
                    // No staged directory has been linked yet.
                    unsafe { allocator.deallocate_frame(frame) };
                }
                return Err(MapError::FrameAllocationFailed);
            }
        }
    }
    if staged
        .iter()
        .flatten()
        .any(|frame| !page_table_frame_address_valid(frame.start_address().as_u64()))
    {
        for frame in staged.into_iter().flatten() {
            unsafe { allocator.deallocate_frame(frame) };
        }
        return Err(MapError::InvalidRange);
    }
    for frame in staged.iter().flatten() {
        zero(*frame);
    }
    let mut created = 0;
    for (entry, frame) in pdpt.iter_mut().skip(FIRST).take(COUNT).zip(staged) {
        if let Some(frame) = frame {
            entry.set_frame(frame, PageTableFlags::PRESENT | PageTableFlags::WRITABLE);
            created += 1;
        }
    }
    Ok(created)
}

/// Ensure a virtual page is backed by a 4 KB PTE (allocate tables or demote 2 MB leaves).
///
/// # Safety
///
/// Caller must ensure the virtual address is valid and CR3 won't change during operation.
///
/// # Note
///
/// This is an internal helper. Callers must hold PT_LOCK (see ensure_pte_range).
pub unsafe fn ensure_pte_level(
    page: Page<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapError> {
    let phys_offset = get_phys_offset();
    let pml4 = active_level_4_table(phys_offset);

    // PML4 entry
    let pml4_idx = page.p4_index();
    let pml4e = &mut pml4[pml4_idx];
    if pml4e.is_unused() {
        return Err(MapError::ParentEntryHugePage);
    }

    // PDPT
    let pdpt_ptr: *mut PageTable = (phys_offset + pml4e.addr().as_u64()).as_mut_ptr();
    let pdpt = &mut *pdpt_ptr;
    let pdpt_idx = page.p3_index();
    let pdpte = &mut pdpt[pdpt_idx];

    // Check for 1GB huge page (not supported for demotion)
    if pdpte.flags().contains(PageTableFlags::HUGE_PAGE) {
        return Err(MapError::ParentEntryHugePage);
    }

    // Allocate PD if needed
    if pdpte.is_unused() {
        let pd_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pd_virt = phys_offset + pd_frame.start_address().as_u64();
        core::ptr::write_bytes(pd_virt.as_mut_ptr::<u8>(), 0, 4096);
        pdpte.set_addr(
            pd_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }

    // PD
    let pd_ptr: *mut PageTable = (phys_offset + pdpte.addr().as_u64()).as_mut_ptr();
    let pd = &mut *pd_ptr;
    let pd_idx = page.p2_index();
    let pde = &mut pd[pd_idx];

    // Demote 2MB huge page to 4KB pages if needed
    if pde.flags().contains(PageTableFlags::HUGE_PAGE) {
        split_2m_entry(pde, frame_allocator)?;
        // X-7 & R68-2 FIX: Flush the entire 2MB range on ALL CPUs.
        //
        // After splitting a huge page, remote CPUs may still have the original
        // 2MB TLB entry cached with (potentially) RWX permissions. If we only
        // flush locally, those CPUs will bypass any 4KB-level permission changes
        // (e.g., W^X enforcement) until the TLB entry naturally expires.
        //
        // We flush the entire 2MB region because TLB entries for huge pages
        // cover the whole range, not individual 4KB pages.
        let huge_base = page.start_address().as_u64() & !0x1f_ffffu64; // Align to 2MB

        // Issue #109 §1.2 (H3): kernel high-half huge pages are shared across
        // every CR3 root and must broadcast to all online CPUs.
        if huge_base >= USER_HALF_END {
            crate::tlb_shootdown::flush_all_address_spaces();
        } else {
            crate::tlb_shootdown::flush_current_as_range(VirtAddr::new(huge_base), 0x20_0000);
        }
    } else if pde.is_unused() {
        // Allocate new PT
        let pt_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pt_virt = phys_offset + pt_frame.start_address().as_u64();
        core::ptr::write_bytes(pt_virt.as_mut_ptr::<u8>(), 0, 4096);
        pde.set_addr(
            pt_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }

    Ok(())
}

/// Internal lock-free version of ensure_pte_range.
///
/// # Safety
///
/// - Caller must hold PT_LOCK
/// - Caller must ensure addresses are valid and CR3 won't change
unsafe fn ensure_pte_range_unlocked(
    start: VirtAddr,
    size: usize,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapError> {
    // Use checked_add to prevent overflow when rounding up
    let pages = size.checked_add(0xfff).ok_or(MapError::InvalidRange)? / 0x1000;
    for i in 0..pages {
        // Use checked arithmetic for offset calculation
        let offset = (i as u64)
            .checked_mul(0x1000)
            .ok_or(MapError::InvalidRange)?;
        let addr_u64 = start
            .as_u64()
            .checked_add(offset)
            .ok_or(MapError::InvalidRange)?;
        let page = Page::<Size4KiB>::containing_address(VirtAddr::new(addr_u64));
        ensure_pte_level(page, frame_allocator)?;
    }
    Ok(())
}

/// Ensure a range is mapped at PTE granularity (4KB pages).
///
/// # Safety
///
/// Caller must ensure addresses are valid and CR3 won't change.
///
/// Uses checked arithmetic to prevent integer overflow
///
/// # Security
///
/// Acquires global PT_LOCK to serialize cross-CPU page table modifications.
pub unsafe fn ensure_pte_range(
    start: VirtAddr,
    size: usize,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapError> {
    // Acquire global page table lock
    let _pt_guard = lock_pt();
    ensure_pte_range_unlocked(start, size, frame_allocator)
}

const MMIO_PAGE_BYTES: usize = 0x1000;
const MAX_MMIO_MAP_BYTES: usize = 256 * 1024 * 1024;
// One 256-MiB range needs at most 128 PTs + one PD + one PDPT. Keep three
// spare slots for boundary crossings and defensive accounting.
const MAX_MMIO_TRACKED_TABLES: usize = 132;

struct MmioPtRecorder<'a> {
    inner: &'a mut crate::memory::FrameAllocator,
    tracked: &'a mut [Option<PhysFrame<Size4KiB>>; MAX_MMIO_TRACKED_TABLES],
    tracked_len: &'a mut usize,
    fault: &'a mut MmioMapFault,
}

#[derive(Default)]
struct MmioMapFault {
    fail_after: Option<usize>,
    allocations: usize,
    injected: bool,
    #[cfg(feature = "mmio_probe")]
    rollback: Option<TrackedTableRollback>,
}

unsafe impl FrameAllocator<Size4KiB> for MmioPtRecorder<'_> {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        if self.fault.fail_after == Some(self.fault.allocations) {
            self.fault.injected = true;
            return None;
        }
        let frame = self.inner.allocate_frame()?;
        if *self.tracked_len >= self.tracked.len() {
            self.inner.deallocate_frame(frame);
            return None;
        }
        self.tracked[*self.tracked_len] = Some(frame);
        *self.tracked_len += 1;
        self.fault.allocations += 1;
        Some(frame)
    }
}

/// Serializes the hosted tests that take `PT_LOCK`: the other asserts the lock
/// is free at its start and end.
#[cfg(test)]
static PT_LOCK_TEST_SERIAL: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod pt_lock_stats_tests {
    use super::*;
    use std::{
        thread,
        time::{Duration, Instant},
    };

    /// C3 E1 (#90): a held `PT_LOCK` makes `try_lock_pt` busy and `lock_pt`
    /// contended, and the wait and both holds are timed.
    #[test]
    fn busy_contention_wait_and_hold_are_counted() {
        let _serial = PT_LOCK_TEST_SERIAL.lock();
        let before = pt_lock_stats();
        let holder = lock_pt();
        assert!(thread::spawn(|| try_lock_pt().is_none()).join().unwrap());
        let waiter = thread::spawn(|| drop(lock_pt()));
        let deadline = Instant::now() + Duration::from_secs(5);
        while pt_lock_stats().contended == before.contended && Instant::now() < deadline {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(5));
        drop(holder);
        waiter.join().unwrap();

        let after = pt_lock_stats();
        assert!(after.acquired >= before.acquired + 2);
        assert!(after.contended > before.contended);
        assert!(after.busy > before.busy);
        assert!(after.wait_tsc > before.wait_tsc && after.wait_tsc_max > 0);
        assert!(after.hold_tsc > before.hold_tsc && after.hold_tsc_max > 0);
    }

    #[test]
    fn per_cpu_counters_are_cache_line_isolated() {
        assert_eq!(core::mem::size_of::<PtLockCpuCounters>(), 64);
        assert_eq!(core::mem::align_of::<PtLockCpuCounters>(), 64);
        assert_eq!(core::mem::size_of::<PtLockSlot>(), 64);
        assert_eq!(core::mem::align_of::<PtLockSlot>(), 64);

        let kernel_line = (&KERNEL_PT_LOCK as *const _ as usize) / 64;
        let shard0_line = (&AS_PT_LOCKS[0] as *const _ as usize) / 64;
        let shard1_line = (&AS_PT_LOCKS[1] as *const _ as usize) / 64;
        let c0_line = (&PT_LOCK_COUNTERS[0] as *const _ as usize) / 64;
        let c1_line = (&PT_LOCK_COUNTERS[1] as *const _ as usize) / 64;
        assert_ne!(kernel_line, shard0_line);
        assert_ne!(kernel_line, c0_line);
        assert_ne!(shard0_line, c0_line);
        assert_eq!(shard1_line, shard0_line + 1);
        assert_eq!(c1_line, c0_line + 1);
    }

    struct TestBootRootGuard(u64);
    impl TestBootRootGuard {
        fn set(root: u64) -> Self {
            let prev = BOOT_ROOT_PHYS.swap(root, Ordering::AcqRel);
            Self(prev)
        }
    }
    impl Drop for TestBootRootGuard {
        fn drop(&mut self) {
            BOOT_ROOT_PHYS.store(self.0, Ordering::Release);
        }
    }

    /// Issue #109 §1.1: holding one per-AS shard must NOT block another disjoint shard.
    #[test]
    fn split_pt_lock_disjoint_shards_do_not_block() {
        let _serial = PT_LOCK_TEST_SERIAL.lock();
        let _boot = TestBootRootGuard::set(0x1000);

        let root_a = 0x20_0000u64;
        let mut root_b = 0x20_1000u64;
        while as_pt_lock_shard(root_b) == as_pt_lock_shard(root_a) {
            root_b += 0x1000;
        }
        assert_ne!(as_pt_lock_shard(root_a), as_pt_lock_shard(root_b));

        let before = pt_lock_stats();
        let guard_a = lock_as_pt(root_a);
        // A second thread acquiring a disjoint shard must succeed without spinning.
        let acquired_b = thread::spawn(move || {
            let g = try_lock_as_pt(root_b);
            g.is_some()
        })
        .join()
        .unwrap();
        assert!(acquired_b, "disjoint AS shards must not block each other");

        // Same-thread cross-shard reentry is still rejected by try_lock_as_pt.
        assert!(try_lock_as_pt(root_b).is_none());
        drop(guard_a);

        let after = pt_lock_stats();
        assert!(after.acquired >= before.acquired + 2);
        assert!(after.busy >= before.busy + 1);
    }

    /// Issue #109 §1.1: two threads targeting the same AS root serialize cleanly and
    /// record owner/busy/contention statistics.
    #[test]
    fn split_pt_lock_same_shard_serializes_and_records_owner() {
        let _serial = PT_LOCK_TEST_SERIAL.lock();
        let _boot = TestBootRootGuard::set(0x1000);

        let root = 0x30_0000u64;
        let shard = as_pt_lock_shard(root);
        let before = pt_lock_stats();

        let holder = lock_as_pt(root);
        assert_eq!(
            AS_PT_LOCKS[shard].owner_cpu.load(Ordering::Acquire),
            cpu_local::current_cpu_id()
        );
        assert!(thread::spawn(move || try_lock_as_pt(root).is_none())
            .join()
            .unwrap());

        let waiter = thread::spawn(move || drop(lock_as_pt(root)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while pt_lock_stats().contended == before.contended && Instant::now() < deadline {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(2));
        drop(holder);
        waiter.join().unwrap();

        assert_eq!(
            AS_PT_LOCKS[shard].owner_cpu.load(Ordering::Acquire),
            NO_PT_LOCK_OWNER
        );
        let after = pt_lock_stats();
        assert!(after.acquired >= before.acquired + 2);
        assert!(after.contended > before.contended);
        assert!(after.busy > before.busy);
    }

    /// Issue #109 §1.1: Fibonacci shard hash spreads consecutive and power-of-2-stride
    /// CR3 physical roots across the 128-shard table without degenerate clustering.
    #[test]
    fn split_pt_lock_hash_distribution_and_alignment() {
        let mut seen_consecutive = [false; AS_PT_LOCK_SHARDS];
        for i in 0..AS_PT_LOCK_SHARDS {
            let root = ((i as u64) + 1) << 12;
            seen_consecutive[as_pt_lock_shard(root)] = true;
        }
        let distinct_consecutive = seen_consecutive.iter().filter(|&&b| b).count();
        assert!(
            distinct_consecutive >= AS_PT_LOCK_SHARDS / 2,
            "consecutive PFNs clustered into only {distinct_consecutive}/{AS_PT_LOCK_SHARDS} shards"
        );

        let mut seen_stride = [false; AS_PT_LOCK_SHARDS];
        for i in 0..AS_PT_LOCK_SHARDS {
            // 2 MiB stride (common buddy/large allocation alignment)
            let root = ((i as u64) + 1) << 21;
            seen_stride[as_pt_lock_shard(root)] = true;
        }
        let distinct_stride = seen_stride.iter().filter(|&&b| b).count();
        assert!(
            distinct_stride >= AS_PT_LOCK_SHARDS / 2,
            "2MiB-strided PFNs clustered into only {distinct_stride}/{AS_PT_LOCK_SHARDS} shards"
        );
    }

    /// Issue #109 §1.1: valid hierarchy `AS_PT_LOCKS -> KERNEL_PT_LOCK` succeeds
    /// (fork high-half PML4 copy path) and leaves hold depths balanced at zero;
    /// reverse `KERNEL_PT_LOCK -> try_lock_as_pt` is rejected fail-closed.
    #[test]
    fn split_pt_lock_hierarchy_allows_as_to_kernel() {
        let _serial = PT_LOCK_TEST_SERIAL.lock();
        let _boot = TestBootRootGuard::set(0x1000);

        let root = 0x40_0000u64;
        let nested_ok = with_as_pt_lock(root, || {
            let (as_d, k_d) = pt_hold_depths(cpu_local::current_cpu_id());
            assert_eq!((as_d, k_d), (1, 0));
            with_kernel_pt_lock(|| {
                let (as_d2, k_d2) = pt_hold_depths(cpu_local::current_cpu_id());
                assert_eq!((as_d2, k_d2), (1, 1));
                true
            })
        });
        assert!(nested_ok);
        assert_eq!(pt_hold_depths(cpu_local::current_cpu_id()), (0, 0));

        // Reverse order (KERNEL_PT_LOCK -> AS_PT_LOCKS) must be rejected by try_lock_as_pt.
        with_kernel_pt_lock(|| {
            assert!(try_lock_as_pt(root).is_none());
        });
        assert_eq!(pt_hold_depths(cpu_local::current_cpu_id()), (0, 0));
    }

    #[test]
    fn per_cpu_aggregation_sums_totals_and_takes_maxima() {
        let per_cpu = [const { PtLockCpuCounters::new() }; 4];
        per_cpu[0].acquired.store(10, Ordering::Relaxed);
        per_cpu[0].contended.store(2, Ordering::Relaxed);
        per_cpu[0].busy.store(1, Ordering::Relaxed);
        per_cpu[0].wait_tsc.store(100, Ordering::Relaxed);
        per_cpu[0].wait_tsc_max.store(75, Ordering::Relaxed);
        per_cpu[0].hold_tsc.store(500, Ordering::Relaxed);
        per_cpu[0].hold_tsc_max.store(120, Ordering::Relaxed);

        per_cpu[2].acquired.store(25, Ordering::Relaxed);
        per_cpu[2].contended.store(4, Ordering::Relaxed);
        per_cpu[2].busy.store(3, Ordering::Relaxed);
        per_cpu[2].wait_tsc.store(400, Ordering::Relaxed);
        per_cpu[2].wait_tsc_max.store(250, Ordering::Relaxed);
        per_cpu[2].hold_tsc.store(900, Ordering::Relaxed);
        per_cpu[2].hold_tsc_max.store(80, Ordering::Relaxed);

        let stats = aggregate_pt_lock_stats(&per_cpu);
        assert_eq!(
            stats,
            PtLockStats {
                acquired: 35,
                contended: 6,
                busy: 4,
                wait_tsc: 500,
                wait_tsc_max: 250,
                hold_tsc: 1400,
                hold_tsc_max: 120,
            }
        );
    }
}

#[cfg(test)]
mod cow_replace_tests {
    use super::*;

    fn frame(addr: u64) -> PhysFrame {
        PhysFrame::from_start_address(PhysAddr::new(addr)).unwrap()
    }

    #[test]
    fn present_replacement_publishes_frame_and_final_permissions() {
        let mut entry = PageTableEntry::new();
        let old = PageTableFlags::PRESENT
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE
            | PageTableFlags::BIT_9;
        let new = (old & !PageTableFlags::BIT_9) | PageTableFlags::WRITABLE;
        entry.set_frame(frame(0x1000), old);
        replace_present_leaf(&mut entry, frame(0x1000), frame(0x2000), new).unwrap();
        assert_eq!(entry.frame().unwrap(), frame(0x2000));
        assert_eq!(entry.flags(), new);
    }

    #[test]
    fn direct_map_store_publishes_only_dirty_on_the_existing_user_leaf() {
        let mut entry = PageTableEntry::new();
        let original = PageTableFlags::PRESENT
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::WRITABLE
            | PageTableFlags::NO_EXECUTE
            | PageTableFlags::ACCESSED
            | PageTableFlags::BIT_10;
        entry.set_frame(frame(0x3000), original);
        for _ in 0..2 {
            PresentLeafMut {
                entry: &mut entry,
                root_phys: 0x1000,
                virt_addr: 0x2000,
            }
            .mark_dirty();
            assert_eq!(entry.frame().unwrap(), frame(0x3000));
            assert_eq!(entry.flags(), original | PageTableFlags::DIRTY);
        }
    }

    #[test]
    fn replacement_errors_leave_the_old_leaf_untouched() {
        let flags =
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::BIT_9;
        for (old_flags, expected, new_flags, error) in [
            (flags, 0x3000, flags, ReplacePageError::FrameMismatch),
            (
                flags,
                0x1000,
                PageTableFlags::WRITABLE,
                ReplacePageError::InvalidFlags,
            ),
            (
                flags,
                0x1000,
                flags | PageTableFlags::HUGE_PAGE,
                ReplacePageError::InvalidFlags,
            ),
            (
                flags & !PageTableFlags::PRESENT,
                0x1000,
                flags,
                ReplacePageError::PageNotMapped,
            ),
        ] {
            let mut entry = PageTableEntry::new();
            entry.set_addr(PhysAddr::new(0x1000), old_flags);
            assert_eq!(
                replace_present_leaf(&mut entry, frame(expected), frame(0x2000), new_flags),
                Err(error)
            );
            assert_eq!(entry.addr(), PhysAddr::new(0x1000));
            assert_eq!(entry.flags(), old_flags);
        }
    }
}

#[cfg(test)]
mod kernel_stack_directory_tests {
    use super::*;
    use x86_64::structures::paging::FrameDeallocator;

    struct Frames {
        remaining: usize,
        allocated: usize,
        freed: usize,
    }
    // Synthetic frame identities; the injected zero callback never dereferences them.
    unsafe impl FrameAllocator<Size4KiB> for Frames {
        fn allocate_frame(&mut self) -> Option<PhysFrame> {
            if self.remaining == 0 {
                return None;
            }
            self.remaining -= 1;
            self.allocated += 1;
            Some(
                PhysFrame::from_start_address(PhysAddr::new((self.allocated as u64) << 12))
                    .unwrap(),
            )
        }
    }
    impl FrameDeallocator<Size4KiB> for Frames {
        unsafe fn deallocate_frame(&mut self, _: PhysFrame) {
            self.freed += 1;
        }
    }

    #[test]
    fn directory_allocation_failure_rolls_back_before_publication() {
        for budget in 0..=2 {
            let mut pdpt = PageTable::new();
            let mut frames = Frames {
                remaining: budget,
                allocated: 0,
                freed: 0,
            };
            let mut zeroed = 0;
            let result = stage_kernel_stack_directories(&mut pdpt, &mut frames, |_| zeroed += 1);
            if budget < 2 {
                assert!(matches!(result, Err(MapError::FrameAllocationFailed)));
                assert!(pdpt.iter().all(PageTableEntry::is_unused));
                assert_eq!(frames.freed, frames.allocated);
                assert_eq!(zeroed, 0);
            } else {
                assert_eq!(result.unwrap(), 2);
                assert_eq!(zeroed, 2);
                assert_eq!(frames.freed, 0);
                assert_eq!(pdpt[506].addr(), PhysAddr::new(0x1000));
                assert_eq!(pdpt[507].addr(), PhysAddr::new(0x2000));
            }
        }
    }

    #[test]
    fn directory_validation_precedes_allocation_and_preserves_existing_entries() {
        let mut pdpt = PageTable::new();
        let mut frames = Frames {
            remaining: 2,
            allocated: 0,
            freed: 0,
        };
        let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
        for bad_addr in [0, DIRECT_MAP_LIMIT] {
            pdpt[507].set_addr(PhysAddr::new(bad_addr), flags);
            assert!(
                stage_kernel_stack_directories(&mut pdpt, &mut frames, |_| panic!(
                    "zero before validation"
                ))
                .is_err()
            );
            assert!(pdpt[506].is_unused());
            assert_eq!(frames.allocated, 0);
        }
        pdpt[507].set_addr(PhysAddr::new(0x8000), flags);
        assert_eq!(
            stage_kernel_stack_directories(&mut pdpt, &mut frames, |_| {}).unwrap(),
            1
        );
        assert_eq!(pdpt[507].addr(), PhysAddr::new(0x8000));
        assert_eq!(frames.allocated, 1);
    }
}

#[cfg(test)]
mod pt_lock_tests {
    use super::{pt_lock_owner_cpu, try_with_current_manager, with_pt_lock, PT_LOCK_TEST_SERIAL};
    use x86_64::VirtAddr;

    #[test]
    fn try_manager_rejects_same_cpu_reentry() {
        let _serial = PT_LOCK_TEST_SERIAL.lock();
        assert_eq!(pt_lock_owner_cpu(), None);
        with_pt_lock(|| {
            let owner = pt_lock_owner_cpu();
            assert_eq!(owner, Some(cpu_local::current_cpu_id()));
            let nested = unsafe { try_with_current_manager(VirtAddr::new(0), |_| ()) };
            assert!(
                nested.is_none(),
                "same-CPU PT lock reentry must be nonblocking"
            );
        });
        assert_eq!(pt_lock_owner_cpu(), None);
    }
}
#[cfg(test)]
mod user_page_access_tests {
    use super::{
        classify_user_page, first_kernel_owned_in, first_occupied_in, UserPageAccess,
        DIRECT_MAP_LIMIT, USER_HALF_END,
    };
    use alloc::collections::BTreeMap;
    use x86_64::structures::paging::PageTableFlags as F;

    const ROOT: u64 = 0x1000;
    const PDPT: u64 = 0x2000;
    const PD_LOW: u64 = 0x3000;
    const PD_SHARED: u64 = 0x4000;
    const PT_SPLIT: u64 = 0x5000;
    const PT_USER: u64 = 0x6000;
    const BEYOND_DIRECT_MAP: u64 = DIRECT_MAP_LIMIT;

    /// The pre-Approach-A R192 layout of a user address space (the boot root
    /// still looks like this): PML4[0] and PDPT[0] are
    /// user-accessible branches; the rest of the low identity map is
    /// supervisor-only (a split 4 KiB PT, 2 MiB leaves, a supervisor PDPT entry
    /// whose shared PD leaves say USER), and PD[2] is the ELF window's user PT.
    fn layout() -> BTreeMap<(u64, usize), u64> {
        let p = F::PRESENT | F::WRITABLE;
        let u = p | F::USER_ACCESSIBLE;
        let mut tables = BTreeMap::new();
        let mut set = |table: u64, index: usize, value: u64, flags: F| {
            tables.insert((table, index), value | flags.bits());
        };
        set(ROOT, 0, PDPT, u);
        set(PDPT, 0, PD_LOW, u);
        set(PDPT, 1, PD_SHARED, p);
        set(PDPT, 2, PD_SHARED, p);
        set(PDPT, 3, BEYOND_DIRECT_MAP, u);
        set(PD_LOW, 0, PT_SPLIT, p);
        set(PD_LOW, 1, 0x20_0000, p | F::HUGE_PAGE);
        set(PD_LOW, 2, PT_USER, u);
        set(PD_LOW, 3, 0x60_0000, p | F::HUGE_PAGE);
        set(PD_SHARED, 0, 0x4000_0000, u | F::HUGE_PAGE);
        set(PT_SPLIT, 0x100, 0x10_0000, p);
        set(PT_USER, 0, 0x7000, u);
        set(
            PT_USER,
            1,
            0x8000,
            F::PRESENT | F::USER_ACCESSIBLE | F::BIT_9,
        );
        tables
    }

    fn reader(tables: &BTreeMap<(u64, usize), u64>) -> impl Fn(u64, usize) -> Option<u64> + '_ {
        move |table, index| {
            if table >= DIRECT_MAP_LIMIT {
                return None;
            }
            Some(tables.get(&(table, index)).copied().unwrap_or(0))
        }
    }

    #[test]
    fn lower_half_ownership_follows_every_level() {
        let tables = layout();
        let read = reader(&tables);
        let access = |addr: u64| classify_user_page(ROOT, addr, &read).0;
        assert_eq!(
            access(0x40_0000),
            UserPageAccess::User {
                writable: true,
                copy_on_write: false
            }
        );
        assert_eq!(
            access(0x40_1234),
            UserPageAccess::User {
                writable: false,
                copy_on_write: true
            }
        );
        assert_eq!(access(0x40_2000), UserPageAccess::NotPresent);
        // Split identity PT, 2 MiB identity leaf, and a supervisor PDPT entry
        // whose shared PD leaf carries USER: all kernel-owned.
        assert_eq!(access(0x10_0000), UserPageAccess::Kernel);
        assert_eq!(access(0x0B_8000), UserPageAccess::Kernel);
        assert_eq!(access(0x20_0000), UserPageAccess::Kernel);
        assert_eq!(access(0x4000_0000), UserPageAccess::Kernel);
        // A table the direct map cannot reach fails closed.
        assert_eq!(access(0xC000_0000), UserPageAccess::Kernel);
        // Fresh user regions (the 64 GiB mmap window, the stack PML4 slot).
        assert_eq!(access(0x10_0000_0000), UserPageAccess::NotPresent);
        assert_eq!(access(0x7FFF_FFFF_E000), UserPageAccess::NotPresent);
        assert_eq!(access(USER_HALF_END), UserPageAccess::Kernel);
    }

    #[test]
    fn range_walk_reports_the_first_kernel_owned_page() {
        let tables = layout();
        let read = reader(&tables);
        let first = |start: u64, len: u64| first_kernel_owned_in(ROOT, start, len, &read);
        assert_eq!(first(0x40_0000, 0x20_0000), None);
        assert_eq!(first(0x40_0000, 0x20_0001), Some(0x60_0000));
        assert_eq!(first(0x5F_F000, 0x1000_0000), Some(0x60_0000));
        assert_eq!(first(0x8000_0000, 0x20_0000), Some(0x8000_0000));
        assert_eq!(first(0x10_0000, 1), Some(0x10_0000));
        assert_eq!(first(0x40_0000, 0), None);
        // Absent subtrees are skipped span by span: a 64 TiB walk terminates.
        assert_eq!(first(0x10_0000_0000, 0x4000_0000_0000), None);
        assert_eq!(first(USER_HALF_END - 0x2000, 0x4000), Some(USER_HALF_END));

        // LEAD-MMAP-OWN-1: any translation occupies a page, user or kernel.
        let occupied = |start: u64, len: u64| first_occupied_in(ROOT, start, len, &read);
        assert_eq!(occupied(0x40_0000, 0x1000), Some(0x40_0000));
        assert_eq!(occupied(0x40_1000, 0x1000), Some(0x40_1000));
        assert_eq!(occupied(0x40_2000, 0x1F_E000), None);
        assert_eq!(occupied(0x40_2000, 0x1F_E001), Some(0x60_0000));
        assert_eq!(occupied(0x10_0000_0000, 0x4000_0000_0000), None);
    }
}

#[cfg(test)]
mod kpti_mirror_tests {
    use super::{mirror_user_half, MirrorOutcome};
    use x86_64::structures::paging::{PageTable, PageTableFlags as F};
    use x86_64::PhysAddr;

    fn root(entries: &[(usize, u64, F)]) -> PageTable {
        let mut table = PageTable::new();
        for &(index, addr, flags) in entries {
            table[index].set_addr(PhysAddr::new(addr), flags);
        }
        table
    }

    #[test]
    fn lead_kpti_pml4_1_mirror_links_new_slots_and_ignores_accessed_bits() {
        let parent = F::PRESENT | F::WRITABLE | F::USER_ACCESSIBLE;
        // The user root was copied with PML4[0] and the stack slot.
        let mut user = root(&[(0, 0x1000, parent), (255, 0x2000, parent)]);
        // Since then the kernel root gained PML4[1] (an mmap at 512 GiB) and
        // PML4[192]; the hardware set the accessed bit in its PML4[0] copy.
        let kernel = root(&[
            (0, 0x1000, parent | F::ACCESSED),
            (1, 0x3000, parent),
            (192, 0x4000, parent),
            (255, 0x2000, parent),
            // The upper half is the entry island's business, never mirrored.
            (300, 0x5000, F::PRESENT | F::WRITABLE),
        ]);
        let outcome = mirror_user_half(&kernel, &mut user);
        assert_eq!(
            outcome,
            MirrorOutcome {
                linked: 2,
                updated: 0,
                diverged: 0
            }
        );
        assert_eq!(user[1].addr(), PhysAddr::new(0x3000));
        assert_eq!(user[192].flags(), parent);
        assert!(!user[0].flags().contains(F::ACCESSED), "copy left alone");
        assert!(user[300].is_unused());
        // A second pass finds nothing to do.
        assert_eq!(
            mirror_user_half(&kernel, &mut user),
            MirrorOutcome::default()
        );
    }

    #[test]
    fn lead_kpti_pml4_1_mirror_follows_rights_and_reports_divergence() {
        let read_only = F::PRESENT | F::USER_ACCESSIBLE;
        let parent = read_only | F::WRITABLE;
        let mut user = root(&[
            (1, 0x3000, read_only),
            (2, 0x6000, parent),
            (3, 0x7000, parent),
        ]);
        // PML4[1] gained W; PML4[2] points at another PDPT; PML4[3] vanished.
        let kernel = root(&[(1, 0x3000, parent), (2, 0x8000, parent)]);
        let outcome = mirror_user_half(&kernel, &mut user);
        assert_eq!(
            outcome,
            MirrorOutcome {
                linked: 0,
                updated: 1,
                diverged: 2
            }
        );
        assert_eq!(user[1].flags(), parent);
        assert_eq!(user[2].addr(), PhysAddr::new(0x8000));
        assert!(user[3].is_unused(), "the kernel root wins");
    }
}

#[cfg(test)]
mod physical_range_tests {
    use super::{
        checked_mmio_page_count, checked_physical_range_for_bits, cpu_physical_address_bits,
        MapError,
    };
    use x86_64::{PhysAddr, VirtAddr};

    #[test]
    fn runtime_physical_width_bounds_complete_range() {
        let limit36 = 1u64 << 36;
        assert!(checked_physical_range_for_bits(limit36 - 0x1000, 0x1000, 36).is_some());
        assert!(checked_physical_range_for_bits(limit36, 1, 36).is_none());
        assert!(checked_physical_range_for_bits(limit36 - 0x1000, 0x1001, 36).is_none());

        let limit52 = 1u64 << 52;
        assert!(checked_physical_range_for_bits(limit52 - 0x1000, 0x1000, 52).is_some());
        assert!(checked_physical_range_for_bits(0, 0, 52).is_none());
        assert!(checked_physical_range_for_bits(u64::MAX, 2, 52).is_none());
        assert!(checked_physical_range_for_bits(0, 1, 0).is_none());
        assert!(checked_physical_range_for_bits(0, 1, 53).is_none());
    }

    #[test]
    fn central_mmio_page_count_rejects_rounded_range_crossing_maxphyaddr() {
        let bits = cpu_physical_address_bits().unwrap_or(52);
        let limit = 1u64 << bits;
        let start = limit - 0x1000;
        let phys = PhysAddr::try_new(start).expect("last in-width page is architectural");
        assert!(matches!(
            checked_mmio_page_count(VirtAddr::new(0x1000), phys, 0x1001),
            Err(MapError::InvalidRange)
        ));
    }
}

static CPU_PHYSICAL_ADDRESS_BITS: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(0);

fn cpu_physical_address_bits() -> Option<u8> {
    use core::sync::atomic::Ordering;

    let cached = CPU_PHYSICAL_ADDRESS_BITS.load(Ordering::Acquire);
    if cached != 0 {
        return Some(cached);
    }
    let max_extended = unsafe { core::arch::x86_64::__cpuid(0x8000_0000) }.eax;
    if max_extended < 0x8000_0008 {
        return None;
    }
    let bits = (unsafe { core::arch::x86_64::__cpuid(0x8000_0008) }.eax & 0xff) as u8;
    if bits == 0 || bits > 52 {
        return None;
    }
    let _ =
        CPU_PHYSICAL_ADDRESS_BITS.compare_exchange(0, bits, Ordering::AcqRel, Ordering::Acquire);
    Some(bits)
}

/// Host-only seam into the production range validator; no simulated mappings.
#[cfg(feature = "host_harness")]
pub fn validate_physical_range_for_test(start: u64, len: u64, bits: u8) -> Option<u64> {
    checked_physical_range_for_bits(start, len, bits).map(|addr| addr.as_u64())
}

fn checked_physical_range_for_bits(start: u64, len: u64, bits: u8) -> Option<PhysAddr> {
    if len == 0 || bits == 0 || bits > 52 {
        return None;
    }
    let last = start.checked_add(len - 1)?;
    let limit = 1u64.checked_shl(u32::from(bits))?;
    if start >= limit || last >= limit {
        return None;
    }
    let start = PhysAddr::try_new(start).ok()?;
    PhysAddr::try_new(last).ok()?;
    Some(start)
}

/// Validate a complete CPU physical range against arithmetic overflow, the
/// x86_64 architectural ceiling, and this CPU's runtime MAXPHYADDR.
pub fn checked_physical_range(start: u64, len: u64) -> Option<PhysAddr> {
    checked_physical_range_for_bits(start, len, cpu_physical_address_bits()?)
}

fn checked_mmio_page_count(virt: VirtAddr, phys: PhysAddr, size: usize) -> Result<usize, MapError> {
    if size == 0
        || virt.as_u64() & (MMIO_PAGE_BYTES as u64 - 1) != 0
        || phys.as_u64() & (MMIO_PAGE_BYTES as u64 - 1) != 0
    {
        return Err(MapError::InvalidRange);
    }
    let mapped_len = size
        .checked_add(MMIO_PAGE_BYTES - 1)
        .map(|value| value & !(MMIO_PAGE_BYTES - 1))
        .ok_or(MapError::InvalidRange)?;
    if mapped_len == 0 || mapped_len > MAX_MMIO_MAP_BYTES {
        return Err(MapError::InvalidRange);
    }
    let tail = (mapped_len - 1) as u64;
    virt.as_u64()
        .checked_add(tail)
        .ok_or(MapError::InvalidRange)?;
    checked_physical_range(phys.as_u64(), mapped_len as u64).ok_or(MapError::InvalidRange)?;
    Ok(mapped_len / MMIO_PAGE_BYTES)
}

/// Map a previously vacant, page-aligned MMIO region with RW+NX+uncached flags.
///
/// This is a strict transaction. Existing/non-present ownership state
/// is rejected; every leaf mapped by a failed call is removed, every page-table
/// frame allocated by the call is reclaimed or retained with a leaf-free
/// hierarchy proof. Upper tables stay linked for peer-root safety; remote
/// translation caches are invalidated before reclaimed frames can be reused.
///
/// # Safety
///
/// The caller must own the complete virtual range as a private MMIO reservation
/// and prove the physical range is a validated device aperture.
pub unsafe fn map_mmio(
    virt: VirtAddr,
    phys: PhysAddr,
    size: usize,
    frame_allocator: &mut crate::memory::FrameAllocator,
) -> Result<(), MapError> {
    map_mmio_with_fault(
        virt,
        phys,
        size,
        frame_allocator,
        &mut MmioMapFault::default(),
    )
}

// The production entrypoint always supplies no fault. Keep injection local to
// this call so unrelated allocators/CPUs cannot observe a global failure switch.
unsafe fn map_mmio_with_fault(
    virt: VirtAddr,
    phys: PhysAddr,
    size: usize,
    frame_allocator: &mut crate::memory::FrameAllocator,
    fault: &mut MmioMapFault,
) -> Result<(), MapError> {
    let pages = checked_mmio_page_count(virt, phys, size)?;
    let mapped_len = pages * MMIO_PAGE_BYTES;
    let mut tracked = [None; MAX_MMIO_TRACKED_TABLES];
    let mut tracked_len = 0usize;
    let mut reclaimed = [None; MAX_MMIO_TRACKED_TABLES];
    let mut mapped_pages = 0usize;

    let result = interrupts::without_interrupts(|| {
        let _pt_guard = lock_pt();
        let phys_offset = get_phys_offset();
        let root_phys = active_root();
        let level_4_table = active_level_4_table(phys_offset);
        let mapper = OffsetPageTable::new(level_4_table, phys_offset);
        let mut mgr = PageTableManager {
            mapper,
            domain: PtDomain::KernelShared,
            root_phys,
        };

        // Preflight the complete virtual reservation before allocating a single
        // paging structure. Hidden non-present PTE ownership and huge parents
        // both fail closed through page_slot_is_unused().
        for index in 0..pages {
            let offset = (index * MMIO_PAGE_BYTES) as u64;
            let page = Page::<Size4KiB>::from_start_address(VirtAddr::new(virt.as_u64() + offset))
                .map_err(|_| MapError::InvalidRange)?;
            if !mgr.page_slot_is_unused(page) {
                return Err(MapError::PageAlreadyMapped);
            }
        }

        let failure = {
            let mut recorder = MmioPtRecorder {
                inner: frame_allocator,
                tracked: &mut tracked,
                tracked_len: &mut tracked_len,
                fault,
            };
            let mut failure = None;
            for index in 0..pages {
                let offset = (index * MMIO_PAGE_BYTES) as u64;
                let page =
                    Page::<Size4KiB>::from_start_address(VirtAddr::new(virt.as_u64() + offset))
                        .map_err(|_| MapError::InvalidRange)?;
                let frame = PhysFrame::<Size4KiB>::from_start_address(PhysAddr::new(
                    phys.as_u64() + offset,
                ))
                .map_err(|_| MapError::InvalidRange)?;
                if let Err(error) = mgr.map_page(page, frame, mmio_flags(), &mut recorder) {
                    failure = Some(error);
                    break;
                }
                mapped_pages += 1;
            }
            failure
        };

        if let Some(error) = failure {
            for index in 0..mapped_pages {
                let offset = (index * MMIO_PAGE_BYTES) as u64;
                let page =
                    Page::<Size4KiB>::from_start_address(VirtAddr::new(virt.as_u64() + offset))
                        .expect("validated MMIO rollback page");
                mgr.unmap_page(page)
                    .unwrap_or_else(|_| panic!("RF186-4: MMIO leaf rollback failed"));
            }
            let rollback = mgr.rollback_tracked_leaf_tables(
                virt,
                mapped_len,
                &tracked,
                tracked_len,
                &mut reclaimed,
                false,
            );
            #[cfg(feature = "mmio_probe")]
            {
                fault.rollback = Some(rollback);
            }
            if !rollback.all_accounted {
                panic!("RF186-4: MMIO page-table rollback accounting failed");
            }
            return Err(error);
        }

        Ok(())
    });

    // Issue #109 §1.2 (H3): MMIO lives in the shared kernel high-half; match
    // `unmap_mmio` by broadcasting across all address spaces AFTER releasing
    // `KERNEL_PT_LOCK` and BEFORE freeing any detached page-table frames.
    crate::tlb_shootdown::flush_all_address_spaces();
    for frame in reclaimed.into_iter().flatten() {
        frame_allocator.deallocate_frame(frame);
    }
    result
}

#[cfg(feature = "mmio_probe")]
#[path = "mmio_probes.rs"]
mod mmio_probes;
#[cfg(feature = "mmio_probe")]
pub use mmio_probes::run_mmio_rollback_self_test;

/// Remove a complete MMIO transaction created by [`map_mmio`].
///
/// The range is preflighted before mutation and empty paging structures are
/// reclaimed bottom-up without heap allocation. This is used by driver mapping
/// transactions to unwind earlier windows when a later window fails.
pub unsafe fn unmap_mmio(
    virt: VirtAddr,
    size: usize,
    frame_allocator: &mut crate::memory::FrameAllocator,
) -> Result<(), UnmapError> {
    let pages = checked_mmio_page_count(virt, PhysAddr::new(0), size)
        .map_err(|_| UnmapError::InvalidRange)?;
    let mapped_len = pages * MMIO_PAGE_BYTES;
    let mut reclaimed = [None; MAX_MMIO_TRACKED_TABLES];
    let mut reclaimed_len = 0usize;

    interrupts::without_interrupts(|| {
        let _pt_guard = lock_pt();
        let phys_offset = get_phys_offset();
        let root_phys = active_root();
        let level_4_table = active_level_4_table(phys_offset);
        let mapper = OffsetPageTable::new(level_4_table, phys_offset);
        let mut mgr = PageTableManager {
            mapper,
            domain: PtDomain::KernelShared,
            root_phys,
        };
        for index in 0..pages {
            let address = VirtAddr::new(virt.as_u64() + (index * MMIO_PAGE_BYTES) as u64);
            let Some((_, flags)) = mgr.translate_with_flags(address) else {
                return Err(UnmapError::PageNotMapped);
            };
            let required = PageTableFlags::PRESENT
                | PageTableFlags::WRITABLE
                | PageTableFlags::NO_EXECUTE
                | PageTableFlags::NO_CACHE;
            if !flags.contains(required) {
                return Err(UnmapError::InvalidRange);
            }
        }
        for index in 0..pages {
            let page = Page::<Size4KiB>::from_start_address(VirtAddr::new(
                virt.as_u64() + (index * MMIO_PAGE_BYTES) as u64,
            ))
            .map_err(|_| UnmapError::InvalidRange)?;
            mgr.unmap_page(page)?;
        }

        detach_empty_mmio_tables(
            &mut mgr,
            virt,
            mapped_len,
            &mut reclaimed,
            &mut reclaimed_len,
        );
        Ok(())
    })?;

    // Broadcast global shootdown strictly AFTER releasing `KERNEL_PT_LOCK` and
    // BEFORE returning detached table frames to the buddy allocator.
    crate::tlb_shootdown::flush_all_address_spaces();
    for frame in reclaimed.into_iter().take(reclaimed_len).flatten() {
        frame_allocator.deallocate_frame(frame);
    }
    Ok(())
}

// ============================================================================
// W^X-Sealed Executable Mapping Region for eBPF JIT Images
// ============================================================================

/// Bitmap tracking allocated 4 KiB virtual slots in `BPF_JIT_REGION` (1024 pages = 16 * 64 bits).
#[cfg(target_os = "none")]
static BPF_JIT_SLOT_BITMAP: Mutex<[u64; BPF_JIT_REGION_PAGES / 64]> =
    Mutex::new([0u64; BPF_JIT_REGION_PAGES / 64]);

#[cfg(target_os = "none")]
fn alloc_bpf_jit_va_slots(pages: usize) -> Option<usize> {
    if pages == 0 || pages > MAX_BPF_JIT_PAGES {
        return None;
    }
    let mut bitmap = BPF_JIT_SLOT_BITMAP.lock();
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    for slot in 0..BPF_JIT_REGION_PAGES {
        let word = slot / 64;
        let bit = slot % 64;
        if (bitmap[word] & (1u64 << bit)) == 0 {
            if run_len == 0 {
                run_start = slot;
            }
            run_len += 1;
            if run_len == pages {
                for s in run_start..(run_start + pages) {
                    bitmap[s / 64] |= 1u64 << (s % 64);
                }
                return Some(run_start);
            }
        } else {
            run_len = 0;
        }
    }
    None
}

#[cfg(target_os = "none")]
fn free_bpf_jit_va_slots(start_slot: usize, pages: usize) {
    let mut bitmap = BPF_JIT_SLOT_BITMAP.lock();
    for s in start_slot..(start_slot + pages).min(BPF_JIT_REGION_PAGES) {
        bitmap[s / 64] &= !(1u64 << (s % 64));
    }
}

/// Owned W^X-sealed executable kernel mapping for a JIT-compiled eBPF program.
///
/// While alive, the backing physical pages are mapped strictly `R-X` (supervisor-only,
/// non-writable, executable) inside `BPF_JIT_REGION` (`PML4[511]/PDPT[505]`), and every
/// kernel linear alias (`PML4[273]` direct map and, for frames `< 1 GiB`, `PML4[511]/PDPT[510]`)
/// is demoted to 4 KiB and marked `R--` (`PRESENT | NO_EXECUTE`) so no writable alias exists
/// anywhere in the page tables. Dropping unmaps the RX pages, shoots down TLBs across all CPUs,
/// restores the linear aliases to `RW+NX`, zeroes the frames, and returns them to the buddy
/// allocator.
#[allow(dead_code)]
pub struct KernelJitExecRegion {
    virt_base: u64,
    phys_frames: [u64; MAX_BPF_JIT_PAGES],
    demoted_low_alias: [bool; MAX_BPF_JIT_PAGES],
    page_count: usize,
    code_len: usize,
    start_slot: usize,
}

impl KernelJitExecRegion {
    /// Entry virtual address of the sealed RX JIT code buffer.
    #[inline]
    pub fn entry_addr(&self) -> u64 {
        self.virt_base
    }

    /// Length of the emitted machine code in bytes.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }
}

#[cfg(target_os = "none")]
unsafe fn split_1g_entry(
    pdpte: &mut PageTableEntry,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapError> {
    let old_flags = pdpte.flags();
    if !old_flags.contains(PageTableFlags::PRESENT | PageTableFlags::HUGE_PAGE) {
        return Ok(());
    }
    let base_phys = pdpte.addr().as_u64() & !0x3fff_ffffu64;
    let pd_frame = frame_allocator
        .allocate_frame()
        .ok_or(MapError::FrameAllocationFailed)?;
    let pd_virt = get_phys_offset() + pd_frame.start_address().as_u64();
    let pd = &mut *pd_virt.as_mut_ptr::<PageTable>();
    pd.zero();

    let pde_flags = (old_flags & !(PageTableFlags::DIRTY | PageTableFlags::ACCESSED))
        | PageTableFlags::HUGE_PAGE;
    for i in 0..512u64 {
        pd[i as usize].set_addr(PhysAddr::new(base_phys + i * 0x20_0000), pde_flags);
    }
    core::sync::atomic::compiler_fence(Ordering::Release);

    let parent_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    pdpte.set_addr(pd_frame.start_address(), parent_flags);
    Ok(())
}

#[cfg(target_os = "none")]
unsafe fn ensure_pte_level_on_root_no_flush(
    root_phys: u64,
    page: Page<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    mutated: &mut bool,
) -> Result<(), MapError> {
    let phys_offset = get_phys_offset();
    let pml4 = table_at(root_phys);

    let pml4e = &mut pml4[page.p4_index()];
    if pml4e.is_unused() {
        return Err(MapError::ParentEntryHugePage);
    }

    let pdpt = &mut *(phys_offset + pml4e.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pdpte = &mut pdpt[page.p3_index()];
    if pdpte.flags().contains(PageTableFlags::HUGE_PAGE) {
        split_1g_entry(pdpte, frame_allocator)?;
        *mutated = true;
    }
    if pdpte.is_unused() {
        let pd_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pd_virt = phys_offset + pd_frame.start_address().as_u64();
        core::ptr::write_bytes(pd_virt.as_mut_ptr::<u8>(), 0, 4096);
        pdpte.set_addr(
            pd_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        *mutated = true;
    }

    let pd = &mut *(phys_offset + pdpte.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pde = &mut pd[page.p2_index()];
    if pde.flags().contains(PageTableFlags::HUGE_PAGE) {
        split_2m_entry(pde, frame_allocator)?;
        *mutated = true;
    } else if pde.is_unused() {
        let pt_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pt_virt = phys_offset + pt_frame.start_address().as_u64();
        core::ptr::write_bytes(pt_virt.as_mut_ptr::<u8>(), 0, 4096);
        pde.set_addr(
            pt_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        *mutated = true;
    }
    Ok(())
}

#[cfg(target_os = "none")]
unsafe fn ensure_pte_level_on_root(
    root_phys: u64,
    page: Page<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapError> {
    let phys_offset = get_phys_offset();
    let pml4 = table_at(root_phys);

    let pml4e = &mut pml4[page.p4_index()];
    if pml4e.is_unused() {
        return Err(MapError::ParentEntryHugePage);
    }

    let pdpt = &mut *(phys_offset + pml4e.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pdpte = &mut pdpt[page.p3_index()];
    if pdpte.flags().contains(PageTableFlags::HUGE_PAGE) {
        split_1g_entry(pdpte, frame_allocator)?;
        crate::tlb_shootdown::flush_all_address_spaces();
    }
    if pdpte.is_unused() {
        let pd_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pd_virt = phys_offset + pd_frame.start_address().as_u64();
        core::ptr::write_bytes(pd_virt.as_mut_ptr::<u8>(), 0, 4096);
        pdpte.set_addr(
            pd_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }

    let pd = &mut *(phys_offset + pdpte.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pde = &mut pd[page.p2_index()];
    if pde.flags().contains(PageTableFlags::HUGE_PAGE) {
        split_2m_entry(pde, frame_allocator)?;
        let huge_base = page.start_address().as_u64() & !0x1f_ffffu64;
        if huge_base >= USER_HALF_END {
            crate::tlb_shootdown::flush_all_address_spaces();
        } else {
            crate::tlb_shootdown::flush_current_as_range(VirtAddr::new(huge_base), 0x20_0000);
        }
    } else if pde.is_unused() {
        let pt_frame = frame_allocator
            .allocate_frame()
            .ok_or(MapError::FrameAllocationFailed)?;
        let pt_virt = phys_offset + pt_frame.start_address().as_u64();
        core::ptr::write_bytes(pt_virt.as_mut_ptr::<u8>(), 0, 4096);
        pde.set_addr(
            pt_frame.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }
    Ok(())
}

#[cfg(target_os = "none")]
unsafe fn pte_entry_mut_4k_on_root(
    root_phys: u64,
    va: VirtAddr,
) -> Result<&'static mut PageTableEntry, MapError> {
    let phys_offset = get_phys_offset();
    let pml4 = table_at(root_phys);
    let pml4e = &pml4[va.p4_index()];
    if !pml4e.flags().contains(PageTableFlags::PRESENT) {
        return Err(MapError::InvalidRange);
    }
    let pdpt = &mut *(phys_offset + pml4e.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pdpte = &pdpt[va.p3_index()];
    if !pdpte.flags().contains(PageTableFlags::PRESENT)
        || pdpte.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return Err(MapError::ParentEntryHugePage);
    }
    let pd = &mut *(phys_offset + pdpte.addr().as_u64()).as_mut_ptr::<PageTable>();
    let pde = &pd[va.p2_index()];
    if !pde.flags().contains(PageTableFlags::PRESENT)
        || pde.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return Err(MapError::ParentEntryHugePage);
    }
    let pt = &mut *(phys_offset + pde.addr().as_u64()).as_mut_ptr::<PageTable>();
    Ok(&mut pt[va.p1_index()])
}

#[cfg(target_os = "none")]
unsafe fn is_va_mapped_writable_on_root(root_phys: u64, va: VirtAddr) -> bool {
    let phys_offset = get_phys_offset();
    let pml4 = table_at(root_phys);
    let pml4e = &pml4[va.p4_index()];
    if !pml4e
        .flags()
        .contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
    {
        return false;
    }
    let pdpt = &*(phys_offset + pml4e.addr().as_u64()).as_ptr::<PageTable>();
    let pdpte = &pdpt[va.p3_index()];
    if !pdpte
        .flags()
        .contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
    {
        return false;
    }
    if pdpte.flags().contains(PageTableFlags::HUGE_PAGE) {
        return true;
    }
    let pd = &*(phys_offset + pdpte.addr().as_u64()).as_ptr::<PageTable>();
    let pde = &pd[va.p2_index()];
    if !pde
        .flags()
        .contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
    {
        return false;
    }
    if pde.flags().contains(PageTableFlags::HUGE_PAGE) {
        return true;
    }
    let pt = &*(phys_offset + pde.addr().as_u64()).as_ptr::<PageTable>();
    let pte = &pt[va.p1_index()];
    pte.flags()
        .contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
}

#[cfg(target_os = "none")]
unsafe fn is_va_mapped_present_on_root(root_phys: u64, va: VirtAddr) -> bool {
    let phys_offset = get_phys_offset();
    let pml4 = table_at(root_phys);
    let pml4e = &pml4[va.p4_index()];
    if !pml4e.flags().contains(PageTableFlags::PRESENT) {
        return false;
    }
    let pdpt = &*(phys_offset + pml4e.addr().as_u64()).as_ptr::<PageTable>();
    let pdpte = &pdpt[va.p3_index()];
    if !pdpte.flags().contains(PageTableFlags::PRESENT) {
        return false;
    }
    if pdpte.flags().contains(PageTableFlags::HUGE_PAGE) {
        return true;
    }
    let pd = &*(phys_offset + pdpte.addr().as_u64()).as_ptr::<PageTable>();
    let pde = &pd[va.p2_index()];
    if !pde.flags().contains(PageTableFlags::PRESENT) {
        return false;
    }
    if pde.flags().contains(PageTableFlags::HUGE_PAGE) {
        return true;
    }
    let pt = &*(phys_offset + pde.addr().as_u64()).as_ptr::<PageTable>();
    let pte = &pt[va.p1_index()];
    pte.flags().contains(PageTableFlags::PRESENT)
}

/// Alias bitmask returned by [`unmap_direct_map_page`] / [`unmap_direct_map_pages`]
/// for symmetric teardown in [`remap_direct_map_page`] / [`remap_direct_map_pages`].
pub const SECRET_ALIAS_LOW: u8 = 1 << 0;
pub const SECRET_ALIAS_BOOT_ID: u8 = 1 << 1;

/// Chunk size (pages) used when batching `memfd_secret(447)` direct-map unmap/remap
/// transactions so a 64 MiB region performs ~128 shootdowns instead of 16,384.
pub const SECRETMEM_DIRECT_MAP_CHUNK_PAGES: usize = 128;

/// Monotonic counter of batched direct-map global TLB flushes issued by
/// [`unmap_direct_map_pages`] and [`remap_direct_map_pages`].
static DIRECT_MAP_BATCH_FLUSHES: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Read the cumulative count of direct-map batch TLB flushes issued so far.
#[inline]
pub fn direct_map_batch_flush_count() -> u64 {
    DIRECT_MAP_BATCH_FLUSHES.load(Ordering::Relaxed)
}

#[cfg(not(target_os = "none"))]
static HOSTED_DIRECT_MAP_FAIL_UNMAP_CALL: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
#[cfg(not(target_os = "none"))]
static HOSTED_DIRECT_MAP_UNMAP_CALLS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Test hook (hosted builds only): fail the Nth 1-based `unmap_direct_map_pages`
/// call (`0` disables fault injection) and reset the hosted call counter.
#[cfg(not(target_os = "none"))]
pub fn set_hosted_direct_map_unmap_fail_on_call(call_index_1based: u64) {
    HOSTED_DIRECT_MAP_UNMAP_CALLS.store(0, Ordering::SeqCst);
    HOSTED_DIRECT_MAP_FAIL_UNMAP_CALL.store(call_index_1based, Ordering::SeqCst);
}

#[cfg(any(target_os = "none", test))]
const BOOT_ID_LIMIT: u64 = 4 * 1024 * 1024 * 1024;

/// Low-level page-table operations executed under `KERNEL_PT_LOCK` during a
/// batched direct-map unmap/remap transaction. Shared between bare-metal page
/// tables and hosted regression-test backends so rollback and flush invariants
/// are verified against the exact production batch state machine.
#[cfg(any(target_os = "none", test))]
pub(crate) trait DirectMapBatchOps {
    fn direct_map_limit(&self) -> u64;
    fn has_boot_root(&self) -> bool;
    fn ensure_direct_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError>;
    fn is_low_alias_present(&self, phys: PhysAddr) -> bool;
    fn ensure_low_alias_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError>;
    fn is_boot_id_present(&self, phys: PhysAddr) -> bool;
    fn ensure_boot_id_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError>;
    fn unmap_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
    fn unmap_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
    fn unmap_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
    fn restore_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
    fn restore_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
    fn restore_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError>;
}

/// Core batched direct-map unmap state machine (lock-held phase).
///
/// Returns `(result, mutated_pt)` where `mutated_pt == true` iff at least one
/// huge-page split, page-table allocation, or PTE write occurred; the caller
/// MUST emit a global TLB shootdown strictly AFTER dropping `KERNEL_PT_LOCK`
/// whenever `mutated_pt == true` — including on partial-failure rollback.
#[cfg(any(target_os = "none", test))]
pub(crate) fn unmap_direct_map_pages_locked<B: DirectMapBatchOps>(
    ops: &mut B,
    phys_pages: &[PhysAddr],
    alias_masks: &mut [u8],
) -> (Result<(), MapError>, bool) {
    if phys_pages.len() != alias_masks.len() {
        return (Err(MapError::InvalidRange), false);
    }
    if phys_pages.is_empty() {
        return (Ok(()), false);
    }
    let dm_limit = ops.direct_map_limit();
    for &phys in phys_pages {
        let phys_u64 = phys.as_u64();
        if (phys_u64 & 0xfff) != 0 || phys_u64 >= dm_limit {
            return (Err(MapError::InvalidRange), false);
        }
    }

    let has_boot_root = ops.has_boot_root();
    let mut mutated = false;
    let mut unmapped_count = 0usize;

    for (idx, &phys) in phys_pages.iter().enumerate() {
        let phys_u64 = phys.as_u64();
        let step_res = (|| -> Result<u8, MapError> {
            ops.ensure_direct_4k(phys, &mut mutated)?;

            let mut unmapped_low = false;
            if phys_u64 < DEFAULT_DIRECT_MAP_LIMIT && ops.is_low_alias_present(phys) {
                ops.ensure_low_alias_4k(phys, &mut mutated)?;
                unmapped_low = true;
            }

            let mut unmapped_boot_id = false;
            if has_boot_root && phys_u64 < BOOT_ID_LIMIT && ops.is_boot_id_present(phys) {
                ops.ensure_boot_id_4k(phys, &mut mutated)?;
                unmapped_boot_id = true;
            }

            let mut mask = 0u8;
            ops.unmap_direct_4k(phys)?;
            mutated = true;

            if unmapped_low {
                if let Err(e) = ops.unmap_low_alias_4k(phys) {
                    let _ = ops.restore_direct_4k(phys);
                    return Err(e);
                }
                mask |= SECRET_ALIAS_LOW;
            }
            if unmapped_boot_id {
                if let Err(e) = ops.unmap_boot_id_4k(phys) {
                    if (mask & SECRET_ALIAS_LOW) != 0 {
                        let _ = ops.restore_low_alias_4k(phys);
                    }
                    let _ = ops.restore_direct_4k(phys);
                    return Err(e);
                }
                mask |= SECRET_ALIAS_BOOT_ID;
            }
            Ok(mask)
        })();

        match step_res {
            Ok(mask) => {
                alias_masks[idx] = mask;
                unmapped_count += 1;
            }
            Err(e) => {
                for j in 0..unmapped_count {
                    let prev_phys = phys_pages[j];
                    let prev_mask = alias_masks[j];
                    let _ = ops.restore_direct_4k(prev_phys);
                    if (prev_mask & SECRET_ALIAS_LOW) != 0 {
                        let _ = ops.restore_low_alias_4k(prev_phys);
                    }
                    if (prev_mask & SECRET_ALIAS_BOOT_ID) != 0 && has_boot_root {
                        let _ = ops.restore_boot_id_4k(prev_phys);
                    }
                    alias_masks[j] = 0;
                }
                return (Err(e), mutated);
            }
        }
    }

    (Ok(()), mutated)
}

/// Core batched direct-map remap state machine (lock-held phase).
///
/// Returns `(restored, mutated_pt)`. Restores each page atomically across its
/// writable aliases (rolling back `direct_4k` if `low_alias` restoration fails
/// so an unscrubbed secret frame is never left exposed), and signals
/// `mutated_pt = true` whenever any PTE write occurred so the caller still
/// issues a global TLB shootdown even if a page had to be rolled back.
#[cfg(any(target_os = "none", test))]
pub(crate) fn remap_direct_map_pages_locked<B: DirectMapBatchOps>(
    ops: &mut B,
    phys_pages: &[PhysAddr],
    alias_masks: &[u8],
    remapped_ok: &mut [bool],
) -> (usize, bool) {
    if phys_pages.len() != alias_masks.len() || phys_pages.len() != remapped_ok.len() {
        return (0, false);
    }
    if phys_pages.is_empty() {
        return (0, false);
    }
    for ok in remapped_ok.iter_mut() {
        *ok = false;
    }

    let has_boot_root = ops.has_boot_root();
    let mut restored = 0usize;
    let mut mutated = false;
    for (idx, &phys) in phys_pages.iter().enumerate() {
        if (phys.as_u64() & 0xfff) != 0 {
            continue;
        }
        let alias_mask = alias_masks[idx];
        if ops.restore_direct_4k(phys).is_err() {
            continue;
        }
        mutated = true;
        if (alias_mask & SECRET_ALIAS_LOW) != 0 && ops.restore_low_alias_4k(phys).is_err() {
            // Roll back direct-map restore so this unscrubbed secret frame cannot
            // remain exposed via a partial writable alias.
            let _ = ops.unmap_direct_4k(phys);
            continue;
        }
        if (alias_mask & SECRET_ALIAS_BOOT_ID) != 0 && has_boot_root {
            let _ = ops.restore_boot_id_4k(phys);
        }
        remapped_ok[idx] = true;
        restored += 1;
    }
    (restored, mutated)
}

#[cfg(target_os = "none")]
struct KernelDirectMapOps {
    root_phys: u64,
    boot_root: u64,
    dm_limit: u64,
    frame_alloc: crate::memory::FrameAllocator,
}

#[cfg(target_os = "none")]
impl DirectMapBatchOps for KernelDirectMapOps {
    #[inline]
    fn direct_map_limit(&self) -> u64 {
        self.dm_limit
    }

    #[inline]
    fn has_boot_root(&self) -> bool {
        self.boot_root != 0
    }

    fn ensure_direct_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError> {
        let direct_va = phys_to_virt(phys);
        unsafe {
            ensure_pte_level_on_root_no_flush(
                self.root_phys,
                Page::<Size4KiB>::containing_address(direct_va),
                &mut self.frame_alloc,
                mutated,
            )
        }
    }

    fn is_low_alias_present(&self, phys: PhysAddr) -> bool {
        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys.as_u64());
        unsafe { is_va_mapped_present_on_root(self.root_phys, low_alias_va) }
    }

    fn ensure_low_alias_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError> {
        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys.as_u64());
        unsafe {
            ensure_pte_level_on_root_no_flush(
                self.root_phys,
                Page::<Size4KiB>::containing_address(low_alias_va),
                &mut self.frame_alloc,
                mutated,
            )
        }
    }

    fn is_boot_id_present(&self, phys: PhysAddr) -> bool {
        self.boot_root != 0
            && unsafe { is_va_mapped_present_on_root(self.boot_root, VirtAddr::new(phys.as_u64())) }
    }

    fn ensure_boot_id_4k(&mut self, phys: PhysAddr, mutated: &mut bool) -> Result<(), MapError> {
        unsafe {
            ensure_pte_level_on_root_no_flush(
                self.boot_root,
                Page::<Size4KiB>::containing_address(VirtAddr::new(phys.as_u64())),
                &mut self.frame_alloc,
                mutated,
            )
        }
    }

    fn unmap_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let direct_va = phys_to_virt(phys);
        let direct_pte = unsafe { pte_entry_mut_4k_on_root(self.root_phys, direct_va)? };
        if !direct_pte.flags().contains(PageTableFlags::PRESENT) {
            return Err(MapError::InvalidRange);
        }
        direct_pte.set_unused();
        Ok(())
    }

    fn unmap_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys.as_u64());
        let low_pte = unsafe { pte_entry_mut_4k_on_root(self.root_phys, low_alias_va)? };
        low_pte.set_unused();
        Ok(())
    }

    fn unmap_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let id_pte =
            unsafe { pte_entry_mut_4k_on_root(self.boot_root, VirtAddr::new(phys.as_u64()))? };
        id_pte.set_unused();
        Ok(())
    }

    fn restore_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        let direct_pte = unsafe { pte_entry_mut_4k_on_root(self.root_phys, phys_to_virt(phys))? };
        direct_pte.set_addr(phys, rw_nx);
        Ok(())
    }

    fn restore_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        let low_va = VirtAddr::new(KERNEL_VIRT_BASE + phys.as_u64());
        let low_pte = unsafe { pte_entry_mut_4k_on_root(self.root_phys, low_va)? };
        low_pte.set_addr(phys, rw_nx);
        Ok(())
    }

    fn restore_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let ro_nx = PageTableFlags::PRESENT | PageTableFlags::NO_EXECUTE;
        let id_pte =
            unsafe { pte_entry_mut_4k_on_root(self.boot_root, VirtAddr::new(phys.as_u64()))? };
        id_pte.set_addr(phys, ro_nx);
        Ok(())
    }
}

/// Unmap a batch of 4 KiB physical pages from the kernel direct map, the
/// `< 1 GiB` `KERNEL_VIRT_BASE` linear alias if present, and the `< 4 GiB`
/// `boot_pml4[0]` read-only identity map if present under a SINGLE
/// `KERNEL_PT_LOCK` hold and emit ONE global TLB shootdown after releasing
/// the lock and re-enabling interrupts.
///
/// Atomic on error: if splitting or unmapping any page in `phys_pages` fails,
/// all earlier pages in the same batch are restored, and a global TLB shootdown
/// is still issued if any page-table mutation occurred before returning `Err`.
pub fn unmap_direct_map_pages(
    phys_pages: &[PhysAddr],
    alias_masks: &mut [u8],
) -> Result<(), MapError> {
    if phys_pages.len() != alias_masks.len() {
        return Err(MapError::InvalidRange);
    }
    if phys_pages.is_empty() {
        return Ok(());
    }
    for &phys in phys_pages {
        if (phys.as_u64() & 0xfff) != 0 {
            return Err(MapError::InvalidRange);
        }
    }

    #[cfg(not(target_os = "none"))]
    {
        for i in 0..phys_pages.len() {
            for j in (i + 1)..phys_pages.len() {
                if phys_pages[i] == phys_pages[j] {
                    return Err(MapError::InvalidRange);
                }
            }
        }
        let fail_target = HOSTED_DIRECT_MAP_FAIL_UNMAP_CALL.load(Ordering::SeqCst);
        if fail_target != 0 {
            let call_num = HOSTED_DIRECT_MAP_UNMAP_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            if call_num == fail_target {
                for mask in alias_masks.iter_mut() {
                    *mask = 0;
                }
                DIRECT_MAP_BATCH_FLUSHES.fetch_add(1, Ordering::Relaxed);
                return Err(MapError::FrameAllocationFailed);
            }
        }
        for mask in alias_masks.iter_mut() {
            *mask = 0;
        }
        DIRECT_MAP_BATCH_FLUSHES.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[cfg(target_os = "none")]
    {
        let dm_limit = direct_map_limit();
        for &phys in phys_pages {
            if phys.as_u64() >= dm_limit {
                return Err(MapError::InvalidRange);
            }
        }
        let (res, mutated) = interrupts::without_interrupts(|| {
            let _pt_guard = lock_kernel_pt();
            let mut ops = KernelDirectMapOps {
                root_phys: edit_root(kpti_root_pair()),
                boot_root: BOOT_ROOT_PHYS.load(Ordering::Acquire),
                dm_limit,
                frame_alloc: crate::memory::FrameAllocator::new(),
            };
            unmap_direct_map_pages_locked(&mut ops, phys_pages, alias_masks)
        });
        // Drop KERNEL_PT_LOCK and re-enable IRQs before broadcasting ONE global
        // TLB shootdown — including on rollback if any huge-page split or PTE
        // mutation occurred before failure.
        if mutated {
            crate::tlb_shootdown::flush_all_address_spaces();
            DIRECT_MAP_BATCH_FLUSHES.fetch_add(1, Ordering::Relaxed);
        }
        res
    }
}

/// Unmap a single 4 KiB physical page from the kernel direct map and aliases.
pub fn unmap_direct_map_page(phys: PhysAddr) -> Result<u8, MapError> {
    let mut masks = [0u8; 1];
    unmap_direct_map_pages(&[phys], &mut masks)?;
    Ok(masks[0])
}

/// Restore a batch of previously direct-map-unmapped 4 KiB physical pages
/// (`memfd_secret` teardown) back to `PRESENT | WRITABLE | NO_EXECUTE` under
/// ONE `KERNEL_PT_LOCK` hold and emit ONE global TLB shootdown after releasing
/// the lock. Sets `remapped_ok[i] = true` for each page restored; callers MUST
/// scrub and release frames strictly AFTER this call returns.
pub fn remap_direct_map_pages(
    phys_pages: &[PhysAddr],
    alias_masks: &[u8],
    remapped_ok: &mut [bool],
) -> usize {
    if phys_pages.len() != alias_masks.len() || phys_pages.len() != remapped_ok.len() {
        return 0;
    }
    if phys_pages.is_empty() {
        return 0;
    }
    for ok in remapped_ok.iter_mut() {
        *ok = false;
    }

    #[cfg(not(target_os = "none"))]
    {
        let mut restored = 0usize;
        for (idx, &phys) in phys_pages.iter().enumerate() {
            if (phys.as_u64() & 0xfff) == 0 {
                remapped_ok[idx] = true;
                restored += 1;
            }
        }
        if restored > 0 {
            DIRECT_MAP_BATCH_FLUSHES.fetch_add(1, Ordering::Relaxed);
        }
        restored
    }

    #[cfg(target_os = "none")]
    {
        let (count, mutated) = interrupts::without_interrupts(|| {
            let _pt_guard = lock_kernel_pt();
            let mut ops = KernelDirectMapOps {
                root_phys: edit_root(kpti_root_pair()),
                boot_root: BOOT_ROOT_PHYS.load(Ordering::Acquire),
                dm_limit: direct_map_limit(),
                frame_alloc: crate::memory::FrameAllocator::new(),
            };
            remap_direct_map_pages_locked(&mut ops, phys_pages, alias_masks, remapped_ok)
        });
        if count > 0 || mutated {
            crate::tlb_shootdown::flush_all_address_spaces();
            DIRECT_MAP_BATCH_FLUSHES.fetch_add(1, Ordering::Relaxed);
        }
        count
    }
}

/// Restore a single previously direct-map-unmapped 4 KiB physical page.
pub fn remap_direct_map_page(phys: PhysAddr, alias_mask: u8) -> Result<(), MapError> {
    if (phys.as_u64() & 0xfff) != 0 {
        return Err(MapError::InvalidRange);
    }
    let mut ok = [false; 1];
    let restored = remap_direct_map_pages(&[phys], &[alias_mask], &mut ok);
    if restored == 1 && ok[0] {
        Ok(())
    } else {
        Err(MapError::InvalidRange)
    }
}

/// Check whether `phys` is currently mapped `PRESENT` in the kernel direct map.
pub fn is_direct_map_page_present(phys: PhysAddr) -> bool {
    #[cfg(not(target_os = "none"))]
    {
        let _ = phys;
        true
    }

    #[cfg(target_os = "none")]
    {
        interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            is_va_mapped_present_on_root(root_phys, phys_to_virt(phys))
        })
    }
}

/// Allocate W^X-sealed executable kernel pages in `BPF_JIT_REGION`, copy `code`
/// (with `0xCC` INT3 trap padding on the tail of the final page), mark every
/// writable linear alias `RO+NX`, shoot down TLBs, and expose the code strictly `R-X`.
pub fn map_bpf_jit_code(code: &[u8]) -> Result<KernelJitExecRegion, MapError> {
    if code.is_empty() {
        return Err(MapError::InvalidRange);
    }
    let pages = code.len().div_ceil(4096);
    if pages > MAX_BPF_JIT_PAGES {
        return Err(MapError::InvalidRange);
    }

    #[cfg(not(target_os = "none"))]
    {
        let _ = pages;
        Err(MapError::InvalidRange)
    }

    #[cfg(target_os = "none")]
    {
        let mut phys_frames = [0u64; MAX_BPF_JIT_PAGES];
        let mut demoted_low_alias = [false; MAX_BPF_JIT_PAGES];
        let dm_limit = direct_map_limit();

        // Phase 0: allocate physical frames and populate machine code via direct map.
        for i in 0..pages {
            let Some(frame) = crate::buddy_allocator::alloc_physical_pages(1) else {
                for &p in &phys_frames[..i] {
                    unsafe {
                        let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                        core::ptr::write_bytes(ptr, 0, 4096);
                        crate::buddy_allocator::free_physical_pages(
                            PhysFrame::containing_address(PhysAddr::new(p)),
                            1,
                        );
                    }
                }
                return Err(MapError::FrameAllocationFailed);
            };
            let phys = frame.start_address().as_u64();
            if phys >= dm_limit {
                crate::buddy_allocator::free_physical_pages(frame, 1);
                for &p in &phys_frames[..i] {
                    unsafe {
                        let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                        core::ptr::write_bytes(ptr, 0, 4096);
                        crate::buddy_allocator::free_physical_pages(
                            PhysFrame::containing_address(PhysAddr::new(p)),
                            1,
                        );
                    }
                }
                return Err(MapError::InvalidRange);
            }
            phys_frames[i] = phys;
            unsafe {
                let dst = phys_to_virt(PhysAddr::new(phys)).as_mut_ptr::<u8>();
                // Pad unused tail bytes with `0xCC` (INT3) so stray branches trap.
                core::ptr::write_bytes(dst, 0xCC, 4096);
                let src_off = i * 4096;
                let copy_len = (code.len() - src_off).min(4096);
                core::ptr::copy_nonoverlapping(code.as_ptr().add(src_off), dst, copy_len);
            }
        }

        let Some(start_slot) = alloc_bpf_jit_va_slots(pages) else {
            for &p in &phys_frames[..pages] {
                unsafe {
                    let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                    core::ptr::write_bytes(ptr, 0, 4096);
                    crate::buddy_allocator::free_physical_pages(
                        PhysFrame::containing_address(PhysAddr::new(p)),
                        1,
                    );
                }
            }
            return Err(MapError::FrameAllocationFailed);
        };
        let virt_base = BPF_JIT_REGION_BASE + (start_slot as u64) * 4096;

        // Phase 1 & 2: materialize 4 KiB PTEs and revoke WRITABLE on linear aliases
        // under `without_interrupts` + `KERNEL_PT_LOCK`, then drop `KERNEL_PT_LOCK`
        // BEFORE broadcasting the global TLB shootdown, then map RX in Phase 3.
        let ro_nx = PageTableFlags::PRESENT | PageTableFlags::NO_EXECUTE;
        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        let (mut demoted_pages, mut phase_err): (usize, Option<MapError>) =
            interrupts::without_interrupts(|| unsafe {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                let mut frame_alloc = crate::memory::FrameAllocator::new();
                for i in 0..pages {
                    let phys = phys_frames[i];
                    let direct_va = phys_to_virt(PhysAddr::new(phys));
                    if let Err(e) = ensure_pte_level_on_root(
                        root_phys,
                        Page::<Size4KiB>::containing_address(direct_va),
                        &mut frame_alloc,
                    ) {
                        return (0, Some(e));
                    }
                    if phys < DEFAULT_DIRECT_MAP_LIMIT {
                        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                        if is_va_mapped_writable_on_root(root_phys, low_alias_va) {
                            if let Err(e) = ensure_pte_level_on_root(
                                root_phys,
                                Page::<Size4KiB>::containing_address(low_alias_va),
                                &mut frame_alloc,
                            ) {
                                return (0, Some(e));
                            }
                            demoted_low_alias[i] = true;
                        }
                    }
                    let jit_va = VirtAddr::new(virt_base + (i as u64) * 4096);
                    if let Err(e) = ensure_pte_level_on_root(
                        root_phys,
                        Page::<Size4KiB>::containing_address(jit_va),
                        &mut frame_alloc,
                    ) {
                        return (0, Some(e));
                    }
                }
                let mut demoted = 0usize;
                for i in 0..pages {
                    let phys = phys_frames[i];
                    let direct_va = phys_to_virt(PhysAddr::new(phys));
                    match pte_entry_mut_4k_on_root(root_phys, direct_va) {
                        Ok(pte) => pte.set_addr(PhysAddr::new(phys), ro_nx),
                        Err(e) => return (demoted, Some(e)),
                    }
                    if demoted_low_alias[i] {
                        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                        match pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                            Ok(low_pte) => low_pte.set_addr(PhysAddr::new(phys), ro_nx),
                            Err(e) => {
                                if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                                    pte.set_addr(PhysAddr::new(phys), rw_nx);
                                }
                                return (demoted, Some(e));
                            }
                        }
                    }
                    demoted = i + 1;
                }
                (demoted, None)
            });

        let mut mapped_rx_pages = 0usize;
        if phase_err.is_none() {
            crate::tlb_shootdown::flush_all_address_spaces();

            // Phase 3: map the JIT pages strictly R-X (PRESENT only: no W, no U, no NX).
            let (mapped, err) = interrupts::without_interrupts(|| unsafe {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                let rx_flags = PageTableFlags::PRESENT;
                let mut mapped = 0usize;
                for i in 0..pages {
                    let phys = phys_frames[i];
                    let jit_va = VirtAddr::new(virt_base + (i as u64) * 4096);
                    match pte_entry_mut_4k_on_root(root_phys, jit_va) {
                        Ok(jit_pte) => {
                            jit_pte.set_addr(PhysAddr::new(phys), rx_flags);
                            mapped = i + 1;
                        }
                        Err(e) => return (mapped, Some(e)),
                    }
                }
                (mapped, None)
            });
            mapped_rx_pages = mapped;
            phase_err = err;
        }

        let map_result: Result<(), MapError> = if let Some(err) = phase_err {
            // Full W^X-safe rollback: unmap any RX pages -> flush -> restore RW+NX -> flush,
            // never holding `KERNEL_PT_LOCK` across shootdowns.
            if mapped_rx_pages > 0 {
                interrupts::without_interrupts(|| unsafe {
                    let _pt_guard = lock_kernel_pt();
                    let root_phys = edit_root(kpti_root_pair());
                    for i in 0..mapped_rx_pages {
                        let jit_va = VirtAddr::new(virt_base + (i as u64) * 4096);
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, jit_va) {
                            pte.set_unused();
                        }
                    }
                });
                crate::tlb_shootdown::flush_all_address_spaces();
            }
            if demoted_pages > 0 {
                interrupts::without_interrupts(|| unsafe {
                    let _pt_guard = lock_kernel_pt();
                    let root_phys = edit_root(kpti_root_pair());
                    for i in 0..demoted_pages {
                        let phys = phys_frames[i];
                        let direct_va = phys_to_virt(PhysAddr::new(phys));
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                            pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                        if demoted_low_alias[i] {
                            let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                            if let Ok(low_pte) = pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                                low_pte.set_addr(PhysAddr::new(phys), rw_nx);
                            }
                        }
                    }
                });
                crate::tlb_shootdown::flush_all_address_spaces();
            }
            demoted_pages = 0;
            let _ = demoted_pages;
            Err(err)
        } else {
            Ok(())
        };

        if let Err(err) = map_result {
            free_bpf_jit_va_slots(start_slot, pages);
            for &p in &phys_frames[..pages] {
                unsafe {
                    let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                    core::ptr::write_bytes(ptr, 0, 4096);
                    crate::buddy_allocator::free_physical_pages(
                        PhysFrame::containing_address(PhysAddr::new(p)),
                        1,
                    );
                }
            }
            return Err(err);
        }

        crate::tlb_shootdown::flush_all_address_spaces();
        Ok(KernelJitExecRegion {
            virt_base,
            phys_frames,
            demoted_low_alias,
            page_count: pages,
            code_len: code.len(),
            start_slot,
        })
    }
}

impl Drop for KernelJitExecRegion {
    fn drop(&mut self) {
        #[cfg(target_os = "none")]
        unsafe {
            // Step 1: unmap all RX pages under `without_interrupts` + `KERNEL_PT_LOCK`,
            // then drop `KERNEL_PT_LOCK` before broadcasting the global TLB shootdown.
            interrupts::without_interrupts(|| {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                for i in 0..self.page_count {
                    let jit_va = VirtAddr::new(self.virt_base + (i as u64) * 4096);
                    if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, jit_va) {
                        pte.set_unused();
                    }
                }
            });
            crate::tlb_shootdown::flush_all_address_spaces();

            // Step 2: restore linear aliases to RW+NX under `without_interrupts` + `KERNEL_PT_LOCK`.
            interrupts::without_interrupts(|| {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                let rw_nx =
                    PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
                for i in 0..self.page_count {
                    let phys = self.phys_frames[i];
                    let direct_va = phys_to_virt(PhysAddr::new(phys));
                    if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                        pte.set_addr(PhysAddr::new(phys), rw_nx);
                    }
                    if self.demoted_low_alias[i] {
                        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                            pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                    }
                }
            });
            crate::tlb_shootdown::flush_all_address_spaces();

            // Step 3: wipe JIT machine code and return frames & virtual slots.
            for i in 0..self.page_count {
                let phys = self.phys_frames[i];
                let ptr = phys_to_virt(PhysAddr::new(phys)).as_mut_ptr::<u8>();
                core::ptr::write_bytes(ptr, 0, 4096);
                crate::buddy_allocator::free_physical_pages(
                    PhysFrame::containing_address(PhysAddr::new(phys)),
                    1,
                );
            }
            free_bpf_jit_va_slots(self.start_slot, self.page_count);
        }
    }
}

// ============================================================================
// W^X-Sealed Executable Mapping Region for Signed Livepatch Handlers
// ============================================================================

#[cfg(target_os = "none")]
const MAX_KPATCH_EXEC_ALLOCS: usize = 64;

#[cfg(target_os = "none")]
#[derive(Clone, Copy)]
struct KpatchExecRecord {
    virt_base: u64,
    requested_len: usize,
    page_count: usize,
    start_slot: usize,
    phys_frames: [u64; MAX_KPATCH_EXEC_PAGES],
    demoted_low_alias: [bool; MAX_KPATCH_EXEC_PAGES],
    aliases_demoted: bool,
    sealed: bool,
}

#[cfg(target_os = "none")]
static KPATCH_EXEC_SLOT_BITMAP: Mutex<[u64; KPATCH_EXEC_REGION_PAGES / 64]> =
    Mutex::new([0u64; KPATCH_EXEC_REGION_PAGES / 64]);

#[cfg(target_os = "none")]
static KPATCH_EXEC_TABLE: Mutex<[Option<KpatchExecRecord>; MAX_KPATCH_EXEC_ALLOCS]> =
    Mutex::new([None; MAX_KPATCH_EXEC_ALLOCS]);

#[cfg(target_os = "none")]
fn alloc_kpatch_va_slots(pages: usize) -> Option<usize> {
    if pages == 0 || pages > MAX_KPATCH_EXEC_PAGES {
        return None;
    }
    let mut bitmap = KPATCH_EXEC_SLOT_BITMAP.lock();
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    for slot in 0..KPATCH_EXEC_REGION_PAGES {
        let word = slot / 64;
        let bit = slot % 64;
        if (bitmap[word] & (1u64 << bit)) == 0 {
            if run_len == 0 {
                run_start = slot;
            }
            run_len += 1;
            if run_len == pages {
                for s in run_start..(run_start + pages) {
                    bitmap[s / 64] |= 1u64 << (s % 64);
                }
                return Some(run_start);
            }
        } else {
            run_len = 0;
        }
    }
    None
}

#[cfg(target_os = "none")]
fn free_kpatch_va_slots(start_slot: usize, pages: usize) {
    let mut bitmap = KPATCH_EXEC_SLOT_BITMAP.lock();
    for s in start_slot..(start_slot + pages).min(KPATCH_EXEC_REGION_PAGES) {
        bitmap[s / 64] &= !(1u64 << (s % 64));
    }
}

/// Allocate writable, non-executable (`RW+NX`) pages inside `KPATCH_EXEC_REGION`
/// padded with `0xCC` (`INT3`) so callers can copy signed handler code before
/// sealing the mapping to strictly `R-X` via [`seal_kpatch_exec_rx`].
pub fn alloc_kpatch_exec_rw(len: usize) -> Result<usize, MapError> {
    if len == 0 {
        return Err(MapError::InvalidRange);
    }
    let pages = len.div_ceil(4096);
    if pages > MAX_KPATCH_EXEC_PAGES {
        return Err(MapError::InvalidRange);
    }

    #[cfg(not(target_os = "none"))]
    {
        let _ = pages;
        Err(MapError::InvalidRange)
    }

    #[cfg(target_os = "none")]
    {
        // Reserve a table slot upfront so we cannot leak or fail after mapping.
        let table_idx = {
            let mut tbl = KPATCH_EXEC_TABLE.lock();
            let Some(idx) = tbl.iter().position(|e| e.is_none()) else {
                return Err(MapError::FrameAllocationFailed);
            };
            // Placeholder sentinel while allocation is in progress (virt_base == 0).
            tbl[idx] = Some(KpatchExecRecord {
                virt_base: 0,
                requested_len: 0,
                page_count: 0,
                start_slot: 0,
                phys_frames: [0u64; MAX_KPATCH_EXEC_PAGES],
                demoted_low_alias: [false; MAX_KPATCH_EXEC_PAGES],
                aliases_demoted: false,
                sealed: false,
            });
            idx
        };

        let mut phys_frames = [0u64; MAX_KPATCH_EXEC_PAGES];
        let dm_limit = direct_map_limit();

        for i in 0..pages {
            let Some(frame) = crate::buddy_allocator::alloc_physical_pages(1) else {
                for &p in &phys_frames[..i] {
                    unsafe {
                        let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                        core::ptr::write_bytes(ptr, 0, 4096);
                        crate::buddy_allocator::free_physical_pages(
                            PhysFrame::containing_address(PhysAddr::new(p)),
                            1,
                        );
                    }
                }
                KPATCH_EXEC_TABLE.lock()[table_idx] = None;
                return Err(MapError::FrameAllocationFailed);
            };
            let phys = frame.start_address().as_u64();
            if phys >= dm_limit {
                crate::buddy_allocator::free_physical_pages(frame, 1);
                for &p in &phys_frames[..i] {
                    unsafe {
                        let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                        core::ptr::write_bytes(ptr, 0, 4096);
                        crate::buddy_allocator::free_physical_pages(
                            PhysFrame::containing_address(PhysAddr::new(p)),
                            1,
                        );
                    }
                }
                KPATCH_EXEC_TABLE.lock()[table_idx] = None;
                return Err(MapError::InvalidRange);
            }
            phys_frames[i] = phys;
            unsafe {
                let dst = phys_to_virt(PhysAddr::new(phys)).as_mut_ptr::<u8>();
                core::ptr::write_bytes(dst, 0xCC, 4096);
            }
        }

        let Some(start_slot) = alloc_kpatch_va_slots(pages) else {
            for &p in &phys_frames[..pages] {
                unsafe {
                    let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                    core::ptr::write_bytes(ptr, 0, 4096);
                    crate::buddy_allocator::free_physical_pages(
                        PhysFrame::containing_address(PhysAddr::new(p)),
                        1,
                    );
                }
            }
            KPATCH_EXEC_TABLE.lock()[table_idx] = None;
            return Err(MapError::FrameAllocationFailed);
        };
        let virt_base = KPATCH_EXEC_REGION_BASE + (start_slot as u64) * 4096;

        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        let (mapped_pages, map_err) = interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            let mut frame_alloc = crate::memory::FrameAllocator::new();
            let mut mapped = 0usize;
            for i in 0..pages {
                let va = VirtAddr::new(virt_base + (i as u64) * 4096);
                if let Err(e) = ensure_pte_level_on_root(
                    root_phys,
                    Page::<Size4KiB>::containing_address(va),
                    &mut frame_alloc,
                ) {
                    return (mapped, Some(e));
                }
                match pte_entry_mut_4k_on_root(root_phys, va) {
                    Ok(pte) => {
                        pte.set_addr(PhysAddr::new(phys_frames[i]), rw_nx);
                        mapped = i + 1;
                    }
                    Err(e) => return (mapped, Some(e)),
                }
            }
            (mapped, None)
        });

        if let Some(err) = map_err {
            if mapped_pages > 0 {
                interrupts::without_interrupts(|| unsafe {
                    let _pt_guard = lock_kernel_pt();
                    let root_phys = edit_root(kpti_root_pair());
                    for i in 0..mapped_pages {
                        let va = VirtAddr::new(virt_base + (i as u64) * 4096);
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, va) {
                            pte.set_unused();
                        }
                    }
                });
                crate::tlb_shootdown::flush_all_address_spaces();
            }
            free_kpatch_va_slots(start_slot, pages);
            for &p in &phys_frames[..pages] {
                unsafe {
                    let ptr = phys_to_virt(PhysAddr::new(p)).as_mut_ptr::<u8>();
                    core::ptr::write_bytes(ptr, 0, 4096);
                    crate::buddy_allocator::free_physical_pages(
                        PhysFrame::containing_address(PhysAddr::new(p)),
                        1,
                    );
                }
            }
            KPATCH_EXEC_TABLE.lock()[table_idx] = None;
            return Err(err);
        }

        crate::tlb_shootdown::flush_all_address_spaces();
        KPATCH_EXEC_TABLE.lock()[table_idx] = Some(KpatchExecRecord {
            virt_base,
            requested_len: len,
            page_count: pages,
            start_slot,
            phys_frames,
            demoted_low_alias: [false; MAX_KPATCH_EXEC_PAGES],
            aliases_demoted: false,
            sealed: false,
        });
        Ok(virt_base as usize)
    }
}

/// Transition a livepatch handler region from `RW+NX` to strictly `R-X` with
/// zero W+X overlap: first demote every linear alias and the region itself to
/// `RO+NX`, shoot down TLBs across all CPUs, then expose `KPATCH_EXEC_REGION`
/// strictly `R-X` and shoot down TLBs again.
pub fn seal_kpatch_exec_rx(addr: usize, len: usize) -> Result<(), MapError> {
    if addr == 0 || len == 0 {
        return Err(MapError::InvalidRange);
    }

    #[cfg(not(target_os = "none"))]
    {
        Err(MapError::InvalidRange)
    }

    #[cfg(target_os = "none")]
    {
        // Detach the matching unsealed record so no concurrent seal/free can race,
        // while keeping the table slot reserved via a sentinel (`virt_base == 0`).
        let (table_idx, mut rec) = {
            let mut tbl = KPATCH_EXEC_TABLE.lock();
            let Some(idx) = tbl.iter().position(|e| {
                e.is_some_and(|r| r.virt_base == addr as u64 && r.requested_len == len && !r.sealed)
            }) else {
                return Err(MapError::InvalidRange);
            };
            let taken = tbl[idx].unwrap();
            tbl[idx] = Some(KpatchExecRecord {
                virt_base: 0,
                requested_len: 0,
                page_count: 0,
                start_slot: 0,
                phys_frames: [0u64; MAX_KPATCH_EXEC_PAGES],
                demoted_low_alias: [false; MAX_KPATCH_EXEC_PAGES],
                aliases_demoted: false,
                sealed: false,
            });
            (idx, taken)
        };

        let pages = rec.page_count;
        let ro_nx = PageTableFlags::PRESENT | PageTableFlags::NO_EXECUTE;
        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        // Phase 1: ensure 4 KiB PTEs for linear aliases and demote all aliases + exec VA to RO+NX.
        let (demoted_pages, mut phase_err) = interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            let mut frame_alloc = crate::memory::FrameAllocator::new();
            for i in 0..pages {
                let phys = rec.phys_frames[i];
                let direct_va = phys_to_virt(PhysAddr::new(phys));
                if let Err(e) = ensure_pte_level_on_root(
                    root_phys,
                    Page::<Size4KiB>::containing_address(direct_va),
                    &mut frame_alloc,
                ) {
                    return (0usize, Some(e));
                }
                if phys < DEFAULT_DIRECT_MAP_LIMIT {
                    let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                    if is_va_mapped_writable_on_root(root_phys, low_alias_va) {
                        if let Err(e) = ensure_pte_level_on_root(
                            root_phys,
                            Page::<Size4KiB>::containing_address(low_alias_va),
                            &mut frame_alloc,
                        ) {
                            return (0usize, Some(e));
                        }
                        rec.demoted_low_alias[i] = true;
                    }
                }
            }
            let mut demoted = 0usize;
            for i in 0..pages {
                let phys = rec.phys_frames[i];
                let direct_va = phys_to_virt(PhysAddr::new(phys));
                match pte_entry_mut_4k_on_root(root_phys, direct_va) {
                    Ok(pte) => pte.set_addr(PhysAddr::new(phys), ro_nx),
                    Err(e) => return (demoted, Some(e)),
                }
                if rec.demoted_low_alias[i] {
                    let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                    match pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                        Ok(low_pte) => low_pte.set_addr(PhysAddr::new(phys), ro_nx),
                        Err(e) => {
                            if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                                pte.set_addr(PhysAddr::new(phys), rw_nx);
                            }
                            return (demoted, Some(e));
                        }
                    }
                }
                let exec_va = VirtAddr::new(rec.virt_base + (i as u64) * 4096);
                match pte_entry_mut_4k_on_root(root_phys, exec_va) {
                    Ok(exec_pte) => exec_pte.set_addr(PhysAddr::new(phys), ro_nx),
                    Err(e) => {
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                            pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                        if rec.demoted_low_alias[i] {
                            let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                            if let Ok(low_pte) = pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                                low_pte.set_addr(PhysAddr::new(phys), rw_nx);
                            }
                        }
                        return (demoted, Some(e));
                    }
                }
                demoted = i + 1;
            }
            (demoted, None)
        });

        let mut sealed_rx_pages = 0usize;
        if phase_err.is_none() {
            // Shoot down all CPUs while every alias and exec VA is RO+NX (zero W+X overlap).
            crate::tlb_shootdown::flush_all_address_spaces();

            // Phase 2: transition KPATCH_EXEC_REGION PTEs strictly to R-X.
            let (mapped, err) = interrupts::without_interrupts(|| unsafe {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                let rx_flags = PageTableFlags::PRESENT;
                let mut mapped = 0usize;
                for i in 0..pages {
                    let phys = rec.phys_frames[i];
                    let exec_va = VirtAddr::new(rec.virt_base + (i as u64) * 4096);
                    match pte_entry_mut_4k_on_root(root_phys, exec_va) {
                        Ok(pte) => {
                            pte.set_addr(PhysAddr::new(phys), rx_flags);
                            mapped = i + 1;
                        }
                        Err(e) => return (mapped, Some(e)),
                    }
                }
                (mapped, None)
            });
            sealed_rx_pages = mapped;
            phase_err = err;
        }

        if let Some(err) = phase_err {
            if sealed_rx_pages > 0 {
                interrupts::without_interrupts(|| unsafe {
                    let _pt_guard = lock_kernel_pt();
                    let root_phys = edit_root(kpti_root_pair());
                    for i in 0..sealed_rx_pages {
                        let phys = rec.phys_frames[i];
                        let exec_va = VirtAddr::new(rec.virt_base + (i as u64) * 4096);
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, exec_va) {
                            pte.set_addr(PhysAddr::new(phys), ro_nx);
                        }
                    }
                });
                crate::tlb_shootdown::flush_all_address_spaces();
            }
            if demoted_pages > 0 {
                interrupts::without_interrupts(|| unsafe {
                    let _pt_guard = lock_kernel_pt();
                    let root_phys = edit_root(kpti_root_pair());
                    for i in 0..demoted_pages {
                        let phys = rec.phys_frames[i];
                        let direct_va = phys_to_virt(PhysAddr::new(phys));
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                            pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                        if rec.demoted_low_alias[i] {
                            let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                            if let Ok(low_pte) = pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                                low_pte.set_addr(PhysAddr::new(phys), rw_nx);
                            }
                        }
                        let exec_va = VirtAddr::new(rec.virt_base + (i as u64) * 4096);
                        if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, exec_va) {
                            pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                    }
                });
                crate::tlb_shootdown::flush_all_address_spaces();
            }
            rec.demoted_low_alias = [false; MAX_KPATCH_EXEC_PAGES];
            rec.aliases_demoted = false;
            rec.sealed = false;
            KPATCH_EXEC_TABLE.lock()[table_idx] = Some(rec);
            return Err(err);
        }

        crate::tlb_shootdown::flush_all_address_spaces();
        rec.aliases_demoted = true;
        rec.sealed = true;
        KPATCH_EXEC_TABLE.lock()[table_idx] = Some(rec);
        Ok(())
    }
}

/// Unmap, wipe, and return a previously allocated livepatch handler region.
pub fn free_kpatch_exec(addr: usize, len: usize) {
    if addr == 0 || len == 0 {
        return;
    }

    #[cfg(target_os = "none")]
    unsafe {
        let Some(rec) = ({
            let mut tbl = KPATCH_EXEC_TABLE.lock();
            tbl.iter()
                .position(|e| {
                    e.is_some_and(|r| r.virt_base == addr as u64 && r.requested_len == len)
                })
                .and_then(|idx| tbl[idx].take())
        }) else {
            return;
        };

        // Step 1: unmap KPATCH_EXEC_REGION PTEs and broadcast TLB shootdown.
        interrupts::without_interrupts(|| {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            for i in 0..rec.page_count {
                let exec_va = VirtAddr::new(rec.virt_base + (i as u64) * 4096);
                if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, exec_va) {
                    pte.set_unused();
                }
            }
        });
        crate::tlb_shootdown::flush_all_address_spaces();

        // Step 2: restore demoted linear aliases to RW+NX before wiping/freeing frames.
        if rec.aliases_demoted {
            interrupts::without_interrupts(|| {
                let _pt_guard = lock_kernel_pt();
                let root_phys = edit_root(kpti_root_pair());
                let rw_nx =
                    PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
                for i in 0..rec.page_count {
                    let phys = rec.phys_frames[i];
                    let direct_va = phys_to_virt(PhysAddr::new(phys));
                    if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, direct_va) {
                        pte.set_addr(PhysAddr::new(phys), rw_nx);
                    }
                    if rec.demoted_low_alias[i] {
                        let low_alias_va = VirtAddr::new(KERNEL_VIRT_BASE + phys);
                        if let Ok(low_pte) = pte_entry_mut_4k_on_root(root_phys, low_alias_va) {
                            low_pte.set_addr(PhysAddr::new(phys), rw_nx);
                        }
                    }
                }
            });
            crate::tlb_shootdown::flush_all_address_spaces();
        }

        // Step 3: wipe code bytes and return physical frames + VA slots.
        for i in 0..rec.page_count {
            let phys = rec.phys_frames[i];
            let ptr = phys_to_virt(PhysAddr::new(phys)).as_mut_ptr::<u8>();
            core::ptr::write_bytes(ptr, 0, 4096);
            crate::buddy_allocator::free_physical_pages(
                PhysFrame::containing_address(PhysAddr::new(phys)),
                1,
            );
        }
        free_kpatch_va_slots(rec.start_slot, rec.page_count);
    }
}

// ============================================================================
// Temporary W^X-Safe Text-Poke Window for Kernel `.text` Patching
// ============================================================================

#[cfg(target_os = "none")]
static TEXT_POKE_LOCK: Mutex<()> = Mutex::new(());

/// Pre-allocate the page-table hierarchy backing [`TEXT_POKE_WINDOW_VA`] while
/// leaving the leaf PTE unmapped (`!PRESENT`).
///
/// Called during livepatch subsystem initialization so subsequent text-pokes
/// (including emergency rollback) do not need to allocate intermediate tables.
pub fn prepare_text_poke_window() -> Result<(), MapError> {
    #[cfg(not(target_os = "none"))]
    {
        Ok(())
    }

    #[cfg(target_os = "none")]
    {
        let _poke_guard = TEXT_POKE_LOCK.lock();
        interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            let mut frame_alloc = crate::memory::FrameAllocator::new();
            let poke_va = VirtAddr::new(TEXT_POKE_WINDOW_VA);
            ensure_pte_level_on_root(
                root_phys,
                Page::<Size4KiB>::containing_address(poke_va),
                &mut frame_alloc,
            )
        })
    }
}

/// Temporarily map a 4 KiB physical page `phys_page` as `RW+NX` at
/// [`TEXT_POKE_WINDOW_VA`], execute `f` against that writable window, and
/// unconditionally unmap the window + flush TLBs before returning.
///
/// Kernel `.text` remains strictly `R-X` and its `PML4[273]` direct-map alias
/// remains strictly `RO+NX` under `CR0.WP`. If page-table setup fails, `f` is
/// never invoked.
pub fn with_text_poke_page<T, E>(
    phys_page: PhysAddr,
    f: impl FnOnce(VirtAddr) -> Result<T, E>,
) -> Result<Result<T, E>, MapError> {
    let phys_u64 = phys_page.as_u64();
    if (phys_u64 & 0xfff) != 0 || phys_u64 >= direct_map_limit() {
        return Err(MapError::InvalidRange);
    }

    #[cfg(not(target_os = "none"))]
    {
        let _ = f;
        Err(MapError::InvalidRange)
    }

    #[cfg(target_os = "none")]
    {
        let _poke_guard = TEXT_POKE_LOCK.lock();
        let can_broadcast_tlb = interrupts::are_enabled();
        let poke_va = VirtAddr::new(TEXT_POKE_WINDOW_VA);
        let rw_nx = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        // Establish write access BEFORE running `f` so callers never arm `#BP`
        // state if preparation fails.
        interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            let mut frame_alloc = crate::memory::FrameAllocator::new();
            ensure_pte_level_on_root(
                root_phys,
                Page::<Size4KiB>::containing_address(poke_va),
                &mut frame_alloc,
            )?;
            let pte = pte_entry_mut_4k_on_root(root_phys, poke_va)?;
            pte.set_addr(phys_page, rw_nx);
            x86_64::instructions::tlb::flush(poke_va);
            Ok::<(), MapError>(())
        })?;

        let res = f(poke_va);

        // Always revoke the temporary writable mapping and flush TLBs before
        // releasing `TEXT_POKE_LOCK` (even if `f` returned `Err`).
        interrupts::without_interrupts(|| unsafe {
            let _pt_guard = lock_kernel_pt();
            let root_phys = edit_root(kpti_root_pair());
            if let Ok(pte) = pte_entry_mut_4k_on_root(root_phys, poke_va) {
                pte.set_unused();
            }
            x86_64::instructions::tlb::flush(poke_va);
        });
        if can_broadcast_tlb {
            crate::tlb_shootdown::flush_all_address_spaces();
        }

        Ok(res)
    }
}

unsafe fn detach_empty_mmio_tables(
    manager: &mut PageTableManager,
    start: VirtAddr,
    len: usize,
    reclaimed: &mut [Option<PhysFrame<Size4KiB>>; MAX_MMIO_TRACKED_TABLES],
    reclaimed_len: &mut usize,
) {
    const PT_SPAN: u64 = 0x20_0000;
    fn empty(table: &PageTable) -> bool {
        table.iter().all(|entry| entry.is_unused())
    }
    fn record(
        output: &mut [Option<PhysFrame<Size4KiB>>; MAX_MMIO_TRACKED_TABLES],
        len: &mut usize,
        frame: PhysFrame<Size4KiB>,
    ) {
        if *len >= output.len() {
            panic!("RF186-4: MMIO table reclaim capacity exceeded");
        }
        output[*len] = Some(frame);
        *len += 1;
    }

    let start_u = start.as_u64();
    let end_u = start_u + (len as u64 - 1);
    let pml4 = manager.mapper.level_4_table_mut();

    let mut cursor = start_u & !(PT_SPAN - 1);
    loop {
        let addr = VirtAddr::new(cursor);
        let pml4e = &pml4[usize::from(addr.p4_index())];
        if pml4e.flags().contains(PageTableFlags::PRESENT) {
            let pdpt = &mut *phys_to_virt(pml4e.addr()).as_mut_ptr::<PageTable>();
            let pdpte = &pdpt[usize::from(addr.p3_index())];
            if pdpte.flags().contains(PageTableFlags::PRESENT)
                && !pdpte.flags().contains(PageTableFlags::HUGE_PAGE)
            {
                let pd = &mut *phys_to_virt(pdpte.addr()).as_mut_ptr::<PageTable>();
                let pde = &mut pd[usize::from(addr.p2_index())];
                if pde.flags().contains(PageTableFlags::PRESENT)
                    && !pde.flags().contains(PageTableFlags::HUGE_PAGE)
                {
                    let table = &*phys_to_virt(pde.addr()).as_ptr::<PageTable>();
                    if empty(table) {
                        let frame = PhysFrame::containing_address(pde.addr());
                        pde.set_unused();
                        record(reclaimed, reclaimed_len, frame);
                    }
                }
            }
        }
        match cursor.checked_add(PT_SPAN) {
            Some(next) if next <= end_u => cursor = next,
            _ => break,
        }
    }

    // Empty PD/PDPT frames remain reachable for reuse. Runtime KPTI roots may
    // carry upper paging-structure entries by value; detaching those tables
    // without a global root registry could leave a stale peer-root alias.
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    /// Local heap-backed page-table arena (`tables[0]` unused so valid frames
    /// start at physical `0x1000`, `tables[1]` is the PML4 root).
    struct HostedPtArena {
        _lru_serial: spin::MutexGuard<'static, ()>,
        tables: Box<[PageTable; 10]>,
    }

    struct HostedFrameAlloc {
        next_idx: usize,
        limit_idx: usize,
    }

    unsafe impl FrameAllocator<Size4KiB> for HostedFrameAlloc {
        fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
            if self.next_idx >= self.limit_idx {
                return None;
            }
            let idx = self.next_idx;
            self.next_idx += 1;
            Some(PhysFrame::containing_address(PhysAddr::new(
                (idx as u64) * 4096,
            )))
        }
    }

    impl HostedPtArena {
        fn new() -> Self {
            Self {
                _lru_serial: crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock(),
                tables: Box::new([const { PageTable::new() }; 10]),
            }
        }

        /// Build a `PageTableManager` pointing into `self.tables` (root = frame 1).
        /// SAFETY: caller must drop the returned `PageTableManager` before `self`.
        unsafe fn manager(&mut self, domain: PtDomain) -> PageTableManager {
            let base = self.tables.as_mut_ptr() as u64;
            let pml4: &'static mut PageTable = &mut *self.tables.as_mut_ptr().add(1);
            let mapper = OffsetPageTable::new(pml4, VirtAddr::new(base));
            PageTableManager {
                mapper,
                domain,
                root_phys: 0x1000,
            }
        }
    }

    #[test]
    fn page_range_slots_unused_handles_empty_straddle_and_occupied_entries() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let straddle_base = KSTACK_REGION_BASE + 0x1fc000; // 4 pages before 2 MiB boundary
        let start_page = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base));
        let kflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        let mut mgr = unsafe { arena.manager(PtDomain::KernelShared) };
        assert!(mgr.page_range_slots_unused(start_page, 8));
        assert!(mgr.page_range_slots_unused(start_page, 0));

        // Map one page in the second PT of the 2 MiB straddle; range must become occupied.
        let fifth_page =
            Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base + 4 * 4096));
        let phys = PhysFrame::containing_address(PhysAddr::new(0x20_0000));
        assert!(mgr
            .map_contiguous_kernel_pages_no_flush(fifth_page, phys, 1, kflags, &mut alloc)
            .is_ok());
        assert!(!mgr.page_range_slots_unused(start_page, 8));
        assert!(mgr.page_range_slots_unused(start_page, 4));

        // Non-present PTE retaining hidden metadata must still be treated as occupied.
        let p4 = usize::from(fifth_page.start_address().p4_index());
        let p3 = usize::from(fifth_page.start_address().p3_index());
        let p2 = usize::from(fifth_page.start_address().p2_index());
        let p1 = usize::from(fifth_page.start_address().p1_index());
        let off = mgr.mapper.phys_offset().as_u64();
        let pt = unsafe {
            let pml4 = mgr.mapper.level_4_table_mut();
            let pdpt = &*(off.wrapping_add(pml4[p4].addr().as_u64()) as *const PageTable);
            let pd = &*(off.wrapping_add(pdpt[p3].addr().as_u64()) as *const PageTable);
            &mut *(off.wrapping_add(pd[p2].addr().as_u64()) as *mut PageTable)
        };
        pt[p1].set_addr(PhysAddr::new(0x20_0000), PageTableFlags::BIT_9);
        assert!(!mgr.page_range_slots_unused(start_page, 8));
        pt[p1].set_unused();
        assert!(mgr.page_range_slots_unused(start_page, 8));

        // Overflowing range fails closed.
        let top_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0xffff_ffff_ffff_f000));
        assert!(!mgr.page_range_slots_unused(top_page, 2));
    }

    #[test]
    fn map_contiguous_kernel_pages_no_flush_maps_and_straddles_2m() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let straddle_base = KSTACK_REGION_BASE + 0x1fc000;
        let start_page = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base));
        let start_frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0x30_0000));
        let kflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        let mut mgr = unsafe { arena.manager(PtDomain::KernelShared) };

        // Reject user-accessible flags and lower-half virtual addresses.
        assert_eq!(
            mgr.map_contiguous_kernel_pages_no_flush(
                start_page,
                start_frame,
                1,
                kflags | PageTableFlags::USER_ACCESSIBLE,
                &mut alloc,
            ),
            Err((0, MapError::InvalidRange))
        );
        let user_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0x40_0000));
        assert_eq!(
            mgr.map_contiguous_kernel_pages_no_flush(user_page, start_frame, 1, kflags, &mut alloc),
            Err((0, MapError::KernelOwned))
        );

        // Map 8 contiguous pages across a 2 MiB boundary (4 in PT0 + 4 in PT1).
        assert!(mgr
            .map_contiguous_kernel_pages_no_flush(start_page, start_frame, 8, kflags, &mut alloc)
            .is_ok());
        assert!(!mgr.page_range_slots_unused(start_page, 8));
        for i in 0..8u64 {
            let va = VirtAddr::new(straddle_base + i * 4096);
            let (pa, flags) = mgr.translate_with_flags(va).expect("mapped kstack leaf");
            assert_eq!(pa.as_u64(), 0x30_0000 + i * 4096);
            assert_eq!(flags, kflags);
        }
    }

    #[test]
    fn map_contiguous_kernel_pages_no_flush_reports_exact_partial_prefix_on_oom_and_collision() {
        let mut arena = HostedPtArena::new();
        // Exactly 3 frames available: PDPT + PD + PT0; PT1 allocation for page 4 must fail OOM.
        let mut tight_alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 5,
        };
        let straddle_base = KSTACK_REGION_BASE + 0x1fc000;
        let start_page = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base));
        let start_frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0x40_0000));
        let kflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        let mut mgr = unsafe { arena.manager(PtDomain::KernelShared) };
        assert_eq!(
            mgr.map_contiguous_kernel_pages_no_flush(
                start_page,
                start_frame,
                8,
                kflags,
                &mut tight_alloc,
            ),
            Err((4, MapError::FrameAllocationFailed))
        );
        // Pages 0..4 were mapped; re-mapping from page 0 collides immediately at prefix 0.
        assert_eq!(
            mgr.map_contiguous_kernel_pages_no_flush(
                start_page,
                start_frame,
                4,
                kflags,
                &mut tight_alloc,
            ),
            Err((0, MapError::PageAlreadyMapped))
        );
        // Re-mapping starting 2 pages earlier collides at exact prefix 2.
        let earlier = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base - 2 * 4096));
        assert_eq!(
            mgr.map_contiguous_kernel_pages_no_flush(
                earlier,
                start_frame,
                4,
                kflags,
                &mut tight_alloc,
            ),
            Err((2, MapError::PageAlreadyMapped))
        );
    }

    #[test]
    fn verify_and_unmap_contiguous_4k_no_flush_prevalidates_and_clears_straddle() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let straddle_base = KSTACK_REGION_BASE + 0x1fc000;
        let start_page = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base));
        let start_frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0x50_0000));
        let wrong_frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0x60_0000));
        let kflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

        let mut mgr = unsafe { arena.manager(PtDomain::KernelShared) };
        mgr.map_contiguous_kernel_pages_no_flush(start_page, start_frame, 8, kflags, &mut alloc)
            .expect("map straddle");

        // Wrong expected physical frame fails Phase 1 without modifying ANY leaf.
        assert_eq!(
            mgr.verify_and_unmap_contiguous_4k_no_flush(start_page, wrong_frame, 8),
            ContiguousUnmapOutcome::PrecheckFailed
        );
        for i in 0..8u64 {
            assert_eq!(
                mgr.translate_addr(VirtAddr::new(straddle_base + i * 4096)),
                Some(PhysAddr::new(0x50_0000 + i * 4096))
            );
        }

        // Exact frame match verifies and clears all 8 straddling leaves.
        assert_eq!(
            mgr.verify_and_unmap_contiguous_4k_no_flush(start_page, start_frame, 8),
            ContiguousUnmapOutcome::Verified
        );
        assert!(mgr.page_range_slots_unused(start_page, 8));
        // Second call sees absent leaves and fails Phase 1 cleanly.
        assert_eq!(
            mgr.verify_and_unmap_contiguous_4k_no_flush(start_page, start_frame, 8),
            ContiguousUnmapOutcome::PrecheckFailed
        );
    }

    #[test]
    fn lookup_present_leaf_mut_replaces_user_leaf_and_rejects_kernel_huge_absent() {
        let mut arena = HostedPtArena::new();
        let off = arena.tables.as_mut_ptr() as u64;
        // Build user hierarchy: PML4[0] -> PDPT(frame 2)[0] -> PD(frame 3)[2] -> PT(frame 4)[3]
        // and a 2 MiB huge entry at PD[4], plus a supervisor-only lower-half entry at PD[5].
        let user_parent =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let user_ro =
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::BIT_9;
        let user_rw =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        arena.tables[1][0].set_addr(PhysAddr::new(0x2000), user_parent);
        arena.tables[2][0].set_addr(PhysAddr::new(0x3000), user_parent);
        arena.tables[3][2].set_addr(PhysAddr::new(0x4000), user_parent);
        arena.tables[4][3].set_addr(PhysAddr::new(0x11_0000), user_ro);
        arena.tables[3][4].set_addr(
            PhysAddr::new(0x80_0000),
            user_parent | PageTableFlags::HUGE_PAGE,
        );
        arena.tables[3][5].set_addr(
            PhysAddr::new(0x5000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        arena.tables[5][0].set_addr(
            PhysAddr::new(0x22_0000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );

        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        assert_eq!(mgr.mapper.phys_offset().as_u64(), off);

        let mapped_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0x40_3000));
        {
            let leaf = mgr
                .lookup_present_leaf_mut(mapped_page)
                .expect("present user leaf");
            assert_eq!(leaf.frame().start_address().as_u64(), 0x11_0000);
            assert_eq!(leaf.flags(), user_ro);
            let old_frame = leaf.frame();
            leaf.replace(
                old_frame,
                PhysFrame::containing_address(PhysAddr::new(0x12_0000)),
                user_rw,
            )
            .expect("atomic leaf replacement");
        }
        assert_eq!(
            mgr.translate_with_flags(VirtAddr::new(0x40_3000)),
            Some((PhysAddr::new(0x12_0000), user_rw))
        );

        let absent_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0x40_4000));
        assert_eq!(
            mgr.lookup_present_leaf_mut(absent_page).err(),
            Some(ReplacePageError::PageNotMapped)
        );
        let huge_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0x80_0000));
        assert_eq!(
            mgr.lookup_present_leaf_mut(huge_page).err(),
            Some(ReplacePageError::ParentEntryHugePage)
        );
        let kernel_low_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0xa0_0000));
        assert_eq!(
            mgr.lookup_present_leaf_mut(kernel_low_page).err(),
            Some(ReplacePageError::KernelOwned)
        );

        // `mark_present_leaf_dirty` marks BOTH 4 KiB and 2 MiB present user leaves
        // dirty while rejecting absent and supervisor-only leaves.
        assert!(mgr.mark_present_leaf_dirty(VirtAddr::new(0x40_3000)));
        assert_eq!(
            mgr.translate_with_flags(VirtAddr::new(0x40_3000)),
            Some((PhysAddr::new(0x12_0000), user_rw | PageTableFlags::DIRTY))
        );
        assert!(mgr.mark_present_leaf_dirty(VirtAddr::new(0x80_0000)));
        assert!(arena.tables[3][4]
            .flags()
            .contains(PageTableFlags::DIRTY | PageTableFlags::HUGE_PAGE));
        assert!(!mgr.mark_present_leaf_dirty(VirtAddr::new(0x40_4000)));
        assert!(!mgr.mark_present_leaf_dirty(VirtAddr::new(0xa0_0000)));
    }

    #[test]
    fn map_user_pages_no_flush_maps_straddling_2m_and_reports_starvation_without_linking() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 6,
        }; // 4 table frames (frames 2,3,4,5)
        let straddle_base: u64 = 0x20_0000 - 3 * 4096;
        let start_page = Page::<Size4KiB>::containing_address(VirtAddr::new(straddle_base));
        let mut frames = [PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(0)); 7];
        for (i, slot) in frames.iter_mut().enumerate() {
            *slot = PhysFrame::containing_address(PhysAddr::new(0x10_0000 + (i as u64) * 4096));
        }
        let uflags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;

        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        // Available = 3 covers PML4->PDPT->PD->PT0 (3 tables), then starves on PT1
        // after mapping the first 3 pages without linking any table for PT1.
        assert_eq!(
            mgr.map_user_pages_no_flush(start_page, &frames, uflags, 3, &mut alloc),
            Err(BatchMapUserError::Starved {
                mapped: 3,
                shortfall: 1,
            })
        );
        for i in 0..3u64 {
            assert_eq!(
                mgr.translate_with_flags(VirtAddr::new(straddle_base + i * 4096)),
                Some((PhysAddr::new(0x10_0000 + i * 4096), uflags))
            );
        }
        assert_eq!(mgr.translate_addr(VirtAddr::new(0x20_0000)), None);

        // Provide the remaining 1 table and finish the tail [3..7].
        let tail_page = Page::<Size4KiB>::containing_address(VirtAddr::new(0x20_0000));
        mgr.map_user_pages_no_flush(tail_page, &frames[3..], uflags, 1, &mut alloc)
            .expect("finish straddling user map");
        for i in 0..7u64 {
            assert_eq!(
                mgr.translate_with_flags(VirtAddr::new(straddle_base + i * 4096)),
                Some((PhysAddr::new(0x10_0000 + i * 4096), uflags))
            );
        }
        // LEAD-KPTI-PML4-1: lower-half PML4E must have final P|W|U flags.
        let pml4_flags = arena.tables[1][0].flags();
        assert!(pml4_flags.contains(
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE
        ));
    }

    #[test]
    fn map_user_pages_no_flush_rejects_kernel_owned_huge_and_occupied() {
        let mut arena = HostedPtArena::new();
        let user_parent =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let uflags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        // PML4[0] -> PDPT(2)[0] -> PD(3):
        //   PD[1] = supervisor-only PT(4)
        //   PD[2] = 2 MiB user huge leaf
        //   PD[3] = user PT(5) with slot 1 occupied
        arena.tables[1][0].set_addr(PhysAddr::new(0x2000), user_parent);
        arena.tables[2][0].set_addr(PhysAddr::new(0x3000), user_parent);
        arena.tables[3][1].set_addr(
            PhysAddr::new(0x4000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        arena.tables[3][2].set_addr(
            PhysAddr::new(0x40_0000),
            user_parent | PageTableFlags::HUGE_PAGE,
        );
        arena.tables[3][3].set_addr(PhysAddr::new(0x5000), user_parent);
        arena.tables[5][1].set_addr(PhysAddr::new(0x99_0000), uflags);

        let frames = [
            PhysFrame::containing_address(PhysAddr::new(0x10_0000)),
            PhysFrame::containing_address(PhysAddr::new(0x10_1000)),
        ];
        let mut alloc = HostedFrameAlloc {
            next_idx: 6,
            limit_idx: 10,
        };
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };

        assert_eq!(
            mgr.map_user_pages_no_flush(
                Page::containing_address(VirtAddr::new(0x20_0000)),
                &frames,
                uflags,
                3,
                &mut alloc,
            ),
            Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::KernelOwned,
            })
        );
        assert_eq!(
            mgr.map_user_pages_no_flush(
                Page::containing_address(VirtAddr::new(0x40_0000)),
                &frames,
                uflags,
                3,
                &mut alloc,
            ),
            Err(BatchMapUserError::Failed {
                mapped: 0,
                error: MapError::ParentEntryHugePage,
            })
        );
        assert_eq!(
            mgr.map_user_pages_no_flush(
                Page::containing_address(VirtAddr::new(0x60_0000)),
                &frames,
                uflags,
                3,
                &mut alloc,
            ),
            Err(BatchMapUserError::Failed {
                mapped: 1,
                error: MapError::PageAlreadyMapped,
            })
        );
    }

    #[test]
    fn map_user_pages_with_fn_no_flush_straddles_2m_and_handles_errors_cleanly() {
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let rx_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        let rw_flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;

        // Map 3 pages straddling the 2 MiB boundary (0x1f_f000, 0x20_0000, 0x20_1000)
        // with per-page flags from the callback.
        let start = Page::containing_address(VirtAddr::new(0x1f_f000));
        mgr.map_user_pages_with_fn_no_flush::<&'static str>(start, 3, &mut alloc, |idx| {
            let phys =
                PhysFrame::containing_address(PhysAddr::new(0x10_0000 + (idx as u64) * 4096));
            let flags = if idx == 0 { rx_flags } else { rw_flags };
            Ok((phys, flags))
        })
        .expect("3-page 2 MiB-straddling map should succeed");

        assert_eq!(
            mgr.translate_addr(VirtAddr::new(0x1f_f000)),
            Some(PhysAddr::new(0x10_0000))
        );
        assert_eq!(
            mgr.translate_addr(VirtAddr::new(0x20_0000)),
            Some(PhysAddr::new(0x10_1000))
        );
        assert_eq!(
            mgr.translate_addr(VirtAddr::new(0x20_1000)),
            Some(PhysAddr::new(0x10_2000))
        );

        // Collision at index 1 must NOT invoke callback for index 1 and must report mapped = 1.
        let mut called = 0usize;
        let err = mgr.map_user_pages_with_fn_no_flush::<&'static str>(
            Page::containing_address(VirtAddr::new(0x1f_e000)),
            2,
            &mut alloc,
            |idx| {
                called += 1;
                Ok((
                    PhysFrame::containing_address(PhysAddr::new(0x20_0000 + (idx as u64) * 4096)),
                    rw_flags,
                ))
            },
        );
        assert_eq!(err, Err((1, Ok(MapError::PageAlreadyMapped))));
        assert_eq!(called, 1);

        // Callback error on index 1 reports mapped = 1 and leaves slot 1 unmapped.
        let err = mgr.map_user_pages_with_fn_no_flush::<&'static str>(
            Page::containing_address(VirtAddr::new(0x20_2000)),
            2,
            &mut alloc,
            |idx| {
                if idx == 1 {
                    return Err("boom");
                }
                Ok((
                    PhysFrame::containing_address(PhysAddr::new(0x30_0000)),
                    rw_flags,
                ))
            },
        );
        assert_eq!(err, Err((1, Err("boom"))));
        assert_eq!(
            mgr.translate_addr(VirtAddr::new(0x20_2000)),
            Some(PhysAddr::new(0x30_0000))
        );
        assert_eq!(mgr.translate_addr(VirtAddr::new(0x20_3000)), None);

        // Supervisor-only parent must be rejected with KernelOwned before callback runs.
        arena.tables[1][1].set_addr(
            PhysAddr::new(0x9000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        let mut sup_called = 0usize;
        let sup_err = mgr.map_user_pages_with_fn_no_flush::<&'static str>(
            Page::containing_address(VirtAddr::new(1u64 << 39)),
            1,
            &mut alloc,
            |_| {
                sup_called += 1;
                Ok((
                    PhysFrame::containing_address(PhysAddr::new(0x40_0000)),
                    rw_flags,
                ))
            },
        );
        assert_eq!(sup_err, Err((0, Ok(MapError::KernelOwned))));
        assert_eq!(sup_called, 0);
    }

    #[test]
    fn mremap_reservations_never_alias_and_cancel_on_partial_failure() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 6,
        };
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        // Destination straddles a PT boundary. Exhaust the staged frames
        // immediately after the first reservation, as a late failure would.
        let src = VirtAddr::new(0x10_000);
        let dst = VirtAddr::new(0x3f_f000);
        let swap = encode_swap_pte(18, 357, true, true, false);
        unsafe {
            for i in 0u64..2 {
                mgr.write_raw_user_pte_alloc_no_flush(src + i * 4096u64, swap, &mut alloc)
                    .unwrap();
            }
            mgr.reserve_user_move_no_flush(src, dst, false, &mut alloc)
                .unwrap();
            assert_eq!(mgr.read_raw_user_pte(dst), Some(MOVE_RESERVATION));
            assert_eq!(mgr.translate_page_4k(Page::containing_address(dst)), None);
            assert_eq!(mgr.translate_with_flags(dst), None);
            assert!(mgr.inspect_user_leaf(dst).is_none());
            assert_eq!(mgr.translate_addr(dst), None);
            assert_eq!(
                mgr.reserve_user_move_no_flush(src + 4096u64, dst + 4096u64, false, &mut alloc),
                Err(MapError::FrameAllocationFailed)
            );
            assert!(mgr.cancel_user_move_no_flush(dst));
            assert!(!mgr.cancel_user_move_no_flush(dst));
            assert_eq!(mgr.read_raw_user_pte(dst), Some(0));
            assert_eq!(mgr.read_raw_user_pte(src), Some(swap));
            assert_eq!(mgr.read_raw_user_pte(src + 4096u64), Some(swap));

            // The failing slot is neither overwritten nor cleared by rollback.
            assert_eq!(
                mgr.reserve_user_move_no_flush(src, src + 4096u64, false, &mut alloc),
                Err(MapError::PageAlreadyMapped)
            );
            assert!(!mgr.cancel_user_move_no_flush(src + 4096u64));
            assert_eq!(mgr.read_raw_user_pte(src + 4096u64), Some(swap));
            mgr.reserve_user_move_no_flush(src, dst, false, &mut alloc)
                .unwrap();
            assert!(mgr.commit_user_move_no_flush(src, dst, false));
            assert_eq!(mgr.read_raw_user_pte(src), Some(0));
            assert_eq!(mgr.read_raw_user_pte(dst), Some(swap));
            assert!(!mgr.commit_user_move_no_flush(src, dst, false));
            assert_eq!(mgr.read_raw_user_pte(dst), Some(swap));
        }
    }

    #[test]
    fn swap_spill_probe_finds_only_eligible_untracked_leaves_with_bounded_work() {
        use PageTableFlags as F;
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let start = 0x40_0000;
        let end = start + 5 * 4096;
        let tracked = 0x2150_0000;
        let spilled = tracked + 4096;
        let user = F::PRESENT | F::USER_ACCESSIBLE;
        let ptes = [
            tracked | user.bits(),
            encode_swap_pte(1, 9, true, true, false),
            (tracked + 8192) | (user | PTE_UFFD_WP).bits(),
            (tracked + 12288) | (user | PTE_SWAP_WP).bits(),
            spilled | (user | F::ACCESSED).bits(),
        ];
        for (idx, raw) in ptes.into_iter().enumerate() {
            let va = VirtAddr::new((start + idx * 4096) as u64);
            unsafe {
                mgr.write_raw_user_pte_alloc_no_flush(va, raw, &mut alloc)
                    .unwrap()
            };
        }
        // Simulate failed LRU insertion with resident accounting intact.
        crate::reclaim::lru_untrack_page(spilled);
        assert!(crate::reclaim::has_spilled_anon());
        let mut out = [0; 4];
        assert_eq!(
            mgr.probe_swap_candidates(0, end, &mut out),
            SwapProbeResult {
                next: 0x20_0000,
                candidates: 0,
                leaf_probes: 0,
                steps: 1,
            }
        );
        let first = mgr.probe_swap_candidates(start, end, &mut out);
        assert_eq!(
            first,
            SwapProbeResult {
                next: end - 4096,
                candidates: 1,
                leaf_probes: 3,
                steps: 4,
            }
        );
        assert_eq!(out[0], tracked);
        assert!(!crate::reclaim::is_spilled_anon(out[0]));
        assert_eq!(
            mgr.probe_swap_candidates(first.next, end, &mut out),
            SwapProbeResult {
                next: end,
                candidates: 1,
                leaf_probes: 1,
                steps: 1,
            }
        );
        assert_eq!(out[0], spilled);
        assert!(crate::reclaim::is_spilled_anon(out[0]));
        assert_eq!(
            mgr.unmap_user_range_no_flush(VirtAddr::new(start as u64), end - start, |_, _| {}),
            1
        );
    }

    #[test]
    fn swap_unmap_counts_moved_ptes_separately_from_resident_frames() {
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let src = VirtAddr::new(0x10_000);
        let dst = VirtAddr::new(0x40_0000);
        let swap = encode_swap_pte(1, 123, true, true, false);
        let flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        unsafe {
            for (idx, raw) in [swap, 0x2100_0000 | flags.bits(), swap]
                .into_iter()
                .enumerate()
            {
                mgr.write_raw_user_pte_alloc_no_flush(src + 4096u64 * idx as u64, raw, &mut alloc)
                    .unwrap();
            }
            mgr.reserve_user_move_no_flush(src, dst, false, &mut alloc)
                .unwrap();
            assert!(mgr.commit_user_move_no_flush(src, dst, false));
        }
        let mut frames = 0;
        let swapped = mgr.unmap_user_range_no_flush(src, 3 * 4096, |_, frame| {
            assert_eq!(frame.start_address().as_u64(), 0x2100_0000);
            frames += 1;
        });
        assert_eq!((frames, swapped), (1, 1));
        assert_eq!(
            mgr.unmap_user_range_no_flush(src, 3 * 4096, |_, _| panic!()),
            0
        );
        let (leaf, _, _, was_swapped) =
            unsafe { mgr.unmap_single_user_page_with_flags_and_prune_no_flush(dst) };
        assert!(leaf.is_none() && was_swapped);
    }

    #[test]
    fn mremap_reloads_cow_leaf_and_preserves_write_barriers() {
        use PageTableFlags as F;
        let mut arena = HostedPtArena::new();
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let src = VirtAddr::new(0xb0_000);
        let dst = src + 4096u64; // distinct slots in the very same PT
        let flags = F::PRESENT | F::USER_ACCESSIBLE | F::NO_EXECUTE;
        let original = 0x3c10_0000 | (flags | F::BIT_9).bits();
        unsafe {
            for barrier in [F::empty(), F::BIT_9, F::BIT_10, PTE_SWAP_WP] {
                mgr.write_raw_user_pte_alloc_no_flush(src, original, &mut alloc)
                    .unwrap();
                mgr.reserve_user_move_no_flush(src, dst, false, &mut alloc)
                    .unwrap();
                assert_eq!(mgr.translate_addr(dst), None);
                // Simulate a COW resolution under another PT lock hold.
                let latest = 0x3c20_0000 | (flags | barrier | PTE_UFFD_WP).bits();
                mgr.write_raw_user_pte_no_flush(src, latest).unwrap();
                assert!(mgr.commit_user_move_no_flush(src, dst, true));
                assert_eq!(mgr.read_raw_user_pte(src), Some(0));
                let expected = (latest & !PTE_UFFD_WP.bits())
                    | if barrier.is_empty() {
                        F::WRITABLE.bits()
                    } else {
                        0
                    };
                assert_eq!(mgr.read_raw_user_pte(dst), Some(expected));
                assert_eq!(
                    crate::rmap::rmap_lookup_flags(
                        0x3c20_0000,
                        mgr.root_phys(),
                        src.as_u64() as usize
                    ),
                    None
                );
                assert_eq!(
                    crate::rmap::rmap_lookup_flags(
                        0x3c20_0000,
                        mgr.root_phys(),
                        dst.as_u64() as usize
                    ),
                    Some(crate::rmap::RMAP_FLAG_ANON)
                );
                mgr.write_raw_user_pte_no_flush(dst, 0).unwrap();
            }
            mgr.reserve_user_move_no_flush(src, dst, true, &mut alloc)
                .unwrap();
            assert_eq!(mgr.read_raw_user_pte(dst), Some(0));
            assert!(!mgr.commit_user_move_no_flush(src, dst, true));
            assert_eq!(
                mgr.reserve_user_move_no_flush(src, dst, false, &mut alloc),
                Err(MapError::InvalidRange)
            );
            // An occupied, nonpresent retained frame is never a lazy hole.
            mgr.write_raw_user_pte_no_flush(src, 0x3c30_0000 | F::NO_EXECUTE.bits())
                .unwrap();
            assert_eq!(
                mgr.reserve_user_move_no_flush(src, dst, true, &mut alloc),
                Err(MapError::InvalidRange)
            );
            mgr.write_raw_user_pte_no_flush(src, 0).unwrap();
        }
    }

    #[test]
    fn user_pt_span_skips_only_absent_subtrees_and_clips_at_end() {
        use UserPtSpan::*;
        let mut arena = HostedPtArena::new();
        let user = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        arena.tables[1][0].set_addr(PhysAddr::new(0x2000), user);
        arena.tables[2][0].set_addr(PhysAddr::new(0x3000), user);
        arena.tables[3][1].set_addr(PhysAddr::new(0x4000), user);
        arena.tables[4][511].set_addr(PhysAddr::new(0x12_0000), PageTableFlags::NO_EXECUTE);
        arena.tables[3][2].set_addr(PhysAddr::new(0x20_0000), user | PageTableFlags::HUGE_PAGE);
        arena.tables[3][3].set_addr(PhysAddr::new(0x5000), PageTableFlags::PRESENT);
        let mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let end = USER_HALF_END as usize;
        assert_eq!(mgr.user_pt_span(0x1000, end), (Skip, 1 << 21));
        assert_eq!(mgr.user_pt_span(1 << 21, end), (Table, 2 << 21));
        assert_eq!(mgr.user_pt_span(1 << 21, 0x201000), (Table, 0x201000));
        assert_eq!(mgr.user_pt_span(2 << 21, end), (Huge2M, 3 << 21));
        assert_eq!(mgr.user_pt_span(3 << 21, end), (Skip, 4 << 21));
        assert_eq!(mgr.user_pt_span(1 << 30, end), (Skip, 2 << 30));
        assert_eq!(mgr.user_pt_span(1 << 39, end), (Skip, 2 << 39));
        assert_eq!(mgr.user_pt_span(end - 4096, end), (Skip, end));
    }

    #[test]
    fn unmap_user_range_no_flush_reclaims_present_and_nonpresent_leaves_across_2m() {
        let mut arena = HostedPtArena::new();
        let user_parent =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let uflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        // PML4[0] -> PDPT(2)[0] -> PD(3):
        //   PD[0] = PT(4): slot 510 present user, slot 511 PROT_NONE (non-present with phys)
        //   PD[1] = PT(5): slot 0 present user, slot 1 supervisor-only (must NOT be cleared!)
        arena.tables[1][0].set_addr(PhysAddr::new(0x2000), user_parent);
        arena.tables[2][0].set_addr(PhysAddr::new(0x3000), user_parent);
        arena.tables[3][0].set_addr(PhysAddr::new(0x4000), user_parent);
        arena.tables[3][1].set_addr(PhysAddr::new(0x5000), user_parent);
        arena.tables[4][510].set_addr(PhysAddr::new(0x11_0000), uflags);
        arena.tables[4][511].set_addr(PhysAddr::new(0x12_0000), PageTableFlags::NO_EXECUTE);
        arena.tables[5][0].set_addr(PhysAddr::new(0x13_0000), uflags);
        arena.tables[5][1].set_addr(
            PhysAddr::new(0x14_0000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );

        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let start = VirtAddr::new(0x20_0000 - 2 * 4096);
        let mut reclaimed = alloc::vec::Vec::new();
        mgr.unmap_user_range_no_flush(start, 4 * 4096, |page, frame| {
            reclaimed.push((
                page.start_address().as_u64(),
                frame.start_address().as_u64(),
            ));
        });
        assert_eq!(
            reclaimed,
            alloc::vec![
                (0x1f_e000, 0x11_0000),
                (0x1f_f000, 0x12_0000),
                (0x20_0000, 0x13_0000),
            ]
        );
        assert!(arena.tables[4][510].is_unused());
        assert!(arena.tables[4][511].is_unused());
        assert!(arena.tables[5][0].is_unused());
        // Supervisor leaf must remain untouched.
        assert_eq!(arena.tables[5][1].addr(), PhysAddr::new(0x14_0000));
    }

    #[test]
    fn direct_map_helpers_enforce_limit_and_separate_kernel_base() {
        assert_eq!(PHYSICAL_MEMORY_OFFSET, 0xffff_8880_0000_0000);
        assert_eq!(KERNEL_VIRT_BASE, 0xffff_ffff_8000_0000);
        assert_ne!(PHYSICAL_MEMORY_OFFSET, KERNEL_VIRT_BASE);
        let limit = direct_map_limit();
        assert!(limit >= DEFAULT_DIRECT_MAP_LIMIT);

        let phys = PhysAddr::new(0x0020_0000);
        let virt = try_phys_to_virt(phys, 4096).expect("within direct map");
        assert_eq!(virt.as_u64(), PHYSICAL_MEMORY_OFFSET + 0x0020_0000);
        assert_eq!(virt_to_phys_direct(virt, 4096), Some(phys));

        // Reject zero-length, beyond-limit, and PML4[511] kernel-image addresses.
        assert_eq!(virt_to_phys_direct(virt, 0), None);
        assert_eq!(try_phys_to_virt(PhysAddr::new(limit), 4096), None);
        assert_eq!(
            virt_to_phys_direct(VirtAddr::new(KERNEL_VIRT_BASE + 0x1000), 4096),
            None
        );
    }

    #[test]
    fn housekeeping_flag_edits_do_not_promote_cold_anon() {
        use crate::reclaim::{lru_anon_pages_in_range, lru_mark_accessed};
        use PageTableFlags as F;
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let va = VirtAddr::new(0x400000);
        let page = Page::containing_address(va);
        let phys = 0x2210_0000;
        let frame = PhysFrame::containing_address(PhysAddr::new(phys));
        let flags = F::PRESENT | F::USER_ACCESSIBLE | F::WRITABLE | F::DIRTY;
        mgr.map_user_pages_no_flush(page, &[frame], flags | F::ACCESSED, 3, &mut alloc)
            .unwrap();
        assert_eq!(lru_anon_pages_in_range(phys, 1), (0, 1));
        mgr.update_flags(page, flags).unwrap();
        assert!(lru_mark_accessed(phys));
        assert_eq!(lru_anon_pages_in_range(phys, 1), (0, 1));
        mgr.update_flags(page, (flags & !(F::WRITABLE | F::DIRTY)) | PTE_SWAP_WP)
            .unwrap();
        mgr.update_flags(page, flags).unwrap();
        assert_eq!(lru_anon_pages_in_range(phys, 1), (0, 1));
        assert!(lru_mark_accessed(phys));
        assert_eq!(lru_anon_pages_in_range(phys, 1), (1, 0));
        assert_eq!(
            unsafe { mgr.unmap_single_user_page_no_flush(va) },
            Some(frame)
        );
    }

    #[test]
    fn page_table_mutations_keep_global_rmap_synchronized() {
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 12,
        };
        let uflags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

        // Use unique physical addresses well within `direct_map_limit()` so
        // parallel mm tests cannot collide.
        let f_orig = PhysFrame::containing_address(PhysAddr::new(0x2200_0000));
        let f_cow = PhysFrame::containing_address(PhysAddr::new(0x2200_1000));
        let va = VirtAddr::new(0x0040_0000);
        let page = Page::containing_address(va);

        // 1. Install user 4 KiB mapping -> rmap records 1 mapping.
        mgr.map_user_pages_no_flush(page, &[f_orig], uflags, 3, &mut alloc)
            .expect("map user page");
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_0000), 1);

        // 2. Exercise CoW leaf replacement (`PresentLeafMut::replace`) -> old frame
        // drops to 0 while replacement frame becomes 1.
        let leaf = mgr
            .lookup_present_leaf_mut(page)
            .expect("lookup present user leaf");
        leaf.replace(f_orig, f_cow, uflags)
            .expect("CoW leaf replace");
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_0000), 0);
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_1000), 1);

        // 3. Single-page MADV_DONTNEED unmap (`unmap_single_user_page_no_flush`) -> 0.
        let cleared = unsafe { mgr.unmap_single_user_page_no_flush(va) };
        assert_eq!(cleared, Some(f_cow));
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_1000), 0);

        // 4. Re-map and exercise single-page munmap (`unmap_single_user_page_and_prune_no_flush`) -> 0.
        mgr.map_user_pages_no_flush(page, &[f_orig], uflags, 0, &mut alloc)
            .expect("remap orig");
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_0000), 1);
        let (pruned_leaf, _, _) = unsafe { mgr.unmap_single_user_page_and_prune_no_flush(va) };
        assert_eq!(pruned_leaf, Some(f_orig));
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_0000), 0);

        // 5. Map a 2 MiB user huge page -> both head and interior subpage #7 resolve
        // to exact mapped virtual addresses, then unmap -> both drop to 0.
        let huge_phys = 0x2400_0000u64;
        let huge_va = VirtAddr::new(0x0080_0000);
        let mut table_pool = [
            Some(PhysFrame::containing_address(PhysAddr::new(0x8000))),
            Some(PhysFrame::containing_address(PhysAddr::new(0x9000))),
        ];
        let mut used_tables = [None; 2];
        mgr.map_user_huge_2m_no_flush(
            huge_va,
            PhysFrame::containing_address(PhysAddr::new(huge_phys)),
            uflags,
            &mut table_pool,
            &mut used_tables,
        )
        .expect("map 2M huge page");
        assert_eq!(crate::rmap::rmap_mapping_count(huge_phys), 1);
        let mut interior = [crate::rmap::RmapEntry::default(); 2];
        let interior_res =
            crate::rmap::rmap_collect_for_frame_checked(huge_phys + 7 * 4096, &mut interior);
        assert_eq!(interior_res.entries, 1);
        assert_eq!(interior[0].va, 0x0080_0000 + 7 * 4096);

        // Unmap the entire 2 MiB huge page cleanly -> rmap count drops to 0.
        let mut huge_subpages = 0usize;
        mgr.unmap_user_range_no_flush(huge_va, 2 * 1024 * 1024, |_, _| {
            huge_subpages += 1;
        });
        assert_eq!(huge_subpages, 512);
        assert_eq!(crate::rmap::rmap_mapping_count(huge_phys), 0);
        assert_eq!(crate::rmap::rmap_mapping_count(huge_phys + 7 * 4096), 0);

        // 6. Per-leaf rmap classification in `map_user_pages_with_fn_rmap_no_flush`
        // preserves FILE vs ANON flags (e.g., borrowed SharedExecFrames text vs private page).
        let f_exec = PhysFrame::containing_address(PhysAddr::new(0x2200_2000));
        let f_priv = PhysFrame::containing_address(PhysAddr::new(0x2200_3000));
        let batch_va = VirtAddr::new(0x0041_0000);
        let batch_page = Page::containing_address(batch_va);
        mgr.map_user_pages_with_fn_rmap_no_flush::<()>(batch_page, 2, &mut alloc, |idx| {
            if idx == 0 {
                Ok((f_exec, uflags, crate::rmap::RMAP_FLAG_FILE))
            } else {
                Ok((f_priv, uflags, crate::rmap::RMAP_FLAG_ANON))
            }
        })
        .expect("batch map mixed FILE/ANON leaves");
        assert_eq!(
            crate::rmap::rmap_lookup_flags(0x2200_2000, mgr.root_phys, 0x0041_0000),
            Some(crate::rmap::RMAP_FLAG_FILE)
        );
        assert_eq!(
            crate::rmap::rmap_lookup_flags(0x2200_3000, mgr.root_phys, 0x0041_1000),
            Some(crate::rmap::RMAP_FLAG_ANON)
        );
        mgr.unmap_user_range_no_flush(batch_va, 2 * 4096, |_, _| {});
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_2000), 0);
        assert_eq!(crate::rmap::rmap_mapping_count(0x2200_3000), 0);
    }

    #[test]
    fn collapse_user_4k_to_2m_replaces_pt_and_updates_rmap() {
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 16,
        };

        let va_2m = VirtAddr::new(0x00A0_0000);
        let uflags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;

        let mut old_phys = [0u64; 512];
        let mut old_frames = alloc::vec::Vec::with_capacity(512);
        for (i, slot) in old_phys.iter_mut().enumerate() {
            let p = 0x3000_0000u64 + (i as u64) * 4096;
            *slot = p;
            old_frames.push(PhysFrame::containing_address(PhysAddr::new(p)));
        }
        mgr.map_user_pages_no_flush(
            Page::containing_address(va_2m),
            &old_frames,
            uflags,
            3,
            &mut alloc,
        )
        .expect("map 512 4K pages");

        let mut obs_phys = [0u64; 512];
        let mut obs_flags = [PageTableFlags::empty(); 512];
        let pt_frame = mgr
            .inspect_user_pt_512(va_2m, &mut obs_phys, &mut obs_flags)
            .expect("inspect 512-entry PT");
        assert_eq!(obs_phys, old_phys);
        assert!(obs_flags.iter().all(|f| f.contains(uflags)));

        // Mismatch in expected frame array must fail closed without mutating PDE.
        let mut bad_phys = old_phys;
        bad_phys[17] ^= 0x1000;
        let huge_phys = 0x3400_0000u64;
        let huge_frame = PhysFrame::containing_address(PhysAddr::new(huge_phys));
        assert!(unsafe {
            mgr.collapse_user_4k_to_2m_no_flush(va_2m, huge_frame, uflags, pt_frame, &bad_phys)
        }
        .is_err());

        // Valid collapse replaces the PT with a single 2 MiB PDE and updates rmap.
        let detached_pt = unsafe {
            mgr.collapse_user_4k_to_2m_no_flush(va_2m, huge_frame, uflags, pt_frame, &old_phys)
        }
        .expect("collapse 512x4K -> 2M");
        assert_eq!(detached_pt, pt_frame);
        assert!(mgr
            .inspect_user_pt_512(va_2m, &mut obs_phys, &mut obs_flags)
            .is_none());
        match mgr.inspect_user_leaf(VirtAddr::new(0x00A0_0000 + 42 * 4096)) {
            Some(UserLeafEntry::Huge2M { frame, flags }) => {
                assert_eq!(frame.start_address().as_u64(), huge_phys);
                assert!(flags.contains(uflags | PageTableFlags::HUGE_PAGE));
            }
            other => panic!("expected Huge2M after collapse, got {:?}", other),
        }
        assert_eq!(crate::rmap::rmap_mapping_count(old_phys[0]), 0);
        assert_eq!(crate::rmap::rmap_mapping_count(old_phys[511]), 0);
        assert_eq!(crate::rmap::rmap_mapping_count(huge_phys), 1);

        // Clean up rmap entries from this test.
        mgr.unmap_user_range_no_flush(va_2m, 2 * 1024 * 1024, |_, _| {});
        assert_eq!(crate::rmap::rmap_mapping_count(huge_phys), 0);
    }

    #[test]
    fn update_user_page_flags_rejects_nonpresent_nonzero_intermediate() {
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let va = VirtAddr::new(0x0040_0000);
        // Install a non-zero, non-PRESENT PML4E pointing at an invalid/unmapped
        // physical address: `is_unused()` would be false, so `update_user_page_flags_no_flush`
        // must fail closed on `!PRESENT` without dereferencing the address.
        mgr.mapper.level_4_table_mut()[va.p4_index()]
            .set_addr(PhysAddr::new(0xdead_0000), PageTableFlags::USER_ACCESSIBLE);
        let page = Page::<Size4KiB>::containing_address(va);
        assert!(matches!(
            mgr.update_user_page_flags_no_flush(page, |f| Some(f)),
            Err(UpdateFlagsError::PageNotMapped)
        ));
    }

    /// Regression test for #446 (`kc-memory-syscalls-8`): atomic leaf clear
    /// in both range and single-page unmap helpers must return the cleared
    /// PTE's `DIRTY` bit so writable `MAP_SHARED` file writes cannot be lost
    /// between a prior harvest and leaf teardown.
    #[test]
    fn unmap_with_flags_atomically_captures_dirty_bit_on_clear() {
        let mut arena = HostedPtArena::new();
        let mut mgr = unsafe { arena.manager(PtDomain::UserAddressSpace) };
        let mut alloc = HostedFrameAlloc {
            next_idx: 2,
            limit_idx: 10,
        };
        let va0 = VirtAddr::new(0x0080_0000);
        let va1 = VirtAddr::new(0x0080_1000);
        let va2 = VirtAddr::new(0x0080_2000);
        let clean_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
        let f0 = PhysFrame::containing_address(PhysAddr::new(0x2100_0000));
        let f1 = PhysFrame::containing_address(PhysAddr::new(0x2100_1000));
        let f2 = PhysFrame::containing_address(PhysAddr::new(0x2100_2000));
        mgr.map_user_pages_no_flush(
            Page::containing_address(va0),
            &[f0, f1, f2],
            clean_flags,
            3,
            &mut alloc,
        )
        .expect("map va0..va2");
        // Simulate hardware setting DIRTY on va0 and va2 (leaving va1 clean).
        mgr.update_user_page_flags_no_flush(Page::containing_address(va0), |f| {
            Some(f | PageTableFlags::DIRTY)
        })
        .expect("mark va0 dirty");
        mgr.update_user_page_flags_no_flush(Page::containing_address(va2), |f| {
            Some(f | PageTableFlags::DIRTY)
        })
        .expect("mark va2 dirty");

        // Range unmap captures DIRTY on va0 and clean on va1.
        let mut observed = alloc::vec::Vec::new();
        mgr.unmap_user_range_with_flags_no_flush(va0, 0x2000, |page, frame, flags| {
            observed.push((
                page.start_address().as_u64(),
                frame.start_address().as_u64(),
                flags.contains(PageTableFlags::DIRTY),
            ));
        });
        assert_eq!(
            observed,
            alloc::vec![
                (0x0080_0000, 0x2100_0000, true),
                (0x0080_1000, 0x2100_1000, false)
            ]
        );
        assert!(mgr.translate_with_flags(va0).is_none());
        assert!(mgr.translate_with_flags(va1).is_none());

        // Single-page unmap+prune captures DIRTY on va2 and clears the leaf.
        let (removed, _pruned, _pruned_len, swapped) =
            unsafe { mgr.unmap_single_user_page_with_flags_and_prune_no_flush(va2) };
        assert!(!swapped);
        let (rf, rflags) = removed.expect("va2 removed");
        assert_eq!(rf.start_address().as_u64(), 0x2100_2000);
        assert!(rflags.contains(PageTableFlags::DIRTY));
        assert!(mgr.translate_with_flags(va2).is_none());
    }
}

#[cfg(test)]
#[path = "regression_tests/memfd_secret_batch_flush.rs"]
mod memfd_secret_batch_flush_regression_tests;
