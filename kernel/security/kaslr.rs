//! KASLR/KPTI Infrastructure for Zero-OS
//!
//! This module provides the infrastructure for Kernel Address Space Layout
//! Randomization (KASLR), Kernel Page Table Isolation (KPTI), and PCID support.
//!
//! # Current Implementation (Phase A.4)
//!
//! - PCID detection and CR4.PCIDE enablement
//! - PCID allocation/free for process-level TLB tagging
//! - KASLR slide generation (2 MiB aligned, 0-512 MiB range)
//! - KernelLayout: Provides runtime kernel location info
//! - KPTI stubs: No-op hooks for future CR3 switching
//!
//! # Implementation Status
//!
//! | Feature | Status | Notes |
//! |---------|--------|-------|
//! | PCID detection | ✅ Complete | CR4.PCIDE enabled if CPU supports |
//! | PCID allocation | ✅ Complete | Bitmap-based allocator (1-4095) |
//! | KASLR slide gen | ✅ Complete | Uses CSPRNG, 2 MiB aligned |
//! | KASLR actual | ❌ Requires bootloader | Kernel load at fixed address |
//! | KPTI framework | 🚧 Stubs only | Needs dual page tables from MM |
//! | KPTI CR3 switch | ❌ Blocked | Requires MM dual-root support |
//!
//! # Blocking Dependencies
//!
//! ## KASLR (Actual Kernel Relocation)
//!
//! The kernel is currently loaded at a fixed physical address (0x100000) by
//! the UEFI bootloader. True KASLR requires:
//!
//! 1. Bootloader generates random slide value
//! 2. Bootloader loads kernel at (base + slide)
//! 3. Bootloader passes slide to kernel via boot info
//! 4. Kernel adjusts all absolute addresses
//!
//! This requires bootloader cooperation - see bootloader/src/main.rs.
//!
//! ## KPTI (Dual Page Tables)
//!
//! Full KPTI requires separate page table hierarchies:
//!
//! - **User CR3**: User mappings + minimal trampoline (syscall entry/exit code)
//! - **Kernel CR3**: User mappings + full kernel
//!
//! The memory manager (kernel/mm/) would need to:
//!
//! 1. Allocate two PML4 roots per process
//! 2. Clone user mappings to both roots
//! 3. Map full kernel only in kernel CR3
//! 4. Map trampoline in both (USER | PRESENT | not-WRITABLE)
//!
//! Until MM provides dual-root support, KPTI hooks remain inert.
//!
//! # Design
//!
//! ```text
//! KASLR:
//! +------------------+
//! | Randomized Slide | (boot-time, from RDRAND via CSPRNG)
//! +------------------+
//! | Kernel Text      | 0xffffffff80000000 + slide
//! +------------------+
//! | Kernel Data      | Text + text_size + slide
//! +------------------+
//!
//! KPTI (future):
//! User CR3:             Kernel CR3:
//! +------------------+  +------------------+
//! | User mappings    |  | User mappings    |
//! +------------------+  +------------------+
//! | Trampoline only  |  | Full kernel      |
//! +------------------+  +------------------+
//! ```
//!
//! # Note on Runtime KASLR
//!
//! The kernel is loaded at a fixed physical address by the bootloader.
//! Full KASLR would require bootloader cooperation to randomize the load
//! address. The current implementation generates and stores a slide value
//! that can be used for:
//! - Future bootloader integration
//! - Runtime address randomization experiments
//! - ASLR for dynamically loaded kernel modules

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::{Mutex, Once};
use x86_64::registers::control::{Cr4, Cr4Flags};

use crate::rng;

/// Whether KASLR is enabled (future: set by bootloader)
static KASLR_ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether KPTI is enabled (future: set during init)
static KPTI_ENABLED: AtomicBool = AtomicBool::new(false);

/// Full KPTI Meltdown isolation is supported: the user PML4 maps only the
/// dedicated page-granular `.kpti.text`, `.kpti.data`, and `.kpti.bss` entry
/// island plus per-address-space private entry-stack frames, and unmaps normal
/// kernel `.text`, `.rodata`, `.data`, `.bss`, heap, task kernel stacks, direct
/// map, and low aliases.
pub const FULL_KPTI_ISOLATION_SUPPORTED: bool = true;

/// Per-address-space private KPTI entry-stack virtual window mapped ONLY in
/// each process's `user_pml4` under `PML4[511] / PDPT[511] / PD[511] / PT[0..4]`.
///
/// Each logical CPU `c` in `0..64` receives a dedicated 256-byte (4 cache-line)
/// slot backed by physical frames owned exclusively by that address space, so
/// no other process on any CPU ever maps another process's saved register frames.
pub const KPTI_USER_ENTRY_STACK_VA_BASE: u64 = 0xFFFF_FFFF_FFE0_0000;
/// Per-CPU slot size inside the per-address-space KPTI entry-stack window
/// (256 bytes = 4 cache lines; max hardware+GPR frame is 21 qwords = 168 bytes).
pub const KPTI_USER_ENTRY_STACK_SLOT_BYTES: u64 = 256;
/// Number of 4 KiB private frames per address space (64 CPUs * 256 B = 16 KiB).
pub const KPTI_USER_ENTRY_STACK_PAGES: usize = 4;
/// PDPT index under `PML4[511]` for `KPTI_USER_ENTRY_STACK_VA_BASE`.
pub const KPTI_USER_ENTRY_STACK_PDPT_INDEX: usize =
    ((KPTI_USER_ENTRY_STACK_VA_BASE >> 30) & 0x1ff) as usize;
/// PD index under `PDPT[511]` for `KPTI_USER_ENTRY_STACK_VA_BASE`.
pub const KPTI_USER_ENTRY_STACK_PD_INDEX: usize =
    ((KPTI_USER_ENTRY_STACK_VA_BASE >> 21) & 0x1ff) as usize;

const _: () = {
    assert!(((KPTI_USER_ENTRY_STACK_VA_BASE >> 39) & 0x1ff) == 511);
    assert!(KPTI_USER_ENTRY_STACK_PDPT_INDEX == 511);
    assert!(KPTI_USER_ENTRY_STACK_PD_INDEX == 511);
    assert!((KPTI_USER_ENTRY_STACK_VA_BASE & 0x1f_ffff) == 0);
    assert!(KPTI_USER_ENTRY_STACK_PAGES * 4096 == 64 * KPTI_USER_ENTRY_STACK_SLOT_BYTES as usize);
};

/// Predicate identifying designated unmapped guard pages inside `.kpti.bss`
/// (registered by `arch::gdt::install_ist_guard_pages_before_smp`).
type KptiGuardPagePredicate = fn(u64) -> bool;
static KPTI_BSS_GUARD_PREDICATE: Once<KptiGuardPagePredicate> = Once::new();

/// Live BSP `TSS.IST[0]` (double-fault) and `TSS.IST[1]` (NMI) stack tops
/// recorded by `arch::gdt` for runtime KPTI entry-island verification.
static BSP_DOUBLE_FAULT_IST_TOP: AtomicU64 = AtomicU64::new(0);
static BSP_NMI_IST_TOP: AtomicU64 = AtomicU64::new(0);
static BSP_DEBUG_IST_TOP: AtomicU64 = AtomicU64::new(0);

/// Register the predicate identifying designated unmapped guard pages inside `.kpti.bss`.
pub fn register_kpti_bss_guard_predicate(predicate: fn(u64) -> bool) {
    KPTI_BSS_GUARD_PREDICATE.call_once(|| predicate);
}

/// Returns true iff `page_vaddr` is a designated unmapped guard page inside `.kpti.bss`.
#[inline]
pub fn is_kpti_bss_guard_page(page_vaddr: u64) -> bool {
    KPTI_BSS_GUARD_PREDICATE
        .get()
        .is_some_and(|pred| pred(page_vaddr))
}

/// Record the live BSP TSS IST stack top for `ist_index` (`0` = #DF, `1` = NMI, `2` = #DB).
#[inline]
pub fn record_bsp_ist_stack_top(ist_index: usize, stack_top: u64) {
    match ist_index {
        0 => BSP_DOUBLE_FAULT_IST_TOP.store(stack_top, Ordering::Release),
        1 => BSP_NMI_IST_TOP.store(stack_top, Ordering::Release),
        2 => BSP_DEBUG_IST_TOP.store(stack_top, Ordering::Release),
        _ => {}
    }
}

/// Return the live BSP TSS IST stack top (`0` = #DF, `1` = NMI, `2` = #DB), or 0 if unset.
#[inline]
pub fn bsp_ist_stack_top(ist_index: usize) -> u64 {
    match ist_index {
        0 => BSP_DOUBLE_FAULT_IST_TOP.load(Ordering::Acquire),
        1 => BSP_NMI_IST_TOP.load(Ordering::Acquire),
        2 => BSP_DEBUG_IST_TOP.load(Ordering::Acquire),
        _ => 0,
    }
}

/// Whether PCID is enabled (set during init if CPU supports it)
static PCID_ENABLED: AtomicBool = AtomicBool::new(false);

// ============================================================================
// Partial KASLR Feature Flags
// ============================================================================

/// Whether heap base randomization is active
static PARTIAL_KASLR_HEAP: AtomicBool = AtomicBool::new(false);

/// Whether kernel stack randomization is active
static PARTIAL_KASLR_KERNEL_STACKS: AtomicBool = AtomicBool::new(false);

/// Boot-time slide applied to the per-process kernel stack region base.
/// 0 = disabled (no randomization).
static KSTACK_BASE_SLIDE: AtomicU64 = AtomicU64::new(0);

/// Whether userspace ASLR is active
static PARTIAL_KASLR_USERSPACE: AtomicBool = AtomicBool::new(false);

// ============================================================================
// PCID Allocation Constants
// ============================================================================

/// Minimum valid PCID (0 is reserved for non-PCID CR3 loads)
const MIN_PCID: u16 = 1;

/// Maximum valid PCID (12-bit field, 0-4095, but 0 is reserved)
const MAX_PCID: u16 = 4095;

/// Number of u64 words needed to track all PCIDs as a bitmap
/// (4096 bits / 64 bits per word) = 64 words
const PCID_BITMAP_WORDS: usize = 64;

/// Bitmap tracking allocated PCIDs to avoid reuse collisions.
///
/// Each bit represents a PCID (0-4095). Bit set = allocated, clear = free.
/// Protected by Mutex for concurrent access from process creation/destruction.
static PCID_BITMAP: Mutex<[u64; PCID_BITMAP_WORDS]> = Mutex::new([0; PCID_BITMAP_WORDS]);

// ============================================================================
// KASLR Configuration Constants
// ============================================================================

/// Maximum randomized slide: 512 MiB
///
/// This must fit within the high-half kernel address space and leave
/// room for the kernel image, heap, and stack areas.
const KASLR_MAX_SLIDE: u64 = 512 * 1024 * 1024;

/// Slide granularity: 64 KiB (matches `bootloader/src/main.rs` `KASLR_SLIDE_GRANULARITY`)
///
/// The UEFI bootloader aligns the PIE kernel load address and KASLR slide to
/// 64 KiB across the 512 MiB window (8,192 uniform slots, ~13 bits of entropy).
const KASLR_SLIDE_GRANULARITY: u64 = 64 * 1024;

/// Global kernel layout (updated during init)
static KERNEL_LAYOUT: Mutex<KernelLayout> = Mutex::new(KernelLayout::fixed());

// ============================================================================
// Partial KASLR Status
// ============================================================================

/// Partial KASLR feature status.
///
/// Partial KASLR provides defense-in-depth by randomizing kernel regions
/// other than the text/rodata/data image. It is useful both when text KASLR
/// is unavailable and as an additional layer when text KASLR is enabled.
#[derive(Debug, Clone, Copy)]
pub struct PartialKaslrStatus {
    /// Heap base randomization via early RDRAND entropy
    pub heap_base: bool,
    /// Per-CPU/IRQ kernel stack randomization
    pub kernel_stacks: bool,
    /// Userspace ASLR (mmap, stack, brk randomization)
    pub userspace_aslr: bool,
}

impl PartialKaslrStatus {
    /// Check if any partial KASLR feature is active.
    #[inline]
    pub fn enabled(&self) -> bool {
        self.heap_base || self.kernel_stacks || self.userspace_aslr
    }

    /// Get a summary string for logging.
    pub fn summary(&self) -> &'static str {
        if self.heap_base && self.kernel_stacks && self.userspace_aslr {
            "all features enabled"
        } else if self.enabled() {
            "partially enabled"
        } else {
            "disabled"
        }
    }
}

/// Partial KASLR feature identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialKaslrFeature {
    /// Heap base address randomization
    HeapBase,
    /// Kernel stack address randomization
    KernelStacks,
    /// Userspace ASLR (mmap, stack, brk)
    UserspaceAslr,
}

/// Text (kernel image) KASLR status.
///
/// Reports whether the kernel image was loaded at a randomized physical/virtual
/// address by the bootloader's `.rela.dyn` relocation engine.
#[derive(Debug, Clone, Copy)]
pub struct TextKaslrStatus {
    /// True when the bootloader completed an unbiased randomized placement.
    /// The selected slide may legitimately be zero.
    pub enabled: bool,
    /// Relocation slide applied to the kernel image (bytes). A non-zero value
    /// may be deterministic availability relocation when `enabled` is false.
    pub slide: u64,
    /// Whether `slide` respects the 2 MiB granularity contract.
    pub slide_aligned_2m: bool,
}

/// Version-validated bootloader placement state.
#[derive(Debug, Clone, Copy)]
pub struct BootKaslrState {
    /// Actual relocation slide reported by the bootloader.
    pub slide: u64,
    /// True only when BootInfo provenance attests a complete unbiased shuffle.
    pub randomized: bool,
}

// ============================================================================
// Partial KASLR: Kernel Stack Base Randomization
// ============================================================================

/// Maximum slide applied to the kernel stack region base: 256 MiB.
///
/// LEAD-KSTACK-WINDOW-1: the kernel stack region is PML4[511] PDPT[506..=507]
/// (`mm::KSTACK_REGION_BASE`..`mm::KSTACK_REGION_END`, 2 GiB). Each process slot
/// is 0x9000 (32 KiB stack + 4 KiB guard), so the 32,769 slots of PIDs
/// 0..=PID_MAX span ~1.13 GiB and, with this slide, end by
/// `0xFFFF_FFFE_D800_9000`, below every fixed high-half window
/// (`kernel_core::process` asserts it). The old base, PDPT[508], let the slid
/// region run into the block and net MMIO windows in PDPT[509].
pub const KSTACK_MAX_SLIDE: u64 = 256 * 1024 * 1024;

/// Kernel stack base slide granularity: 2 MiB.
///
/// Keeps the slide huge-page aligned for TLB efficiency. Also a multiple
/// of common page table entry granularity, preventing partial-page overlap.
const KSTACK_SLIDE_GRANULARITY: u64 = 2 * 1024 * 1024;

/// Get the active per-process kernel stack base slide (0 if disabled).
///
/// Used by `kernel_stack_slot()` in process.rs to offset all per-process
/// kernel stacks by a boot-time random value.
#[inline]
pub fn kernel_stack_slide() -> u64 {
    KSTACK_BASE_SLIDE.load(Ordering::Acquire)
}

/// Generate a per-boot kernel stack base slide using the CSPRNG.
///
/// Returns 0 on RNG failure (feature disabled, stacks at static base).
fn generate_kstack_slide() -> u64 {
    let max_slots = KSTACK_MAX_SLIDE / KSTACK_SLIDE_GRANULARITY;
    if max_slots == 0 {
        return 0;
    }

    // Pick slot in [1, max_slots] to guarantee a non-zero slide when RNG works.
    match rng::random_range(max_slots) {
        Ok(slot0) => slot0.saturating_add(1) * KSTACK_SLIDE_GRANULARITY,
        Err(_) => {
            klog!(
                Warn,
                "WARNING: kernel stack ASLR RNG failure — using static kstack base"
            );
            0
        }
    }
}

// ============================================================================
// Partial KASLR: Userspace mmap Base Randomization
// ============================================================================

/// Maximum randomized offset for the userspace mmap base: 256 MiB.
///
/// The default mmap base is now 0x10_0000_0000
/// (64 GiB — `kernel_core::process::DEFAULT_MMAP_BASE`; the old 1 GiB base
/// collided with the identity map inherited into user address spaces). We add
/// a random offset in [0, MMAP_MAX_OFFSET) so the effective base sits in
/// [64 GiB, ~64.25 GiB). This stays well within the 47-bit canonical
/// userspace range while providing meaningful entropy against user-mode ASLR
/// bypass attacks.
pub const MMAP_MAX_OFFSET: u64 = 256 * 1024 * 1024;

/// Granularity for mmap base randomization: page-aligned (4 KiB).
const MMAP_OFFSET_GRANULARITY: u64 = 4096;

/// Generate a per-process randomized mmap base address.
///
/// Called during `Process::new()` and `sys_exec` address-space reset.
/// Returns `default_base` unchanged on RNG failure (graceful degradation).
pub fn randomized_mmap_base(default_base: usize) -> usize {
    if !PARTIAL_KASLR_USERSPACE.load(Ordering::Acquire) {
        return default_base;
    }

    let max_slots = MMAP_MAX_OFFSET / MMAP_OFFSET_GRANULARITY;
    if max_slots == 0 {
        return default_base;
    }

    match rng::random_range(max_slots) {
        Ok(slot) => {
            let offset = slot.saturating_mul(MMAP_OFFSET_GRANULARITY);
            (default_base as u64).saturating_add(offset) as usize
        }
        Err(_) => default_base,
    }
}

// ============================================================================
// Userspace ASLR (PIE, PT_INTERP, Stack, vDSO/vvar)
// ============================================================================

/// Maximum randomized upward offset for `ET_DYN` PIE main executables (256 MiB).
///
/// With `PIE_LOAD_BASE = 1 GiB`, the effective PIE load base sits in
/// `[1 GiB, 1.25 GiB)`, leaving >62 GiB of contiguous `brk` headroom below
/// `DEFAULT_MMAP_BASE` (64 GiB) while providing 16 bits of page-aligned entropy.
pub const PIE_ASLR_MAX_OFFSET: u64 = 256 * 1024 * 1024;

/// Maximum randomized upward offset for `PT_INTERP` dynamic linkers (256 MiB).
///
/// With `INTERP_LOAD_BASE = 0x7F00_0000_0000`, the effective interpreter base
/// sits in `[0x7F00_0000_0000, 0x7F00_1000_0000)` (16 bits of page entropy),
/// well above `DEFAULT_MMAP_BASE` and well below the vDSO/stack reserved window.
pub const INTERP_ASLR_MAX_OFFSET: u64 = 256 * 1024 * 1024;

/// Maximum randomized downward offset for the initial user stack top (256 KiB).
///
/// Uses 16-byte granularity (`USER_STACK_ASLR_GRANULARITY`), yielding 16384
/// distinct stack positions (14 bits of entropy: 6 page bits + 8 sub-page bits)
/// while keeping the eager mapped stack region comfortably inside the 2 MiB
/// architectural user-stack window above its guard page.
pub const USER_STACK_ASLR_MAX_OFFSET: u64 = 256 * 1024;

/// Alignment granularity for user stack ASLR (x86-64 SysV ABI 16-byte alignment).
pub const USER_STACK_ASLR_GRANULARITY: u64 = 16;

/// Size of the paired `[vvar, vdso]` mapping slot (2 x 4 KiB = 8 KiB).
pub const VDSO_VVAR_PAIR_SIZE: usize = 2 * 4096;

/// Generate a per-exec randomized base address for an `ET_DYN` PIE executable.
///
/// Returns `default_base` unchanged when userspace ASLR is disabled or RNG fails.
pub fn randomized_pie_base(default_base: usize) -> usize {
    if !PARTIAL_KASLR_USERSPACE.load(Ordering::Acquire) {
        return default_base;
    }

    let max_slots = PIE_ASLR_MAX_OFFSET / MMAP_OFFSET_GRANULARITY;
    if max_slots == 0 {
        return default_base;
    }

    match rng::random_range(max_slots) {
        Ok(slot) => {
            let offset = slot.saturating_mul(MMAP_OFFSET_GRANULARITY);
            (default_base as u64).saturating_add(offset) as usize
        }
        Err(_) => default_base,
    }
}

/// Generate a per-exec randomized base address for a `PT_INTERP` dynamic linker.
///
/// Returns `default_base` unchanged when userspace ASLR is disabled or RNG fails.
pub fn randomized_interp_base(default_base: usize) -> usize {
    if !PARTIAL_KASLR_USERSPACE.load(Ordering::Acquire) {
        return default_base;
    }

    let max_slots = INTERP_ASLR_MAX_OFFSET / MMAP_OFFSET_GRANULARITY;
    if max_slots == 0 {
        return default_base;
    }

    match rng::random_range(max_slots) {
        Ok(slot) => {
            let offset = slot.saturating_mul(MMAP_OFFSET_GRANULARITY);
            (default_base as u64).saturating_add(offset) as usize
        }
        Err(_) => default_base,
    }
}

/// Generate a per-exec randomized initial user stack top inside the stack window.
///
/// Returns a 16-byte-aligned address in
/// `(default_top - USER_STACK_ASLR_MAX_OFFSET, default_top]`.
/// Returns `default_top` unchanged when userspace ASLR is disabled or RNG fails.
pub fn randomized_user_stack_top(default_top: u64) -> u64 {
    if !PARTIAL_KASLR_USERSPACE.load(Ordering::Acquire) {
        return default_top;
    }

    let max_slots = USER_STACK_ASLR_MAX_OFFSET / USER_STACK_ASLR_GRANULARITY;
    if max_slots == 0 {
        return default_top;
    }

    match rng::random_range(max_slots) {
        Ok(slot) => {
            let offset = slot.saturating_mul(USER_STACK_ASLR_GRANULARITY);
            default_top.saturating_sub(offset) & !0xFu64
        }
        Err(_) => default_top,
    }
}

/// Generate a per-exec randomized `vvar` base inside `[window_start, window_end)`.
///
/// The paired `[vvar_va, vvar_va + 0x2000)` (`vvar` followed immediately by `vdso`)
/// is guaranteed to be page-aligned and strictly contained in `[window_start, window_end)`.
pub fn randomized_vdso_vvar_base(window_start: usize, window_end: usize) -> usize {
    let span = window_end.saturating_sub(window_start);
    if span < VDSO_VVAR_PAIR_SIZE {
        return window_start;
    }
    let slots = (span / VDSO_VVAR_PAIR_SIZE) as u64;
    if slots <= 1 || !PARTIAL_KASLR_USERSPACE.load(Ordering::Acquire) {
        return window_start;
    }

    match rng::random_range(slots) {
        Ok(slot) => {
            window_start.saturating_add((slot as usize).saturating_mul(VDSO_VVAR_PAIR_SIZE))
        }
        Err(_) => window_start,
    }
}

// ============================================================================
// Kernel Layout
// ============================================================================

/// Current (fixed) kernel virtual base address
pub const KERNEL_VIRT_BASE: u64 = 0xffffffff80000000;

/// Current (fixed) kernel physical base address
pub const KERNEL_PHYS_BASE: u64 = 0x100000;

/// Current (fixed) kernel entry point offset from base
pub const KERNEL_ENTRY_OFFSET: u64 = 0x100000;

/// Current (fixed) physical memory offset for high-half direct mapping
pub const PHYSICAL_MEMORY_OFFSET: u64 = 0xffffffff80000000;

/// Kernel layout information
///
/// This struct provides runtime information about the kernel's actual location
/// in memory. Randomization provenance is deliberately stored outside the
/// numeric slide; use `is_kaslr_enabled()` for the security verdict.
///
/// # Section Fields
///
/// The section fields (text_start, rodata_start, etc.) are currently set to
/// placeholder values until early initialization populates them from linker
/// symbols. Do not rely on them before `init()` completes.
#[derive(Debug, Clone, Copy)]
pub struct KernelLayout {
    /// Virtual base address of the kernel (high-half mapping)
    pub virt_base: u64,

    /// Physical base address where kernel is loaded
    pub phys_base: u64,

    /// Relocation slide. Zero is a valid uniformly selected placement and a
    /// non-zero slide may be deterministic availability relocation.
    pub kaslr_slide: u64,

    /// Virtual address of kernel text section start
    pub text_start: u64,

    /// Size of kernel text section in bytes
    pub text_size: u64,

    /// Virtual address of kernel rodata section start
    pub rodata_start: u64,

    /// Size of kernel rodata section in bytes
    pub rodata_size: u64,

    /// Virtual address of kernel data section start
    pub data_start: u64,

    /// Size of kernel data section in bytes
    pub data_size: u64,

    /// Virtual address of kernel BSS section start
    pub bss_start: u64,

    /// Size of kernel BSS section in bytes
    pub bss_size: u64,

    /// Virtual address of kernel heap start
    pub heap_start: u64,

    /// Size of kernel heap in bytes
    pub heap_size: u64,

    /// Physical memory offset (for phys-to-virt translation)
    pub phys_offset: u64,
}

impl Default for KernelLayout {
    fn default() -> Self {
        Self::fixed()
    }
}

impl KernelLayout {
    /// Create a kernel layout with fixed (non-randomized) addresses
    ///
    /// This is used for static initialization. The actual layout is populated
    /// at runtime by `build_kernel_layout_from_linker()` which uses the real
    /// heap address (potentially randomized via Partial KASLR).
    pub const fn fixed() -> Self {
        Self {
            virt_base: KERNEL_VIRT_BASE,
            phys_base: KERNEL_PHYS_BASE,
            kaslr_slide: 0,
            // Section bounds - placeholders until linker symbol integration
            // TODO: Populate from linker symbols (__text_start, __text_end, etc.)
            text_start: KERNEL_VIRT_BASE + KERNEL_ENTRY_OFFSET,
            text_size: 0, // Unknown until linker symbols integrated
            rodata_start: 0,
            rodata_size: 0,
            data_start: 0,
            data_size: 0,
            bss_start: 0,
            bss_size: 0,
            // Fixed heap address (placeholder - actual value set at runtime via mm::memory)
            // This matches mm::memory::HEAP_DEFAULT_BASE
            heap_start: 0xffffffff80400000,
            heap_size: 1 * 1024 * 1024, // 1 MiB
            phys_offset: PHYSICAL_MEMORY_OFFSET,
        }
    }

    /// Create a kernel layout with KASLR slide (future)
    ///
    /// # Safety
    ///
    /// The slide value must be page-aligned and must not cause the kernel
    /// to overlap with other memory regions.
    ///
    /// # R39-7 FIX
    ///
    /// phys_base is now also adjusted by the slide value to match
    /// the actual kernel load address.
    ///
    /// # R119-4 FIX
    ///
    /// `virt_base` is now always `KERNEL_VIRT_BASE` regardless of slide.
    /// The high-half page table mapping is fixed at `0xffffffff80000000 -> 0x0`
    /// and does NOT change with KASLR. The slide only affects where WITHIN
    /// the mapped region the kernel image physically resides. Using a slid
    /// `virt_base` would cause `virt_to_phys()` to return incorrect physical
    /// addresses.
    ///
    /// # Note
    ///
    /// This is a const fn using placeholder values. Runtime heap address
    /// (potentially randomized) is obtained from mm::memory at init time.
    #[allow(dead_code)]
    pub const fn with_slide(slide: u64) -> Self {
        Self {
            virt_base: KERNEL_VIRT_BASE,         // Never add slide to virt_base
            phys_base: KERNEL_PHYS_BASE + slide, // Include slide in physical base
            kaslr_slide: slide,
            text_start: KERNEL_VIRT_BASE + KERNEL_ENTRY_OFFSET + slide,
            text_size: 0,
            rodata_start: 0,
            rodata_size: 0,
            data_start: 0,
            data_size: 0,
            bss_start: 0,
            bss_size: 0,
            // Placeholder - actual heap address set at runtime via mm::memory
            heap_start: 0xffffffff80400000 + slide,
            heap_size: 1 * 1024 * 1024,
            phys_offset: PHYSICAL_MEMORY_OFFSET,
        }
    }

    /// Check whether the image was relocated away from its link-time slot.
    /// This is not a KASLR verdict; use `is_kaslr_enabled()` for provenance.
    #[inline]
    pub fn is_relocated(&self) -> bool {
        self.kaslr_slide != 0
    }

    /// Convert a physical address to virtual using this layout's offset
    #[inline]
    pub fn phys_to_virt(&self, phys: u64) -> u64 {
        phys + self.phys_offset
    }

    /// Convert a virtual address to physical (for high-half kernel addresses)
    ///
    /// # R119-4 FIX
    ///
    /// Uses the fixed `PHYSICAL_MEMORY_OFFSET` constant directly rather than
    /// `self.virt_base` / `self.phys_base`. The bootloader's high-half page table
    /// mapping is always `0xffffffff80000000 -> 0x0` regardless of KASLR slide,
    /// so `phys = virt - 0xffffffff80000000` is the correct translation for all
    /// high-half virtual addresses.
    #[inline]
    pub fn virt_to_phys(&self, virt: u64) -> Option<u64> {
        if virt >= PHYSICAL_MEMORY_OFFSET {
            Some(virt - PHYSICAL_MEMORY_OFFSET)
        } else {
            None
        }
    }

    /// Get the kernel's entry point virtual address
    #[inline]
    pub fn entry_point(&self) -> u64 {
        self.text_start
    }
}

// ============================================================================
// Linker Symbols
// ============================================================================

// Linker-provided section boundaries (defined in kernel.ld)
#[cfg(target_os = "none")]
extern "C" {
    static kernel_start: u8;
    static text_start: u8;
    static text_end: u8;
    static kpti_text_start: u8;
    static kpti_text_end: u8;
    static rodata_start: u8;
    static rodata_end: u8;
    static kpti_data_start: u8;
    static kpti_data_end: u8;
    static data_start: u8;
    static data_end: u8;
    static kpti_bss_start: u8;
    static kpti_bss_end: u8;
    static bss_start: u8;
    static bss_end: u8;
    static kernel_end: u8;
}

#[cfg(not(target_os = "none"))]
static kernel_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static text_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static text_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_text_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_text_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static rodata_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static rodata_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_data_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_data_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static data_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static data_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_bss_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static kpti_bss_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static bss_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static bss_end: u8 = 0;
#[cfg(not(target_os = "none"))]
static kernel_end: u8 = 0;

/// Page-aligned virtual address ranges of the dedicated KPTI entry-island
/// linker sections (`.kpti.text`, `.kpti.data`, `.kpti.bss`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KptiIslandRanges {
    /// Start of `.kpti.text` (R-X supervisor entry/exit trampolines).
    pub text_start: u64,
    /// Exclusive end of `.kpti.text`.
    pub text_end: u64,
    /// Start of `.kpti.data` (RW-NX per-CPU syscall/TSS/GDT metadata).
    pub data_start: u64,
    /// Exclusive end of `.kpti.data`.
    pub data_end: u64,
    /// Start of `.kpti.bss` (RW-NX IDT, KPTI entry stacks, scratch & IST stacks).
    pub bss_start: u64,
    /// Exclusive end of `.kpti.bss`.
    pub bss_end: u64,
}

impl KptiIslandRanges {
    /// Returns true if the ranges are well-formed (page-aligned, non-inverted,
    /// and containing a non-empty `.kpti.text` section and at least one KPTI
    /// data/bss section).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        let aligned = (self.text_start & 0xfff) == 0
            && (self.text_end & 0xfff) == 0
            && (self.data_start & 0xfff) == 0
            && (self.data_end & 0xfff) == 0
            && (self.bss_start & 0xfff) == 0
            && (self.bss_end & 0xfff) == 0;
        let ordered = self.text_start < self.text_end
            && self.data_start <= self.data_end
            && self.bss_start <= self.bss_end;
        let has_data = self.data_start < self.data_end || self.bss_start < self.bss_end;
        aligned && ordered && has_data
    }
}

/// Return the live (KASLR-relocated) virtual address ranges of the KPTI
/// entry-island linker sections.
pub fn kpti_island_ranges() -> KptiIslandRanges {
    // Safety: symbols are provided by kernel.ld and relocated with KASLR slide.
    unsafe {
        KptiIslandRanges {
            text_start: sym_addr(&kpti_text_start),
            text_end: sym_addr(&kpti_text_end),
            data_start: sym_addr(&kpti_data_start),
            data_end: sym_addr(&kpti_data_end),
            bss_start: sym_addr(&kpti_bss_start),
            bss_end: sym_addr(&kpti_bss_end),
        }
    }
}

/// Convert a linker symbol reference to its virtual address
#[inline]
unsafe fn sym_addr(sym: &u8) -> u64 {
    sym as *const u8 as u64
}

/// Build kernel layout from linker symbols at runtime
///
/// This function reads the actual section boundaries from linker symbols
/// and populates the KernelLayout structure. This allows accurate bounds
/// checking even without bootloader-assisted KASLR.
///
/// # R39-7 FIX
///
/// phys_base is now calculated as KERNEL_PHYS_BASE + runtime_slide to match
/// the actual physical load address when KASLR is enabled.
fn build_kernel_layout_from_linker() -> KernelLayout {
    // Safety: symbols are provided by kernel.ld and valid after kernel load
    let kernel_start_addr = unsafe { sym_addr(&kernel_start) };
    let text_start_addr = unsafe { sym_addr(&text_start) };
    let text_end_addr = unsafe { sym_addr(&text_end) };
    let rodata_start_addr = unsafe { sym_addr(&rodata_start) };
    let rodata_end_addr = unsafe { sym_addr(&rodata_end) };
    let data_start_addr = unsafe { sym_addr(&data_start) };
    let data_end_addr = unsafe { sym_addr(&data_end) };
    let bss_start_addr = unsafe { sym_addr(&bss_start) };
    let bss_end_addr = unsafe { sym_addr(&bss_end) };

    // Calculate runtime slide by comparing actual vs expected addresses
    // If bootloader relocates kernel, this will show the offset
    let runtime_slide = kernel_start_addr.saturating_sub(KERNEL_VIRT_BASE + KERNEL_ENTRY_OFFSET);

    // Partial KASLR: Use actual heap address from mm::memory (may be randomized)
    let heap_start = mm::memory::heap_base() as u64;
    let heap_size = mm::memory::heap_size() as u64;

    KernelLayout {
        virt_base: KERNEL_VIRT_BASE, // Never add slide; mapping is fixed
        phys_base: KERNEL_PHYS_BASE + runtime_slide, // Include slide in physical base
        kaslr_slide: runtime_slide,
        text_start: text_start_addr,
        text_size: text_end_addr.saturating_sub(text_start_addr),
        rodata_start: rodata_start_addr,
        rodata_size: rodata_end_addr.saturating_sub(rodata_start_addr),
        data_start: data_start_addr,
        data_size: data_end_addr.saturating_sub(data_start_addr),
        bss_start: bss_start_addr,
        bss_size: bss_end_addr.saturating_sub(bss_start_addr),
        heap_start,
        heap_size,
        phys_offset: PHYSICAL_MEMORY_OFFSET,
    }
}

/// Update the global kernel layout from linker symbols
fn set_kernel_layout(layout: KernelLayout, randomized: bool) {
    // Store the layout BEFORE publishing KASLR_ENABLED with Release ordering so
    // any reader observing `is_kaslr_enabled() == true` sees the initialized layout.
    {
        let mut guard = KERNEL_LAYOUT.lock();
        *guard = layout;
    }
    // Relocation and randomization are separate facts. In
    // particular, deterministic availability relocation must not satisfy the
    // Secure-profile KASLR gate, while a uniformly selected zero slide does.
    KASLR_ENABLED.store(randomized, Ordering::Release);
}

#[inline]
fn boot_randomization_verified(boot_state: Option<BootKaslrState>, runtime_slide: u64) -> bool {
    boot_state.is_some_and(|state| {
        state.randomized
            && state.slide == runtime_slide
            && state.slide <= KASLR_MAX_SLIDE
            && state.slide.is_multiple_of(KASLR_SLIDE_GRANULARITY)
    })
}

// ============================================================================
// KPTI Infrastructure
// ============================================================================

/// Page table context for KPTI
///
/// When KPTI is enabled, each process has two page table roots:
/// - `user_cr3`: Contains user mappings + minimal trampoline
/// - `kernel_cr3`: Contains user mappings + full kernel
///
/// # CR3 Format
///
/// The `user_cr3` and `kernel_cr3` fields contain the physical address of
/// the PML4 page table root. They do NOT include PCID bits - the PCID is
/// stored separately in the `pcid` field. When loading CR3, the caller
/// must combine them appropriately:
///
/// - Without PCID: `mov cr3, [user_cr3 or kernel_cr3]`
/// - With PCID: `mov cr3, [cr3_value | (pcid as u64) | (no_flush_bit)]`
///
/// The `cr3_with_pcid()` method handles this combination.
#[derive(Debug, Clone, Copy)]
pub struct KptiContext {
    /// User-mode page table root (physical address of PML4)
    /// Contains user mappings plus the current broad supervisor entry region
    /// Does NOT include PCID bits
    pub user_cr3: u64,

    /// Kernel-mode page table root (physical address of PML4)
    /// Contains user mappings and full kernel
    /// Does NOT include PCID bits
    pub kernel_cr3: u64,

    /// PCID (Process Context ID) for TLB optimization
    /// 0 = PCID not used, 1-4095 = valid PCID
    pub pcid: u16,
}

impl Default for KptiContext {
    fn default() -> Self {
        Self {
            user_cr3: 0,
            kernel_cr3: 0,
            pcid: 0,
        }
    }
}

impl KptiContext {
    /// Create a KPTI-disabled context (single CR3)
    ///
    /// When KPTI is not enabled, both CR3 values point to the same root.
    pub fn single(cr3: u64) -> Self {
        Self {
            user_cr3: cr3,
            kernel_cr3: cr3,
            pcid: 0,
        }
    }

    /// Create a KPTI-enabled context with separate roots
    #[allow(dead_code)]
    pub fn dual(user_cr3: u64, kernel_cr3: u64, pcid: u16) -> Self {
        Self {
            user_cr3,
            kernel_cr3,
            pcid,
        }
    }

    /// Check if this context has KPTI separation
    #[inline]
    pub fn has_kpti(&self) -> bool {
        self.user_cr3 != self.kernel_cr3
    }

    /// Get CR3 value with PCID bits for user mode
    ///
    /// Returns the user_cr3 combined with PCID if enabled.
    /// The NO_FLUSH bit (bit 63) is not set - caller should set if needed.
    ///
    /// # R102-14 FIX
    ///
    /// Defensively masks the CR3 address to ensure 4 KiB alignment before
    /// OR-ing in PCID bits. Includes debug assertions to catch misuse early.
    #[inline]
    pub fn user_cr3_with_pcid(&self) -> u64 {
        let cr3 = self.user_cr3 & !0xFFF;
        if self.pcid != 0 {
            debug_assert_eq!(self.user_cr3 & 0xFFF, 0, "user_cr3 must be 4 KiB aligned");
            debug_assert!(
                self.pcid <= 0xFFF,
                "PCID out of 12-bit range: {}",
                self.pcid
            );
            cr3 | (self.pcid as u64 & 0xFFF)
        } else {
            cr3
        }
    }

    /// Get CR3 value with PCID bits for kernel mode
    ///
    /// Returns the kernel_cr3 combined with PCID if enabled.
    /// The NO_FLUSH bit (bit 63) is not set - caller should set if needed.
    ///
    /// # R102-14 FIX
    ///
    /// Same defensive masking and assertions as `user_cr3_with_pcid()`.
    #[inline]
    pub fn kernel_cr3_with_pcid(&self) -> u64 {
        let cr3 = self.kernel_cr3 & !0xFFF;
        if self.pcid != 0 {
            debug_assert_eq!(
                self.kernel_cr3 & 0xFFF,
                0,
                "kernel_cr3 must be 4 KiB aligned"
            );
            debug_assert!(
                self.pcid <= 0xFFF,
                "PCID out of 12-bit range: {}",
                self.pcid
            );
            cr3 | (self.pcid as u64 & 0xFFF)
        } else {
            cr3
        }
    }
}

/// Lock-free KPTI context storage.
///
/// Replaced the global `Mutex<KptiContext>` with three atomic fields to
/// eliminate spinlock contention on the syscall/interrupt entry/exit hot path.
/// A Mutex here would deadlock if an interrupt fires while the lock is held
/// and the interrupt handler also needs the KPTI context.
///
/// # R103-I1 FIX: Seqlock for consistent snapshots
///
/// Without the seqlock, a concurrent `install_kpti_context()` call can produce
/// a torn read where `user_cr3` comes from one context and `kernel_cr3` from
/// another — loading such a mixed CR3 pair into the CPU would cause an
/// immediate page fault or, worse, silently bypass KPTI isolation.
///
/// # H.3 SMP FIX: Per-CPU Storage
///
/// The KPTI context is now stored in the per-CPU `PerCpuData` structure
/// (`cpu_local` crate) instead of global atomics. Each CPU runs a different
/// process with different CR3 values, so a global context would cause one
/// CPU to see another CPU's context — producing immediate page faults or
/// silently bypassing KPTI isolation on SMP systems.
///
/// Protocol (unchanged from R103-I1, now applied per-CPU):
/// - Writer increments `kpti_seq` to an odd value (write-in-progress),
///   updates the three fields, then increments to the next even value.
/// - Reader loads `kpti_seq` (Acquire); if odd, spins. Reads the three
///   fields (Acquire). Loads `kpti_seq` again; if it changed, retries.

/// Install a new KPTI context (enables/disables KPTI based on separation)
///
/// # Arguments
///
/// * `ctx` - The KPTI context to install
///
/// # Note
///
/// This should only be called during process switch or KPTI setup.
/// Installing a context with different user/kernel CR3 enables KPTI.
///
/// # R102-1 FIX
///
/// Uses atomic stores with Release ordering and a per-CPU seqlock to ensure the
/// context is fully visible before readers observe the updated sequence number.
///
/// # R103-I1 Safety Requirement
///
/// **Interrupts must be disabled** (or the caller must otherwise guarantee
/// that no interrupt handler will call `current_kpti_context()` /
/// `enter_kernel_mode()` / `return_to_user_mode()` on the same CPU) while
/// this function is executing.  The seqlock write path sets `kpti_seq` to
/// an odd value; if an interrupt fires in that window and the handler reads
/// the seqlock, it will spin forever waiting for the writer to complete —
/// which cannot happen until the interrupt returns.  Process switch paths
/// already run with interrupts disabled, so this is satisfied in practice.
///
/// # H.3 SMP Safety
///
/// Per-CPU storage ensures each CPU's KPTI context is independent. The
/// writer and reader are always on the same CPU (install during context
/// switch, read during syscall/interrupt entry on the same CPU), so the
/// seqlock only protects against interrupt-level concurrency, not cross-CPU.
#[inline]
fn with_kaslr_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

pub fn install_kpti_context(ctx: KptiContext) {
    // Mask interrupts unconditionally (not just in debug builds) so an interrupt
    // handler calling `current_kpti_context()` on the same CPU can never observe
    // an odd `kpti_seq` and deadlock.
    with_kaslr_irqs_disabled(|| {
        // SMP FIX: Access this CPU's KPTI context via per-CPU storage.
        let pcpu = cpu_local::current_cpu();

        // Seqlock write protocol (per-CPU).
        //
        // Step 1: Acquire exclusive write access by CAS-ing kpti_seq from an
        //         even value to odd (write-in-progress).  If another writer is
        //         active (seq is odd), spin until it completes.
        let seq = loop {
            let s = pcpu.kpti_seq.load(Ordering::Relaxed);
            if (s & 1) != 0 {
                // Another writer is in progress; wait.
                core::hint::spin_loop();
                continue;
            }
            match pcpu.kpti_seq.compare_exchange_weak(
                s,
                s.wrapping_add(1), // odd → write in progress
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => break s,
                Err(_) => {
                    core::hint::spin_loop();
                    continue;
                }
            }
        };

        // Step 2: Write the three context fields.
        pcpu.kpti_user_cr3.store(ctx.user_cr3, Ordering::Release);
        pcpu.kpti_kernel_cr3
            .store(ctx.kernel_cr3, Ordering::Release);
        pcpu.kpti_pcid.store(ctx.pcid as u64, Ordering::Release);

        // Step 3: Publish the completed write by advancing kpti_seq to the
        //         next even value.  Release ordering ensures all field stores
        //         are visible before a reader observes the new sequence number.
        pcpu.kpti_seq.store(seq.wrapping_add(2), Ordering::Release);
    });

    // REMOVED dynamic KPTI_ENABLED toggling.
    //
    // Previously this line stored `ctx.has_kpti()` into the global KPTI_ENABLED
    // flag on every context switch. On SMP, when any CPU switched to a non-KPTI
    // task (e.g., kernel idle), it would clear KPTI_ENABLED for ALL CPUs, causing
    // other CPUs' fork/exec to skip user PML4 creation.
    //
    // KPTI_ENABLED is a system-wide policy flag set once during boot by
    // enable_kpti() — it must never be toggled per-context-switch.
}

/// Read the current KPTI context for this CPU (lock-free)
///
/// # R102-1 FIX
///
/// Reads three atomics without taking any lock, making this safe to call
/// from syscall entry/exit and interrupt handlers.
///
/// # R103-I1 FIX
///
/// Uses a seqlock read protocol to guarantee a consistent snapshot of the
/// three KPTI fields.  The reader spins only if a concurrent writer is
/// active (sequence number is odd) or if the sequence number changed
/// between the first and second read (indicating a concurrent update).
/// In practice, `install_kpti_context()` runs only during process switch
/// or KPTI setup, so contention is extremely rare and the loop typically
/// completes on the first iteration.
///
/// # H.3 SMP Safety
///
/// Reads from the current CPU's per-CPU KPTI context. Each CPU has its own
/// independent context, so this never sees another CPU's CR3 values.
#[inline]
pub fn current_kpti_context() -> KptiContext {
    let pcpu = cpu_local::current_cpu();
    loop {
        let seq1 = pcpu.kpti_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            // Write in progress — spin.
            core::hint::spin_loop();
            continue;
        }

        let user_cr3 = pcpu.kpti_user_cr3.load(Ordering::Acquire);
        let kernel_cr3 = pcpu.kpti_kernel_cr3.load(Ordering::Acquire);
        let pcid = pcpu.kpti_pcid.load(Ordering::Acquire) as u16;

        let seq2 = pcpu.kpti_seq.load(Ordering::Acquire);
        if seq1 == seq2 {
            return KptiContext {
                user_cr3,
                kernel_cr3,
                pcid,
            };
        }
        // Sequence changed — a concurrent write occurred; retry.
        core::hint::spin_loop();
    }
}

// ============================================================================
// KPTI CR3 Switching
// ============================================================================

/// Switch to kernel CR3 on syscall/interrupt entry
///
/// When KPTI is enabled, this switches from the user page table
/// (which still has broad supervisor kernel mappings) to the kernel page table
/// (which has full kernel access).
///
/// # Safety
///
/// This function modifies CR3 register. It should only be called
/// from syscall/interrupt entry paths before accessing kernel data.
#[inline]
pub fn enter_kernel_mode() {
    // Acquire ordering ensures that when KPTI_ENABLED is true,
    // all field stores from install_kpti_context() are visible to this CPU
    // before current_kpti_context() reads them.
    if !KPTI_ENABLED.load(Ordering::Acquire) {
        return;
    }

    let ctx = current_kpti_context();
    if !ctx.has_kpti() {
        return;
    }

    // Switch to kernel CR3
    unsafe {
        core::arch::asm!(
            "mov cr3, {}",
            in(reg) ctx.kernel_cr3_with_pcid(),
            options(nostack, preserves_flags)
        );
    }
}

/// Switch to user CR3 before returning to userspace
///
/// When KPTI is enabled, this switches from the kernel page table
/// to the user page table (which retains the broad supervisor entry region).
///
/// # Safety
///
/// This function modifies CR3 register. It should only be called
/// from syscall/interrupt exit paths just before returning to user mode.
#[inline]
pub fn return_to_user_mode() {
    // Acquire ordering (see enter_kernel_mode comment).
    if !KPTI_ENABLED.load(Ordering::Acquire) {
        return;
    }

    let ctx = current_kpti_context();
    if !ctx.has_kpti() {
        return;
    }

    // Switch to user CR3
    unsafe {
        core::arch::asm!(
            "mov cr3, {}",
            in(reg) ctx.user_cr3_with_pcid(),
            options(nostack, preserves_flags)
        );
    }
}

/// Invalidate TLB entries for a specific address
///
/// When KPTI is enabled, this may need to invalidate entries in both
/// page table hierarchies.
#[inline]
pub fn invalidate_page(addr: u64) {
    mm::tlb_shootdown::flush_page_local(x86_64::VirtAddr::new(addr));
}

/// Perform a full TLB flush
///
/// When KPTI is enabled, this flushes all TLB entries.
/// May use PCID-aware flush if supported.
#[inline]
pub fn flush_tlb() {
    mm::tlb_shootdown::flush_all_local();
}

// ============================================================================
// KASLR/KPTI State Queries
// ============================================================================

/// Check if KASLR is currently enabled
#[inline]
pub fn is_kaslr_enabled() -> bool {
    KASLR_ENABLED.load(Ordering::Acquire)
}

/// Check if KPTI is currently enabled
#[inline]
pub fn is_kpti_enabled() -> bool {
    KPTI_ENABLED.load(Ordering::Acquire)
}

/// Check if any partial KASLR feature is enabled.
///
/// Partial KASLR provides defense-in-depth when full text KASLR is unavailable.
#[inline]
pub fn is_partial_kaslr_enabled() -> bool {
    partial_kaslr_status().enabled()
}

/// Get the current partial KASLR feature status.
pub fn partial_kaslr_status() -> PartialKaslrStatus {
    PartialKaslrStatus {
        heap_base: PARTIAL_KASLR_HEAP.load(Ordering::Relaxed),
        kernel_stacks: PARTIAL_KASLR_KERNEL_STACKS.load(Ordering::Relaxed),
        userspace_aslr: PARTIAL_KASLR_USERSPACE.load(Ordering::Relaxed),
    }
}

/// Get text KASLR status (kernel image slide).
///
/// The slide and randomization provenance are independent: deterministic
/// relocation can be non-zero, and an unbiased random selection can choose
/// the zero slot.
pub fn text_kaslr_status() -> TextKaslrStatus {
    let slide = get_kernel_layout().kaslr_slide;
    TextKaslrStatus {
        enabled: is_kaslr_enabled(),
        slide,
        slide_aligned_2m: slide % KASLR_SLIDE_GRANULARITY == 0,
    }
}

/// Enable a partial KASLR feature.
///
/// # Arguments
///
/// * `feature` - The feature to enable
pub fn enable_partial_kaslr(feature: PartialKaslrFeature) {
    match feature {
        PartialKaslrFeature::HeapBase => PARTIAL_KASLR_HEAP.store(true, Ordering::SeqCst),
        PartialKaslrFeature::KernelStacks => {
            PARTIAL_KASLR_KERNEL_STACKS.store(true, Ordering::SeqCst)
        }
        PartialKaslrFeature::UserspaceAslr => PARTIAL_KASLR_USERSPACE.store(true, Ordering::SeqCst),
    }
}

/// Get the current kernel layout
///
/// Returns the global kernel layout, which may include a KASLR slide
/// if KASLR was enabled during initialization.
pub fn get_kernel_layout() -> KernelLayout {
    *KERNEL_LAYOUT.lock()
}

/// Enable KPTI (called during security init)
///
/// # Safety
///
/// This should only be called after page tables are set up with
/// dual roots. Once enabled, all syscall/interrupt paths must
/// use the KPTI CR3 switching stubs.
#[allow(dead_code)]
pub fn enable_kpti() {
    KPTI_ENABLED.store(true, Ordering::SeqCst);
}

// ============================================================================
// PCID Detection and Enablement
// ============================================================================

/// Execute CPUID leaf 1 to get feature flags
///
/// Returns (eax, ebx, ecx, edx) where:
/// - ecx[17] = PCID support
/// - ecx[30] = RDRAND support
/// - edx[13] = PGE (Global Pages) support
///
/// Remove nostack and nomem since push/pop uses stack memory.
fn cpuid_leaf1() -> (u32, u32, u32, u32) {
    let eax: u32;
    let ebx: u32;
    let ecx: u32;
    let edx: u32;

    unsafe {
        core::arch::asm!(
            "push rbx",
            "cpuid",
            "mov {ebx_out:e}, ebx",
            "pop rbx",
            inout("eax") 1u32 => eax,
            ebx_out = out(reg) ebx,
            lateout("ecx") ecx,
            lateout("edx") edx,
            // No options - push/pop uses both stack and memory
        );
    }

    (eax, ebx, ecx, edx)
}

/// Check if PCID is supported (CPUID.01H:ECX[17])
///
/// PCID (Process Context Identifiers) allows the CPU to maintain TLB
/// entries tagged with a process ID, reducing TLB flushes on context switch.
fn pcid_supported() -> bool {
    let (_, _, ecx, _) = cpuid_leaf1();
    (ecx & (1 << 17)) != 0
}

/// Check if Global Pages are supported (CPUID.01H:EDX[13])
///
/// PGE is a prerequisite for PCID on some implementations.
fn pge_supported() -> bool {
    let (_, _, _, edx) = cpuid_leaf1();
    (edx & (1 << 13)) != 0
}

/// Enable PCID by setting CR4.PCIDE if CPU supports it
///
/// Returns true if PCID was successfully enabled.
///
/// # Prerequisites
///
/// - CPU must support PCID (CPUID.01H:ECX[17])
/// - CPU must support PGE (CPUID.01H:EDX[13])
fn enable_pcid_if_supported() -> bool {
    if !pcid_supported() {
        return false;
    }

    // Read current CR4
    let mut cr4 = Cr4::read();

    // Enable PGE (Global Pages) - often a prerequisite for PCID
    if pge_supported() && !cr4.contains(Cr4Flags::PAGE_GLOBAL) {
        cr4.insert(Cr4Flags::PAGE_GLOBAL);
    }

    // Enable PCID
    if !cr4.contains(Cr4Flags::PCID) {
        cr4.insert(Cr4Flags::PCID);
        unsafe { Cr4::write(cr4) };
    }

    // Verify PCID is now enabled
    let new_cr4 = Cr4::read();
    let enabled = new_cr4.contains(Cr4Flags::PCID);
    PCID_ENABLED.store(enabled, Ordering::SeqCst);
    enabled
}

/// Check if PCID is currently enabled
#[inline]
pub fn is_pcid_enabled() -> bool {
    PCID_ENABLED.load(Ordering::Acquire)
}

// ============================================================================
// PCID Allocation
// ============================================================================

/// Convert a PCID to its bitmap index and bit mask.
///
/// # Arguments
///
/// * `pcid` - The PCID value (0-4095)
///
/// # Returns
///
/// Tuple of (word index, bit mask) for the bitmap
#[inline]
fn pcid_index_and_mask(pcid: u16) -> (usize, u64) {
    let idx = (pcid as usize) / 64;
    let bit = (pcid as usize) % 64;
    (idx, 1u64 << bit)
}

/// Allocate a new PCID for a process.
///
/// PCIDs (Process Context Identifiers) allow the CPU to tag TLB entries
/// with a process ID, reducing TLB flushes on context switch when KPTI
/// is enabled.
///
/// # Returns
///
/// * `Some(pcid)` - A valid PCID in the range 1-4095
/// * `None` - If PCID is not enabled or all PCIDs are exhausted
///
/// # Note
///
/// PCID 0 is reserved and never allocated. When PCID is disabled in CR4,
/// all CR3 loads implicitly use PCID 0.
///
/// # Example
///
/// ```rust,ignore
/// if let Some(pcid) = allocate_pcid() {
///     process.kpti_ctx.pcid = pcid;
/// }
/// ```
pub fn allocate_pcid() -> Option<u16> {
    if !is_pcid_enabled() {
        return None;
    }

    let kpti_pcid = mm::tlb_shootdown::kpti_pcid_active();
    with_kaslr_irqs_disabled(|| {
        let mut bitmap = PCID_BITMAP.lock();

        // Word-level scan using `(!word).trailing_zeros()` (up to 64x faster
        // than bit-by-bit scanning across all 4096 PCIDs).
        for (word_idx, word) in bitmap.iter_mut().enumerate() {
            let base = (word_idx * 64) as u16;
            // Start with all already-allocated bits masked out; also mask bit 0
            // (PCID 0 is reserved) on word 0.
            let mut occupied = *word;
            if word_idx == 0 {
                occupied |= 1u64;
            }
            while occupied != u64::MAX {
                let bit = (!occupied).trailing_zeros() as u16;
                let pcid = base + bit;
                if pcid > MAX_PCID {
                    break;
                }
                if kpti_pcid && mm::tlb_shootdown::is_kpti_reserved_pcid(pcid) {
                    occupied |= 1u64 << bit;
                    continue;
                }
                *word |= 1u64 << bit;
                // Issue #109 §1.2 (H4): latch fail-closed broadcast mode if any
                // non-zero PCID is ever allocated without per-PCID residency maps.
                mm::tlb_shootdown::note_nonzero_pcid_in_use();
                return Some(pcid);
            }
        }

        None
    })
}

/// Free a previously allocated PCID.
///
/// Returns the PCID to the pool for reuse by future processes.
/// Invalid PCIDs (0 or >4095) are silently ignored.
///
/// # Arguments
///
/// * `pcid` - The PCID to free (must be 1-4095)
///
/// # Safety
///
/// The caller must ensure the PCID is no longer in use by any CPU's CR3
/// and that all TLB entries for this PCID have been flushed.
///
/// # Example
///
/// ```rust,ignore
/// // During process cleanup
/// if process.kpti_ctx.pcid != 0 {
///     free_pcid(process.kpti_ctx.pcid);
/// }
/// ```
pub fn free_pcid(pcid: u16) {
    // Validate PCID range (0 is reserved, >4095 is invalid, KPTI reserved PCIDs cannot be freed)
    if pcid < MIN_PCID
        || pcid > MAX_PCID
        || (mm::tlb_shootdown::kpti_pcid_active() && mm::tlb_shootdown::is_kpti_reserved_pcid(pcid))
    {
        return;
    }

    let (idx, mask) = pcid_index_and_mask(pcid);
    with_kaslr_irqs_disabled(|| {
        let mut bitmap = PCID_BITMAP.lock();
        bitmap[idx] &= !mask;
    });
}

/// Get the number of currently allocated PCIDs.
///
/// Useful for debugging and monitoring PCID usage.
///
/// # Returns
///
/// Count of allocated PCIDs (0 if PCID is disabled)
pub fn allocated_pcid_count() -> usize {
    if !is_pcid_enabled() {
        return 0;
    }

    with_kaslr_irqs_disabled(|| {
        let bitmap = PCID_BITMAP.lock();
        bitmap.iter().map(|w| w.count_ones() as usize).sum()
    })
}

// ============================================================================
// Trampoline Support (Preparation for KPTI)
// ============================================================================

/// Trampoline mapping descriptor
///
/// The trampoline is a small code region that must be mapped in both
/// user and kernel page tables for KPTI to work. It contains the
/// syscall entry/exit code that switches CR3.
#[derive(Debug, Clone, Copy)]
pub struct TrampolineDesc {
    /// Virtual address of the trampoline
    pub virt_addr: u64,

    /// Physical address of the trampoline
    pub phys_addr: u64,

    /// Size of the trampoline in bytes (must be page-aligned)
    pub size: u64,

    /// Page table flags for the trampoline mapping
    /// Must be: PRESENT | USER | not-WRITABLE (code only)
    pub flags: u64,
}

impl Default for TrampolineDesc {
    fn default() -> Self {
        Self {
            virt_addr: 0,
            phys_addr: 0,
            size: 0,
            flags: 0,
        }
    }
}

impl TrampolineDesc {
    /// Check if this is a valid trampoline descriptor
    pub fn is_valid(&self) -> bool {
        self.virt_addr != 0 && self.phys_addr != 0 && self.size > 0
    }

    /// Get the number of pages required for this trampoline
    pub fn page_count(&self) -> u64 {
        (self.size + 4095) / 4096
    }
}

// ============================================================================
// Initialization
// ============================================================================

/// Initialize KASLR/KPTI subsystem
///
/// # Arguments
///
/// * `boot_state` - Optional relocation slide plus validated randomization
///   provenance from BootInfo
///
/// # R25-11 Fix
///
/// Until bootloader cooperation enables actual kernel relocation,
/// KASLR is always disabled and reported as such. The slide value
/// is set to 0 to prevent KernelLayout from containing incorrect addresses.
///
/// # R39-7 FIX
///
/// Now accepts the KASLR slide from the bootloader's BootInfo structure
/// and verifies it matches the runtime-detected slide from linker symbols.
pub fn init(boot_state: Option<BootKaslrState>) {
    // Step 1: Enable PCID if CPU supports it
    let pcid_enabled = enable_pcid_if_supported();

    // Step 2: Build kernel layout from linker symbols
    // This populates section bounds accurately even without bootloader-assisted KASLR
    let layout = build_kernel_layout_from_linker();

    // Verify the relocation claim before trusting its
    // provenance. Any mismatch demotes text KASLR to disabled; Secure policy
    // will then fail closed after this function returns.
    let randomized = boot_randomization_verified(boot_state, layout.kaslr_slide);
    if let Some(state) = boot_state {
        if state.slide != layout.kaslr_slide {
            // Gate address-containing messages behind debug_assertions.
            // KASLR slide values are security-sensitive and must not leak in production.
            #[cfg(debug_assertions)]
            kprintln!(
                "  ! KASLR slide mismatch: bootloader=0x{:x}, runtime=0x{:x}",
                state.slide,
                layout.kaslr_slide
            );
            #[cfg(not(debug_assertions))]
            klog!(
                Info,
                "  ! KASLR slide mismatch detected (details hidden in release mode)"
            );
        } else if state.randomized && !randomized {
            klog!(
                Info,
                "  ! KASLR provenance rejected: slide violates the bounded alignment contract"
            );
        }
    }

    set_kernel_layout(layout, randomized);

    // Step 3: Generate kernel stack base slide using CSPRNG
    let kstack_slide = generate_kstack_slide();
    if kstack_slide != 0 {
        KSTACK_BASE_SLIDE.store(kstack_slide, Ordering::Release);
        enable_partial_kaslr(PartialKaslrFeature::KernelStacks);
        // Userspace mmap ASLR is also RNG-dependent; enable when CSPRNG is healthy
        enable_partial_kaslr(PartialKaslrFeature::UserspaceAslr);
    }

    // Step 4: Track Partial KASLR features
    // Heap randomization status is determined during mm::memory::init() (before this runs)
    if mm::memory::heap_randomized() {
        enable_partial_kaslr(PartialKaslrFeature::HeapBase);
    }

    let partial = partial_kaslr_status();

    // Report status
    // Gate KASLR slide, heap base, and kernel section addresses behind
    // debug_assertions. Logging these values in production completely negates KASLR
    // by exposing the exact kernel memory layout to anyone with serial console access.
    klog_always!(
        "  PCID: {}",
        if pcid_enabled {
            "enabled"
        } else {
            "unsupported/disabled"
        }
    );
    #[cfg(debug_assertions)]
    {
        kprintln!(
            "  Text KASLR: {} (slide: 0x{:x}, relocation: {})",
            if randomized { "enabled" } else { "disabled" },
            layout.kaslr_slide,
            if layout.kaslr_slide != 0 {
                "non-zero"
            } else {
                "zero"
            }
        );
    }
    #[cfg(not(debug_assertions))]
    klog_always!(
        "  Text KASLR: {}{}",
        if randomized { "enabled" } else { "disabled" },
        if !randomized && layout.kaslr_slide != 0 {
            " (deterministic availability relocation)"
        } else {
            ""
        }
    );
    // Report Partial KASLR status
    klog_always!(
        "  Partial KASLR: heap={}, kstack={}, user={}",
        if partial.heap_base { "yes" } else { "no" },
        if partial.kernel_stacks { "yes" } else { "no" },
        if partial.userspace_aslr { "yes" } else { "no" }
    );
    #[cfg(debug_assertions)]
    if partial.heap_base {
        kprintln!(
            "    Heap base: 0x{:x} (randomized)",
            mm::memory::heap_base()
        );
    }
    #[cfg(debug_assertions)]
    if partial.kernel_stacks {
        kprintln!(
            "    Kstack slide: 0x{:x} ({} MiB)",
            kstack_slide,
            kstack_slide / (1024 * 1024)
        );
    }
    #[cfg(debug_assertions)]
    kprintln!(
        "  Kernel sections: text={:#x}..{:#x} ({} bytes)",
        layout.text_start,
        layout.text_start + layout.text_size,
        layout.text_size
    );
    klog_always!(
        "  Dual-root mechanism: {}; full KPTI isolation supported",
        if is_kpti_enabled() {
            "enabled"
        } else {
            "disabled"
        }
    );
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_layout_fixed() {
        let layout = KernelLayout::fixed();
        assert_eq!(layout.virt_base, KERNEL_VIRT_BASE);
        assert_eq!(layout.phys_base, KERNEL_PHYS_BASE);
        assert_eq!(layout.kaslr_slide, 0);
        assert!(!layout.is_relocated());
    }

    #[test]
    fn test_kernel_layout_with_slide() {
        let slide = 0x200000; // 2 MiB slide
        let layout = KernelLayout::with_slide(slide);
        // virt_base is always KERNEL_VIRT_BASE regardless of slide
        assert_eq!(layout.virt_base, KERNEL_VIRT_BASE);
        assert_eq!(layout.phys_base, KERNEL_PHYS_BASE + slide);
        assert_eq!(layout.kaslr_slide, slide);
        assert!(layout.is_relocated());
    }

    #[test]
    fn test_boot_randomization_provenance_is_independent_of_slide() {
        let relocated = 0x20_0000;
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                slide: relocated,
                randomized: false,
            }),
            relocated,
        ));
        assert!(boot_randomization_verified(
            Some(BootKaslrState {
                slide: 0,
                randomized: true,
            }),
            0,
        ));
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                slide: relocated,
                randomized: true,
            }),
            relocated + KASLR_SLIDE_GRANULARITY,
        ));
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                slide: 1,
                randomized: true,
            }),
            1,
        ));
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                slide: KASLR_MAX_SLIDE + KASLR_SLIDE_GRANULARITY,
                randomized: true,
            }),
            KASLR_MAX_SLIDE + KASLR_SLIDE_GRANULARITY,
        ));
    }

    #[test]
    fn test_virt_to_phys() {
        let layout = KernelLayout::fixed();
        let virt = KERNEL_VIRT_BASE + 0x1000;
        let phys = layout.virt_to_phys(virt);
        // phys = virt - PHYSICAL_MEMORY_OFFSET (the mapping is 0xffffffff80000000 -> 0x0)
        assert_eq!(phys, Some(0x1000));
    }

    #[test]
    fn test_kpti_context_single() {
        let ctx = KptiContext::single(0x12345000);
        assert_eq!(ctx.user_cr3, ctx.kernel_cr3);
        assert!(!ctx.has_kpti());
    }

    #[test]
    fn test_kpti_context_dual() {
        let ctx = KptiContext::dual(0x12345000, 0x67890000, 1);
        assert_ne!(ctx.user_cr3, ctx.kernel_cr3);
        assert!(ctx.has_kpti());
    }

    #[test]
    fn test_slide_granularity() {
        // Verify constants match bootloader (`bootloader/src/main.rs`).
        assert_eq!(KASLR_SLIDE_GRANULARITY, 64 * 1024); // 64 KiB
        assert_eq!(KASLR_MAX_SLIDE, 512 * 1024 * 1024); // 512 MiB

        // Max slots should be 8192 (512 MiB / 64 KiB)
        let max_slots = KASLR_MAX_SLIDE / KASLR_SLIDE_GRANULARITY;
        assert_eq!(max_slots, 8192);
    }

    #[test]
    fn boot_randomization_verified_accepts_64k_bootloader_slides() {
        // Regression test for #433 (`bootloader-4`): 64 KiB slides generated by
        // the UEFI bootloader (not divisible by 2 MiB) must verify cleanly.
        let slide_64k = 64 * 1024;
        assert!(boot_randomization_verified(
            Some(BootKaslrState {
                randomized: true,
                slide: slide_64k,
            }),
            slide_64k
        ));
        // Unaligned 4 KiB slide must still fail closed.
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                randomized: true,
                slide: 4096,
            }),
            4096
        ));
        // Above KASLR_MAX_SLIDE must fail closed.
        let over_max = KASLR_MAX_SLIDE + slide_64k;
        assert!(!boot_randomization_verified(
            Some(BootKaslrState {
                randomized: true,
                slide: over_max,
            }),
            over_max
        ));
    }

    #[test]
    fn test_pcid_index_and_mask() {
        // Test PCID 0
        let (idx, mask) = pcid_index_and_mask(0);
        assert_eq!(idx, 0);
        assert_eq!(mask, 1);

        // Test PCID 63 (last bit of first word)
        let (idx, mask) = pcid_index_and_mask(63);
        assert_eq!(idx, 0);
        assert_eq!(mask, 1u64 << 63);

        // Test PCID 64 (first bit of second word)
        let (idx, mask) = pcid_index_and_mask(64);
        assert_eq!(idx, 1);
        assert_eq!(mask, 1);

        // Test MAX_PCID (4095)
        let (idx, mask) = pcid_index_and_mask(MAX_PCID);
        assert_eq!(idx, 63); // 4095 / 64 = 63
        assert_eq!(mask, 1u64 << 63); // 4095 % 64 = 63
    }

    #[test]
    fn test_pcid_bitmap_size() {
        // Verify bitmap has enough words for all PCIDs
        assert_eq!(PCID_BITMAP_WORDS, 64); // 4096 bits / 64 bits per word
        assert!(PCID_BITMAP_WORDS * 64 >= (MAX_PCID as usize + 1));
    }

    #[test]
    fn test_pcid_constants() {
        // PCID 0 is reserved
        assert_eq!(MIN_PCID, 1);
        // PCID is a 12-bit field
        assert_eq!(MAX_PCID, 4095);
    }
}
