//! SMP (Symmetric Multi-Processing) Bootstrap Support
//!
//! This module handles AP (Application Processor) bring-up for multi-core systems.
//!
//! # Overview
//!
//! The BSP (Bootstrap Processor) uses this module to:
//! 1. Enumerate available CPUs via ACPI MADT parsing
//! 2. Copy the AP trampoline to low memory
//! 3. Allocate per-AP stacks
//! 4. Send INIT-SIPI-SIPI sequences to wake each AP
//! 5. Wait for APs to signal ready
//!
//! # Security Considerations
//!
//! - Trampoline page is executable only during AP bring-up
//! - All APs inherit BSP's CR4/EFER security settings (SMEP, SMAP, NXE)
//! - Per-CPU stacks are properly isolated
//! - LAPIC ID mapping prevents CPU ID spoofing
//!
//! # Usage
//!
//! ```rust,ignore
//! // After BSP init, bring up APs
//! let num_cpus = arch::smp::start_aps();
//! kprintln!("Brought up {} CPUs", num_cpus);
//! ```

#![allow(dead_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use crate::apic;
use crate::hpet;
use crate::interrupts;
use crate::syscall;
use mm::page_table::recursive_pd;
use spin::Once;
use x86_64::structures::paging::PageTableFlags;

/// Root-registered AP security initialization avoids an
/// arch-to-security crate dependency and fails closed if boot wiring is lost.
static AP_SECURITY_INIT: Once<fn() -> bool> = Once::new();

pub fn register_ap_security_init(callback: fn() -> bool) {
    AP_SECURITY_INIT.call_once(|| callback);
}

// ============================================================================
// Constants
// ============================================================================

/// Physical address where immutable AP trampoline code + GDT is copied
/// (must be < 1MB, page-aligned). Never writable while executable.
const TRAMPOLINE_PHYS: u64 = 0x8000;

/// Separate low-memory 4 KiB page for per-AP mutable `ApTrampolineData`.
/// Keeping data on its own non-executable page lets `TRAMPOLINE_PHYS` (`0x8000`)
/// transition once (`RW+NX` write -> `PML4[511]` RO+NX -> `PML4[0]` R-X ->
/// `PML4[0]` RO+NX) with zero writable alias during AP bring-up.
const TRAMPOLINE_DATA_PHYS: u64 = 0x9000;

/// SIPI vector = physical page number of trampoline
const TRAMPOLINE_VECTOR: u8 = (TRAMPOLINE_PHYS / 0x1000) as u8;

/// Number of 4KB pages for each AP's kernel stack (64 KiB total: 1 unmapped
/// 4 KiB guard page at the bottom + 15 usable pages = 60 KiB, matching BSP's
/// 64 KiB `KERNEL_STACK_SIZE` so AP idle deferred teardown never overflows into
/// an adjacent CPU's stack).
const AP_STACK_PAGES: usize = 16;

/// Number of unmapped 4 KiB guard pages at the bottom of each AP stack.
const AP_STACK_GUARD_PAGES: usize = 1;

/// Guard size in bytes at the bottom of each AP stack.
const AP_STACK_GUARD_SIZE: usize = AP_STACK_GUARD_PAGES * 4096;

/// Total size of each AP's kernel stack allocation (64 KiB, order-4 block).
const AP_STACK_SIZE: usize = AP_STACK_PAGES * 4096;

/// Physical memory offset for high-half linear direct map (`PML4[273]`).
const PHYSICAL_MEMORY_OFFSET: u64 = mm::PHYSICAL_MEMORY_OFFSET;

/// Start of BIOS RSDP search region
const RSDP_SEARCH_START: u64 = 0xE0000;

/// End of BIOS RSDP search region
const RSDP_SEARCH_END: u64 = 0x100000;

/// Maximum CPUs we support
const MAX_CPUS: usize = cpu_local::MAX_CPUS;

/// CR4 bit 17 (PCIDE). Per Intel SDM Vol. 3A §4.10.1, setting CR4.PCIDE=1
/// outside IA-32e mode (`EFER.LMA == 0`) or while `CR3[11:0] != 0` raises
/// `#GP(0)`. The 32-bit protected-mode AP trampoline must clear this bit and
/// let `ap_rust_entry` re-enable it once in 64-bit long mode.
const CR4_PCIDE_BIT: u64 = 1 << 17;

/// Mask IA-32e-only CR4 bits that must not be written by the 32-bit
/// protected-mode AP trampoline before `EFER.LMA == 1`.
#[inline]
const fn trampoline_safe_cr4(bsp_cr4: u64) -> u64 {
    bsp_cr4 & !CR4_PCIDE_BIT
}

/// Strip any active PCID bits (`CR3[11:0]`) from the PML4 physical address
/// passed to the AP trampoline so the AP enters long mode with `CR3[11:0] == 0`
/// (an Intel SDM prerequisite before enabling `CR4.PCIDE` in `ap_rust_entry`).
#[inline]
const fn trampoline_safe_cr3(bsp_cr3: u64) -> u64 {
    bsp_cr3 & !0xFFF
}

/// Whether BSP had `CR4.PCIDE` enabled at SMP bring-up time; APs mirror this
/// in `ap_rust_entry` after entering 64-bit long mode.
static BSP_CR4_PCIDE: AtomicBool = AtomicBool::new(false);

/// Timeout for AP to signal ready (in spin iterations)
const AP_READY_TIMEOUT: usize = 1_000_000;

/// Nominal wall-clock bound for the post-publication AP
/// deferred-drain handshake.
///
/// The BSP-global software tick is not a valid deadline source here: its update
/// depends on a timer interrupt which can be masked or stalled while this wait
/// is in progress. HPET is used when it is initialized; the independent spin
/// ceiling below remains a finite fail-closed fallback when HPET is absent.
const PROCESS_DEFERRED_ACK_TIMEOUT_SECONDS: u64 = 30;
const PROCESS_DEFERRED_ACK_MAX_SPINS: u64 = 250_000_000;

/// Consult the HPET deadline only once per this many spins.
///
/// `ProcessDeferredAckDeadline::expired()` is an MMIO read; performing it on
/// every failed ACK spin serializes the wait loop on uncached MMIO traffic.
/// Batching adds at most `PROCESS_DEFERRED_ACK_HPET_POLL_INTERVAL - 1` spins
/// of deadline-detection latency (microseconds against a 30 s deadline); the
/// independent spin ceiling below is checked every iteration and stays exact.
/// Must be a power of two (used as a mask).
const PROCESS_DEFERRED_ACK_HPET_POLL_INTERVAL: u64 = 1024;

#[derive(Clone, Copy)]
struct ProcessDeferredAckDeadline {
    start: u64,
    ticks: u64,
    counter_64bit: bool,
}

impl ProcessDeferredAckDeadline {
    #[inline]
    fn new() -> Option<Self> {
        let info = hpet::info()?;
        if info.frequency_hz == 0 {
            return None;
        }
        let ticks = (info.frequency_hz as u128)
            .checked_mul(PROCESS_DEFERRED_ACK_TIMEOUT_SECONDS as u128)?
            .min(u64::MAX as u128) as u64;
        if ticks == 0 {
            return None;
        }
        // A 32-bit counter must not be allowed to wrap twice during the
        // nominal deadline, otherwise elapsed-time subtraction is ambiguous.
        if !info.counter_64bit && ticks > u32::MAX as u64 {
            return None;
        }
        let start = hpet::read_main_counter()?;
        Some(Self {
            start,
            ticks,
            counter_64bit: info.counter_64bit,
        })
    }

    #[inline]
    fn expired(self) -> bool {
        let Some(now) = hpet::read_main_counter() else {
            return false;
        };
        let elapsed = if self.counter_64bit {
            now.wrapping_sub(self.start)
        } else {
            (now as u32).wrapping_sub(self.start as u32) as u64
        };
        elapsed >= self.ticks
    }
}

// ============================================================================
// Trampoline Data Structure
// ============================================================================

/// Data structure shared between BSP and AP during bootstrap.
///
/// This is written by BSP and read by AP trampoline code.
/// Located at a fixed offset within the trampoline.
///
/// # R67-2 FIX
///
/// Added `data_claimed` field - the AP sets this to 1 after reading all data,
/// allowing BSP to safely move to the next AP without risking data corruption.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ApTrampolineData {
    /// Physical address of PML4 page table
    pub pml4_phys: u64,
    /// Virtual address of AP stack top
    pub stack_top: u64,
    /// Virtual address of Rust entry point
    pub entry_point: u64,
    /// Logical CPU index (1, 2, 3, ...)
    pub cpu_index: u32,
    /// Hardware LAPIC ID
    pub lapic_id: u32,
    /// EFER MSR value (for NXE, LME, etc.)
    pub efer: u64,
    /// CR4 value (for PAE, SMEP, SMAP, etc.)
    pub cr4: u64,
    /// Address of claim flag - AP writes 1 here after reading data
    pub claim_flag_addr: u64,
}

// ============================================================================
// AP Trampoline Binary
// ============================================================================
//
// This is a hand-assembled AP trampoline that:
// 1. Starts in 16-bit real mode
// 2. Transitions to 32-bit protected mode
// 3. Enables long mode and paging
// 4. Jumps to 64-bit code and calls the Rust entry point
//
// The trampoline places immutable code + GDT at TRAMPOLINE_PHYS (0x8000) and
// per-AP ApTrampolineData on the separate non-executable page TRAMPOLINE_DATA_PHYS (0x9000).

/// Size of the immutable trampoline code + GDT image copied to TRAMPOLINE_PHYS
const TRAMPOLINE_SIZE: usize = 0x100;

/// Offset of claim_flag_addr within ApTrampolineData (byte 48)
const CLAIM_FLAG_ADDR_OFFSET: u8 = 48;

/// Generate the immutable AP trampoline binary (code + GDT only).
/// Returns a fixed-size array that can be copied to `TRAMPOLINE_PHYS` (0x8000)
/// BEFORE that page is transitioned to R-X.
///
/// Layout:
/// - 0x00-0x3F: 16-bit real mode code
/// - 0x40-0x5F: 32-bit protected mode entry + segment setup
/// - 0x60-0x67: GDT pointer (6 bytes + 2 padding)
/// - 0x68-0x6F: Padding
/// - 0x70-0x8F: GDT (4 entries * 8 bytes = 32 bytes)
/// - 0x90-0xBF: 32-bit continuation code (CR4, CR3, EFER, enable paging)
/// - 0xC0-0xFF: 64-bit long mode entry
///
/// `ApTrampolineData` lives separately at `TRAMPOLINE_DATA_PHYS` (0x9000).
fn generate_trampoline() -> [u8; TRAMPOLINE_SIZE] {
    let mut code = [0u8; TRAMPOLINE_SIZE];
    let mut i = 0;

    // ============ 16-bit Real Mode Entry (offset 0x00) ============
    // cli
    code[i] = 0xFA;
    i += 1;
    // cld
    code[i] = 0xFC;
    i += 1;

    // xor ax, ax
    code[i] = 0x31;
    code[i + 1] = 0xC0;
    i += 2;
    // mov ds, ax
    code[i] = 0x8E;
    code[i + 1] = 0xD8;
    i += 2;
    // mov es, ax
    code[i] = 0x8E;
    code[i + 1] = 0xC0;
    i += 2;
    // mov ss, ax
    code[i] = 0x8E;
    code[i + 1] = 0xD0;
    i += 2;

    // Set up stack on the data page: mov sp, 0x9FF0
    code[i] = 0xBC;
    i += 1;
    let sp_addr = (TRAMPOLINE_DATA_PHYS as u16) + 0xFF0;
    code[i] = (sp_addr & 0xFF) as u8;
    i += 1;
    code[i] = ((sp_addr >> 8) & 0xFF) as u8;
    i += 1;

    // lgdt [gdt_ptr] - GDT pointer at offset 0x60
    let gdt_ptr_addr = TRAMPOLINE_PHYS as u16 + 0x60;
    code[i] = 0x0F;
    code[i + 1] = 0x01;
    code[i + 2] = 0x16;
    i += 3;
    code[i] = (gdt_ptr_addr & 0xFF) as u8;
    i += 1;
    code[i] = ((gdt_ptr_addr >> 8) & 0xFF) as u8;
    i += 1;

    // Enable protected mode: mov eax, cr0; or eax, 1; mov cr0, eax
    code[i] = 0x0F;
    code[i + 1] = 0x20;
    code[i + 2] = 0xC0;
    i += 3; // mov eax, cr0
    code[i] = 0x66;
    code[i + 1] = 0x83;
    code[i + 2] = 0xC8;
    code[i + 3] = 0x01;
    i += 4; // or eax, 1
    code[i] = 0x0F;
    code[i + 1] = 0x22;
    code[i + 2] = 0xC0;
    i += 3; // mov cr0, eax

    // Far jump to 32-bit protected mode at offset 0x40
    let pm_entry = TRAMPOLINE_PHYS as u32 + 0x40;
    code[i] = 0x66;
    code[i + 1] = 0xEA;
    i += 2;
    code[i] = (pm_entry & 0xFF) as u8;
    i += 1;
    code[i] = ((pm_entry >> 8) & 0xFF) as u8;
    i += 1;
    code[i] = ((pm_entry >> 16) & 0xFF) as u8;
    i += 1;
    code[i] = ((pm_entry >> 24) & 0xFF) as u8;
    i += 1;
    code[i] = 0x08;
    code[i + 1] = 0x00;
    i += 2; // selector 0x08

    // Pad to offset 0x40
    while i < 0x40 {
        code[i] = 0x90; // nop
        i += 1;
    }

    // ============ 32-bit Protected Mode Entry (offset 0x40) ============
    // Use flat data segments in protected mode. The final per-CPU GDT
    // clears DS/ES/FS/GS in long mode before syscall GS setup.
    code[i] = 0x66;
    code[i + 1] = 0xB8;
    code[i + 2] = 0x10;
    code[i + 3] = 0x00;
    i += 4; // mov ax, 0x10
    code[i] = 0x8E;
    code[i + 1] = 0xD8;
    i += 2; // mov ds, ax
    code[i] = 0x8E;
    code[i + 1] = 0xC0;
    i += 2; // mov es, ax
    code[i] = 0x8E;
    code[i + 1] = 0xD0;
    i += 2; // mov ss, ax
    code[i] = 0x8E;
    code[i + 1] = 0xE0;
    i += 2; // mov fs, ax
    code[i] = 0x8E;
    code[i + 1] = 0xE8;
    i += 2; // mov gs, ax

    // Load EDI with data structure address (on separate non-executable page 0x9000)
    let data_addr = TRAMPOLINE_DATA_PHYS as u32;
    code[i] = 0xBF;
    i += 1; // mov edi, imm32
    code[i] = (data_addr & 0xFF) as u8;
    i += 1;
    code[i] = ((data_addr >> 8) & 0xFF) as u8;
    i += 1;
    code[i] = ((data_addr >> 16) & 0xFF) as u8;
    i += 1;
    code[i] = ((data_addr >> 24) & 0xFF) as u8;
    i += 1;

    // Jump to continuation at offset 0x90 (skip GDT area)
    let current_pos = i + 2;
    let rel_offset = 0x90i32 - current_pos as i32;
    code[i] = 0xEB;
    i += 1; // jmp rel8
    code[i] = rel_offset as u8;
    i += 1;

    // Pad to offset 0x60 (GDT pointer location)
    while i < 0x60 {
        code[i] = 0x90;
        i += 1;
    }

    // ============ GDT Pointer (offset 0x60) ============
    // Limit: 4 entries * 8 bytes - 1 = 31
    code[i] = 0x1F;
    code[i + 1] = 0x00;
    i += 2;
    // Base: GDT at offset 0x70
    let gdt_base = TRAMPOLINE_PHYS as u32 + 0x70;
    code[i] = (gdt_base & 0xFF) as u8;
    i += 1;
    code[i] = ((gdt_base >> 8) & 0xFF) as u8;
    i += 1;
    code[i] = ((gdt_base >> 16) & 0xFF) as u8;
    i += 1;
    code[i] = ((gdt_base >> 24) & 0xFF) as u8;
    i += 1;
    // Padding to 8 bytes
    code[i] = 0x00;
    code[i + 1] = 0x00;
    i += 2;

    // Pad to offset 0x70 (GDT location)
    while i < 0x70 {
        code[i] = 0x00;
        i += 1;
    }

    // ============ GDT (offset 0x70) ============
    // Entry 0: Null descriptor
    for _ in 0..8 {
        code[i] = 0x00;
        i += 1;
    }

    // Entry 1 (selector 0x08): 32-bit code descriptor
    // 0x00CF9B000000FFFF: Base=0, Limit=0xFFFFF, G=1, D/B=1, L=0, P=1, DPL=0, S=1, Type=0xB (Accessed=1)
    // Pre-setting the Accessed bit (bit 0 of the access byte) ensures segment
    // loads never trigger a hardware descriptor write cycle on a read-only
    // W^X trampoline page (Intel SDM Vol. 3A §3.4.5.1).
    code[i] = 0xFF;
    code[i + 1] = 0xFF;
    code[i + 2] = 0x00;
    code[i + 3] = 0x00;
    code[i + 4] = 0x00;
    code[i + 5] = 0x9B;
    code[i + 6] = 0xCF;
    code[i + 7] = 0x00;
    i += 8;

    // Entry 2 (selector 0x10): 32-bit data descriptor
    // 0x00CF93000000FFFF: Base=0, Limit=0xFFFFF, G=1, D/B=1, L=0, P=1, DPL=0, S=1, Type=0x3 (Accessed=1)
    code[i] = 0xFF;
    code[i + 1] = 0xFF;
    code[i + 2] = 0x00;
    code[i + 3] = 0x00;
    code[i + 4] = 0x00;
    code[i + 5] = 0x93;
    code[i + 6] = 0xCF;
    code[i + 7] = 0x00;
    i += 8;

    // Entry 3 (selector 0x18): 64-bit code descriptor
    // 0x00AF9B000000FFFF: Base=0, Limit=0xFFFFF, G=1, D/B=0, L=1, P=1, DPL=0, S=1, Type=0xB (Accessed=1)
    // Real Intel hardware / KVM enforces CR0.WP=1 on GDT Accessed-bit updates
    // during `jmp far 0x18:0x80c0`; with `0x9A` on the read-only trampoline
    // page (memory_hardening.rs), loading CS=0x18 raised `#PF(CR2=0x8088)`.
    code[i] = 0xFF;
    code[i + 1] = 0xFF;
    code[i + 2] = 0x00;
    code[i + 3] = 0x00;
    code[i + 4] = 0x00;
    code[i + 5] = 0x9B;
    code[i + 6] = 0xAF;
    code[i + 7] = 0x00;
    i += 8;

    // GDT ends at 0x70 + 32 = 0x90

    // ============ 32-bit Continuation Code (offset 0x90) ============
    // NOTE: Keep this code minimal! Far jump at end targets 0xC0, only 48 bytes available.

    // Step 1: Load CR4 with PAE enabled
    // mov eax, [edi+40] (cr4 from data structure)
    code[i] = 0x8B;
    code[i + 1] = 0x47;
    code[i + 2] = 40;
    i += 3;
    // or eax, 0xA0 (PAE=bit5, PGE=bit7)
    code[i] = 0x0D;
    i += 1;
    code[i] = 0xA0;
    code[i + 1] = 0x00;
    code[i + 2] = 0x00;
    code[i + 3] = 0x00;
    i += 4;
    // mov cr4, eax
    code[i] = 0x0F;
    code[i + 1] = 0x22;
    code[i + 2] = 0xE0;
    i += 3;

    // Step 2: Load CR3 with PML4 physical address
    // mov eax, [edi] (pml4_phys low 32 bits)
    code[i] = 0x8B;
    code[i + 1] = 0x07;
    i += 2;
    // mov cr3, eax
    code[i] = 0x0F;
    code[i + 1] = 0x22;
    code[i + 2] = 0xD8;
    i += 3;

    // Step 3: Enable long mode in EFER MSR
    // mov ecx, 0xC0000080 (EFER MSR)
    code[i] = 0xB9;
    i += 1;
    code[i] = 0x80;
    code[i + 1] = 0x00;
    code[i + 2] = 0x00;
    code[i + 3] = 0xC0;
    i += 4;
    // mov eax, 0x901 (SCE | LME | NXE)
    code[i] = 0xB8;
    i += 1;
    code[i] = 0x01;
    code[i + 1] = 0x09;
    code[i + 2] = 0x00;
    code[i + 3] = 0x00;
    i += 4;
    // xor edx, edx (high 32 bits = 0)
    code[i] = 0x31;
    code[i + 1] = 0xD2;
    i += 2;
    // wrmsr
    code[i] = 0x0F;
    code[i + 1] = 0x30;
    i += 2;

    // Step 4: Enable paging (activates long mode)
    // mov eax, cr0
    code[i] = 0x0F;
    code[i + 1] = 0x20;
    code[i + 2] = 0xC0;
    i += 3;
    // Or eax, 0x80010001 (PG | WP | PE).
    // The BSP runs ring 0 with CR0.WP=1, so supervisor writes honor the
    // read-only PTE bit (W^X for kernel .text/.rodata, COW pages reached via
    // kernel writes). The prior trampoline enabled only PG|PE (0x80000001),
    // leaving every AP in ring 0 with WP=0 — supervisor write-protection
    // DISABLED for the life of the AP. Setting WP (bit 16) in the SAME CR0 write
    // that sets PG closes the class with zero WP=0 window in long mode: the AP's
    // pre-Rust path only writes RW memory (claim flag, stack; GDT/IDT loads are
    // reads), so an honest write-protect cannot fault the trampoline itself.
    code[i] = 0x0D;
    i += 1;
    code[i] = 0x01;
    code[i + 1] = 0x00;
    code[i + 2] = 0x01;
    code[i + 3] = 0x80;
    i += 4;
    // mov cr0, eax
    code[i] = 0x0F;
    code[i + 1] = 0x22;
    code[i + 2] = 0xC0;
    i += 3;

    // Far jump to 64-bit code at offset 0xC0
    let lm_entry = TRAMPOLINE_PHYS as u32 + 0xC0;
    code[i] = 0xEA;
    i += 1;
    code[i] = (lm_entry & 0xFF) as u8;
    i += 1;
    code[i] = ((lm_entry >> 8) & 0xFF) as u8;
    i += 1;
    code[i] = ((lm_entry >> 16) & 0xFF) as u8;
    i += 1;
    code[i] = ((lm_entry >> 24) & 0xFF) as u8;
    i += 1;
    code[i] = 0x18;
    code[i + 1] = 0x00;
    i += 2; // selector 0x18 (64-bit code)

    // Pad to offset 0xC0
    while i < 0xC0 {
        code[i] = 0x90;
        i += 1;
    }

    // ============ 64-bit Long Mode Entry (offset 0xC0) ============
    // Load RBX with data structure address (identity mapped, RO+NX page 0x9000)
    let data_virt = TRAMPOLINE_DATA_PHYS;
    code[i] = 0x48;
    code[i + 1] = 0xBB;
    i += 2; // mov rbx, imm64
    for shift in (0..8).map(|x| x * 8) {
        code[i] = ((data_virt >> shift) & 0xFF) as u8;
        i += 1;
    }

    // mov rsp, [rbx+8] (stack_top)
    code[i] = 0x48;
    code[i + 1] = 0x8B;
    code[i + 2] = 0x63;
    code[i + 3] = 0x08;
    i += 4;

    // and rsp, -16 (align stack)
    code[i] = 0x48;
    code[i + 1] = 0x83;
    code[i + 2] = 0xE4;
    code[i + 3] = 0xF0;
    i += 4;

    // mov edi, [rbx+24] (cpu_index - first arg)
    code[i] = 0x8B;
    code[i + 1] = 0x7B;
    code[i + 2] = 24;
    i += 3;

    // mov esi, [rbx+28] (lapic_id - second arg)
    code[i] = 0x8B;
    code[i + 1] = 0x73;
    code[i + 2] = 28;
    i += 3;

    // mov rdx, [rbx+8] (stack_top - third arg)
    code[i] = 0x48;
    code[i + 1] = 0x8B;
    code[i + 2] = 0x53;
    code[i + 3] = 0x08;
    i += 4;

    // mov rax, [rbx+16] (entry_point)
    code[i] = 0x48;
    code[i + 1] = 0x8B;
    code[i + 2] = 0x43;
    code[i + 3] = 16;
    i += 4;

    // Pass claim_flag_addr as fourth argument (rcx) so Rust can
    // perform an atomic release store. This ensures proper memory ordering
    // with BSP's acquire load and avoids mixing atomic/non-atomic accesses.
    //
    // mov rcx, [rbx+48] (claim_flag_addr - fourth arg in System V AMD64 ABI)
    code[i] = 0x48;
    code[i + 1] = 0x8B;
    code[i + 2] = 0x4B;
    code[i + 3] = CLAIM_FLAG_ADDR_OFFSET;
    i += 4;

    // call rax
    code[i] = 0xFF;
    code[i + 1] = 0xD0;
    i += 2;

    // Halt loop (shouldn't reach here)
    code[i] = 0xFA;
    i += 1; // cli
    code[i] = 0xF4;
    i += 1; // hlt
    code[i] = 0xEB;
    code[i + 1] = 0xFC; // jmp -2

    code
}

// ============================================================================
// Global State
// ============================================================================

/// Number of APs that have signaled ready
static AP_ONLINE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Flag set by AP trampoline after it has read bootstrap data.
///
/// BSP must wait for this flag before overwriting trampoline data for the next AP.
/// Without this, a slow AP could read the wrong data if BSP times out and moves on.
static AP_DATA_CLAIMED: AtomicU64 = AtomicU64::new(0);

/// BSP-owned admission handshake for the one AP currently using
/// the shared trampoline. Bring-up is serialized, so one state machine is
/// sufficient and prevents a timed-out AP from publishing itself after the
/// scheduler/cpuset topology snapshot has been frozen.
const AP_BOOT_IDLE: u8 = 0;
const AP_BOOT_STARTING: u8 = 1;
const AP_BOOT_READY: u8 = 2;
const AP_BOOT_ACCEPTED: u8 = 3;
const AP_BOOT_REJECTED: u8 = 4;
const AP_BOOT_ONLINE: u8 = 5;
static AP_BOOT_STATE: AtomicU8 = AtomicU8::new(AP_BOOT_IDLE);

/// Flag set when SMP bring-up is complete
static SMP_INIT_DONE: AtomicBool = AtomicBool::new(false);

/// Total number of CPUs (including BSP)
static TOTAL_CPUS: AtomicUsize = AtomicUsize::new(1);

/// Exact post-publication acknowledgement bitmap.
///
/// Bit N is set by logical CPU N only after that AP completes one full
/// process-context deferred drain. The BSP requires exact equality with the
/// authoritative online-CPU mask (minus BSP bit 0) before admitting Ring-3.
static PROCESS_DEFERRED_ACK_MASK: AtomicU64 = AtomicU64::new(0);

/// Physical address of the ACPI RSDP provided by the bootloader
static RSDP_PHYS_ADDR: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Trampoline Page Permissions
// ============================================================================

/// Make the trampoline code page (`TRAMPOLINE_PHYS`, 0x8000) strictly R-X in
/// `PML4[0]` while stripping write permission from its high-half alias in
/// `PML4[511]` (`U55-6`: zero live writable alias during AP bring-up).
///
/// Must be called AFTER copying the immutable trampoline code + GDT to
/// `PHYSICAL_MEMORY_OFFSET + TRAMPOLINE_PHYS`. Fails closed if either `PD[0]`
/// is still a 2 MiB huge page (the bootloader pre-splits `PD[0]` in both
/// `PML4[0]` and `PML4[511]` to 4 KiB leaves).
fn make_trampoline_executable() {
    // Acquire PT_LOCK for consistency with the kernel's documented
    // contract that all page table mutations must be serialized.
    mm::page_table::with_pt_lock(|| unsafe {
        use mm::page_table::recursive_pt;

        let trampoline_pt_idx = (TRAMPOLINE_PHYS / 0x1000) as usize; // 0x8000 / 4096 = 8

        // Step 1: Strip WRITABLE (keep NO_EXECUTE) on BOTH
        // high-half aliases of `TRAMPOLINE_PHYS` — `PML4[511]/PDPT[510]/PD[0]`
        // (kernel image alias) and `PML4[273]/PDPT[0]/PD[0]` (linear direct map)
        // BEFORE granting execute on PML4[0], and flush TLB so no stale writable
        // mapping exists anywhere.
        for &(pml4_idx, pdpt_idx, label) in &[
            (511usize, 510usize, "PML4[511]/PDPT[510]"),
            (mm::DIRECT_MAP_PML4_INDEX, 0usize, "PML4[273]/PDPT[0]"),
        ] {
            let hi_pd = recursive_pd(pml4_idx, pdpt_idx);
            let hi_pd_entry = &hi_pd[0];
            if hi_pd_entry.is_unused() || hi_pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
                panic!(
                    "U55-6: {} PD[0] missing or 2 MiB huge; refusing writable alias on SMP trampoline",
                    label
                );
            }
            let hi_pt = recursive_pt(pml4_idx, pdpt_idx, 0);
            let hi_pte = &mut hi_pt[trampoline_pt_idx];
            if !hi_pte.is_unused() {
                let mut hi_flags = hi_pte.flags();
                hi_flags.remove(PageTableFlags::WRITABLE);
                hi_flags.insert(PageTableFlags::NO_EXECUTE);
                hi_pte.set_addr(hi_pte.addr(), hi_flags);
            }
        }
        mm::tlb_shootdown::flush_all_local();

        // Step 2: Grant R-X (`!WRITABLE`, `!NO_EXECUTE`) ONLY on the single
        // 4 KiB trampoline PTE in PML4[0]/PDPT[0]/PD[0].
        let pd = recursive_pd(0, 0);
        let pd_entry = &mut pd[0];
        if pd_entry.is_unused() || pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
            panic!(
                "U55-6: low-identity PD[0] missing or 2 MiB huge; refusing 2 MiB executable trampoline"
            );
        }

        let pd_flags = pd_entry.flags();
        let pd_addr = pd_entry.addr();
        if pd_flags.contains(PageTableFlags::NO_EXECUTE) {
            let mut new_flags = pd_flags;
            new_flags.remove(PageTableFlags::NO_EXECUTE);
            pd_entry.set_addr(pd_addr, new_flags);
        }

        let pt = recursive_pt(0, 0, 0);
        let pt_entry = &mut pt[trampoline_pt_idx];
        if pt_entry.is_unused() {
            panic!("U55-6: missing low-identity PTE for SMP trampoline");
        }
        let mut new_flags = pt_entry.flags();
        new_flags.remove(PageTableFlags::WRITABLE);
        new_flags.remove(PageTableFlags::NO_EXECUTE);
        pt_entry.set_addr(pt_entry.addr(), new_flags);

        // Use PCID-aware flush instead of raw tlb::flush_all()
        mm::tlb_shootdown::flush_all_local();
        klog_always!(
            "[SMP] Trampoline (4KB page) transitioned RW+NX -> R-X (high-half alias RO+NX)"
        );
    });
}

/// Restore NX bit on the trampoline page after SMP bring-up is complete.
///
/// Re-enables RO+NX on `PML4[0]` `0x8000` (its high-half alias in `PML4[511]`
/// also remains RO+NX).
fn make_trampoline_nonexecutable() {
    // Acquire PT_LOCK for consistency (see make_trampoline_executable).
    mm::page_table::with_pt_lock(|| unsafe {
        use mm::page_table::recursive_pt;

        let pd = recursive_pd(0, 0);
        let pd_entry = &mut pd[0];

        if pd_entry.is_unused() {
            return;
        }

        let pd_flags = pd_entry.flags();
        let pd_addr = pd_entry.addr();
        let is_huge = pd_flags.contains(PageTableFlags::HUGE_PAGE);

        if is_huge {
            if !pd_flags.contains(PageTableFlags::NO_EXECUTE) {
                let mut new_flags = pd_flags;
                new_flags.insert(PageTableFlags::NO_EXECUTE);
                pd_entry.set_addr(pd_addr, new_flags);
            }
        } else {
            let pt = recursive_pt(0, 0, 0);
            let trampoline_pt_idx = (TRAMPOLINE_PHYS / 0x1000) as usize;
            let pt_entry = &mut pt[trampoline_pt_idx];

            if !pt_entry.is_unused() {
                let mut new_flags = pt_entry.flags();
                new_flags.remove(PageTableFlags::WRITABLE);
                new_flags.insert(PageTableFlags::NO_EXECUTE);
                pt_entry.set_addr(pt_entry.addr(), new_flags);
            }
        }

        // + Issue #109 §1.2 (H3): restoring NX on the boot trampoline
        // affects a shared low-identity mapping; broadcast unconditionally to
        // every online CPU regardless of its active CR3 (one-time boot path).
        mm::flush_all_address_spaces();
    });
}

// ============================================================================
// Public API
// ============================================================================

/// Record the ACPI RSDP address provided by the bootloader.
///
/// This must be called before start_aps() for SMP to work on UEFI systems.
pub fn set_rsdp_address(rsdp_phys: u64) {
    RSDP_PHYS_ADDR.store(rsdp_phys, Ordering::Release);
    if rsdp_phys != 0 {
        // I.1 klog containment: Do not leak physical addresses in release builds.
        // Raw RSDP address would defeat KASLR by revealing physical memory layout.
        #[cfg(debug_assertions)]
        kprintln!("[SMP] RSDP address set to 0x{:x}", rsdp_phys);
        #[cfg(not(debug_assertions))]
        klog!(Info, "[SMP] RSDP address configured");
    }
}

/// Return whether every firmware-reported LAPIC identity occurs exactly once.
///
/// The MADT list is bounded by `MAX_CPUS`, so this allocation-free O(n²) check
/// is preferable to introducing a boot-time collection. Duplicate identities
/// must be rejected before INIT/SIPI can target the same AP twice or publish a
/// non-bijective CPU-local mapping.
#[inline]
fn lapic_ids_are_unique(lapic_ids: &[u32]) -> bool {
    lapic_ids
        .iter()
        .enumerate()
        .all(|(index, lapic_id)| !lapic_ids[..index].contains(lapic_id))
}

/// End SMP bring-up for `cpu_local`: choose how every CPU finds its id
/// (C3 repair 2, #90), print the choice, then stop the CPU-0 fallback.
/// Every exit of `start_aps` that ends bring-up goes through here.
fn finish_cpu_local_smp_init() {
    let method = cpu_local::select_identity_method();
    klog_always!("CPU identity lookup: {}", method.name());
    cpu_local::set_smp_init_done();
}

/// Start all Application Processors.
///
/// This function:
/// 1. Enumerates CPUs via ACPI MADT
/// 2. Copies trampoline to low memory
/// 3. Sends INIT-SIPI-SIPI to each AP
/// 4. Waits for each AP to signal ready
///
/// Returns the total number of online CPUs (including BSP).
///
/// # Panics
///
/// Panics if trampoline copy fails or memory allocation fails.
pub fn start_aps() -> usize {
    if SMP_INIT_DONE.load(Ordering::Acquire) {
        return TOTAL_CPUS.load(Ordering::Acquire);
    }

    // Get BSP's LAPIC ID and register BSP CPUID topology for sched_domain.
    let bsp_lapic = unsafe { apic::lapic_id() };
    kernel_core::sched_domain::detect_and_register_current_cpu_topology(0, bsp_lapic);

    // Enumerate all CPU LAPIC IDs
    let all_lapic_ids = enumerate_cpus();

    // Validate the whole topology, not just the BSP entry. A
    // duplicate AP identity would otherwise receive INIT/SIPI twice and later
    // allow a stale reverse LAPIC map to alias KCOV per-CPU state.
    if !lapic_ids_are_unique(&all_lapic_ids) {
        panic!("R187-7: MADT contains duplicate LAPIC identities");
    }

    // The BSP must appear exactly once. If firmware omits it, treating every
    // MADT entry as an AP could send INIT/SIPI to the running BSP and corrupt
    // the one-shot acknowledgement topology.
    if all_lapic_ids.iter().filter(|id| **id == bsp_lapic).count() != 1 {
        panic!("RF180-58: MADT does not contain exactly one BSP LAPIC identity");
    }

    // Filter out BSP to get AP list
    let ap_lapic_ids: Vec<u32> = all_lapic_ids
        .into_iter()
        .filter(|id| *id != bsp_lapic)
        .collect();

    if ap_lapic_ids.is_empty() {
        klog_always!("[SMP] Single-core system detected");
        SMP_INIT_DONE.store(true, Ordering::Release);
        finish_cpu_local_smp_init();
        TOTAL_CPUS.store(1, Ordering::Release);
        return 1;
    }

    klog_always!("[SMP] Found {} AP(s), starting...", ap_lapic_ids.len());

    // Copy immutable trampoline code + GDT while 0x8000 is RW+NX in
    // PML4[511] and RO+NX in PML4[0], THEN transition 0x8000 to R-X in PML4[0]
    // with RO+NX on its PML4[511] alias (zero writable/executable overlap).
    let trampoline = generate_trampoline();
    let trampoline_virt = (PHYSICAL_MEMORY_OFFSET + TRAMPOLINE_PHYS) as *mut u8;
    unsafe {
        ptr::copy_nonoverlapping(trampoline.as_ptr(), trampoline_virt, TRAMPOLINE_SIZE);
    }
    make_trampoline_executable();

    // Read BSP's page table and CPU feature state
    let cr3_phys = read_cr3();
    let cr4 = read_cr4();
    let efer = read_efer();
    let bsp_pcide = (cr4 & CR4_PCIDE_BIT) != 0;
    BSP_CR4_PCIDE.store(bsp_pcide, Ordering::Release);
    let trampoline_cr3 = trampoline_safe_cr3(cr3_phys);
    let trampoline_cr4 = trampoline_safe_cr4(cr4);

    // Use kprintln! (debug-only) instead of klog! (release-active)
    // to prevent leaking BSP CR3 physical address in release builds.
    // CR3 reveals the kernel page table root — critical for KASLR bypass.
    kprintln!(
        "[SMP] BSP CR3=0x{:x} CR4=0x{:x} EFER=0x{:x}",
        cr3_phys,
        cr4,
        efer
    );

    // Pre-allocate all AP stacks and unmap each stack's bottom 4 KiB guard page
    // on the BSP BEFORE sending the first INIT-SIPI-SIPI so shared kernel page
    // tables are never mutated after any AP is online.
    let ap_stack_tops: Vec<u64> = ap_lapic_ids.iter().map(|_| alloc_ap_stack()).collect();

    // Start each AP
    for (i, lapic_id) in ap_lapic_ids.iter().enumerate() {
        let cpu_index = i + 1; // BSP is CPU 0

        // Reset claim flag before setting up this AP's data.
        // The AP will set this to 1 after reading all trampoline data.
        AP_DATA_CLAIMED.store(0, Ordering::Release);
        AP_BOOT_STATE.store(AP_BOOT_STARTING, Ordering::Release);

        // Use the pre-allocated guarded per-AP stack
        let stack_top = ap_stack_tops[i];

        // Fill in trampoline data on the separate non-executable data page (0x9000)
        let data_ptr = (PHYSICAL_MEMORY_OFFSET + TRAMPOLINE_DATA_PHYS) as *mut ApTrampolineData;
        unsafe {
            (*data_ptr).pml4_phys = trampoline_cr3;
            (*data_ptr).stack_top = stack_top;
            (*data_ptr).entry_point = ap_rust_entry as *const () as u64;
            (*data_ptr).cpu_index = cpu_index as u32;
            (*data_ptr).lapic_id = *lapic_id;
            (*data_ptr).efer = efer;
            (*data_ptr).cr4 = trampoline_cr4;
            // Provide address where AP signals it has read all data.
            // We use the virtual address since the AP runs with paging enabled.
            (*data_ptr).claim_flag_addr = &AP_DATA_CLAIMED as *const AtomicU64 as u64;
        }

        // Send INIT-SIPI-SIPI sequence
        klog_always!("[SMP] Waking CPU {} (LAPIC ID {})", cpu_index, lapic_id);

        unsafe {
            // INIT IPI
            apic::send_init_ipi(*lapic_id);
            delay_10ms();

            // First SIPI
            apic::send_sipi(*lapic_id, TRAMPOLINE_VECTOR);
            delay_200us();

            // Second SIPI (per Intel spec)
            apic::send_sipi(*lapic_id, TRAMPOLINE_VECTOR);
        }

        // Wait for AP to claim (read) trampoline data before we can
        // safely overwrite it for the next AP. This prevents data races where
        // a slow AP reads the wrong cpu_index, stack, or lapic_id.
        let mut claim_timeout = AP_READY_TIMEOUT;
        while AP_DATA_CLAIMED.load(Ordering::Acquire) == 0 {
            core::hint::spin_loop();
            claim_timeout -= 1;
            if claim_timeout == 0 {
                // AP did not claim data - it may have failed during 16-bit/32-bit
                // mode before reaching the claim code. We cannot safely continue
                // to the next AP as this AP might still be running and could
                // read corrupted data later.
                klog!(
                    Error,
                    "[SMP] CRITICAL: CPU {} did not claim trampoline data - halting SMP init",
                    cpu_index
                );
                // Even if this AP reaches Rust later, it must lose
                // admission and halt before any online-topology publication.
                AP_BOOT_STATE.store(AP_BOOT_REJECTED, Ordering::Release);
                // Return early with partial CPU count rather than risk data corruption
                let partial_total = cpu_local::num_online_cpus();
                TOTAL_CPUS.store(partial_total, Ordering::Release);
                SMP_INIT_DONE.store(true, Ordering::Release);
                finish_cpu_local_smp_init();
                make_trampoline_nonexecutable();
                return partial_total;
            }
        }

        // wait for the AP to finish all pre-publication initialization,
        // then make an explicit BSP admission decision. A timeout rejects this AP
        // and stops bring-up, preserving a dense online-ID prefix for legacy
        // count-indexed consumers while bitmap consumers remain authoritative.
        let mut timeout = AP_READY_TIMEOUT;
        loop {
            let state = AP_BOOT_STATE.load(Ordering::Acquire);
            if state == AP_BOOT_READY {
                break;
            }
            core::hint::spin_loop();
            timeout -= 1;
            if timeout == 0 {
                match AP_BOOT_STATE.compare_exchange(
                    AP_BOOT_STARTING,
                    AP_BOOT_REJECTED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        klog!(
                            Warn,
                            "[SMP] WARNING: CPU {} failed admission; freezing partial topology",
                            cpu_index
                        );
                        let partial_total = cpu_local::num_online_cpus();
                        TOTAL_CPUS.store(partial_total, Ordering::Release);
                        SMP_INIT_DONE.store(true, Ordering::Release);
                        finish_cpu_local_smp_init();
                        make_trampoline_nonexecutable();
                        return partial_total;
                    }
                    // The AP won the STARTING->READY race at the deadline; it is
                    // fully initialized and may be admitted normally.
                    Err(AP_BOOT_READY) => break,
                    Err(other) => {
                        klog!(
                            Error,
                            "[SMP] CPU {} invalid admission state {}; freezing partial topology",
                            cpu_index,
                            other
                        );
                        AP_BOOT_STATE.store(AP_BOOT_REJECTED, Ordering::Release);
                        let partial_total = cpu_local::num_online_cpus();
                        TOTAL_CPUS.store(partial_total, Ordering::Release);
                        SMP_INIT_DONE.store(true, Ordering::Release);
                        finish_cpu_local_smp_init();
                        make_trampoline_nonexecutable();
                        return partial_total;
                    }
                }
            }
        }

        if AP_BOOT_STATE
            .compare_exchange(
                AP_BOOT_READY,
                AP_BOOT_ACCEPTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            klog!(
                Error,
                "[SMP] CPU {} admission changed before acceptance; freezing partial topology",
                cpu_index
            );
            AP_BOOT_STATE.store(AP_BOOT_REJECTED, Ordering::Release);
            let partial_total = cpu_local::num_online_cpus();
            TOTAL_CPUS.store(partial_total, Ordering::Release);
            SMP_INIT_DONE.store(true, Ordering::Release);
            finish_cpu_local_smp_init();
            make_trampoline_nonexecutable();
            return partial_total;
        }

        // Once accepted, topology publication is a committed transaction. Wait
        // for its Release publication rather than timing out into a late-AP race.
        while AP_BOOT_STATE.load(Ordering::Acquire) != AP_BOOT_ONLINE {
            core::hint::spin_loop();
        }
        debug_assert!(cpu_local::is_cpu_online(cpu_index));
        klog_always!("[SMP] CPU {} online", cpu_index);
    }

    let total = cpu_local::num_online_cpus();
    TOTAL_CPUS.store(total, Ordering::Release);
    SMP_INIT_DONE.store(true, Ordering::Release);
    finish_cpu_local_smp_init();

    // Restore security: make trampoline page non-executable again
    // This is important for W^X policy compliance
    make_trampoline_nonexecutable();

    klog_always!("[SMP] {} CPU(s) online", total);
    total
}

/// Check if SMP initialization is complete.
#[inline]
pub fn smp_initialized() -> bool {
    SMP_INIT_DONE.load(Ordering::Acquire)
}

/// Get total number of online CPUs.
#[inline]
pub fn online_cpus() -> usize {
    TOTAL_CPUS.load(Ordering::Acquire)
}

/// Wait until every online AP has completed one full post-publication
/// process-context deferred-work drain.
///
/// The BSP calls this with interrupts enabled after the readiness
/// Release store and reschedule IPI, but before publishing Ring-3 runnable
/// work. A missing, duplicate-topology, or out-of-range acknowledgement fails
/// closed instead of allowing userspace to race incomplete AP initialization.
pub fn wait_for_process_deferred_acknowledgements() {
    if cpu_local::current_cpu_id() != 0 {
        panic!("RF180-54: only the BSP may wait for AP deferred acknowledgements");
    }
    if !x86_64::instructions::interrupts::are_enabled() {
        panic!("RF180-54: BSP deferred-ack wait requires interrupts enabled");
    }
    if !kernel_core::process_deferred_work_ready() {
        panic!("RF180-54: deferred-ack wait ran before readiness publication");
    }

    let total = online_cpus();
    if total == 0 || total > MAX_CPUS {
        panic!("RF180-54: invalid online CPU count for deferred-ack wait");
    }
    let expected_online_mask = cpu_local::online_cpu_mask();
    if expected_online_mask & 1 == 0 || expected_online_mask.count_ones() as usize != total {
        panic!("RF180-54: inconsistent online CPU topology for deferred-ack wait");
    }
    let expected_ap_mask = expected_online_mask & !1u64;

    // use an independently advancing hardware deadline when
    // available, with the finite spin ceiling below as the fail-closed floor.
    let deadline = ProcessDeferredAckDeadline::new();
    let mut spins = 0u64;
    loop {
        let acknowledged = PROCESS_DEFERRED_ACK_MASK.load(Ordering::Acquire);
        if acknowledged & !expected_ap_mask != 0 {
            panic!("RF180-54: invalid CPU acknowledged the deferred-work gate");
        }
        if acknowledged == expected_ap_mask {
            break;
        }
        spins = spins.saturating_add(1);
        // The spin ceiling is exact (checked every iteration); the
        // HPET MMIO deadline read is batched to every
        // PROCESS_DEFERRED_ACK_HPET_POLL_INTERVAL spins.
        if spins >= PROCESS_DEFERRED_ACK_MAX_SPINS
            || (spins & (PROCESS_DEFERRED_ACK_HPET_POLL_INTERVAL - 1) == 0
                && deadline.map(|value| value.expired()).unwrap_or(false))
        {
            panic!("RF180-58: timed out waiting for AP deferred-work acknowledgements");
        }
        core::hint::spin_loop();
    }

    let ap_count = total - 1;
    // One BSP-owned line replaces concurrent per-AP serial logging, whose byte
    // streams can interleave and corrupt an otherwise successful 4-core gate.
    klog_always!(
        "[SMP] process-deferred gate complete: {}/{} APs acknowledged",
        ap_count,
        ap_count
    );
}

// ============================================================================
// AP Entry Point
// ============================================================================

#[inline(never)]
fn halt_rejected_ap() -> ! {
    loop {
        unsafe {
            core::arch::asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

/// Rust entry point for Application Processors.
///
/// Called from the AP trampoline after switching to long mode.
/// At this point:
/// - Running in 64-bit mode with paging enabled
/// - Using per-AP stack from BSP
/// - Sharing page tables with BSP
///
/// # Arguments
///
/// * `cpu_index` - Logical CPU index (1, 2, 3, ...)
/// * `lapic_id` - Hardware LAPIC ID
/// * `stack_top` - Virtual address of stack top
/// * `claim_flag_addr` - Kernel virtual address of AP_DATA_CLAIMED atomic
///
/// # Safety
///
/// This is called from assembly and must never return.
#[no_mangle]
pub extern "C" fn ap_rust_entry(
    cpu_index: u64,
    lapic_id: u64,
    stack_top: u64,
    claim_flag_addr: u64,
) -> ! {
    // Signal BSP that we have read all trampoline data BEFORE
    // any other initialization. This allows BSP to safely reuse the
    // trampoline buffer for the next AP. Use atomic Release store to
    // ensure all our reads of trampoline data are visible.
    //
    // SAFETY: claim_flag_addr is a valid pointer to AP_DATA_CLAIMED static,
    // passed from BSP via trampoline data. We're in long mode with the same
    // page tables as BSP, so the kernel virtual address is valid.
    unsafe {
        let claim_flag = claim_flag_addr as *const AtomicU64;
        (*claim_flag).store(1, Ordering::Release);
    }

    let cpu_idx = cpu_index as usize;

    // Synchronize this AP's hardware LAPIC mode (x2APIC vs xAPIC) with the BSP
    // BEFORE reading `apic::lapic_id()` or loading an IDT whose handlers may
    // call `cpu_local::current_cpu_id()`.
    if !unsafe { apic::enable_x2apic_for_ap_if_active() } {
        klog!(
            Error,
            "[SMP] SECURITY: CPU {} does not support BSP x2APIC mode - halting AP",
            cpu_idx
        );
        let _ = AP_BOOT_STATE.compare_exchange(
            AP_BOOT_STARTING,
            AP_BOOT_REJECTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        halt_rejected_ap();
    }

    // Verify hardware LAPIC ID matches trampoline data
    // Prevents CPU spoofing via malformed MADT or misrouted SIPI
    let lapic_expected = lapic_id as u32;
    let lapic_actual = unsafe { apic::lapic_id() };
    if lapic_actual != lapic_expected {
        klog!(
            Error,
            "[SMP] SECURITY: LAPIC ID mismatch (expected {}, found {}) - halting AP",
            lapic_expected,
            lapic_actual
        );
        // Critical security violation - halt this AP permanently
        loop {
            unsafe {
                core::arch::asm!("cli; hlt", options(nomem, nostack));
            }
        }
    }
    let lapic = lapic_actual;

    // CRITICAL: Load the kernel GDT first!
    // The AP is currently using the trampoline's minimal GDT which has:
    // - Wrong segment selectors (0x08/0x10/0x18 vs kernel's layout)
    // - No TSS (required for interrupt handling)
    // This must be done before any other initialization that might trigger interrupts.
    //
    // Install this CPU's fallback RSP0 and dedicated IST stacks. Loading
    // null FS/GS selectors here must precede init_syscall_percpu below.
    unsafe {
        crate::gdt::init_for_ap(cpu_idx, stack_top);
    }

    // Register CPU in LAPIC ID map and discover CPUID SMT/Core/LLC topology.
    cpu_local::register_cpu_id(cpu_idx, lapic);
    kernel_core::sched_domain::detect_and_register_current_cpu_topology(cpu_idx, lapic);

    // Load the IDT (shared with BSP)
    unsafe {
        interrupts::load_idt_for_ap();
    }

    // Synchronize CR0/CR4.OSXSAVE and per-CPU XCR0 with BSP before enabling interrupts.
    crate::context_switch::init_fpu_for_ap();

    // Initialize this AP's LAPIC (with LINT0 masked - only BSP has 8259 PIC)
    unsafe {
        apic::init_lapic_for_ap();
    }

    // Initialize per-CPU data
    cpu_local::init_ap(
        cpu_idx,
        lapic,
        stack_top as usize,
        stack_top as usize, // IRQ stack (same for now)
        stack_top as usize, // Syscall stack (same for now)
    );
    kernel_core::force_init_resched_locals();

    // Real-hardware / KVM parity: the 32-bit protected-mode trampoline masks
    // CR4.PCIDE because Intel SDM Vol. 3A §4.10.1 forbids setting PCIDE while
    // EFER.LMA == 0. Now that this AP is in 64-bit IA-32e mode with CR3[11:0]
    // == 0 (ensured by `trampoline_safe_cr3`), mirror BSP's CR4.PCIDE before
    // enabling interrupts or joining TLB shootdowns.
    if BSP_CR4_PCIDE.load(Ordering::Acquire) {
        use x86_64::registers::control::{Cr3, Cr4, Cr4Flags};
        let (_, raw_cr3_low) = Cr3::read_raw();
        let cr3_pcid = raw_cr3_low & 0x0FFF;
        let pcid_supported = (unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 17)) != 0;
        if cr3_pcid != 0 || !pcid_supported {
            klog!(
                Error,
                "[SMP] SECURITY: CPU {} cannot enable CR4.PCIDE (cr3_pcid=0x{:x}, supported={}) - halting AP",
                cpu_idx,
                cr3_pcid,
                pcid_supported
            );
            let _ = AP_BOOT_STATE.compare_exchange(
                AP_BOOT_STARTING,
                AP_BOOT_REJECTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            halt_rejected_ap();
        }
        let mut ap_cr4 = Cr4::read();
        if !ap_cr4.contains(Cr4Flags::PCID) {
            ap_cr4.insert(Cr4Flags::PCID);
            unsafe { Cr4::write(ap_cr4) };
        }
    }

    // Issue #109 §4.2: fail-closed verify this AP matches BSP's latched SMAP
    // state and enforces CR0.WP=1 before enabling interrupts or accepting user
    // tasks (hardware usercopy relies on both CR0.WP and CR4.SMAP).
    {
        use x86_64::registers::control::{Cr0, Cr0Flags, Cr4, Cr4Flags};
        let cr4_hw = Cr4::read();
        let smap_hw = cr4_hw.contains(Cr4Flags::SUPERVISOR_MODE_ACCESS_PREVENTION);
        let pcide_hw = cr4_hw.contains(Cr4Flags::PCID);
        let wp_hw = Cr0::read().contains(Cr0Flags::WRITE_PROTECT);
        let pcide_expected = BSP_CR4_PCIDE.load(Ordering::Acquire);
        if smap_hw != kernel_core::smap_enabled_cached() || pcide_hw != pcide_expected || !wp_hw {
            klog!(
                Error,
                "[SMP] SECURITY: CPU {} CR4/CR0 mismatch (smap={} expected={}, pcide={} expected={}, wp={}) - halting AP",
                cpu_idx,
                smap_hw,
                kernel_core::smap_enabled_cached(),
                pcide_hw,
                pcide_expected,
                wp_hw
            );
            let _ = AP_BOOT_STATE.compare_exchange(
                AP_BOOT_STARTING,
                AP_BOOT_REJECTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            halt_rejected_ap();
        }
    }

    // Program this AP's per-CPU SYSCALL/SYSRET MSRs
    // (STAR/LSTAR/SFMASK + EFER.SCE). These are per-CPU MSRs at reset values on a
    // freshly-started AP; the BSP-only call in main.rs never reached this CPU, so
    // a `syscall` on a user task migrated here would otherwise transfer to RIP 0
    // in ring 0. The GDT is already loaded for this AP (init_for_ap above), which
    // is the documented precondition. Must precede init_syscall_percpu (matching
    // the BSP order in main.rs: init_syscall_msr then init_syscall_percpu).
    //
    // Initialize per-CPU syscall metadata and GS base for this AP
    unsafe {
        syscall::init_syscall_msr(syscall::syscall_entry_stub as *const () as u64);
        syscall::init_syscall_percpu(cpu_idx);
    }

    // Initialize Spectre mitigations for this AP
    // (IBRS, STIBP, SSBD, IBPB predictor flush). Each AP must program its own
    // per-CPU MSRs (IA32_SPEC_CTRL, IA32_PRED_CMD) — the BSP's init_cpu() call
    // in main.rs only affected the BSP. Must be called after GDT/IDT/LAPIC init
    // but before enabling interrupts.
    let security_init = AP_SECURITY_INIT
        .get()
        .copied()
        .expect("per-AP security initialization callback not registered");
    // Do not advertise an AP whose local mitigation
    // MSRs cannot meet the BSP-published Spectre floor. Prefer clean rejection
    // (halt before IRQ/online/shootdown publication) over panic-on-AP — panic
    // can race BSP admission and is harder to observe on serial.
    if !security_init() {
        klog!(
            Warn,
            "[SMP] CPU {} cannot meet BSP Spectre mitigation floor; halting AP",
            cpu_idx
        );
        // Ensure BSP does not wait forever if we lost the STARTING→READY race
        // window; mark rejected if still STARTING, then halt without publishing.
        let _ = AP_BOOT_STATE.compare_exchange(
            AP_BOOT_STARTING,
            AP_BOOT_REJECTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        halt_rejected_ap();
    }

    // C3 repair 2 (#90): publish this CPU's id in IA32_TSC_AUX and check it
    // against the LAPIC, before READY: the BSP selects the lookup method only
    // after every admitted CPU has published. A mismatch panics here.
    cpu_local::publish_identity(cpu_idx);
    // Issue #109 §2.1: publish this AP's GS-base per-CPU identity (gs:[80] / gs:[88])
    // after both PER_CPU_DATA[cpu_idx] and SYSCALL_PERCPU[cpu_idx] are live.
    syscall::publish_gs_percpu_identity(cpu_idx);

    // Finishing initialization is not permission to publish.
    // The BSP either accepts this exact serialized bring-up attempt or rejects
    // it on timeout. A rejected/late AP halts before enabling interrupts,
    // registering for shootdowns, or changing the authoritative online mask.
    match AP_BOOT_STATE.compare_exchange(
        AP_BOOT_STARTING,
        AP_BOOT_READY,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => {}
        Err(AP_BOOT_REJECTED) => halt_rejected_ap(),
        Err(other) => {
            klog!(
                Error,
                "[SMP] CPU {} observed invalid admission state {}; halting",
                cpu_idx,
                other
            );
            halt_rejected_ap();
        }
    }

    loop {
        match AP_BOOT_STATE.load(Ordering::Acquire) {
            AP_BOOT_ACCEPTED => break,
            AP_BOOT_REJECTED => halt_rejected_ap(),
            _ => core::hint::spin_loop(),
        }
    }

    // Issue #109 §1.2 (H2): publish this AP's active BOOT_CR3 with IF=0
    // strictly before enabling interrupts and publishing the CPU in the
    // authoritative online mask. Combined with the SeqCst target scan, no
    // online AP starts in the untracked `0` state.
    mm::tlb_shootdown::track_current_cr3();

    // Enable interrupts BEFORE advertising this CPU as online.
    //
    // Critical for TLB shootdown correctness: If we mark ourselves online while
    // interrupts are disabled, other CPUs will include us in TLB shootdown targets
    // but we cannot receive or ACK the IPI. This causes either:
    // - Shootdown timeout leading to stale TLB entries on this CPU
    // - Deadlock if the requester blocks waiting for our ACK
    //
    // By enabling interrupts first, we guarantee that once we appear in the
    // authoritative cpu_local online mask, we can immediately service any IPIs
    // sent to us.
    //
    // Note: The IDT and LAPIC are already initialized above, so it's safe to
    // receive interrupts at this point.
    x86_64::instructions::interrupts::enable();

    // Publish one authoritative registered-and-online topology state.
    // The TLB compatibility entry point delegates to cpu_local's serialized
    // lifecycle transaction; IPI, TLB, scheduler, and KCOV all read that same
    // mask. Publication occurs only after this AP can service interrupts.
    mm::tlb_shootdown::register_cpu_online();
    debug_assert!(cpu_local::is_cpu_online(cpu_idx));
    debug_assert_eq!(
        mm::tlb_shootdown::online_cpu_count() as usize,
        cpu_local::num_online_cpus()
    );

    // Signal that we're online
    AP_ONLINE_COUNT.fetch_add(1, Ordering::Release);
    AP_BOOT_STATE.store(AP_BOOT_ONLINE, Ordering::Release);

    // Enter scheduler-aware idle loop instead of dead HLT loop
    // This allows APs to participate in scheduling and receive work via IPIs
    ap_idle_loop();
}

/// Scheduler-aware idle path for APs.
///
/// Race-free idle loop.
///
/// The original implementation had a race condition:
/// 1. Complete the IRQ-enabled deferred drain, then check `need_resched`.
/// 2. [IPI arrives, sets need_resched=true, handler runs and returns]
/// 3. sti; hlt executes -> CPU halts with work pending!
///
/// Fix: keep the full drain IRQ-enabled, then disable interrupts only for the
/// `need_resched`/readiness recheck and atomic sti;hlt arming window. On x86,
/// STI enables interrupts starting with the NEXT instruction, so any pending
/// interrupt wakes from HLT immediately.
///
/// This enables true SMP scheduling where all CPUs participate in running
/// user processes, not just the BSP.
/// Issue #109 §1.2: one-shot AP test probe rendezvous for SMP runtime tests.
static AP_TEST_PROBE_TARGET_CPU: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(usize::MAX);
static AP_TEST_PROBE_FN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Register (or clear) a one-shot probe closure to run on `target_cpu` in
/// `ap_idle_loop` with interrupts enabled. Intended exclusively for boot-time
/// SMP runtime tests (e.g., targeted TLB shootdown negative control).
///
/// When clearing (`func == None`), returns `true` if the pending probe for
/// `target_cpu` was cancelled before the AP claimed it (and `false` if the AP
/// had already claimed it or none was pending).
pub fn set_ap_test_probe(target_cpu: usize, func: Option<fn()>) -> bool {
    match func {
        Some(f) => {
            AP_TEST_PROBE_FN.store(f as usize, Ordering::Release);
            AP_TEST_PROBE_TARGET_CPU.store(target_cpu, Ordering::Release);
            true
        }
        None => {
            let cancelled = AP_TEST_PROBE_TARGET_CPU
                .compare_exchange(target_cpu, usize::MAX, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
            AP_TEST_PROBE_FN.store(0, Ordering::Release);
            cancelled
        }
    }
}

fn run_ap_test_probe_if_targeted(this_cpu: usize) {
    if AP_TEST_PROBE_TARGET_CPU.load(Ordering::Acquire) == this_cpu {
        let fn_addr = AP_TEST_PROBE_FN.load(Ordering::Acquire);
        if fn_addr != 0
            && AP_TEST_PROBE_TARGET_CPU
                .compare_exchange(this_cpu, usize::MAX, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            // SAFETY: `fn_addr` was stored from a real `fn()` in `set_ap_test_probe`.
            let probe: fn() = unsafe { core::mem::transmute(fn_addr) };
            probe();
        }
    }
}

/// Optional idle-loop background work callback (e.g. parallel audit HMAC batch
/// draining on idle APs without stealing time from busy user tasks).
static IDLE_BG_WORK_PENDING_CB: spin::Once<fn() -> bool> = spin::Once::new();
static IDLE_BG_WORK_RUN_CB: spin::Once<fn()> = spin::Once::new();

pub fn register_idle_background_work(pending: fn() -> bool, run: fn()) {
    IDLE_BG_WORK_PENDING_CB.call_once(|| pending);
    IDLE_BG_WORK_RUN_CB.call_once(|| run);
}

#[inline(always)]
fn idle_bg_work_pending() -> bool {
    IDLE_BG_WORK_PENDING_CB.get().is_some_and(|cb| cb())
}

#[inline(always)]
fn run_idle_bg_work_if_pending() {
    if idle_bg_work_pending() {
        if let Some(&run) = IDLE_BG_WORK_RUN_CB.get() {
            run();
        }
    }
}

/// Wake an idle peer CPU (excluding `self_cpu`) via reschedule IPI so it can
/// service registered idle background work (e.g. audit batch drain).
/// Returns `true` iff an idle peer CPU was found and kicked.
pub fn kick_idle_peer_for_background_work(self_cpu: usize) -> bool {
    if let Some(peer) = cpu_local::pick_idle_helper_peer(self_cpu) {
        crate::ipi::send_ipi(peer, crate::ipi::IpiType::Reschedule);
        true
    } else {
        false
    }
}

#[inline(always)]
pub fn mark_current_cpu_idle_helper() -> usize {
    let cpu = cpu_local::current_cpu_id();
    cpu_local::mark_cpu_idle_helper(cpu);
    cpu
}

#[inline(always)]
pub fn clear_cpu_idle_helper(cpu: usize) {
    cpu_local::clear_cpu_idle_helper(cpu);
}

fn ap_idle_loop() -> ! {
    let mut process_deferred_ready_acknowledged = false;
    loop {
        // Run the full deferred-work drain with
        // interrupts ENABLED. reschedule_if_needed() is NOT a lightweight check
        // — it is the system's process-context deferred-work flush: blocking
        // Level-8 TCP-timer teardown (sockets/tcp_conns), the J2-8 Level-5
        // CGROUP_REGISTRY port-uncharge (drain_deferred_port_uncharges ->
        // uncharge_ports -> lookup_cgroup), stdin/irq-terminate drains,
        // rcu::poll, and a context-switch callback. Running it with IRQs masked
        // (the prior `disable()` then `reschedule_if_needed()`) could block on
        // an L8/L5 lock held by another CPU with IRQs off, stalling timer /
        // TLB-shootdown / reschedule / halt IPIs on this AP (unbounded IRQ
        // latency / cross-CPU stall), and made the scheduler_hook L5
        // "never IRQ-adjacent" contract false. The BSP idle loop (main.rs) has
        // run this identical drain IRQs-ON since R98-3; this brings the AP to
        // parity.
        //
        // R70-1 is preserved: that idle race only requires the need_resched
        // CHECK + the sti;hlt arming to be atomic w.r.t. IPIs — NOT the drain —
        // so we disable IRQs ONLY across that narrow window below. The leading
        // enable() also covers the `continue` branch so the loop never re-enters
        // with IRQs left disabled.
        x86_64::instructions::interrupts::enable();

        let this_cpu = cpu_local::current_cpu_id();
        run_ap_test_probe_if_targeted(this_cpu);

        // C3 repair 3 (#90): this CPU's wait sequence before the pass. A wake
        // of a task in this CPU's queue after this point either moves it, so
        // the halt below is not taken, or finds this CPU halted and kicks it.
        let snapshot = kernel_core::wait_kick::snapshot();

        // APs are published before the BSP initializes the
        // scheduler and the complete process-deferred-work dependency graph.
        // Until the BSP's Release publication, this loop may only service
        // interrupts and use the race-free sti;hlt path below; callback,
        // network, cgroup, and scheduler publication is not yet complete.
        let process_deferred_ready = kernel_core::process_deferred_work_ready();
        if process_deferred_ready {
            // Drain deferred work + consume reschedule requests in true process
            // context (IRQs on), exactly as the BSP idle loop and syscall return do.
            if !process_deferred_ready_acknowledged {
                // Publish this CPU's exact bit after the full drain,
                // but before the scheduler callback can context-switch and
                // prevent this frame from returning. The BSP admits Ring-3 work
                // only after every online AP bit is present.
                kernel_core::reschedule_if_needed_with_post_drain(
                    acknowledge_process_deferred_work,
                );
                process_deferred_ready_acknowledged = true;
            } else {
                kernel_core::reschedule_if_needed();
            }
        }

        #[cfg(feature = "namespace_probe")]
        if process_deferred_ready {
            kernel_core::namespace_probe::step();
        }

        // Narrow race-free window. `halt_until_event` masks IRQs
        // only for its checks and arms the halt with `sti; hlt`, so no IPI can
        // slip in between: one that arrives is held pending across STI and
        // ends the HLT at once. It returns without halting when a wake was
        // published for this CPU's queue since the snapshot (C3 repair 3) or
        // the check below finds work; the loop then runs again.
        if process_deferred_ready {
            run_idle_bg_work_if_pending();
            cpu_local::mark_cpu_idle_helper(this_cpu);
            kernel_core::wait_kick::halt_until_event(
                snapshot,
                kernel_core::wait_kick::HaltSite::Idle,
                || {
                    cpu_local::current_cpu().need_resched.load(Ordering::SeqCst)
                        || idle_bg_work_pending()
                        || AP_TEST_PROBE_TARGET_CPU.load(Ordering::SeqCst) == this_cpu
                },
            );
            cpu_local::clear_cpu_idle_helper(this_cpu);
        } else {
            // close the publication-to-halt race. If readiness
            // became visible after the IRQ-enabled check above, loop back
            // before HLT so the full drain runs with interrupts enabled. If
            // publication happens after this check, the BSP's post-publication
            // reschedule IPI is held pending across sti;hlt and wakes this CPU.
            kernel_core::wait_kick::halt_until_event(
                snapshot,
                kernel_core::wait_kick::HaltSite::Idle,
                || {
                    kernel_core::process_deferred_work_ready()
                        || AP_TEST_PROBE_TARGET_CPU.load(Ordering::SeqCst) == this_cpu
                },
            );
        }
    }
}

/// Publish one AP's post-publication deferred-drain completion.
fn acknowledge_process_deferred_work() {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id == 0 || cpu_id >= MAX_CPUS || !cpu_local::is_cpu_online(cpu_id) {
        panic!("RF180-54: invalid AP deferred-work acknowledgement");
    }
    PROCESS_DEFERRED_ACK_MASK.fetch_or(1u64 << cpu_id, Ordering::Release);
}

// ============================================================================
// Stack Allocation
// ============================================================================

/// Allocate a guarded stack for an AP inside the KPTI entry-island window (`PML4[511]/PDPT[510]`).
///
/// Allocates `AP_STACK_PAGES` (64 KiB) contiguous pages below 1 GiB, unmaps the
/// bottom `AP_STACK_GUARD_SIZE` (4 KiB) guard page in the kernel page tables
/// before any AP boots, and zeroes the usable 60 KiB stack body.
///
/// Returns the virtual address of the stack top (highest address).
fn alloc_ap_stack() -> u64 {
    use x86_64::structures::paging::{Page, Size4KiB};
    use x86_64::VirtAddr;

    // AP bootstrap/idle stacks MUST reside inside the KPTI entry
    // island (`PML4[511]/PDPT[510]`, `KERNEL_VIRT_BASE + [0, 1 GiB)`) because
    // an AP executes `mov cr3, user_cr3` during Ring-3 transitions while the
    // general linear direct map (`PML4[273]`) is unmapped in user KPTI roots.
    let frame = mm::buddy_allocator::alloc_physical_pages_below(
        AP_STACK_PAGES,
        mm::DEFAULT_DIRECT_MAP_LIMIT,
    )
    .expect("[SMP] Failed to allocate AP stack inside KPTI entry-island window (<1 GiB)");

    let phys = frame.start_address().as_u64();
    assert!(
        phys.checked_add(AP_STACK_SIZE as u64)
            .is_some_and(|end| end <= mm::DEFAULT_DIRECT_MAP_LIMIT),
        "[SMP] AP stack frame outside <1 GiB KPTI entry-island window"
    );

    let virt = mm::KERNEL_VIRT_BASE + phys;
    let guard_va = VirtAddr::new(virt);
    let usable_va = virt + AP_STACK_GUARD_SIZE as u64;
    let usable_bytes = AP_STACK_SIZE - AP_STACK_GUARD_SIZE;

    // Demote any enclosing 2 MiB leaf and unmap the bottom 4 KiB guard page
    // so an AP stack overflow traps immediately into #PF/#DF (IST) instead of
    // silently overwriting an adjacent CPU's AP stack.
    let mut frame_allocator = mm::memory::FrameAllocator::new();
    unsafe {
        mm::page_table::ensure_pte_range(guard_va, AP_STACK_GUARD_SIZE, &mut frame_allocator)
            .unwrap_or_else(|error| {
                panic!(
                    "[SMP] Failed to demote AP stack guard page {:#x}: {:?}",
                    virt, error
                )
            });
        mm::page_table::with_kernel_manager(VirtAddr::new(0), |manager| {
            let guard_page = Page::<Size4KiB>::containing_address(guard_va);
            manager.unmap_page(guard_page).unwrap_or_else(|error| {
                panic!(
                    "[SMP] Failed to unmap AP stack guard page {:#x}: {:?}",
                    virt, error
                )
            });
            assert!(
                manager.translate_addr(guard_va).is_none(),
                "[SMP] AP stack guard page remained mapped at {:#x}",
                virt
            );
            assert!(
                manager.translate_addr(VirtAddr::new(usable_va)).is_some(),
                "[SMP] AP stack usable body unexpectedly unmapped at {:#x}",
                usable_va
            );
        });
    }

    unsafe {
        ptr::write_bytes(usable_va as *mut u8, 0, usable_bytes);
    }

    // Return stack top (highest address), 16-byte aligned
    (virt + AP_STACK_SIZE as u64) & !0xFu64
}

// ============================================================================
// CPU Enumeration
// ============================================================================

/// Enumerate all CPUs in the system.
///
/// Tries ACPI MADT first, falls back to BSP-only if parsing fails.
fn enumerate_cpus() -> Vec<u32> {
    // Try ACPI MADT parsing
    if let Some(ids) = unsafe { parse_madt() } {
        return ids;
    }

    // Fallback: BSP only
    klog_always!("[SMP] MADT missing or invalid, single-core fallback");
    vec![unsafe { apic::lapic_id() }]
}

// ============================================================================
// ACPI Parsing
// ============================================================================

/// RSDP v1 structure (ACPI 1.0)
#[repr(C, packed)]
struct RsdpV1 {
    signature: [u8; 8],
    checksum: u8,
    oemid: [u8; 6],
    revision: u8,
    rsdt_address: u32,
}

/// RSDP v2 structure (ACPI 2.0+)
#[repr(C, packed)]
struct RsdpV2 {
    v1: RsdpV1,
    length: u32,
    xsdt_address: u64,
    extended_checksum: u8,
    reserved: [u8; 3],
}

/// ACPI SDT header
///
/// HPET: Made pub(crate) so hpet.rs can access ACPI table parsing.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(crate) struct SdtHeader {
    pub signature: [u8; 4],
    pub length: u32,
    pub revision: u8,
    pub checksum: u8,
    pub oemid: [u8; 6],
    pub oemtableid: [u8; 8],
    pub oem_revision: u32,
    pub creator_id: u32,
    pub creator_rev: u32,
}

/// MADT header
#[repr(C, packed)]
struct Madt {
    header: SdtHeader,
    lapic_address: u32,
    flags: u32,
}

/// Parse MADT to get list of LAPIC IDs.
unsafe fn parse_madt() -> Option<Vec<u32>> {
    // Find RSDP
    let (rsdt_phys, xsdt_phys) = find_rsdp()?;

    // Find MADT in XSDT or RSDT
    let madt_phys = if xsdt_phys != 0 {
        find_table_xsdt(xsdt_phys, b"APIC").or_else(|| find_table_rsdt(rsdt_phys, b"APIC"))
    } else {
        find_table_rsdt(rsdt_phys, b"APIC")
    }?;

    // Validate MADT header
    let header = read_sdt_header(madt_phys)?;
    let total_len = header.length as usize;
    // Bound the firmware length before reading the table.
    if total_len > MAX_ACPI_CHILD_TABLE_BYTES {
        klog_always!(
            "[SMP] rejecting oversized MADT (length={}, cap={})",
            total_len,
            MAX_ACPI_CHILD_TABLE_BYTES
        );
        return None;
    }
    let table = phys_slice(madt_phys, total_len)?;

    if !validate_checksum(table) {
        return None;
    }

    parse_madt_entries(table, cpu_local::x2apic_active())
}

/// Walk a checksum-validated MADT without accessing physical memory.
fn parse_madt_entries(table: &[u8], x2apic: bool) -> Option<Vec<u32>> {
    let total_len = table.len();
    if total_len < core::mem::size_of::<Madt>() {
        return None;
    }

    // Parse MADT entries
    let mut ids = Vec::new();
    ids.try_reserve_exact(MAX_CPUS).ok()?;
    let mut offset = core::mem::size_of::<Madt>();

    while offset + 2 <= total_len {
        let entry_type = table[offset];
        let entry_len = table[offset + 1] as usize;

        if entry_len < 2 || offset + entry_len > total_len {
            // A structurally malformed entry invalidates the whole
            // table. Accepting the valid prefix would silently start fewer
            // APs from a corrupt MADT; fail closed to BSP-only enumeration,
            // matching the RF180-58 duplicate/over-capacity polarity.
            klog_always!(
                "[SMP] rejecting malformed MADT entry (type={}, len={}, offset={}, total={})",
                entry_type,
                entry_len,
                offset,
                total_len
            );
            return None;
        }

        // ACPI 6.5 §5.2.12.2 and §5.2.12.12. Type 0 always uses the
        // byte-sized ID space. ID 255 is unicast only in a Type 9 record.
        let entry = &table[offset..offset + entry_len];
        offset += entry_len;
        let (apic_id, flags) = match entry_type {
            0 => {
                let pla = entry.first_chunk::<8>()?;
                (u32::from(pla[3]), pla[4])
            }
            9 if x2apic => {
                let pla = entry.first_chunk::<16>()?;
                (u32::from_le_bytes(pla[4..8].try_into().ok()?), pla[8])
            }
            _ => continue,
        };
        // Only enabled processors participate in the online topology.
        // ACPI firmware may emit disabled placeholder entries (flags & 1 == 0)
        // carrying 0xFF (Type 0) or 0xFFFFFFFF (Type 9); skip them before
        // validating unicast IDs so empty sockets do not reject the whole MADT.
        if flags & 1 == 0 {
            continue;
        }
        if !cpu_local::is_unicast_lapic_id(apic_id, entry_type == 9) {
            klog_always!(
                "[SMP] rejecting MADT broadcast ID (type={}, id={})",
                entry_type,
                apic_id
            );
            return None;
        }

        if ids.len() >= MAX_CPUS || ids.contains(&apic_id) {
            // Reject the entire table. A partial topology could cause
            // duplicate INIT/SIPI or leave a deferred acknowledgement pending.
            klog_always!(
                "[SMP] rejecting invalid MADT LAPIC topology (id={}, count={})",
                apic_id,
                ids.len()
            );
            return None;
        }
        ids.push(apic_id);
    }

    // The walk must consume the table exactly. A 1-byte trailing
    // remainder exits the loop "successfully" but is the same structural
    // corruption as a malformed entry; reject the whole table.
    if offset != total_len {
        klog_always!(
            "[SMP] rejecting MADT with trailing garbage ({} byte(s) after last entry)",
            total_len - offset
        );
        return None;
    }

    if ids.is_empty() {
        None
    } else {
        Some(ids)
    }
}

/// Find RSDP using bootloader-provided address or BIOS memory fallback.
///
/// For UEFI systems, the bootloader provides the RSDP address from the
/// EFI Configuration Table. For legacy BIOS systems, we scan 0xE0000-0x100000.
///
/// HPET: Made pub(crate) so hpet.rs can locate ACPI tables.
pub(crate) unsafe fn find_rsdp() -> Option<(u64, u64)> {
    // First try bootloader-provided RSDP address (UEFI path)
    let rsdp_phys = RSDP_PHYS_ADDR.load(Ordering::Acquire);
    if rsdp_phys != 0 {
        if let Some(result) = validate_rsdp_at(rsdp_phys) {
            return Some(result);
        }
        // Use kprintln! (debug-only) instead of klog! (release-active)
        // to prevent leaking RSDP physical address in release builds.
        kprintln!(
            "[SMP] Bootloader RSDP at 0x{:x} invalid, trying BIOS scan",
            rsdp_phys
        );
    }

    // Fallback: scan BIOS memory region (legacy BIOS path)
    for phys in (RSDP_SEARCH_START..RSDP_SEARCH_END).step_by(16) {
        if let Some(result) = validate_rsdp_at(phys) {
            return Some(result);
        }
    }
    None
}

/// Validate RSDP at a specific physical address using `read` and extract
/// `(rsdt_address, xsdt_address)`.
///
/// ACPI 2.0+ (`revision >= 2`) must declare `length >= size_of::<RsdpV2>()`
/// so `xsdt_address` is guaranteed covered by the extended checksum.
unsafe fn validate_rsdp_at_with<'a, F>(phys: u64, read: &F) -> Option<(u64, u64)>
where
    F: Fn(u64, usize) -> Option<&'a [u8]>,
{
    let slice = read(phys, core::mem::size_of::<RsdpV1>())?;

    // Check signature
    if &slice[0..8] != b"RSD PTR " {
        return None;
    }

    // Validate v1 checksum (first 20 bytes)
    if !validate_checksum(&slice[..20]) {
        return None;
    }

    let v1 = ptr::read_unaligned(slice.as_ptr() as *const RsdpV1);

    // ACPI 1.0
    if v1.revision < 2 {
        return Some((v1.rsdt_address as u64, 0));
    }

    // ACPI 2.0+: require the complete v2 structure (including xsdt_address)
    // to fall inside the checksummed length.
    let slice2 = read(phys, core::mem::size_of::<RsdpV2>())?;
    let v2 = ptr::read_unaligned(slice2.as_ptr() as *const RsdpV2);
    let v2_len = v2.length as usize;
    if v2_len < core::mem::size_of::<RsdpV2>() || v2_len > MAX_ACPI_CHILD_TABLE_BYTES {
        return None;
    }
    let full = read(phys, v2_len)?;
    if !validate_checksum(full) {
        return None;
    }

    Some((v2.v1.rsdt_address as u64, v2.xsdt_address))
}

/// Validate RSDP at a specific physical address and extract RSDT/XSDT addresses.
unsafe fn validate_rsdp_at(phys: u64) -> Option<(u64, u64)> {
    validate_rsdp_at_with(phys, &phys_slice)
}

/// Find a table in RSDT by signature.
///
/// HPET: Made pub(crate) so hpet.rs can locate ACPI tables.
pub(crate) unsafe fn find_table_rsdt(rsdt_phys: u64, sig: &[u8; 4]) -> Option<u64> {
    let header = read_sdt_header(rsdt_phys)?;
    if &header.signature != b"RSDT" {
        return None;
    }

    let total_len = header.length as usize;
    let header_len = core::mem::size_of::<SdtHeader>();
    // Bound the firmware length before reading the table.
    if total_len < header_len || total_len > MAX_ACPI_ROOT_TABLE_BYTES {
        return None;
    }
    let body_len = total_len - header_len;
    if body_len % 4 != 0 {
        return None;
    }
    let body = phys_slice(rsdt_phys, total_len)?;
    let entries = body_len / 4;

    for i in 0..entries {
        let off = core::mem::size_of::<SdtHeader>() + i * 4;
        let entry_phys = u32::from_le_bytes(body[off..off + 4].try_into().ok()?) as u64;

        if let Some(hdr) = read_sdt_header(entry_phys) {
            if &hdr.signature == sig {
                return Some(entry_phys);
            }
        }
    }
    None
}

/// Find a table in XSDT by signature.
///
/// HPET: Made pub(crate) so hpet.rs can locate ACPI tables.
pub(crate) unsafe fn find_table_xsdt(xsdt_phys: u64, sig: &[u8; 4]) -> Option<u64> {
    let header = read_sdt_header(xsdt_phys)?;
    if &header.signature != b"XSDT" {
        return None;
    }

    let total_len = header.length as usize;
    let header_len = core::mem::size_of::<SdtHeader>();
    // Bound the firmware length before reading the table.
    if total_len < header_len || total_len > MAX_ACPI_ROOT_TABLE_BYTES {
        return None;
    }
    let body_len = total_len - header_len;
    if body_len % 8 != 0 {
        return None;
    }
    let body = phys_slice(xsdt_phys, total_len)?;
    let entries = body_len / 8;

    for i in 0..entries {
        let off = core::mem::size_of::<SdtHeader>() + i * 8;
        let entry_phys = u64::from_le_bytes(body[off..off + 8].try_into().ok()?);

        if let Some(hdr) = read_sdt_header(entry_phys) {
            if &hdr.signature == sig {
                return Some(entry_phys);
            }
        }
    }
    None
}

/// Read an SDT header from physical memory.
///
/// HPET: Made pub(crate) so hpet.rs can parse ACPI tables.
pub(crate) fn read_sdt_header(phys: u64) -> Option<SdtHeader> {
    let slice = phys_slice(phys, core::mem::size_of::<SdtHeader>())?;
    Some(unsafe { ptr::read_unaligned(slice.as_ptr() as *const SdtHeader) })
}

/// Get a slice of firmware (ACPI) memory.
///
/// HPET: Made pub(crate) so hpet.rs can read ACPI table data.
/// F9: tables above the 1 GiB direct map (UEFI places them near the top of low
/// RAM, so a 2 GiB guest has them there) are copied through
/// `mm::read_firmware_bytes`; `None` still means unreadable.
pub(crate) fn phys_slice(phys: u64, len: usize) -> Option<&'static [u8]> {
    mm::read_firmware_bytes(phys, len)
}

/// Result of strictly probing ACPI root tables (RSDP -> XSDT/RSDT) for a table.
///
/// Unlike `find_acpi_table` (which collapses missing tables and firmware
/// validation errors into `None`), `probe_acpi_table` only reports `Absent`
/// when RSDP and the root SDT(s) validated cleanly and every entry header was
/// readable without matching `sig`. Any discovery, unreadable entry, bounds, or
/// checksum error returns `Invalid` so kexec fails closed instead of falling
/// back to segment-0 legacy PCI quiescence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcpiTableProbe<'a> {
    Found(&'a [u8]),
    Absent,
    Invalid,
}

/// Stream-validate an ACPI table's byte checksum in bounded 256-byte chunks
/// via `copy` so large non-target tables (e.g. SSDTs) never consume the
/// permanent 64 KiB firmware arena.
fn validate_firmware_checksum_with<C>(phys: u64, total_len: usize, copy: &C) -> bool
where
    C: Fn(u64, &mut [u8]) -> bool,
{
    let mut buf = [0u8; 256];
    let mut offset = 0usize;
    let mut sum = 0u8;
    while offset < total_len {
        let Some(addr) = phys.checked_add(offset as u64) else {
            return false;
        };
        let n = (total_len - offset).min(buf.len());
        if !copy(addr, &mut buf[..n]) {
            return false;
        }
        for &b in &buf[..n] {
            sum = sum.wrapping_add(b);
        }
        offset += n;
    }
    sum == 0
}

fn copy_sdt_header_with<C>(phys: u64, copy: &C) -> Option<SdtHeader>
where
    C: Fn(u64, &mut [u8]) -> bool,
{
    let mut buf = [0u8; core::mem::size_of::<SdtHeader>()];
    if !copy(phys, &mut buf) {
        return None;
    }
    Some(unsafe { ptr::read_unaligned(buf.as_ptr() as *const SdtHeader) })
}

fn copy_root_entry_phys_with<C>(
    root_phys: u64,
    entry_index: usize,
    entry_size: usize,
    copy: &C,
) -> Option<u64>
where
    C: Fn(u64, &mut [u8]) -> bool,
{
    let off =
        core::mem::size_of::<SdtHeader>().checked_add(entry_index.checked_mul(entry_size)?)?;
    let addr = root_phys.checked_add(off as u64)?;
    if entry_size == 8 {
        let mut raw = [0u8; 8];
        if !copy(addr, &mut raw) {
            return None;
        }
        Some(u64::from_le_bytes(raw))
    } else {
        let mut raw = [0u8; 4];
        if !copy(addr, &mut raw) {
            return None;
        }
        Some(u32::from_le_bytes(raw) as u64)
    }
}

fn probe_acpi_root_with<'a, C, R>(
    root_phys: u64,
    expected_sig: &[u8; 4],
    entry_size: usize,
    target_sig: &[u8; 4],
    copy: &C,
    read_retained: &R,
) -> AcpiTableProbe<'a>
where
    C: Fn(u64, &mut [u8]) -> bool,
    R: Fn(u64, usize) -> Option<&'a [u8]>,
{
    let header_len = core::mem::size_of::<SdtHeader>();
    let Some(header) = copy_sdt_header_with(root_phys, copy) else {
        return AcpiTableProbe::Invalid;
    };
    if &header.signature != expected_sig {
        return AcpiTableProbe::Invalid;
    }
    let total_len = header.length as usize;
    if total_len < header_len || total_len > MAX_ACPI_ROOT_TABLE_BYTES {
        return AcpiTableProbe::Invalid;
    }
    let body_len = total_len - header_len;
    if body_len % entry_size != 0 {
        return AcpiTableProbe::Invalid;
    }
    if !validate_firmware_checksum_with(root_phys, total_len, copy) {
        return AcpiTableProbe::Invalid;
    }
    let entries = body_len / entry_size;

    // Pass 1: locate `target_sig` using transient copies (zero arena usage).
    // Only the matched target table is copied into the permanent firmware arena.
    for i in 0..entries {
        let Some(entry_phys) = copy_root_entry_phys_with(root_phys, i, entry_size, copy) else {
            return AcpiTableProbe::Invalid;
        };
        if entry_phys == 0 {
            return AcpiTableProbe::Invalid;
        }
        let Some(child_hdr) = copy_sdt_header_with(entry_phys, copy) else {
            return AcpiTableProbe::Invalid;
        };
        if &child_hdr.signature != target_sig {
            continue;
        }
        let child_len = child_hdr.length as usize;
        if child_len < header_len || child_len > MAX_ACPI_CHILD_TABLE_BYTES {
            return AcpiTableProbe::Invalid;
        }
        let Some(bytes) = read_retained(entry_phys, child_len) else {
            return AcpiTableProbe::Invalid;
        };
        if !validate_checksum(bytes) {
            return AcpiTableProbe::Invalid;
        }
        return AcpiTableProbe::Found(bytes);
    }

    // Pass 2: no entry matched `target_sig`. Stream-validate every child's
    // length, readability, and checksum via transient copies (zero arena usage)
    // before concluding `Absent` so a corrupted target signature fails closed.
    for i in 0..entries {
        let Some(entry_phys) = copy_root_entry_phys_with(root_phys, i, entry_size, copy) else {
            return AcpiTableProbe::Invalid;
        };
        let Some(child_hdr) = copy_sdt_header_with(entry_phys, copy) else {
            return AcpiTableProbe::Invalid;
        };
        let child_len = child_hdr.length as usize;
        if child_len < header_len || child_len > MAX_ACPI_ROOT_TABLE_BYTES {
            return AcpiTableProbe::Invalid;
        }
        if !validate_firmware_checksum_with(entry_phys, child_len, copy) {
            return AcpiTableProbe::Invalid;
        }
    }
    AcpiTableProbe::Absent
}

fn probe_acpi_table_with<'a, C, R>(
    rsdp: Option<(u64, u64)>,
    sig: &[u8; 4],
    copy: C,
    read_retained: R,
) -> AcpiTableProbe<'a>
where
    C: Fn(u64, &mut [u8]) -> bool,
    R: Fn(u64, usize) -> Option<&'a [u8]>,
{
    let Some((rsdt_phys, xsdt_phys)) = rsdp else {
        return AcpiTableProbe::Invalid;
    };
    if xsdt_phys != 0 {
        match probe_acpi_root_with(xsdt_phys, b"XSDT", 8, sig, &copy, &read_retained) {
            AcpiTableProbe::Found(bytes) => AcpiTableProbe::Found(bytes),
            AcpiTableProbe::Invalid => AcpiTableProbe::Invalid,
            AcpiTableProbe::Absent => {
                if rsdt_phys != 0 {
                    probe_acpi_root_with(rsdt_phys, b"RSDT", 4, sig, &copy, &read_retained)
                } else {
                    AcpiTableProbe::Absent
                }
            }
        }
    } else if rsdt_phys != 0 {
        probe_acpi_root_with(rsdt_phys, b"RSDT", 4, sig, &copy, &read_retained)
    } else {
        AcpiTableProbe::Invalid
    }
}

/// Strictly probe ACPI root tables for `sig`, distinguishing verified absence
/// from discovery, readability, bounds, or checksum failures without consuming
/// the permanent firmware arena for root or non-target tables.
pub fn probe_acpi_table(sig: &[u8; 4]) -> AcpiTableProbe<'static> {
    let rsdp = unsafe { find_rsdp() };
    probe_acpi_table_with(rsdp, sig, mm::copy_firmware_bytes, phys_slice)
}

/// Locate an ACPI SDT table by 4-byte signature (e.g., `b"MCFG"`), validate its
/// header bounds and byte checksum, and return its raw firmware byte slice.
pub fn find_acpi_table(sig: &[u8; 4]) -> Option<&'static [u8]> {
    unsafe {
        let (rsdt_phys, xsdt_phys) = find_rsdp()?;
        let table_phys = if xsdt_phys != 0 {
            find_table_xsdt(xsdt_phys, sig).or_else(|| {
                if rsdt_phys != 0 {
                    find_table_rsdt(rsdt_phys, sig)
                } else {
                    None
                }
            })
        } else if rsdt_phys != 0 {
            find_table_rsdt(rsdt_phys, sig)
        } else {
            None
        }?;
        let header = read_sdt_header(table_phys)?;
        if &header.signature != sig {
            return None;
        }
        let total_len = header.length as usize;
        if total_len < core::mem::size_of::<SdtHeader>() || total_len > MAX_ACPI_CHILD_TABLE_BYTES {
            return None;
        }
        let bytes = phys_slice(table_phys, total_len)?;
        let checksum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        if checksum != 0 {
            return None;
        }
        Some(bytes)
    }
}

/// Upper bound on an RSDT/XSDT `header.length` (mirrors
/// `iommu::dmar::MAX_ACPI_ROOT_TABLE_BYTES`). Below 1 GiB `read_firmware_bytes`
/// returns a direct-map slice of whatever length the header claims, so the
/// arena cap does not bound it.
pub(crate) const MAX_ACPI_ROOT_TABLE_BYTES: usize = 1024 * 1024;
/// Upper bound on a MADT/HPET `header.length` (64 KiB holds a
/// MADT of about 4000 16-byte x2APIC entries).
pub(crate) const MAX_ACPI_CHILD_TABLE_BYTES: usize = 64 * 1024;

/// Validate ACPI checksum (sum of all bytes must be 0).
///
/// HPET: Made pub(crate) so hpet.rs can validate ACPI tables.
pub(crate) fn validate_checksum(data: &[u8]) -> bool {
    data.iter().fold(0u8, |acc, b| acc.wrapping_add(*b)) == 0
}

// ============================================================================
// Low-level CPU Operations
// ============================================================================

/// Read CR3 (page table base register).
#[inline]
fn read_cr3() -> u64 {
    let value: u64;
    unsafe {
        core::arch::asm!(
            "mov {}, cr3",
            out(reg) value,
            options(nomem, nostack, preserves_flags)
        );
    }
    value
}

/// Read CR4 (control register 4).
#[inline]
fn read_cr4() -> u64 {
    let value: u64;
    unsafe {
        core::arch::asm!(
            "mov {}, cr4",
            out(reg) value,
            options(nomem, nostack, preserves_flags)
        );
    }
    value
}

/// Read EFER MSR.
#[inline]
fn read_efer() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        core::arch::asm!(
            "rdmsr",
            in("ecx") 0xC0000080u32,
            out("eax") low,
            out("edx") high,
            options(nomem, nostack, preserves_flags)
        );
    }
    ((high as u64) << 32) | (low as u64)
}

// ============================================================================
// Timing
// ============================================================================

/// Read the Time Stamp Counter (TSC).
#[inline]
fn read_tsc() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack)
        );
    }
    ((high as u64) << 32) | (low as u64)
}

/// Delay for approximately the given number of microseconds.
/// Uses TSC for more accurate timing (assumes ~2GHz CPU).
#[inline]
fn delay_us(microseconds: u64) {
    // Assume 2GHz CPU = 2000 cycles per microsecond
    // This is approximate but much better than spin_loop
    let cycles = microseconds * 2000;
    let start = read_tsc();
    while read_tsc().wrapping_sub(start) < cycles {
        core::hint::spin_loop();
    }
}

/// Delay approximately 200 microseconds.
#[inline]
fn delay_200us() {
    delay_us(200);
}

/// Delay approximately 10 milliseconds.
#[inline]
fn delay_10ms() {
    delay_us(10_000);
}

#[cfg(test)]
mod topology_tests {
    #[test]
    fn madt_broadcast_id_invalidates_the_entire_topology() {
        let mut table = alloc::vec![0; core::mem::size_of::<super::Madt>()];
        // Enabled Type 0 records for the BSP and the last unicast xAPIC ID.
        table.extend_from_slice(&[0, 8, 0, 0, 1, 0, 0, 0]);
        table.extend_from_slice(&[0, 8, 1, 0xfe, 1, 0, 0, 0]);
        assert_eq!(super::parse_madt_entries(&table, false).unwrap(), [0, 0xfe]);

        table.extend_from_slice(&[0, 8, 2, 0xff, 1, 0, 0, 0]);
        assert_eq!(super::parse_madt_entries(&table, false), None);
        assert_eq!(super::parse_madt_entries(&table, true), None);
    }

    #[test]
    fn madt_x2apic_entries_preserve_wide_unicast_ids() {
        let mut table = alloc::vec![0; core::mem::size_of::<super::Madt>()];
        table.extend_from_slice(&[0, 8, 0, 0, 1, 0, 0, 0]);
        for id in [0xff_u32, 0x1234_56ff] {
            table.extend_from_slice(&[9, 16, 0, 0]);
            table.extend_from_slice(&id.to_le_bytes());
            table.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
        }
        assert_eq!(super::parse_madt_entries(&table, false).unwrap(), [0]);
        assert_eq!(
            super::parse_madt_entries(&table, true).unwrap(),
            [0, 0xff, 0x1234_56ff]
        );
        let end = table.len();
        table[end - 12..end - 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(super::parse_madt_entries(&table, true), None);
    }

    #[test]
    fn madt_disabled_broadcast_placeholders_are_skipped_without_rejecting_table() {
        let mut table = alloc::vec![0; core::mem::size_of::<super::Madt>()];
        // Enabled BSP (Type 0, id=0, flags=1)
        table.extend_from_slice(&[0, 8, 0, 0, 1, 0, 0, 0]);
        // Disabled Type 0 placeholder with id=0xFF (flags=0)
        table.extend_from_slice(&[0, 8, 1, 0xff, 0, 0, 0, 0]);
        // Enabled AP (Type 0, id=2, flags=1)
        table.extend_from_slice(&[0, 8, 2, 2, 1, 0, 0, 0]);
        // Disabled Type 9 placeholder with id=0xFFFF_FFFF (flags=0)
        table.extend_from_slice(&[9, 16, 0, 0]);
        table.extend_from_slice(&u32::MAX.to_le_bytes());
        table.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
        // Enabled x2APIC AP (Type 9, id=0x100, flags=1)
        table.extend_from_slice(&[9, 16, 0, 0]);
        table.extend_from_slice(&0x100u32.to_le_bytes());
        table.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);

        assert_eq!(super::parse_madt_entries(&table, false).unwrap(), [0, 2]);
        assert_eq!(
            super::parse_madt_entries(&table, true).unwrap(),
            [0, 2, 0x100]
        );
    }

    #[test]
    fn lapic_identity_validation_rejects_duplicates() {
        assert!(super::lapic_ids_are_unique(&[0, 1, 2, 3]));
        assert!(!super::lapic_ids_are_unique(&[0, 1, 1, 2]));
        assert!(!super::lapic_ids_are_unique(&[7, 7]));
    }

    #[test]
    fn trampoline_gdt_descriptors_preset_accessed_bit() {
        let code = super::generate_trampoline();
        // GDT lives at offset 0x70: 4 entries x 8 bytes.
        // Entry 0 (0x70..0x78): null descriptor.
        assert_eq!(&code[0x70..0x78], &[0u8; 8]);
        // Entry 1 (0x78..0x80): 32-bit code, access byte 0x9B (Accessed=1), flags 0xCF.
        assert_eq!(code[0x78 + 5], 0x9B);
        assert_eq!(code[0x78 + 6], 0xCF);
        // Entry 2 (0x80..0x88): 32-bit data, access byte 0x93 (Accessed=1), flags 0xCF.
        assert_eq!(code[0x80 + 5], 0x93);
        assert_eq!(code[0x80 + 6], 0xCF);
        // Entry 3 (0x88..0x90): 64-bit code, access byte 0x9B (Accessed=1), flags 0xAF.
        assert_eq!(code[0x88 + 5], 0x9B);
        assert_eq!(code[0x88 + 6], 0xAF);
    }

    #[test]
    fn trampoline_cr4_and_cr3_sanitizers_strip_pcid_only() {
        // PAE | PGE | OSFXSR | OSXMMEXCPT | UMIP | SMEP | SMAP (without PCIDE)
        let bsp_cr4_no_pcid: u64 =
            (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 20) | (1 << 21);
        assert_eq!(super::trampoline_safe_cr4(bsp_cr4_no_pcid), bsp_cr4_no_pcid);

        let bsp_cr4_with_pcid = bsp_cr4_no_pcid | super::CR4_PCIDE_BIT;
        let safe_cr4 = super::trampoline_safe_cr4(bsp_cr4_with_pcid);
        assert_eq!(safe_cr4 & super::CR4_PCIDE_BIT, 0);
        assert_eq!(safe_cr4, bsp_cr4_no_pcid);

        let bsp_cr3: u64 = 0x0000_0000_0e03_5abc;
        assert_eq!(super::trampoline_safe_cr3(bsp_cr3), 0x0000_0000_0e03_5000);
        assert_eq!(
            super::trampoline_safe_cr3(0x0000_0000_0e03_5000),
            0x0000_0000_0e03_5000
        );
    }

    #[test]
    fn trampoline_code_and_data_pages_are_disjoint() {
        assert_ne!(
            super::TRAMPOLINE_PHYS / 0x1000,
            super::TRAMPOLINE_DATA_PHYS / 0x1000,
            "U55-6: AP trampoline code and mutable data must occupy separate 4 KiB pages"
        );
        assert!(super::TRAMPOLINE_SIZE <= 0x1000);
        let code = super::generate_trampoline();
        // 64-bit long-mode entry at 0xC0 begins with `mov rbx, TRAMPOLINE_DATA_PHYS` (48 BB <u64>).
        assert_eq!(code[0xC0], 0x48);
        assert_eq!(code[0xC1], 0xBB);
        let data_virt = u64::from_le_bytes(code[0xC2..0xCA].try_into().unwrap());
        assert_eq!(data_virt, super::TRAMPOLINE_DATA_PHYS);
    }

    fn make_sdt(sig: &[u8; 4], payload: &[u8]) -> alloc::vec::Vec<u8> {
        let len = core::mem::size_of::<super::SdtHeader>() + payload.len();
        let mut buf = alloc::vec![0u8; len];
        buf[0..4].copy_from_slice(sig);
        buf[4..8].copy_from_slice(&(len as u32).to_le_bytes());
        buf[core::mem::size_of::<super::SdtHeader>()..].copy_from_slice(payload);
        let sum = buf.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        buf[9] = 0u8.wrapping_sub(sum);
        buf
    }

    #[test]
    fn probe_acpi_table_distinguishes_absent_from_corrupt_or_unreadable() {
        let fadt = make_sdt(b"FACP", &[1, 2, 3, 4]);
        let large_ssdt = make_sdt(b"SSDT", &alloc::vec![0x55u8; 80 * 1024]);
        let mcfg_ok = make_sdt(b"MCFG", &[0u8; 24]);
        let mut mcfg_bad_cksum = mcfg_ok.clone();
        mcfg_bad_cksum[9] ^= 0xff;
        let mut mcfg_bad_len = mcfg_ok.clone();
        mcfg_bad_len[4..8].copy_from_slice(&12u32.to_le_bytes()); // < SdtHeader

        let mut mcfg_bad_sig = mcfg_ok.clone();
        mcfg_bad_sig[0] = b'X'; // Flipped signature breaks checksum too.
        let xsdt_absent = make_sdt(b"XSDT", &0x1000u64.to_le_bytes());
        let mut ssdt_then_mcfg = alloc::vec::Vec::new();
        ssdt_then_mcfg.extend_from_slice(&0x10_0000u64.to_le_bytes());
        ssdt_then_mcfg.extend_from_slice(&0x2000u64.to_le_bytes());
        let xsdt_found_after_large_ssdt = make_sdt(b"XSDT", &ssdt_then_mcfg);
        let xsdt_absent_large_ssdt = make_sdt(b"XSDT", &0x10_0000u64.to_le_bytes());
        let xsdt_bad_cksum = make_sdt(b"XSDT", &0x3000u64.to_le_bytes());
        let xsdt_bad_len = make_sdt(b"XSDT", &0x4000u64.to_le_bytes());
        let xsdt_unreadable_child = make_sdt(b"XSDT", &0x5000u64.to_le_bytes());
        let xsdt_corrupt_sig = make_sdt(b"XSDT", &0x6000u64.to_le_bytes());
        let mut xsdt_corrupt = xsdt_absent.clone();
        xsdt_corrupt[9] ^= 1;

        let tables: &[(u64, &[u8])] = &[
            (0x1000, &fadt),
            (0x2000, &mcfg_ok),
            (0x3000, &mcfg_bad_cksum),
            (0x4000, &mcfg_bad_len),
            (0x6000, &mcfg_bad_sig),
            (0x10_0000, &large_ssdt),
            (0x1_0000, &xsdt_absent),
            (0x2_0000, &xsdt_found_after_large_ssdt),
            (0x3_0000, &xsdt_bad_cksum),
            (0x4_0000, &xsdt_bad_len),
            (0x5_0000, &xsdt_unreadable_child),
            (0x6_0000, &xsdt_corrupt),
            (0x7_0000, &xsdt_corrupt_sig),
            (0x8_0000, &xsdt_absent_large_ssdt),
        ];

        let copy = |phys: u64, dst: &mut [u8]| -> bool {
            for &(base, bytes) in tables {
                if phys >= base {
                    let off = (phys - base) as usize;
                    if off < bytes.len() && dst.len() <= bytes.len() - off {
                        dst.copy_from_slice(&bytes[off..off + dst.len()]);
                        return true;
                    }
                }
            }
            false
        };
        let retained_bytes = core::sync::atomic::AtomicUsize::new(0);
        let read_retained = |phys: u64, len: usize| -> Option<&[u8]> {
            for &(base, bytes) in tables {
                if phys == base && len <= bytes.len() {
                    retained_bytes.fetch_add(len, core::sync::atomic::Ordering::Relaxed);
                    return Some(&bytes[..len]);
                }
            }
            None
        };

        // Missing RSDP or zero root pointers fail closed.
        assert_eq!(
            super::probe_acpi_table_with(None, b"MCFG", copy, read_retained),
            super::AcpiTableProbe::Invalid
        );
        assert_eq!(
            super::probe_acpi_table_with(Some((0, 0)), b"MCFG", copy, read_retained),
            super::AcpiTableProbe::Invalid
        );
        // Valid XSDT with only FACP or an 80 KiB SSDT (> 64 KiB arena) reports
        // verified Absent while consuming ZERO permanent arena bytes.
        assert_eq!(
            super::probe_acpi_table_with(Some((0, 0x1_0000)), b"MCFG", copy, read_retained),
            super::AcpiTableProbe::Absent
        );
        assert_eq!(
            super::probe_acpi_table_with(Some((0, 0x8_0000)), b"MCFG", copy, read_retained),
            super::AcpiTableProbe::Absent
        );
        assert_eq!(
            retained_bytes.load(core::sync::atomic::Ordering::Relaxed),
            0
        );

        // Valid MCFG preceded by an 80 KiB SSDT succeeds and retains ONLY MCFG.
        assert_eq!(
            super::probe_acpi_table_with(Some((0, 0x2_0000)), b"MCFG", copy, read_retained),
            super::AcpiTableProbe::Found(mcfg_ok.as_slice())
        );
        assert_eq!(
            retained_bytes.load(core::sync::atomic::Ordering::Relaxed),
            mcfg_ok.len()
        );

        // Bad MCFG checksum, bad MCFG length, unreadable child, corrupt XSDT,
        // or corrupted signature on a child table must all report Invalid.
        for bad_xsdt in [0x3_0000, 0x4_0000, 0x5_0000, 0x6_0000, 0x7_0000] {
            assert_eq!(
                super::probe_acpi_table_with(Some((0, bad_xsdt)), b"MCFG", copy, read_retained),
                super::AcpiTableProbe::Invalid
            );
        }

        // ACPI 2.0 RSDP declaring length 20 leaves xsdt_address outside the
        // extended checksum and must be rejected; full 36-byte RSDP passes.
        let mut rsdp_v2 = [0u8; core::mem::size_of::<super::RsdpV2>()];
        rsdp_v2[0..8].copy_from_slice(b"RSD PTR ");
        rsdp_v2[15] = 2; // revision 2
        rsdp_v2[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes()); // xsdt_address
        let v1_sum = rsdp_v2[..20].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        rsdp_v2[8] = 0u8.wrapping_sub(v1_sum);
        // Truncated length = 20 (even with valid v1 checksum over first 20 bytes)
        let mut rsdp_short = rsdp_v2;
        rsdp_short[20..24].copy_from_slice(&20u32.to_le_bytes());
        assert_eq!(
            unsafe {
                super::validate_rsdp_at_with(0x8000, &|p, l| {
                    (p == 0x8000 && l <= rsdp_short.len()).then_some(&rsdp_short[..l])
                })
            },
            None
        );
        // Full 36-byte length with valid extended checksum succeeds.
        let rsdp_v2_len = rsdp_v2.len() as u32;
        rsdp_v2[20..24].copy_from_slice(&rsdp_v2_len.to_le_bytes());
        let v2_sum = rsdp_v2.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        rsdp_v2[32] = 0u8.wrapping_sub(v2_sum);
        assert_eq!(
            unsafe {
                super::validate_rsdp_at_with(0x8000, &|p, l| {
                    (p == 0x8000 && l <= rsdp_v2.len()).then_some(&rsdp_v2[..l])
                })
            },
            Some((0, 0x1_0000))
        );
    }
}
