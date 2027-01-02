#![no_std]
#![no_main]

extern crate alloc;
mod boot_config;
mod font8x16;
mod gui;
mod sha256;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use boot_config::{
    apply_boot_tries_policy_with_options, apply_components_to_cmdline_checked,
    clamp_cmdline_tokens_checked, effective_tries_for, parse_boot_config, try_append_cmdline_token,
    BootComponent, BootRole, BootTriesState, FallbackPolicy, ParsedBootConfig, KERNEL_PAGE_CLAIMED,
    KERNEL_PAGE_EXECUTABLE, KERNEL_PAGE_SIZE, KERNEL_PAGE_WRITABLE, MAX_BOOT_CFG_SIZE,
    MAX_BOOT_ENTRIES, MAX_BOOT_TRIES_SIZE, MAX_CMDLINE_BYTES, RECOVERY_CMDLINE,
};
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, Ordering};
use log::{error, info, warn};
use sha256::{constant_time_eq, format_hex_prefix, Sha256};
use uefi::prelude::*;
use uefi::proto::console::gop::{GraphicsOutput, PixelFormat as GopPixelFormat};
use uefi::proto::console::text::{Key, ScanCode};
use uefi::proto::loaded_image::LoadedImage;
use uefi::proto::media::file::{
    Directory, File, FileAttribute, FileInfo, FileMode, FileSystemInfo, FileType,
};
use uefi::proto::media::fs::SimpleFileSystem;
use uefi::table::boot::{
    AllocateType, BootServices, EventType, MemoryType, ScopedProtocol, TimerTrigger, Tpl,
};
use uefi::table::cfg::{ACPI2_GUID, ACPI_GUID};
use uefi::table::runtime::ResetType;
use uefi::CStr16;
use uefi::Identify;
use xmas_elf::program::Type;
use xmas_elf::sections::SectionData;
use xmas_elf::ElfFile;

// ============================================================================
// KASLR Configuration
// ============================================================================

/// Kernel load base physical address (matches kernel/security/kaslr.rs)
const KERNEL_PHYS_BASE: u64 = 0x100000;
/// Kernel virtual base address matching the linker script.
/// Used to filter out non-kernel LOAD segments (e.g., `.rela.dyn` metadata at VA 0).
const KERNEL_VIRT_BASE: u64 = 0xffffffff80000000;

/// BootInfo ABI version. MUST match `BOOT_INFO_VERSION` in
/// `kernel/mm/memory.rs`. Bump on any change to the `BootInfo` layout.
const BOOT_INFO_VERSION: u64 = 4;

/// Dedicated high-half linear direct map (`PML4[273]`), decoupled
/// from the 1 GiB kernel image window at `PML4[511]/PDPT[510]`.
const DIRECT_MAP_PML4_INDEX: usize = 273;
const DIRECT_MAP_OFFSET: u64 = 0xffff_8880_0000_0000;
/// Maximum physical address mapped into `PML4[273]` (64 GiB; 1 PML4 + 1 PDPT + <=64 PDs).
const DIRECT_MAP_MAX_PHYS_CAP: u64 = 64 * 1024 * 1024 * 1024;
const ONE_GIB: u64 = 1024 * 1024 * 1024;
const TWO_MIB: u64 = 2 * 1024 * 1024;

/// BootInfo `kaslr_flags`: the exact placement order was produced by a
/// complete, unbiased RDRAND-backed shuffle. A non-zero relocation slide
/// without this bit is availability relocation, not KASLR.
const BOOT_INFO_KASLR_RANDOMIZED: u64 = 1 << 0;

/// Maximum KASLR slide (512 MiB, within the 1GB high-half mapping)
const KASLR_MAX_SLIDE: u64 = 512 * 1024 * 1024;

/// KASLR slide granularity.  The initial page tables cover the whole 1 GiB
/// window, so placement does not need to be constrained to huge-page
/// boundaries.  A 64 KiB quantum provides materially more than the old
/// eight-bit placement entropy while keeping the bounded permutation small.
const KASLR_SLIDE_GRANULARITY: u64 = 64 * 1024;

/// Physical window covered by the initial high-half 1 GiB mapping.
const KERNEL_PHYS_WINDOW_END: u64 = 1024 * 1024 * 1024;

/// F9: highest address of a page the kernel reaches through its 1 GiB direct
/// map (page-table frames, BootInfo, the memory-map copy). UEFI allocates
/// top-down, so with 2 GiB of RAM or more an unbounded allocation landed above
/// the window and the kernel's first page-table walk faulted.
const DIRECT_MAP_MAX_ADDRESS: u64 = KERNEL_PHYS_WINDOW_END - 1;

/// Defensive upper bound for the kernel file read.  The UEFI file metadata is
/// untrusted input; refusing an absurd length keeps a corrupt directory entry
/// from turning the bootloader's initial allocation into an unbounded request.
const KERNEL_MAX_FILE_SIZE: usize = 64 * 1024 * 1024;

/// Maximum accepted initramfs archive size (128 MiB).
const INITRAMFS_MAX_FILE_SIZE: usize = 128 * 1024 * 1024;
/// Maximum number of boot entries rendered at once in the text console menu.
const MAX_TEXT_VISIBLE_ENTRIES: usize = 8;

/// Maximum post-ExitBootServices memory-map snapshot.  The buffer is sized for
/// a deliberately generous descriptor budget (2 MiB) and is checked against
/// the firmware-reported byte count before copying; a corrupt/hostile map is
/// rejected without an out-of-bounds write.
const MEMORY_MAP_COPY_PAGES: usize = 512;

/// Number of bounded placement slots, including slide zero.
const KASLR_SLOT_COUNT: usize = (KASLR_MAX_SLIDE / KASLR_SLIDE_GRANULARITY + 1) as usize;

const _: () = assert!(KASLR_MAX_SLIDE.is_multiple_of(KASLR_SLIDE_GRANULARITY));
const _: () = assert!(KERNEL_PHYS_BASE + KASLR_MAX_SLIDE < KERNEL_PHYS_WINDOW_END);
const _: () = assert!(KASLR_SLOT_COUNT <= u16::MAX as usize + 1);

/// Position-independent 64-bit CR3-switch-and-jump stub copied into a
/// dedicated 4 KiB `LOADER_CODE` page below `DIRECT_MAP_MAX_ADDRESS`.
///
/// Register contract on entry (interrupts disabled, EFER.NXE=1, CR0.WP=1):
/// - `rax`: new CR3 value (PML4 physical address | CR3 flags)
/// - `rdi`: `BootInfo` pointer (System V AMD64 arg 1 for kernel `_start`)
/// - `r8`:  high-half kernel entry virtual address
///
/// Instructions:
/// - `0f 22 d8`: `mov cr3, rax`  (switches to W^X-hardened PML4)
/// - `41 ff e0`: `jmp r8`        (transfers directly to high-half RX kernel `_start`)
/// - `0f 0b`:    `ud2`           (unreachable trap)
const CR3_TRANSITION_STUB: [u8; 8] = [0x0F, 0x22, 0xD8, 0x41, 0xFF, 0xE0, 0x0F, 0x0B];

/// Fail-closed verification of the boot page tables before `ExitBootServices`.
///
/// Proves that from the very first instruction after `mov cr3, rax`:
/// 1. Neither `PML4[0]` (identity map), `PML4[273]` (linear direct map), nor
///    `PML4[511]` (high-half kernel image window) contains any leaf that is
///    simultaneously writable and executable (W+X).
/// 2. In `PML4[0]`, the ONLY executable leaf is the single 4 KiB R-X CR3
///    transition stub page at `transition_stub_phys`.
/// 3. In `PML4[273]`, `NO_EXECUTE` is set at the PML4 entry and ZERO leaves are
///    executable.
/// 4. No physical frame mapped executable in `PML4[0]` or `PML4[511]` has a
///    live writable alias in any other root hierarchy.
/// 5. `PML4[510]` (recursive mapping) has `NO_EXECUTE` set.
unsafe fn verify_boot_page_tables(pml4_frame: u64, transition_stub_phys: u64) {
    use x86_64::structures::paging::{PageTable, PageTableFlags as Flags};

    let pml4 = &*(pml4_frame as *const PageTable);

    // 1. Recursive slot and linear direct map slot must remain non-executable.
    let rec = &pml4[510];
    if rec.is_unused() || !rec.flags().contains(Flags::NO_EXECUTE) {
        panic!("U55-6: PML4[510] recursive mapping missing or executable");
    }
    let dm = &pml4[DIRECT_MAP_PML4_INDEX];
    if dm.is_unused()
        || !dm.flags().contains(Flags::PRESENT)
        || !dm.flags().contains(Flags::NO_EXECUTE)
    {
        panic!("U55-6: PML4[273] linear direct map missing or executable");
    }

    let lookup_writable = |root_idx: usize, target_phys: u64| -> bool {
        let pml4e = &pml4[root_idx];
        if pml4e.is_unused() || !pml4e.flags().contains(Flags::PRESENT) {
            return false;
        }
        let mut eff_w = pml4e.flags().contains(Flags::WRITABLE);
        let pdpt = &*(pml4e.addr().as_u64() as *const PageTable);
        let pdpt_idx = if root_idx == 511 {
            if target_phys >= KERNEL_PHYS_WINDOW_END {
                return false;
            }
            510usize
        } else {
            let idx = (target_phys / 0x4000_0000) as usize;
            if idx >= 512 {
                return false;
            }
            idx
        };
        let pdpte = &pdpt[pdpt_idx];
        if pdpte.is_unused() || !pdpte.flags().contains(Flags::PRESENT) {
            return false;
        }
        eff_w &= pdpte.flags().contains(Flags::WRITABLE);
        if pdpte.flags().contains(Flags::HUGE_PAGE) {
            return eff_w;
        }
        let pd = &*(pdpte.addr().as_u64() as *const PageTable);
        let pd_idx = ((target_phys % 0x4000_0000) / 0x20_0000) as usize;
        let pde = &pd[pd_idx];
        if pde.is_unused() || !pde.flags().contains(Flags::PRESENT) {
            return false;
        }
        eff_w &= pde.flags().contains(Flags::WRITABLE);
        if pde.flags().contains(Flags::HUGE_PAGE) {
            return eff_w;
        }
        let pt = &*(pde.addr().as_u64() as *const PageTable);
        let pt_idx = ((target_phys % 0x20_0000) / KERNEL_PAGE_SIZE) as usize;
        let pte = &pt[pt_idx];
        if pte.is_unused() || !pte.flags().contains(Flags::PRESENT) {
            return false;
        }
        eff_w && pte.flags().contains(Flags::WRITABLE)
    };

    let mut low_exec_leaves = 0usize;
    let mut high_exec_leaves = 0usize;
    let roots = [0usize, DIRECT_MAP_PML4_INDEX, 511usize];

    for &root_idx in &roots {
        let pml4e = &pml4[root_idx];
        if pml4e.is_unused() || !pml4e.flags().contains(Flags::PRESENT) {
            panic!("U55-6: expected PML4[{}] to be present", root_idx);
        }
        let p4_w = pml4e.flags().contains(Flags::WRITABLE);
        let p4_x = !pml4e.flags().contains(Flags::NO_EXECUTE);
        let pdpt = &*(pml4e.addr().as_u64() as *const PageTable);
        for pdpte in pdpt.iter() {
            if pdpte.is_unused() || !pdpte.flags().contains(Flags::PRESENT) {
                continue;
            }
            let p3_w = p4_w && pdpte.flags().contains(Flags::WRITABLE);
            let p3_x = p4_x && !pdpte.flags().contains(Flags::NO_EXECUTE);
            if pdpte.flags().contains(Flags::HUGE_PAGE) {
                if p3_w && p3_x {
                    panic!("U55-6: 1 GiB RWX leaf in PML4[{}]", root_idx);
                }
                if p3_x {
                    panic!(
                        "U55-6: unexpected 1 GiB executable leaf in PML4[{}]",
                        root_idx
                    );
                }
                continue;
            }
            let pd = &*(pdpte.addr().as_u64() as *const PageTable);
            for pde in pd.iter() {
                if pde.is_unused() || !pde.flags().contains(Flags::PRESENT) {
                    continue;
                }
                let p2_w = p3_w && pde.flags().contains(Flags::WRITABLE);
                let p2_x = p3_x && !pde.flags().contains(Flags::NO_EXECUTE);
                if pde.flags().contains(Flags::HUGE_PAGE) {
                    if p2_w && p2_x {
                        panic!("U55-6: 2 MiB RWX leaf in PML4[{}]", root_idx);
                    }
                    if p2_x {
                        panic!(
                            "U55-6: unexpected 2 MiB executable leaf in PML4[{}]",
                            root_idx
                        );
                    }
                    continue;
                }
                let pt = &*(pde.addr().as_u64() as *const PageTable);
                for pte in pt.iter() {
                    if pte.is_unused() || !pte.flags().contains(Flags::PRESENT) {
                        continue;
                    }
                    let p1_w = p2_w && pte.flags().contains(Flags::WRITABLE);
                    let p1_x = p2_x && !pte.flags().contains(Flags::NO_EXECUTE);
                    if p1_w && p1_x {
                        panic!("U55-6: 4 KiB RWX leaf in PML4[{}]", root_idx);
                    }
                    if p1_x {
                        let phys = pte.addr().as_u64();
                        if root_idx == 0 {
                            if phys != transition_stub_phys {
                                panic!("U55-6: unexpected executable leaf in PML4[0]");
                            }
                            low_exec_leaves += 1;
                        } else if root_idx == 511 {
                            high_exec_leaves += 1;
                        } else {
                            panic!("U55-6: unexpected executable leaf in PML4[{}]", root_idx);
                        }
                        for &other_idx in &roots {
                            if other_idx != root_idx && lookup_writable(other_idx, phys) {
                                panic!(
                                    "U55-6: live writable alias in PML4[{}] for executable leaf in PML4[{}]",
                                    other_idx, root_idx
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    if low_exec_leaves != 1 {
        panic!(
            "U55-6: expected exactly 1 executable leaf in PML4[0] (transition stub), found {}",
            low_exec_leaves
        );
    }
    if high_exec_leaves == 0 {
        panic!("U55-6: expected at least 1 executable kernel leaf in PML4[511]");
    }
}

/// ELF relocation type: R_X86_64_RELATIVE (base + addend)
const R_X86_64_RELATIVE: u32 = 8;

/// Apply `.rela.dyn` relocations to the loaded kernel image.
///
/// A static-PIE kernel emits only `R_X86_64_RELATIVE` relocations (no GOT/PLT
/// symbol references). Each entry patches an absolute address in the loaded
/// image: `*site = addend + load_bias`.
///
/// # Arguments
///
/// * `elf` — Parsed ELF file (still refers to the original in-memory buffer)
/// * `kernel_min_vaddr` — Lowest virtual address among LOAD segments (link-time base)
/// * `kernel_phys_base` — Physical address where the kernel image is loaded
/// * `load_bias` — KASLR slide: the delta between the actual and linked load addresses
///
/// # Panics
///
/// Panics if:
/// - `load_bias != 0` but the kernel has no `.rela.dyn` section
/// - Any relocation type other than `R_X86_64_RELATIVE` is encountered
/// - A relocation targets a VA below `kernel_min_vaddr`
/// - A relocation target + 8 exceeds the kernel image bounds
fn apply_rela_dyn_relocations(
    elf: &ElfFile<'_>,
    kernel_min_vaddr: u64,
    kernel_size: u64,
    kernel_phys_base: u64,
    load_bias: u64,
) {
    let rela_dyn = match elf.find_section_by_name(".rela.dyn") {
        Some(section) => section,
        None => {
            if load_bias != 0 {
                // Do not include the KASLR slide value in the panic
                // string — it would be captured by UEFI firmware logs, serial
                // console, or BMC/IPMI history, leaking the slide in release builds.
                panic!(
                    "KASLR slide is non-zero but kernel has no .rela.dyn section — \
                     kernel must be compiled as PIE (-C relocation-model=pie) \
                     and keep relocation sections in the linker script"
                );
            }
            // No relocations and no slide — nothing to do
            return;
        }
    };

    let relas = match rela_dyn
        .get_data(elf)
        .expect("Failed to parse .rela.dyn section data")
    {
        SectionData::Rela64(relas) => relas,
        _ => panic!("Unexpected .rela.dyn format (expected Rela64 for x86_64 kernel)"),
    };

    if relas.is_empty() {
        return;
    }

    // Gate load_bias value behind debug_assertions to prevent KASLR
    // slide leak to serial console observers. The relocation count is safe to log.
    #[cfg(debug_assertions)]
    info!(
        "Applying {} .rela.dyn relocations (load_bias=0x{:x})",
        relas.len(),
        load_bias
    );
    #[cfg(not(debug_assertions))]
    info!("Applying {} .rela.dyn relocations", relas.len());

    let mut applied = 0u64;
    for rela in relas {
        let rtype = rela.get_type();
        if rtype != R_X86_64_RELATIVE {
            panic!(
                "Unsupported relocation type {} at offset 0x{:x} — \
                 static-PIE kernel should only emit R_X86_64_RELATIVE (type 8)",
                rtype,
                rela.get_offset()
            );
        }

        // R_X86_64_RELATIVE must have symbol index 0
        if rela.get_symbol_table_index() != 0 {
            panic!(
                "R_X86_64_RELATIVE at offset 0x{:x} has unexpected symbol index {} — \
                 expected 0 for base-relative relocations",
                rela.get_offset(),
                rela.get_symbol_table_index()
            );
        }

        let reloc_va = rela.get_offset();
        if reloc_va < kernel_min_vaddr {
            panic!(
                "Relocation target VA 0x{:x} is below kernel base VA 0x{:x}",
                reloc_va, kernel_min_vaddr
            );
        }
        let offset_in_image = reloc_va - kernel_min_vaddr;
        // Each relocation writes a u64 (8 bytes); ensure the write stays within
        // the allocated kernel image to prevent out-of-bounds memory corruption.
        if offset_in_image + 8 > kernel_size {
            panic!(
                "Relocation at VA 0x{:x} (offset 0x{:x}) + 8 exceeds kernel image size 0x{:x}",
                reloc_va, offset_in_image, kernel_size
            );
        }

        // Translate the virtual address to the physical address in the loaded image
        let site_phys = kernel_phys_base + offset_in_image;

        // R_X86_64_RELATIVE: *site = addend + load_bias
        // addend is the link-time absolute VA; adding load_bias shifts it to the slid VA
        let value = rela.get_addend().wrapping_add(load_bias);

        unsafe {
            core::ptr::write_unaligned(site_phys as *mut u64, value);
        }
        applied += 1;
    }

    info!("  {} relocations applied successfully", applied);
}

#[cfg(feature = "kaslr")]
#[derive(Clone, Copy)]
struct HardwareEntropyCapabilities {
    rdseed: bool,
    rdrand: bool,
}

/// Detect each hardware entropy instruction independently.
///
/// CPUID leaf 7 is queried only when the maximum basic leaf advertises it.
/// This distinction is load-bearing: RDRAND support does not imply RDSEED
/// support, and executing an unsupported instruction raises #UD in firmware.
#[cfg(feature = "kaslr")]
fn hardware_entropy_capabilities() -> HardwareEntropyCapabilities {
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    let maximum_basic_leaf = unsafe { __cpuid(0) }.eax;
    let rdrand = if maximum_basic_leaf >= 1 {
        (unsafe { __cpuid(1) }.ecx & (1 << 30)) != 0
    } else {
        false
    };
    let rdseed = if maximum_basic_leaf >= 7 {
        (unsafe { __cpuid_count(7, 0) }.ebx & (1 << 18)) != 0
    } else {
        false
    };

    HardwareEntropyCapabilities { rdseed, rdrand }
}

/// Probe hardware entropy safely before the permutation consumes additional
/// samples. RDSEED is preferred when present; RDRAND is retained as a
/// fallback. The capability set is carried through the whole permutation so
/// no later sample can execute an instruction that CPUID did not authorize;
/// transient RDSEED backpressure can still fall through to supported RDRAND.
/// A successful sample is deliberately discarded; provenance is published
/// only after the complete unbiased shuffle succeeds.
#[cfg(feature = "kaslr")]
fn probe_entropy_sources() -> Option<HardwareEntropyCapabilities> {
    let capabilities = hardware_entropy_capabilities();

    let rdseed_ready = capabilities.rdseed && unsafe { next_rdseed_u64() }.is_some();
    let rdrand_ready = capabilities.rdrand && unsafe { next_rdrand_u64() }.is_some();
    if rdseed_ready || rdrand_ready {
        Some(capabilities)
    } else {
        None
    }
}

#[cfg(feature = "kaslr")]
/// Read one RDSEED sample with bounded retries.
///
/// # Safety
///
/// The caller must first verify CPUID.07H:EBX[18]. Executing RDSEED without
/// that capability raises #UD before the bootloader can install an exception
/// handler.
unsafe fn next_rdseed_u64() -> Option<u64> {
    for _ in 0..16 {
        let value: u64;
        let success: u8;
        unsafe {
            core::arch::asm!(
                "rdseed {value}",
                "setc {success}",
                value = out(reg) value,
                success = out(reg_byte) success,
                options(nostack, nomem),
            );
        }
        if success == 1 {
            return Some(value);
        }
    }
    None
}

#[cfg(feature = "kaslr")]
#[inline]
fn read_tsc_entropy() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nostack, nomem, preserves_flags),
        );
    }
    (u64::from(high) << 32) | u64::from(low)
}

#[cfg(feature = "kaslr")]
/// Read one RDRAND sample with bounded retries.
///
/// # Safety
///
/// The caller must first verify CPUID.01H:ECX[30]. Executing RDRAND without
/// that capability raises #UD before the bootloader can install an exception
/// handler.
unsafe fn next_rdrand_u64() -> Option<u64> {
    for _ in 0..10 {
        let value: u64;
        let success: u8;
        unsafe {
            core::arch::asm!(
                "rdrand {value}",
                "setc {success}",
                value = out(reg) value,
                success = out(reg_byte) success,
                options(nostack, nomem),
            );
        }
        if success == 1 {
            return Some(value);
        }
    }
    None
}

#[cfg(feature = "kaslr")]
fn next_entropy_u64(sources: HardwareEntropyCapabilities) -> Option<u64> {
    let tsc = read_tsc_entropy();
    if sources.rdseed {
        if let Some(seed) = unsafe { next_rdseed_u64() } {
            return Some(seed ^ tsc.rotate_left(17));
        }
    }
    if sources.rdrand {
        return unsafe { next_rdrand_u64() }.map(|random| random ^ tsc.rotate_left(29));
    }
    None
}

#[cfg(feature = "kaslr")]
fn uniform_entropy_below(upper: u64, sources: HardwareEntropyCapabilities) -> Option<u64> {
    assert!(upper > 0, "entropy bound must be non-zero");
    let threshold = upper.wrapping_neg() % upper;
    for _ in 0..32 {
        let value = next_entropy_u64(sources)?;
        if value >= threshold {
            return Some(value % upper);
        }
    }
    None
}

/// Build a complete exact-address candidate order.
///
/// With healthy entropy this is an unbiased Fisher-Yates permutation, so the
/// first UEFI-allocatable member is uniform over the viable subset even when
/// much of the configured window is absent. If CPUID, RDRAND, or any shuffle
/// sample fails, discard the partial permutation and search every slot in a
/// deterministic order for availability without claiming KASLR.
fn kernel_placement_order() -> ([u16; KASLR_SLOT_COUNT], bool) {
    let mut deterministic = [0u16; KASLR_SLOT_COUNT];
    for (index, slot) in deterministic.iter_mut().enumerate() {
        *slot = u16::try_from(index).expect("KASLR slot index exceeds u16");
    }

    #[cfg(feature = "kaslr")]
    {
        let Some(sources) = probe_entropy_sources() else {
            return (deterministic, false);
        };
        let mut shuffled = deterministic;
        for upper in (2..=KASLR_SLOT_COUNT).rev() {
            let Some(other) = uniform_entropy_below(upper as u64, sources) else {
                return (deterministic, false);
            };
            shuffled.swap(upper - 1, other as usize);
        }
        (shuffled, true)
    }

    #[cfg(not(feature = "kaslr"))]
    {
        (deterministic, false)
    }
}

/// Allocate the kernel at an exact, relocatable address inside
/// the initial high-half physical window.
///
/// UEFI `AllocateType::Address` is the allocation authority. A memory-map
/// snapshot would introduce a stale-snapshot TOCTOU, so this consumes the
/// complete candidate order above and lets exact allocation decide. The first
/// exact allocation wins; no failed candidate publishes state.
fn allocate_kernel_image_pages(
    boot_services: &BootServices,
    pages: usize,
    alloc_bytes: u64,
) -> (u64, u64, bool) {
    assert!(
        pages > 0,
        "ELF kernel allocation must contain at least one page"
    );
    assert!(alloc_bytes > 0, "ELF kernel allocation must contain bytes");

    let (order, randomized) = kernel_placement_order();

    for (attempt, slot) in order.into_iter().enumerate() {
        let slide = u64::from(slot)
            .checked_mul(KASLR_SLIDE_GRANULARITY)
            .expect("KASLR slot multiplication overflow");
        let candidate = KERNEL_PHYS_BASE
            .checked_add(slide)
            .expect("KASLR physical base overflow");
        let candidate_end = candidate
            .checked_add(alloc_bytes)
            .expect("KASLR physical extent overflow");
        if candidate_end > KERNEL_PHYS_WINDOW_END {
            continue;
        }

        match boot_services.allocate_pages(
            AllocateType::Address(candidate),
            MemoryType::LOADER_DATA,
            pages,
        ) {
            Ok(allocated) => {
                if allocated != candidate {
                    let freed = unsafe { boot_services.free_pages(allocated, pages) };
                    assert!(
                        freed.is_ok(),
                        "UEFI returned and retained an unexpected kernel allocation"
                    );
                    panic!("UEFI violated exact-address kernel allocation semantics");
                }
                #[cfg(debug_assertions)]
                if attempt != 0 {
                    info!(
                        "Kernel placement used bounded fallback attempt {} of {}",
                        attempt + 1,
                        KASLR_SLOT_COUNT
                    );
                }
                #[cfg(not(debug_assertions))]
                if attempt != 0 {
                    info!("Kernel placement used bounded exact-address fallback");
                }
                return (allocated, slide, randomized);
            }
            Err(error) => match error.status() {
                uefi::Status::NOT_FOUND | uefi::Status::OUT_OF_RESOURCES => continue,
                uefi::Status::INVALID_PARAMETER => {
                    panic!("UEFI rejected a validated kernel allocation request")
                }
                _ => panic!("UEFI returned an unexpected kernel allocation failure"),
            },
        }
    }

    panic!(
        "FATAL: no contiguous {}-page kernel range exists in the bounded {}-slot high-half window",
        pages, KASLR_SLOT_COUNT
    );
}

/// Locate the ACPI RSDP via the UEFI configuration table.
///
/// Prefers ACPI 2.0 GUID, falls back to ACPI 1.0 GUID if not available.
/// Returns 0 if RSDP cannot be found.
fn find_rsdp_address(system_table: &SystemTable<Boot>) -> u64 {
    // Try ACPI 2.0 first (preferred)
    for entry in system_table.config_table() {
        if entry.guid == ACPI2_GUID {
            let addr = entry.address as usize as u64;
            info!("ACPI 2.0 RSDP found at 0x{:x}", addr);
            return addr;
        }
    }

    // Fall back to ACPI 1.0
    for entry in system_table.config_table() {
        if entry.guid == ACPI_GUID {
            let addr = entry.address as usize as u64;
            info!("ACPI 1.0 RSDP found at 0x{:x}", addr);
            return addr;
        }
    }

    info!("ACPI RSDP not found in UEFI configuration table");
    0
}

/// Read explicit UEFI LoadOptions (excluding `\cmdline.txt` fallback).
fn read_uefi_load_options(handle: Handle, system_table: &SystemTable<Boot>) -> (usize, [u8; 256]) {
    let mut cmdline = [0u8; 256];
    let mut cmdline_len = 0usize;

    let boot_services = system_table.boot_services();
    if let Ok(loaded_image) = boot_services.open_protocol_exclusive::<LoadedImage>(handle) {
        if let Some(bytes) = loaded_image.load_options_as_bytes() {
            let mut i = 0;
            while i + 1 < bytes.len() {
                let lo = bytes[i];
                let hi = bytes[i + 1];
                i += 2;
                if lo == 0 && hi == 0 {
                    break;
                }
                assert!(
                    cmdline_len < cmdline.len(),
                    "boot command line exceeds 256 bytes"
                );
                cmdline[cmdline_len] = if hi == 0 && lo <= 0x7F { lo } else { b'?' };
                cmdline_len += 1;
            }
        }
    }

    (cmdline_len, cmdline)
}

/// Read UEFI load options (boot command line) into a fixed-size ASCII buffer,
/// falling back to `\cmdline.txt` on the boot volume when no explicit options
/// were provided.
fn read_uefi_cmdline(
    handle: Handle,
    system_table: &SystemTable<Boot>,
    (mut cmdline_len, mut cmdline): (usize, [u8; 256]),
) -> (usize, [u8; 256]) {
    let boot_services = system_table.boot_services();

    // Fallback: if UEFI LoadOptions is empty, check optional `\cmdline.txt` on ESP
    // so universal kernel images can pass `selftest=0 init=/mnt/doom ...` cleanly.
    if cmdline_len == 0 {
        if let Ok(mut fs) = boot_services.get_image_file_system(handle) {
            if let Ok(mut root) = fs.open_volume() {
                let mut name_buf = [0u16; 16];
                if let Ok(path) = CStr16::from_str_with_buf("cmdline.txt", &mut name_buf) {
                    if let Ok(file_handle) = root.open(path, FileMode::Read, FileAttribute::empty())
                    {
                        if let Ok(FileType::Regular(mut reg)) = file_handle.into_type() {
                            let mut raw = [0u8; 257];
                            let mut total = 0usize;
                            while total < raw.len() {
                                match reg.read(&mut raw[total..]) {
                                    Ok(0) => break,
                                    Ok(n) => total += n,
                                    Err(_) => panic!("failed reading cmdline.txt"),
                                }
                            }
                            assert!(total <= cmdline.len(), "cmdline.txt exceeds 256 bytes");
                            while total > 0
                                && matches!(raw[total - 1], b'\n' | b'\r' | b' ' | b'\t' | 0)
                            {
                                total -= 1;
                            }
                            assert!(
                                !raw[..total].contains(&0),
                                "cmdline.txt contains embedded NUL"
                            );
                            cmdline[..total].copy_from_slice(&raw[..total]);
                            cmdline_len = total;
                        }
                    }
                }
            }
        }
    }

    (cmdline_len, cmdline)
}

/// Open the SimpleFileSystem volume that `BOOTX64.EFI` was loaded from,
/// falling back to the first enumerated filesystem handle only if the
/// loaded-image device handle does not expose `SimpleFileSystem`.
fn open_boot_fs(
    handle: Handle,
    boot_services: &BootServices,
) -> ScopedProtocol<'_, SimpleFileSystem> {
    if let Ok(fs) = boot_services.get_image_file_system(handle) {
        return fs;
    }
    let fs_handles = boot_services
        .locate_handle_buffer(uefi::table::boot::SearchType::ByProtocol(
            &SimpleFileSystem::GUID,
        ))
        .expect("Failed to locate file system handles");
    let fs_handle = fs_handles[0];
    boot_services
        .open_protocol_exclusive::<SimpleFileSystem>(fs_handle)
        .expect("Failed to open file system protocol")
}

/// Open a specific `SimpleFileSystem` volume when selected (e.g. an installed
/// local-disk ESP discovered while booting from Live media), otherwise open the
/// boot volume that `BOOTX64.EFI` was loaded from.
fn open_selected_fs(
    selected_fs: Option<Handle>,
    boot_image_handle: Handle,
    boot_services: &BootServices,
) -> ScopedProtocol<'_, SimpleFileSystem> {
    if let Some(fs_handle) = selected_fs {
        return boot_services
            .open_protocol_exclusive::<SimpleFileSystem>(fs_handle)
            .expect("Failed to open selected file system protocol");
    }
    open_boot_fs(boot_image_handle, boot_services)
}

pub(crate) struct BootEntry {
    pub(crate) title: String,
    pub(crate) id: Option<String>,
    pub(crate) role: BootRole,
    pub(crate) kernel: String,
    pub(crate) kernel_sha256: Option<[u8; 32]>,
    pub(crate) initramfs: Option<String>,
    pub(crate) initramfs_sha256: Option<[u8; 32]>,
    pub(crate) tries: Option<u8>,
    pub(crate) effective_tries: Option<u8>,
    pub(crate) cmdline: String,
    base_cmdline: String,
    inherited_policy: Option<FallbackPolicy>,
    /// Optional foreign `SimpleFileSystem` handle (e.g. an installed local-disk
    /// ESP detected when booting from Live ISO/USB media). `None` loads from
    /// the current boot volume.
    pub(crate) fs_handle: Option<Handle>,
    /// Optional rollback target residing on the same volume as a discovered
    /// foreign-disk entry (so a digest/ELF failure rolls back to the installed
    /// disk's own `known_good` rather than Live media).
    pub(crate) fallback_entry: Option<Box<BootEntry>>,
    /// Active entry IDs on a foreign volume (used to prune obsolete retry
    /// counters before updating `\loader\boot-tries.cfg`).
    pub(crate) volume_entry_ids: Vec<String>,
}

pub(crate) struct BootConfig {
    pub(crate) schema_version: u32,
    pub(crate) timeout_secs: u32,
    pub(crate) default_index: usize,
    pub(crate) known_good_index: Option<usize>,
    pub(crate) entries: Vec<BootEntry>,
    pub(crate) components: Vec<BootComponent>,
    pub(crate) warning: Option<String>,
    /// Boot-volume `(kernel_path, sha256)` pins captured before live-media menu
    /// truncation so emergency recovery never loses configured digests.
    boot_volume_digests: Vec<(String, [u8; 32])>,
}

impl BootConfig {
    fn from_parsed(parsed: ParsedBootConfig, tries_state: &BootTriesState) -> Self {
        let boot_volume_digests: Vec<(String, [u8; 32])> = parsed
            .entries
            .iter()
            .filter_map(|e| e.kernel_sha256.map(|d| (e.kernel.clone(), d)))
            .collect();
        let entries = parsed
            .entries
            .into_iter()
            .map(|e| {
                let effective_tries = effective_tries_for(&e, tries_state);
                BootEntry {
                    title: e.title,
                    id: e.id,
                    role: e.role,
                    kernel: e.kernel,
                    kernel_sha256: e.kernel_sha256,
                    initramfs: e.initramfs,
                    initramfs_sha256: e.initramfs_sha256,
                    tries: e.tries,
                    effective_tries,
                    cmdline: e.cmdline,
                    base_cmdline: e.base_cmdline,
                    inherited_policy: e.inherited_policy,
                    fs_handle: None,
                    fallback_entry: None,
                    volume_entry_ids: Vec::new(),
                }
            })
            .collect();
        Self {
            schema_version: parsed.schema_version,
            timeout_secs: parsed.timeout_secs,
            default_index: parsed.default_index,
            known_good_index: parsed.known_good_index,
            entries,
            components: parsed.components,
            warning: parsed.warning,
            boot_volume_digests,
        }
    }
}

enum FileReadOutcome {
    NotFound,
    Ok(Vec<u8>),
    Error,
}

/// Non-panicking bounded file reader for UEFI `SimpleFileSystem` volumes.
fn read_bounded_file(root_dir: &mut Directory, rel_path: &str, max_size: usize) -> FileReadOutcome {
    let mut name_buf = [0u16; 256];
    let Ok(path) = CStr16::from_str_with_buf(rel_path, &mut name_buf) else {
        return FileReadOutcome::Error;
    };
    let file_handle = match root_dir.open(path, FileMode::Read, FileAttribute::empty()) {
        Ok(h) => h,
        Err(err) if err.status() == Status::NOT_FOUND => return FileReadOutcome::NotFound,
        Err(_) => return FileReadOutcome::Error,
    };
    let Ok(FileType::Regular(mut reg)) = file_handle.into_type() else {
        return FileReadOutcome::Error;
    };
    let Ok(info) = reg.get_boxed_info::<FileInfo>() else {
        return FileReadOutcome::Error;
    };
    let Ok(file_size) = usize::try_from(info.file_size()) else {
        return FileReadOutcome::Error;
    };
    if file_size == 0 || file_size > max_size {
        return FileReadOutcome::Error;
    }
    let mut data = Vec::new();
    if data.try_reserve_exact(file_size).is_err() {
        return FileReadOutcome::Error;
    }
    data.resize(file_size, 0);
    let mut read_total = 0usize;
    while read_total < file_size {
        let Ok(n) = reg.read(&mut data[read_total..]) else {
            return FileReadOutcome::Error;
        };
        if n == 0 {
            return FileReadOutcome::Error;
        }
        read_total += n;
    }
    FileReadOutcome::Ok(data)
}

enum TriesWriteOutcome {
    Persisted,
    ReadOnlyMedia,
    Failed(Status),
}

fn write_small_file(
    root_dir: &mut Directory,
    rel_path: &str,
    payload: &[u8],
) -> Result<(), Status> {
    let mut path_buf = [0u16; 64];
    let path = CStr16::from_str_with_buf(rel_path, &mut path_buf)
        .map_err(|_| Status::INVALID_PARAMETER)?;
    // Delete any existing file first so shorter updates never leave trailing bytes on FAT32.
    match root_dir.open(path, FileMode::ReadWrite, FileAttribute::empty()) {
        Ok(existing) => {
            existing.delete().map_err(|e| e.status())?;
        }
        Err(err) if err.status() == Status::NOT_FOUND => {}
        Err(err) => return Err(err.status()),
    }
    let created = root_dir
        .open(path, FileMode::CreateReadWrite, FileAttribute::empty())
        .map_err(|e| e.status())?;
    let mut reg = match created.into_type().map_err(|e| e.status())? {
        FileType::Regular(f) => f,
        _ => return Err(Status::UNSUPPORTED),
    };
    reg.write(payload).map_err(|e| e.status())?;
    reg.flush().map_err(|e| e.status())
}

fn read_boot_tries_from_volume(root_dir: &mut Directory) -> BootTriesState {
    if let FileReadOutcome::Ok(bytes) =
        read_bounded_file(root_dir, "loader\\boot-tries.cfg", MAX_BOOT_TRIES_SIZE)
    {
        if let Some(parsed) = BootTriesState::parse_strict(&bytes) {
            return parsed;
        }
        warn!("Primary \\loader\\boot-tries.cfg is corrupt; checking \\loader\\boot-tries.cfg.bak");
    }
    if let FileReadOutcome::Ok(bak_bytes) =
        read_bounded_file(root_dir, "loader\\boot-tries.cfg.bak", MAX_BOOT_TRIES_SIZE)
    {
        if let Some(parsed) = BootTriesState::parse_strict(&bak_bytes) {
            warn!("Recovered retry counters from \\loader\\boot-tries.cfg.bak");
            return parsed;
        }
    }
    BootTriesState::default()
}

/// Durable best-effort persistence of `\loader\boot-tries.cfg` on a writable ESP.
/// Copies any valid existing state to `\loader\boot-tries.cfg.bak` BEFORE replacing
/// the primary file so an interrupted write never resets exhausted retry counters.
/// Explicitly distinguishes read-only media (`WRITE_PROTECTED` / `ACCESS_DENIED`)
/// from writable-ESP errors (`VOLUME_FULL`, I/O failure) so callers can fail over
/// to `known_good` instead of looping a failing staged kernel indefinitely.
fn write_boot_tries_to_volume(
    root_dir: &mut Directory,
    state: &BootTriesState,
) -> TriesWriteOutcome {
    let serialized = state.serialize();
    let payload = serialized.as_bytes();
    if payload.is_empty() || payload.len() > MAX_BOOT_TRIES_SIZE {
        return TriesWriteOutcome::Failed(Status::INVALID_PARAMETER);
    }
    let volume_read_only = root_dir
        .get_boxed_info::<FileSystemInfo>()
        .map(|info| info.read_only())
        .unwrap_or(false);
    let classify = |st: Status| -> TriesWriteOutcome {
        if st == Status::WRITE_PROTECTED || (st == Status::ACCESS_DENIED && volume_read_only) {
            TriesWriteOutcome::ReadOnlyMedia
        } else {
            TriesWriteOutcome::Failed(st)
        }
    };
    // Preserve the previous valid primary state in `.bak` before deleting primary.
    if let FileReadOutcome::Ok(prev_bytes) =
        read_bounded_file(root_dir, "loader\\boot-tries.cfg", MAX_BOOT_TRIES_SIZE)
    {
        if BootTriesState::parse_strict(&prev_bytes).is_some() {
            if let Err(st) = write_small_file(root_dir, "loader\\boot-tries.cfg.bak", &prev_bytes) {
                return classify(st);
            }
        }
    }
    match write_small_file(root_dir, "loader\\boot-tries.cfg", payload) {
        Ok(()) => TriesWriteOutcome::Persisted,
        Err(st) => classify(st),
    }
}

fn parse_and_apply_boot_config(
    raw: &[u8],
    tries_state: &BootTriesState,
    prefix_warning: Option<&str>,
    max_cmdline_bytes: usize,
    load_options: &str,
) -> Option<BootConfig> {
    let mut parsed = parse_boot_config(raw)?;
    let rolled_back_from = apply_boot_tries_policy_with_options(
        &mut parsed,
        tries_state,
        max_cmdline_bytes,
        load_options,
    );
    if let Some(ref failed) = rolled_back_from {
        warn!(
            "P0 auto-rollback triggered: {} exhausted tries, switching default to entry [{}]",
            failed,
            parsed.default_index + 1
        );
    }
    if let Some(prefix) = prefix_warning {
        parsed.warning = match parsed.warning {
            Some(existing) => Some(format!("{} | {}", prefix, existing)),
            None => Some(prefix.to_string()),
        };
    }
    Some(BootConfig::from_parsed(parsed, tries_state))
}

fn synthesize_emergency_fallback_config(
    root_dir: &mut Directory,
    reason: &str,
) -> Option<BootConfig> {
    let fallback_kernel = if regular_file_exists_nonempty(
        root_dir,
        "nilix\\fallback\\kernel.elf",
        KERNEL_MAX_FILE_SIZE,
    ) {
        "nilix\\fallback\\kernel.elf"
    } else if regular_file_exists_nonempty(root_dir, "kernel.elf", KERNEL_MAX_FILE_SIZE) {
        "kernel.elf"
    } else {
        return None;
    };
    warn!(
        "{}; synthesizing emergency recovery entry for \\{}",
        reason, fallback_kernel
    );
    Some(BootConfig {
        schema_version: 2,
        timeout_secs: 3,
        default_index: 0,
        known_good_index: Some(0),
        entries: alloc::vec![BootEntry {
            title: "Nilix OS Emergency Recovery (Fallback Kernel)".to_string(),
            id: Some("recovery".to_string()),
            role: BootRole::Recovery,
            kernel: fallback_kernel.to_string(),
            kernel_sha256: None,
            initramfs: None,
            initramfs_sha256: None,
            tries: None,
            effective_tries: None,
            // No parseable selection survives here. Firmware LoadOptions
            // still apply at handoff and in the automatic digest check.
            cmdline: RECOVERY_CMDLINE.to_string(),
            base_cmdline: RECOVERY_CMDLINE.to_string(),
            inherited_policy: Some(FallbackPolicy::default()),
            fs_handle: None,
            fallback_entry: None,
            volume_entry_ids: Vec::new(),
        }],
        components: Vec::new(),
        warning: Some(reason.to_string()),
        boot_volume_digests: Vec::new(),
    })
}

/// 4-level fail-safe `\loader\nilix.cfg` discovery (never panics on corrupt config):
///   Level 1: `\loader\nilix.cfg` (schema v1/v2 + `boot-tries.cfg` auto-rollback)
///   Level 2: `\loader\nilix.cfg.bak` when primary is missing/corrupt
///   Level 3: Emergency recovery entry (`\nilix\fallback\kernel.elf` -> `\kernel.elf`)
///   Legacy : When neither `nilix.cfg` nor `nilix.cfg.bak` exists, returns `None`
///            so legacy single-kernel ESP images boot `\kernel.elf` directly.
fn try_read_boot_config_failsafe(
    root_dir: &mut Directory,
    max_cmdline_bytes: usize,
    load_options: &str,
) -> (Option<BootConfig>, BootTriesState) {
    let tries_state = read_boot_tries_from_volume(root_dir);

    let primary_missing = match read_bounded_file(root_dir, "loader\\nilix.cfg", MAX_BOOT_CFG_SIZE)
    {
        FileReadOutcome::Ok(bytes) => {
            if let Some(cfg) = parse_and_apply_boot_config(
                &bytes,
                &tries_state,
                None,
                max_cmdline_bytes,
                load_options,
            ) {
                return (Some(cfg), tries_state);
            }
            warn!("Primary \\loader\\nilix.cfg is malformed; attempting \\loader\\nilix.cfg.bak");
            false
        }
        FileReadOutcome::Error => {
            warn!(
                "Primary \\loader\\nilix.cfg could not be read; attempting \\loader\\nilix.cfg.bak"
            );
            false
        }
        FileReadOutcome::NotFound => true,
    };

    // Level 2: backup config.
    match read_bounded_file(root_dir, "loader\\nilix.cfg.bak", MAX_BOOT_CFG_SIZE) {
        FileReadOutcome::Ok(bak_bytes) => {
            let warn_msg = if primary_missing {
                "WARN: primary nilix.cfg missing, using .bak"
            } else {
                "WARN: primary nilix.cfg corrupt, using .bak"
            };
            if let Some(cfg) = parse_and_apply_boot_config(
                &bak_bytes,
                &tries_state,
                Some(warn_msg),
                max_cmdline_bytes,
                load_options,
            ) {
                warn!("{}", warn_msg);
                return (Some(cfg), tries_state);
            }
            warn!("Backup \\loader\\nilix.cfg.bak is also malformed");
        }
        FileReadOutcome::NotFound if primary_missing => {
            // Legacy no-config volume (single `\kernel.elf`).
            return (None, tries_state);
        }
        FileReadOutcome::NotFound | FileReadOutcome::Error => {
            warn!("Backup \\loader\\nilix.cfg.bak unavailable");
        }
    }

    // Level 3: emergency recovery entry.
    let reason = "WARN: nilix.cfg and .bak unusable, using fallback kernel";
    (
        synthesize_emergency_fallback_config(root_dir, reason),
        tries_state,
    )
}

/// Best-effort, non-panicking `\loader\nilix.cfg` reader used when probing
/// secondary UEFI `SimpleFileSystem` volumes for an installed Nilix OS.
fn try_read_boot_config_best_effort(
    root_dir: &mut Directory,
    max_cmdline_bytes: usize,
    load_options: &str,
) -> Option<BootConfig> {
    let tries_state = read_boot_tries_from_volume(root_dir);
    if let FileReadOutcome::Ok(bytes) =
        read_bounded_file(root_dir, "loader\\nilix.cfg", MAX_BOOT_CFG_SIZE)
    {
        if let Some(cfg) =
            parse_and_apply_boot_config(&bytes, &tries_state, None, max_cmdline_bytes, load_options)
        {
            return Some(cfg);
        }
    }
    if let FileReadOutcome::Ok(bak_bytes) =
        read_bounded_file(root_dir, "loader\\nilix.cfg.bak", MAX_BOOT_CFG_SIZE)
    {
        if let Some(cfg) = parse_and_apply_boot_config(
            &bak_bytes,
            &tries_state,
            Some("WARN: local disk nilix.cfg corrupt, using .bak"),
            max_cmdline_bytes,
            load_options,
        ) {
            return Some(cfg);
        }
    }
    None
}

/// Non-panicking check that a relative UEFI file path exists on `root_dir`,
/// is a regular file, and has a valid size within `1..=max_size`.
fn regular_file_exists_nonempty(root_dir: &mut Directory, rel_path: &str, max_size: usize) -> bool {
    let mut path_buf = [0u16; 256];
    let Ok(uefi_path) = CStr16::from_str_with_buf(rel_path, &mut path_buf) else {
        return false;
    };
    let Ok(file_handle) = root_dir.open(uefi_path, FileMode::Read, FileAttribute::empty()) else {
        return false;
    };
    let Ok(FileType::Regular(mut reg)) = file_handle.into_type() else {
        return false;
    };
    let Ok(info) = reg.get_boxed_info::<FileInfo>() else {
        return false;
    };
    let Ok(size) = usize::try_from(info.file_size()) else {
        return false;
    };
    size > 0 && size <= max_size
}

fn is_installed_os_entry(entry: &BootEntry) -> bool {
    let mut has_disk_root = false;
    for tok in entry.cmdline.split_ascii_whitespace() {
        if tok == "root=live" {
            return false;
        }
        if tok.starts_with("root=PARTUUID=")
            || tok.starts_with("root=UUID=")
            || tok.starts_with("root=LABEL=")
            || tok.starts_with("root=/dev/")
        {
            has_disk_root = true;
        }
    }
    has_disk_root
}

fn is_live_boot_config(cfg: &BootConfig) -> bool {
    if cfg.entries.is_empty() {
        return false;
    }
    let mut any_live = false;
    for entry in &cfg.entries {
        if is_installed_os_entry(entry) {
            return false;
        }
        if entry
            .cmdline
            .split_ascii_whitespace()
            .any(|tok| tok == "root=live")
        {
            any_live = true;
        }
    }
    any_live
}

/// When booted from Live ISO/USB media (`root=live`), scan all other UEFI
/// `SimpleFileSystem` handles for an installed Nilix OS ESP containing a valid
/// `\loader\nilix.cfg` (`root=PARTUUID=...`) and non-empty kernel image.
///
/// This guarantees that rebooting after installation boots straight into the
/// installed local disk even when the Live ISO/USB remains attached ahead of
/// the hard disk in firmware boot order.
fn discover_installed_os_entry(
    boot_image_handle: Handle,
    boot_services: &BootServices,
    max_cmdline_bytes: usize,
    load_options: &str,
) -> Option<BootEntry> {
    let boot_dev_handle = boot_services
        .open_protocol_exclusive::<LoadedImage>(boot_image_handle)
        .ok()
        .and_then(|li| li.device());

    let fs_handles = boot_services
        .locate_handle_buffer(uefi::table::boot::SearchType::ByProtocol(
            &SimpleFileSystem::GUID,
        ))
        .ok()?;

    for &fs_handle in fs_handles.iter() {
        if Some(fs_handle) == boot_dev_handle {
            continue;
        }
        let Ok(mut fs) = boot_services.open_protocol_exclusive::<SimpleFileSystem>(fs_handle)
        else {
            continue;
        };
        let Ok(mut root_dir) = fs.open_volume() else {
            continue;
        };
        let Some(other_cfg) =
            try_read_boot_config_best_effort(&mut root_dir, max_cmdline_bytes, load_options)
        else {
            continue;
        };
        let is_eligible = |idx: usize, e: &BootEntry| {
            is_installed_os_entry(e)
                && e.effective_tries != Some(0)
                && (e.effective_tries.is_none()
                    || (e.id.is_some() && other_cfg.known_good_index.is_some_and(|kg| kg != idx)))
        };
        let selected_idx = other_cfg
            .entries
            .get(other_cfg.default_index)
            .filter(|e| is_eligible(other_cfg.default_index, e))
            .map(|_| other_cfg.default_index)
            .or_else(|| {
                other_cfg
                    .entries
                    .iter()
                    .enumerate()
                    .find(|(idx, e)| is_eligible(*idx, e))
                    .map(|(idx, _)| idx)
            });
        let Some(sel_idx) = selected_idx else {
            continue;
        };
        let entry = &other_cfg.entries[sel_idx];
        if !regular_file_exists_nonempty(&mut root_dir, &entry.kernel, KERNEL_MAX_FILE_SIZE) {
            continue;
        }
        if let Some(ref initrd) = entry.initramfs {
            if !regular_file_exists_nonempty(&mut root_dir, initrd, INITRAMFS_MAX_FILE_SIZE) {
                continue;
            }
        }
        let volume_entry_ids: Vec<String> = other_cfg
            .entries
            .iter()
            .filter_map(|e| e.id.clone())
            .collect();
        let fallback_entry = other_cfg.known_good_index.and_then(|kg_idx| {
            if kg_idx == sel_idx || kg_idx >= other_cfg.entries.len() {
                return None;
            }
            let kg = &other_cfg.entries[kg_idx];
            if !is_installed_os_entry(kg)
                || !regular_file_exists_nonempty(&mut root_dir, &kg.kernel, KERNEL_MAX_FILE_SIZE)
            {
                return None;
            }
            if let Some(ref initrd) = kg.initramfs {
                if !regular_file_exists_nonempty(&mut root_dir, initrd, INITRAMFS_MAX_FILE_SIZE) {
                    return None;
                }
            }
            Some(Box::new(BootEntry {
                title: kg.title.clone(),
                id: kg.id.clone(),
                role: kg.role,
                kernel: kg.kernel.clone(),
                kernel_sha256: kg.kernel_sha256,
                initramfs: kg.initramfs.clone(),
                initramfs_sha256: kg.initramfs_sha256,
                tries: kg.tries,
                effective_tries: kg.effective_tries,
                cmdline: kg.cmdline.clone(),
                base_cmdline: kg.base_cmdline.clone(),
                inherited_policy: kg.inherited_policy,
                fs_handle: Some(fs_handle),
                fallback_entry: None,
                volume_entry_ids: Vec::new(),
            }))
        });
        return Some(BootEntry {
            title: alloc::format!("Boot Installed Nilix OS (Local Disk) - {}", entry.title),
            id: entry.id.clone(),
            role: entry.role,
            kernel: entry.kernel.clone(),
            kernel_sha256: entry.kernel_sha256,
            initramfs: entry.initramfs.clone(),
            initramfs_sha256: entry.initramfs_sha256,
            tries: entry.tries,
            effective_tries: entry.effective_tries,
            cmdline: entry.cmdline.clone(),
            base_cmdline: entry.base_cmdline.clone(),
            inherited_policy: entry.inherited_policy,
            fs_handle: Some(fs_handle),
            fallback_entry,
            volume_entry_ids,
        });
    }
    None
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum MenuMode {
    Main,
    EditCmdline,
    SelectComponents,
}

pub(crate) fn format_selected_components(cfg: &BootConfig, enabled: &[bool]) -> String {
    let mut out = String::new();
    for (comp, &on) in cfg.components.iter().zip(enabled.iter()) {
        if on {
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(&comp.id);
        }
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

fn build_untruncated_components_cmdline(
    base: &str,
    components: &[BootComponent],
    enabled: &[bool],
    force_append: bool,
) -> String {
    let mut normalized = String::new();
    let mut has_explicit_pkgs = false;
    for tok in base.split_ascii_whitespace() {
        if tok.starts_with("nilix.pkgs=") {
            has_explicit_pkgs = true;
        }
        if !normalized.is_empty() {
            normalized.push(' ');
        }
        normalized.push_str(tok);
    }
    if components.is_empty() || (!force_append && !has_explicit_pkgs) {
        return normalized;
    }

    let mut stripped = String::new();
    for tok in normalized.split_ascii_whitespace() {
        if tok.starts_with("nilix.pkgs=") {
            continue;
        }
        if !stripped.is_empty() {
            stripped.push(' ');
        }
        stripped.push_str(tok);
    }
    if !stripped.is_empty() {
        stripped.push(' ');
    }
    stripped.push_str("nilix.pkgs=");
    let mut any = false;
    for (comp, &on) in components.iter().zip(enabled.iter()) {
        if !on {
            continue;
        }
        if any {
            stripped.push(',');
        }
        stripped.push_str(&comp.id);
        any = true;
    }
    if !any {
        stripped.push_str("none");
    }
    stripped
}

fn apply_components_to_cmdline(
    base: &str,
    cfg: &BootConfig,
    enabled: &[bool],
    force_append: bool,
    limit: usize,
) -> (String, bool) {
    match apply_components_to_cmdline_checked(base, &cfg.components, enabled, force_append, limit) {
        Ok(cmdline) => (cmdline, false),
        Err(_) => {
            // If an optional auto-rollback marker pushed the entry over the
            // component-expanded cmdline budget (either imported expansion or
            // manual component selection), omit the optional marker so the
            // known-good entry remains bootable.
            if base
                .split_ascii_whitespace()
                .any(|t| t.starts_with("nilix.rollback_from="))
            {
                let without_rb = boot_config::strip_rollback_marker(base);
                if let Ok(cmdline) = apply_components_to_cmdline_checked(
                    &without_rb,
                    &cfg.components,
                    enabled,
                    force_append,
                    limit,
                ) {
                    return (cmdline, false);
                }
            }
            // Retain the full untruncated command line so EditCmdline never
            // loses trailing tokens (e.g. `profile=secure`) and cannot clear
            // `cmdline_truncated` by saving an unchanged preview.
            let full =
                build_untruncated_components_cmdline(base, &cfg.components, enabled, force_append);
            (full, true)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_boot_menu(
    system_table: &mut SystemTable<Boot>,
    gui: &mut Option<gui::GuiCanvas>,
    cfg: &BootConfig,
    selected: usize,
    cmdline: &str,
    cmdline_truncated: bool,
    max_cmdline_bytes: usize,
    remaining_secs: Option<u32>,
    mode: MenuMode,
    comp_enabled: &[bool],
    comp_customized: bool,
    comp_cursor: usize,
) {
    {
        let stdout = system_table.stdout();
        let _ = stdout.clear();
        if mode == MenuMode::SelectComponents {
            let _ = writeln!(
                stdout,
                "======================================================================"
            );
            let _ = writeln!(
                stdout,
                "  Nilix OS x86_64 - Software & Package Selection (GNU/glibc 2.41)"
            );
            let _ = writeln!(
                stdout,
                "======================================================================"
            );
            let _ = writeln!(stdout);
            for (idx, comp) in cfg.components.iter().enumerate() {
                let cursor = if idx == comp_cursor { ">" } else { " " };
                let check = if comp_enabled.get(idx).copied().unwrap_or(false) {
                    "X"
                } else {
                    " "
                };
                let _ = writeln!(
                    stdout,
                    "  {} [{}] {} ({})",
                    cursor, check, comp.label, comp.id
                );
            }
            let _ = writeln!(stdout);
            let _ = writeln!(
                stdout,
                "  Selected : {}",
                format_selected_components(cfg, comp_enabled)
            );
            let _ = writeln!(stdout);
            let _ = writeln!(
                stdout,
                "  Up/Down: Move | Space: Toggle | a: All | n: None | Enter: Apply | Esc: Back"
            );
        } else {
            let _ = writeln!(
                stdout,
                "======================================================================"
            );
            let _ = writeln!(
                stdout,
                "  Nilix OS x86_64 UEFI Boot Manager (schema v{})",
                cfg.schema_version
            );
            let _ = writeln!(
                stdout,
                "======================================================================"
            );
            if let Some(ref warn_msg) = cfg.warning {
                let _ = writeln!(stdout, "  [!] {}", warn_msg);
            }
            let _ = writeln!(stdout);
            let max_vis = MAX_TEXT_VISIBLE_ENTRIES;
            let view_start = if selected >= max_vis {
                selected + 1 - max_vis
            } else {
                0
            };
            let view_end = (view_start + max_vis).min(cfg.entries.len());
            if view_start > 0 {
                let _ = writeln!(stdout, "      ^ {} more above (Up/PgUp)", view_start);
            }
            for (idx, entry) in cfg
                .entries
                .iter()
                .enumerate()
                .skip(view_start)
                .take(max_vis)
            {
                let marker = if idx == selected { ">" } else { " " };
                let role_suffix = match entry.role {
                    BootRole::Staged => match entry.effective_tries {
                        Some(t) => format!(" [TESTING: {} tries left]", t),
                        None => " [TESTING]".to_string(),
                    },
                    BootRole::KnownGood => " [KNOWN-GOOD]".to_string(),
                    BootRole::Recovery => " [RECOVERY]".to_string(),
                    BootRole::Previous => " [PREVIOUS]".to_string(),
                    _ => String::new(),
                };
                if cfg.entries.len() > 9 {
                    let _ = writeln!(
                        stdout,
                        "  {} [{:2}] {}{}",
                        marker,
                        idx + 1,
                        entry.title,
                        role_suffix
                    );
                } else {
                    let _ = writeln!(
                        stdout,
                        "  {} [{}] {}{}",
                        marker,
                        idx + 1,
                        entry.title,
                        role_suffix
                    );
                }
            }
            if view_end < cfg.entries.len() {
                let _ = writeln!(
                    stdout,
                    "      v {} more below (Down/PgDn)",
                    cfg.entries.len() - view_end
                );
            }
            let _ = writeln!(stdout);
            let _ = writeln!(stdout, "  Kernel   : \\{}", cfg.entries[selected].kernel);
            if let Some(ref initrd) = cfg.entries[selected].initramfs {
                let _ = writeln!(stdout, "  Initramfs: \\{}", initrd);
            }
            if !cfg.components.is_empty() {
                if comp_customized {
                    let _ = writeln!(
                        stdout,
                        "  Packages : {}",
                        format_selected_components(cfg, comp_enabled)
                    );
                } else {
                    let _ = writeln!(
                        stdout,
                        "  Packages : (profile defaults; press 'c' to customize)"
                    );
                }
            }
            if mode == MenuMode::EditCmdline {
                let _ = writeln!(stdout, "  Cmdline  : {}_", cmdline);
                let _ = writeln!(stdout);
                let _ = writeln!(
                    stdout,
                    "  [EDIT MODE] Type ASCII | Backspace | Enter: Save | Esc: Cancel"
                );
            } else {
                let _ = writeln!(stdout, "  Cmdline  : {}", cmdline);
                if cmdline_truncated {
                    let _ = writeln!(
                        stdout,
                        "  [!] ERROR: Cmdline exceeds {}B limit (trailing tokens would be dropped; press 'e' to shorten)",
                        max_cmdline_bytes
                    );
                }
                let _ = writeln!(stdout);
                let max_digit = cfg.entries.len().min(9);
                let rb_hint = if cfg.known_good_index.is_some() {
                    " | r: Known-Good"
                } else {
                    ""
                };
                if cfg.components.is_empty() {
                    let _ = writeln!(
                        stdout,
                        "  Up/Down/PgUp/PgDn or 1-{}: Select | Enter: Boot | e: Edit{} | Space: Pause",
                        max_digit, rb_hint
                    );
                } else {
                    let _ = writeln!(
                        stdout,
                        "  Up/Down or 1-{}: Select | Enter: Boot | c: Pkgs | e: Edit{} | Space: Pause",
                        max_digit, rb_hint
                    );
                }
                match remaining_secs {
                    Some(secs) => {
                        let _ = writeln!(stdout, "  Auto-booting selected entry in {}s...", secs);
                    }
                    None => {
                        let _ = writeln!(stdout, "  Auto-boot countdown paused.");
                    }
                }
            }
        }
    }

    if let Some(ref mut canvas) = gui {
        canvas.render_menu(
            cfg,
            selected,
            cmdline,
            cmdline_truncated,
            max_cmdline_bytes,
            remaining_secs,
            mode,
            comp_enabled,
            comp_customized,
            comp_cursor,
        );
    }
}

fn run_boot_menu(
    system_table: &mut SystemTable<Boot>,
    cfg: &BootConfig,
    max_cmdline_bytes: usize,
) -> (usize, String, bool) {
    let mut selected = cfg.default_index;
    let mut comp_enabled: Vec<bool> = cfg.components.iter().map(|c| c.default_enabled).collect();
    let mut comp_customized = false;
    let (mut cmdline, mut cmdline_truncated) = apply_components_to_cmdline(
        &cfg.entries[selected].cmdline,
        cfg,
        &comp_enabled,
        false,
        max_cmdline_bytes,
    );

    if cfg.timeout_secs == 0 {
        return (selected, cmdline, cmdline_truncated);
    }

    // Disable the default 5-minute UEFI boot watchdog while interactive menu
    // input or a paused countdown is active so firmware does not reset mid-edit.
    let _ = system_table
        .boot_services()
        .set_watchdog_timer(0, 0x10000, None);

    let Some(key_event) = system_table.stdin().wait_for_key_event() else {
        return (selected, cmdline, cmdline_truncated);
    };
    let timer_event = match unsafe {
        system_table
            .boot_services()
            .create_event(EventType::TIMER, Tpl::APPLICATION, None, None)
    } {
        Ok(ev) => ev,
        Err(_) => return (selected, cmdline, cmdline_truncated),
    };
    if system_table
        .boot_services()
        .set_timer(&timer_event, TimerTrigger::Periodic(10_000_000))
        .is_err()
    {
        let _ = system_table.boot_services().close_event(timer_event);
        return (selected, cmdline, cmdline_truncated);
    }

    let mut gui_canvas = gui::GuiCanvas::try_init(system_table.boot_services());
    let mut remaining_secs: Option<u32> = Some(cfg.timeout_secs);
    let mut mode = MenuMode::Main;
    let mut edit_backup = String::new();
    let mut comp_backup: Vec<bool> = Vec::new();
    let mut comp_cursor: usize = 0;
    let mut ignore_next_lf = false;
    let mut events = [key_event, timer_event];

    render_boot_menu(
        system_table,
        &mut gui_canvas,
        cfg,
        selected,
        &cmdline,
        cmdline_truncated,
        max_cmdline_bytes,
        remaining_secs,
        mode,
        &comp_enabled,
        comp_customized,
        comp_cursor,
    );

    loop {
        let signalled = match system_table.boot_services().wait_for_event(&mut events) {
            Ok(idx) => idx,
            Err(_) => break,
        };

        if signalled == 1 {
            if mode == MenuMode::Main {
                if let Some(secs) = remaining_secs {
                    if secs <= 1 {
                        break;
                    }
                    remaining_secs = Some(secs - 1);
                    render_boot_menu(
                        system_table,
                        &mut gui_canvas,
                        cfg,
                        selected,
                        &cmdline,
                        cmdline_truncated,
                        max_cmdline_bytes,
                        remaining_secs,
                        mode,
                        &comp_enabled,
                        comp_customized,
                        comp_cursor,
                    );
                }
            }
            continue;
        }

        // Key pressed: drain pending keys from stdin.
        let mut boot_now = false;
        let mut dirty = false;
        while let Ok(Some(key)) = system_table.stdin().read_key() {
            if ignore_next_lf {
                ignore_next_lf = false;
                if let Key::Printable(ch) = key {
                    if u16::from(ch) == b'\n' as u16 {
                        continue;
                    }
                }
            }
            match mode {
                MenuMode::EditCmdline => match key {
                    Key::Special(ScanCode::ESCAPE) => {
                        cmdline = edit_backup.clone();
                        mode = MenuMode::Main;
                        dirty = true;
                    }
                    Key::Printable(ch) => {
                        let raw = u16::from(ch);
                        if raw == b'\r' as u16 || raw == b'\n' as u16 {
                            if raw == b'\r' as u16 {
                                ignore_next_lf = true;
                            }
                            cmdline_truncated =
                                clamp_cmdline_tokens_checked(&cmdline, max_cmdline_bytes).is_err();
                            mode = MenuMode::Main;
                            dirty = true;
                        } else if raw == 0x08 {
                            cmdline.pop();
                            dirty = true;
                        } else if (0x20..=0x7E).contains(&raw) && cmdline.len() < max_cmdline_bytes
                        {
                            cmdline.push(raw as u8 as char);
                            dirty = true;
                        }
                    }
                    _ => {}
                },
                MenuMode::SelectComponents => match key {
                    Key::Special(ScanCode::ESCAPE) => {
                        comp_enabled = comp_backup.clone();
                        mode = MenuMode::Main;
                        dirty = true;
                    }
                    Key::Special(ScanCode::UP) => {
                        if !cfg.components.is_empty() {
                            comp_cursor = if comp_cursor == 0 {
                                cfg.components.len() - 1
                            } else {
                                comp_cursor - 1
                            };
                            dirty = true;
                        }
                    }
                    Key::Special(ScanCode::DOWN) => {
                        if !cfg.components.is_empty() {
                            comp_cursor = (comp_cursor + 1) % cfg.components.len();
                            dirty = true;
                        }
                    }
                    Key::Printable(ch) => {
                        let raw = u16::from(ch);
                        if raw == b' ' as u16 {
                            if let Some(slot) = comp_enabled.get_mut(comp_cursor) {
                                *slot = !*slot;
                                dirty = true;
                            }
                        } else if raw == b'a' as u16 || raw == b'A' as u16 {
                            for slot in comp_enabled.iter_mut() {
                                *slot = true;
                            }
                            dirty = true;
                        } else if raw == b'n' as u16 || raw == b'N' as u16 {
                            for slot in comp_enabled.iter_mut() {
                                *slot = false;
                            }
                            dirty = true;
                        } else if raw == b'\r' as u16 || raw == b'\n' as u16 {
                            if raw == b'\r' as u16 {
                                ignore_next_lf = true;
                            }
                            comp_customized = true;
                            let (next_cmd, next_trunc) = apply_components_to_cmdline(
                                &cmdline,
                                cfg,
                                &comp_enabled,
                                true,
                                max_cmdline_bytes,
                            );
                            cmdline = next_cmd;
                            cmdline_truncated = next_trunc;
                            mode = MenuMode::Main;
                            dirty = true;
                        }
                    }
                    _ => {}
                },
                MenuMode::Main => match key {
                    Key::Special(ScanCode::UP) => {
                        remaining_secs = None;
                        selected = if selected == 0 {
                            cfg.entries.len() - 1
                        } else {
                            selected - 1
                        };
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Special(ScanCode::DOWN) => {
                        remaining_secs = None;
                        selected = (selected + 1) % cfg.entries.len();
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Special(ScanCode::PAGE_UP) => {
                        remaining_secs = None;
                        selected = selected.saturating_sub(MAX_TEXT_VISIBLE_ENTRIES);
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Special(ScanCode::PAGE_DOWN) => {
                        remaining_secs = None;
                        selected = (selected + MAX_TEXT_VISIBLE_ENTRIES)
                            .min(cfg.entries.len().saturating_sub(1));
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Special(ScanCode::HOME) => {
                        remaining_secs = None;
                        selected = 0;
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Special(ScanCode::END) => {
                        remaining_secs = None;
                        selected = cfg.entries.len().saturating_sub(1);
                        (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                            &cfg.entries[selected].cmdline,
                            cfg,
                            &comp_enabled,
                            comp_customized && cfg.entries[selected].fs_handle.is_none(),
                            max_cmdline_bytes,
                        );
                        dirty = true;
                    }
                    Key::Printable(ch) => {
                        let raw = u16::from(ch);
                        if raw == b'\r' as u16 || raw == b'\n' as u16 {
                            if cmdline_truncated {
                                remaining_secs = None;
                                dirty = true;
                            } else {
                                boot_now = true;
                                break;
                            }
                        } else if raw == b' ' as u16 {
                            remaining_secs = None;
                            dirty = true;
                        } else if raw == b'r' as u16 || raw == b'R' as u16 {
                            if let Some(kg_idx) = cfg.known_good_index {
                                if kg_idx < cfg.entries.len() {
                                    remaining_secs = None;
                                    selected = kg_idx;
                                    (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                                        &cfg.entries[selected].cmdline,
                                        cfg,
                                        &comp_enabled,
                                        comp_customized
                                            && cfg.entries[selected].fs_handle.is_none(),
                                        max_cmdline_bytes,
                                    );
                                    dirty = true;
                                }
                            }
                        } else if raw == b'e' as u16 || raw == b'E' as u16 {
                            remaining_secs = None;
                            edit_backup = cmdline.clone();
                            mode = MenuMode::EditCmdline;
                            dirty = true;
                        } else if (raw == b'c' as u16 || raw == b'C' as u16)
                            && !cfg.components.is_empty()
                            && cfg.entries[selected].fs_handle.is_none()
                        {
                            remaining_secs = None;
                            comp_backup = comp_enabled.clone();
                            mode = MenuMode::SelectComponents;
                            dirty = true;
                        } else if (b'1' as u16..=b'9' as u16).contains(&raw) {
                            let idx = (raw - b'1' as u16) as usize;
                            if idx < cfg.entries.len() {
                                remaining_secs = None;
                                selected = idx;
                                (cmdline, cmdline_truncated) = apply_components_to_cmdline(
                                    &cfg.entries[selected].cmdline,
                                    cfg,
                                    &comp_enabled,
                                    comp_customized && cfg.entries[selected].fs_handle.is_none(),
                                    max_cmdline_bytes,
                                );
                                dirty = true;
                            }
                        }
                    }
                    _ => {}
                },
            }
        }

        if boot_now {
            break;
        }
        if dirty {
            render_boot_menu(
                system_table,
                &mut gui_canvas,
                cfg,
                selected,
                &cmdline,
                cmdline_truncated,
                max_cmdline_bytes,
                remaining_secs,
                mode,
                &comp_enabled,
                comp_customized,
                comp_cursor,
            );
        }
    }

    let [_key_ev, timer_ev] = events;
    let _ = system_table
        .boot_services()
        .set_timer(&timer_ev, TimerTrigger::Cancel);
    let _ = system_table.boot_services().close_event(timer_ev);
    let _ = system_table.stdout().clear();
    if let Some(ref mut canvas) = gui_canvas {
        canvas.render_booting(&cfg.entries[selected].title, &cmdline);
    }
    (selected, cmdline, cmdline_truncated)
}

/// Merge an entry cmdline and optional UEFI LoadOptions into the 256-byte BootInfo buffer.
fn compose_cmdline(base: &str, extra: &[u8], base_truncated: bool) -> (usize, [u8; 256]) {
    assert!(
        !base_truncated,
        "refusing to boot with truncated command line (exceeds 256 bytes)"
    );
    let mut buf = [0u8; 256];
    let mut len = 0usize;

    let base_trimmed = base.trim();
    let base_bytes = base_trimmed.as_bytes();
    assert!(
        base_bytes.len() <= buf.len(),
        "boot entry command line exceeds 256 bytes"
    );
    buf[..base_bytes.len()].copy_from_slice(base_bytes);
    len += base_bytes.len();

    let extra_str = core::str::from_utf8(extra).unwrap_or("").trim();
    if !extra_str.is_empty() {
        let extra_bytes = extra_str.as_bytes();
        let sep = usize::from(len > 0);
        assert!(
            len + sep + extra_bytes.len() <= buf.len(),
            "combined boot command line exceeds 256 bytes"
        );
        if sep > 0 {
            buf[len] = b' ';
            len += 1;
        }
        buf[len..len + extra_bytes.len()].copy_from_slice(extra_bytes);
        len += extra_bytes.len();
    }

    (len, buf)
}

/// Load and verify an initramfs CPIO archive into page-aligned `LOADER_DATA`
/// below `DIRECT_MAP_MAX_ADDRESS` so the kernel can read it through `PML4[273]`.
/// Returns `Err` cleanly (freeing any allocated pages) on I/O, size, or SHA-256
/// mismatch so the bootloader can fail over to `known_good`.
fn try_load_initramfs_from_volume(
    root_dir: &mut Directory,
    boot_services: &BootServices,
    rel_path: &str,
    expected_sha256: Option<[u8; 32]>,
) -> Result<(u64, u64), &'static str> {
    let mut path_buf = [0u16; 256];
    let uefi_path = CStr16::from_str_with_buf(rel_path, &mut path_buf)
        .map_err(|_| "invalid UTF-16 initramfs path")?;
    let mut initrd_file = root_dir
        .open(uefi_path, FileMode::Read, FileAttribute::empty())
        .map_err(|_| "failed to open initramfs file")?
        .into_regular_file()
        .ok_or("initramfs path is not a regular file")?;

    let info = initrd_file
        .get_boxed_info::<FileInfo>()
        .map_err(|_| "failed to get initramfs file info")?;
    let file_size = usize::try_from(info.file_size()).map_err(|_| "initramfs size overflow")?;
    if file_size == 0 || file_size > INITRAMFS_MAX_FILE_SIZE {
        return Err("initramfs size outside supported bootloader bound");
    }

    let pages = file_size.div_ceil(KERNEL_PAGE_SIZE as usize);
    let phys_addr = boot_services
        .allocate_pages(
            AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
            MemoryType::LOADER_DATA,
            pages,
        )
        .map_err(|_| "failed to allocate low physical pages for initramfs")?;

    let dst = unsafe { core::slice::from_raw_parts_mut(phys_addr as *mut u8, pages * 4096) };
    dst.fill(0);

    let mut total_read = 0usize;
    while total_read < file_size {
        match initrd_file.read(&mut dst[total_read..file_size]) {
            Ok(0) | Err(_) => {
                let _ = unsafe { boot_services.free_pages(phys_addr, pages) };
                return Err("initramfs read truncated or failed");
            }
            Ok(n) => total_read += n,
        }
    }

    if let Some(expected) = expected_sha256 {
        let actual = Sha256::digest(&dst[..file_size]);
        if !constant_time_eq(&actual, &expected) {
            error!(
                "Initramfs SHA-256 mismatch for \\{}: expected {}..., got {}...",
                rel_path,
                format_hex_prefix(&expected, 8),
                format_hex_prefix(&actual, 8)
            );
            let _ = unsafe { boot_services.free_pages(phys_addr, pages) };
            return Err("initramfs SHA-256 verification failed");
        }
        info!(
            "Initramfs SHA-256 verified ({}...)",
            format_hex_prefix(&actual, 8)
        );
    }

    info!(
        "Initramfs loaded: \\{} ({} bytes at phys 0x{:x})",
        rel_path, file_size, phys_addr
    );
    Ok((phys_addr, file_size as u64))
}

struct VerifiedKernel {
    data: Vec<u8>,
    page_permissions: Vec<u8>,
}

/// Non-panicking kernel file reader with optional SHA-256 digest and ELF header
/// verification so corrupt/tampered generations cleanly roll back.
fn load_and_verify_kernel_bytes(
    root_dir: &mut Directory,
    rel_path: &str,
    expected_sha256: Option<[u8; 32]>,
) -> Result<VerifiedKernel, &'static str> {
    let data = match read_bounded_file(root_dir, rel_path, KERNEL_MAX_FILE_SIZE) {
        FileReadOutcome::Ok(bytes) => bytes,
        FileReadOutcome::NotFound => return Err("kernel file not found"),
        FileReadOutcome::Error => return Err("kernel file unreadable or out of bounds"),
    };

    if let Some(expected) = expected_sha256 {
        let actual = Sha256::digest(&data);
        if !constant_time_eq(&actual, &expected) {
            error!(
                "Kernel SHA-256 mismatch for \\{}: expected {}..., got {}...",
                rel_path,
                format_hex_prefix(&expected, 8),
                format_hex_prefix(&actual, 8)
            );
            return Err("kernel SHA-256 verification failed");
        }
        info!(
            "Kernel SHA-256 verified for \\{} ({}...)",
            rel_path,
            format_hex_prefix(&actual, 8)
        );
    }

    let elf = ElfFile::new(&data).map_err(|_| "invalid ELF header")?;
    if elf.header.pt1.magic != [0x7f, 0x45, 0x4c, 0x46] {
        return Err("invalid ELF magic");
    }
    if elf.header.pt1.class() != xmas_elf::header::Class::SixtyFour {
        return Err("ELF is not 64-bit");
    }

    // Validate program header table entry size, alignment, and bounds BEFORE
    // calling `program_iter()` (prevents panics inside `xmas_elf`/`zero::read`).
    let ph_off =
        usize::try_from(elf.header.pt2.ph_offset()).map_err(|_| "ELF ph_offset overflow")?;
    let ph_size = usize::from(elf.header.pt2.ph_entry_size());
    let ph_count = usize::from(elf.header.pt2.ph_count());
    let expected_ph_size = core::mem::size_of::<xmas_elf::program::ProgramHeader64>();
    let expected_ph_align = core::mem::align_of::<xmas_elf::program::ProgramHeader64>();
    if ph_size != expected_ph_size
        || !ph_off.is_multiple_of(expected_ph_align)
        || !(data.as_ptr() as usize + ph_off).is_multiple_of(expected_ph_align)
    {
        return Err("ELF program header table layout incompatible");
    }
    let ph_table_bytes = ph_size
        .checked_mul(ph_count)
        .ok_or("ELF program header table size overflow")?;
    let ph_end = ph_off
        .checked_add(ph_table_bytes)
        .ok_or("ELF program header table end overflow")?;
    if ph_count == 0 || ph_end > data.len() {
        return Err("ELF program header table truncated or missing");
    }

    let entry_point = elf.header.pt2.entry_point();
    let mut entry_point_valid = false;
    let mut min_addr = u64::MAX;
    let mut max_addr = 0u64;
    for ph in elf.program_iter() {
        if ph.get_type() != Ok(Type::Load) {
            continue;
        }
        let virt_addr = ph.virtual_addr();
        if virt_addr < KERNEL_VIRT_BASE {
            continue;
        }
        let mem_size = ph.mem_size();
        let file_size = ph.file_size();
        let file_offset = ph.offset();
        let end_addr = virt_addr
            .checked_add(mem_size)
            .ok_or("ELF PT_LOAD virt_addr + mem_size overflow")?;
        if virt_addr < min_addr {
            min_addr = virt_addr;
        }
        if end_addr > max_addr {
            max_addr = end_addr;
        }
        if mem_size == 0 {
            continue;
        }
        if file_size > mem_size {
            return Err("ELF PT_LOAD file_size exceeds mem_size");
        }
        let file_end = file_offset
            .checked_add(file_size)
            .ok_or("ELF PT_LOAD file_offset + file_size overflow")?;
        let file_end_usize =
            usize::try_from(file_end).map_err(|_| "ELF PT_LOAD file_end overflow")?;
        if file_end_usize > data.len() {
            return Err("ELF PT_LOAD segment extends past EOF");
        }
        if ph.flags().is_write() && ph.flags().is_execute() {
            return Err("ELF PT_LOAD segment violates W^X");
        }
        if ph.flags().is_execute() && file_size > 0 {
            let exec_file_end = virt_addr
                .checked_add(file_size)
                .ok_or("ELF PT_LOAD exec range overflow")?;
            if entry_point >= virt_addr && entry_point < exec_file_end {
                entry_point_valid = true;
            }
        }
    }

    if !entry_point_valid {
        return Err("ELF entry point outside executable high-half PT_LOAD segment");
    }

    let kernel_span = max_addr
        .checked_sub(min_addr)
        .ok_or("ELF has no valid high-half PT_LOAD segments")?;
    let kernel_span_usize = usize::try_from(kernel_span).map_err(|_| "ELF kernel span overflow")?;
    if kernel_span_usize == 0 {
        return Err("ELF kernel span is zero");
    }
    let pages = kernel_span_usize
        .checked_add(0xFFF)
        .ok_or("ELF kernel page alignment overflow")?
        / 0x1000;
    let alloc_bytes = pages
        .checked_mul(0x1000)
        .ok_or("ELF kernel allocation bytes overflow")?;
    if alloc_bytes as u64 >= KERNEL_PHYS_WINDOW_END {
        return Err("ELF kernel image exceeds high-half physical window");
    }

    // Validate the declared section header table, string table, and `.rela.dyn`
    // relocation data BEFORE accepting the candidate so `apply_rela_dyn_relocations`
    // cannot panic on a partially copied kernel when KASLR applies a nonzero slide.
    let sh_count = usize::from(elf.header.pt2.sh_count());
    let sh_off =
        usize::try_from(elf.header.pt2.sh_offset()).map_err(|_| "ELF sh_offset overflow")?;
    let sh_size = usize::from(elf.header.pt2.sh_entry_size());
    if sh_count > 0 || sh_off > 0 {
        let expected_sh_size: usize = 64; // sizeof(Elf64_Shdr)
        let expected_sh_align: usize = 8; // alignof(Elf64_Shdr)
        if sh_count == 0
            || sh_size != expected_sh_size
            || !sh_off.is_multiple_of(expected_sh_align)
            || !(data.as_ptr() as usize + sh_off).is_multiple_of(expected_sh_align)
        {
            return Err("ELF section header table layout incompatible");
        }
        let sh_table_bytes = sh_size
            .checked_mul(sh_count)
            .ok_or("ELF section header table size overflow")?;
        let sh_end = sh_off
            .checked_add(sh_table_bytes)
            .ok_or("ELF section header table end overflow")?;
        if sh_end > data.len() {
            return Err("ELF section header table truncated");
        }
        let sh_str_idx = usize::from(elf.header.pt2.sh_str_index());
        if sh_str_idx >= sh_count {
            return Err("ELF sh_str_index out of bounds");
        }
        let str_sh = elf
            .section_header(sh_str_idx as u16)
            .map_err(|_| "ELF section string table unreadable")?;
        let str_off = usize::try_from(str_sh.offset())
            .map_err(|_| "ELF section string table offset overflow")?;
        let str_end = str_sh
            .offset()
            .checked_add(str_sh.size())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("ELF section string table bounds overflow")?;
        if str_off > str_end || str_end > data.len() {
            return Err("ELF section string table truncated");
        }
        let shstrtab = &data[str_off..str_end];

        let mut found_rela_dyn = false;
        for sh in elf.section_iter() {
            let name_off = sh.name() as usize;
            let tail = shstrtab
                .get(name_off..)
                .ok_or("ELF section sh_name out of bounds")?;
            let nul_pos = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or("ELF section name missing NUL terminator")?;
            let name = core::str::from_utf8(&tail[..nul_pos])
                .map_err(|_| "ELF section name is not valid UTF-8")?;
            if name == ".rela.dyn" {
                found_rela_dyn = true;
                if sh.get_type() != Ok(xmas_elf::sections::ShType::Rela) {
                    return Err("ELF .rela.dyn has unexpected section type");
                }
                let rela_end = sh
                    .offset()
                    .checked_add(sh.size())
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("ELF .rela.dyn bounds overflow")?;
                if rela_end > data.len() {
                    return Err("ELF .rela.dyn section truncated");
                }
                let rela_size =
                    usize::try_from(sh.size()).map_err(|_| "ELF .rela.dyn size overflow")?;
                let rela_entry_sz = core::mem::size_of::<xmas_elf::sections::Rela<u64>>();
                let rela_align = core::mem::align_of::<xmas_elf::sections::Rela<u64>>();
                let rela_off =
                    usize::try_from(sh.offset()).map_err(|_| "ELF .rela.dyn offset overflow")?;
                if !rela_size.is_multiple_of(rela_entry_sz)
                    || !(data.as_ptr() as usize + rela_off).is_multiple_of(rela_align)
                {
                    return Err("ELF .rela.dyn layout incompatible");
                }
                let SectionData::Rela64(relas) =
                    sh.get_data(&elf).map_err(|_| "ELF .rela.dyn unreadable")?
                else {
                    return Err("ELF .rela.dyn unexpected format");
                };
                for rela in relas {
                    if rela.get_type() != 8 {
                        return Err("ELF .rela.dyn contains unsupported relocation type");
                    }
                    if rela.get_symbol_table_index() != 0 {
                        return Err("ELF .rela.dyn has nonzero symbol table index");
                    }
                    let va = rela.get_offset();
                    let off = va
                        .checked_sub(min_addr)
                        .ok_or("ELF .rela.dyn target below kernel base")?;
                    if off.checked_add(8).is_none_or(|end| end > kernel_span) {
                        return Err("ELF .rela.dyn target exceeds kernel image bounds");
                    }
                }
                break;
            }
        }
        #[cfg(feature = "kaslr")]
        if !found_rela_dyn {
            return Err("ELF missing .rela.dyn required for PIE/KASLR");
        }
        #[cfg(not(feature = "kaslr"))]
        let _ = found_rela_dyn;
    } else {
        #[cfg(feature = "kaslr")]
        return Err("ELF missing section headers required for PIE/KASLR");
    }

    // Use the same image-relative offsets as the copy loop. Even disjoint
    // R-X and RW segments can share one physical page after placement.
    let mut page_permissions = Vec::new();
    page_permissions
        .try_reserve_exact(pages)
        .map_err(|_| "kernel page-permission allocation failed")?;
    page_permissions.resize(pages, 0);
    for ph in elf.program_iter() {
        if ph.get_type() == Ok(Type::Load) && ph.virtual_addr() >= KERNEL_VIRT_BASE {
            boot_config::record_load_permissions(
                &mut page_permissions,
                ph.virtual_addr() - min_addr,
                ph.mem_size(),
                ph.flags().is_write(),
                ph.flags().is_execute(),
            )?;
        }
    }
    Ok(VerifiedKernel {
        data,
        page_permissions,
    })
}

struct BootCandidate {
    label: String,
    kernel_path: String,
    kernel_sha256: Option<[u8; 32]>,
    initramfs_path: Option<String>,
    initramfs_sha256: Option<[u8; 32]>,
    fs_handle: Option<Handle>,
    cmdline: Option<String>,
    cmdline_truncated: bool,
    decrement_tries: Option<(String, u8)>,
    prune_ids: Vec<String>,
    fallback_policy: Option<FallbackPolicy>,
}

/// 内存映射信息，传递给内核
#[repr(C)]
pub struct MemoryMapInfo {
    pub buffer: u64,             // 内存映射缓冲区地址
    pub size: usize,             // 缓冲区大小
    pub descriptor_size: usize,  // 每个描述符的大小
    pub descriptor_version: u32, // 描述符版本
}

/// 像素格式
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum PixelFormat {
    /// RGB (8位红, 8位绿, 8位蓝, 8位保留)
    Rgb = 0,
    /// BGR (8位蓝, 8位绿, 8位红, 8位保留)
    Bgr = 1,
    /// 未知格式
    Unknown = 2,
}

/// 帧缓冲区信息 (GOP framebuffer)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FramebufferInfo {
    /// 帧缓冲区物理地址
    pub base: u64,
    /// 帧缓冲区大小（字节）
    pub size: usize,
    /// 水平分辨率（像素）
    pub width: u32,
    /// 垂直分辨率（像素）
    pub height: u32,
    /// 每行的字节数（stride）
    pub stride: u32,
    /// 像素格式
    pub pixel_format: PixelFormat,
}

/// 引导信息结构，传递给内核
#[repr(C)]
pub struct BootInfo {
    pub memory_map: MemoryMapInfo,
    pub framebuffer: FramebufferInfo,
    /// Relocation slide. Randomization is reported separately
    /// in `kaslr_flags`; zero is a valid randomly selected slot.
    pub kaslr_slide: u64,
    /// ACPI RSDP physical address (from UEFI configuration table)
    pub rsdp_address: u64,
    /// UEFI boot command line length in bytes (ASCII, max 256).
    pub cmdline_len: usize,
    /// UEFI boot command line buffer (ASCII, NUL-padded).
    pub cmdline: [u8; 256],
    /// Physical base where the kernel image was loaded
    /// (`KERNEL_PHYS_BASE + kaslr_slide`).
    pub kernel_phys_base: u64,
    /// in-memory size of the kernel image in bytes.
    pub kernel_phys_size: u64,
    /// BootInfo ABI version (see `BOOT_INFO_VERSION`).
    pub version: u64,
    /// Placement provenance flags. `BOOT_INFO_KASLR_RANDOMIZED`
    /// means the complete candidate order was uniformly randomized; the slide
    /// alone never proves KASLR because deterministic relocation is permitted.
    pub kaslr_flags: u64,
    /// Virtual base of the linear physical direct map (`PML4[273]`).
    pub direct_map_base: u64,
    /// Exclusive upper physical bound covered by `PML4[273]`
    /// (1 GiB multiple, `>= 1 GiB`, `<= DIRECT_MAP_MAX_PHYS_CAP`).
    pub direct_map_limit: u64,
    /// Physical base of the bootloader-loaded initramfs CPIO archive (`0` if absent).
    pub initramfs_phys_base: u64,
    /// Exact byte size of the bootloader-loaded initramfs CPIO archive (`0` if absent).
    pub initramfs_phys_size: u64,
}

/// Inspect the UEFI memory map before page-table construction so
/// `PML4[273]` maps every write-back RAM and firmware range up to 64 GiB while
/// leaving pure PCI MMIO holes unmapped.
fn discover_direct_map_plan(boot_services: &BootServices) -> (u64, Vec<(u64, u64)>) {
    use uefi::table::boot::MemoryAttribute;

    let mmap = boot_services
        .memory_map(MemoryType::LOADER_DATA)
        .expect("N3.1a: failed to query UEFI memory map for direct-map sizing");

    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut max_end: u64 = ONE_GIB;

    for desc in mmap.entries() {
        if desc.page_count == 0 {
            continue;
        }
        let is_ram_or_fw = matches!(
            desc.ty,
            MemoryType::CONVENTIONAL
                | MemoryType::LOADER_CODE
                | MemoryType::LOADER_DATA
                | MemoryType::BOOT_SERVICES_CODE
                | MemoryType::BOOT_SERVICES_DATA
                | MemoryType::RUNTIME_SERVICES_CODE
                | MemoryType::RUNTIME_SERVICES_DATA
                | MemoryType::ACPI_RECLAIM
                | MemoryType::ACPI_NON_VOLATILE
                | MemoryType::PERSISTENT_MEMORY
        ) || (desc.ty == MemoryType::RESERVED
            && desc.att.contains(MemoryAttribute::WRITE_BACK));
        if !is_ram_or_fw {
            continue;
        }
        let start = desc.phys_start;
        if start >= DIRECT_MAP_MAX_PHYS_CAP {
            continue;
        }
        let end = start
            .saturating_add(desc.page_count.saturating_mul(KERNEL_PAGE_SIZE))
            .min(DIRECT_MAP_MAX_PHYS_CAP);
        if end <= start {
            continue;
        }
        if end > max_end {
            max_end = end;
        }
        ranges.push((start, end));
    }

    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }

    let aligned_limit = ((max_end + ONE_GIB - 1) & !(ONE_GIB - 1))
        .max(ONE_GIB)
        .min(DIRECT_MAP_MAX_PHYS_CAP);
    (aligned_limit, merged)
}

#[inline]
fn range_overlaps_any(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    ranges.iter().any(|&(lo, hi)| lo < end && start < hi)
}

struct KernelPagePermissions {
    phys_base: u64,
    pages: Vec<u8>,
}

impl KernelPagePermissions {
    fn get(&self, phys_page: u64) -> Option<u8> {
        let offset = phys_page.checked_sub(self.phys_base)?;
        if !offset.is_multiple_of(KERNEL_PAGE_SIZE) {
            return None;
        }
        let index = usize::try_from(offset / KERNEL_PAGE_SIZE).ok()?;
        self.pages.get(index).copied()
    }
}

#[entry]
fn efi_main(handle: Handle, mut system_table: SystemTable<Boot>) -> Status {
    uefi::helpers::init(&mut system_table).unwrap();

    info!("Nilix OS UEFI Bootloader v1.6.0 (UEFI Boot Menu + Initramfs)");
    info!("Initializing...");

    let (uefi_extra_len, uefi_extra_buf) = read_uefi_load_options(handle, &system_table);
    let load_options = core::str::from_utf8(&uefi_extra_buf[..uefi_extra_len])
        .unwrap_or("")
        .trim();
    let extra_trimmed_len = load_options.len();
    let max_menu_bytes = if extra_trimmed_len == 0 {
        MAX_CMDLINE_BYTES
    } else {
        MAX_CMDLINE_BYTES.saturating_sub(extra_trimmed_len.saturating_add(1))
    };

    // Discover optional `\loader\nilix.cfg` (with fail-safe `.bak` and fallback
    // kernel degradation) on the image's boot volume and, when booted from Live
    // ISO/USB media (`root=live`), also probe other UEFI filesystems for an
    // installed Nilix OS on local disk.
    let (mut boot_cfg, mut boot_tries_state) = {
        let boot_services = system_table.boot_services();
        let mut fs = open_boot_fs(handle, boot_services);
        let mut root_dir = fs.open_volume().expect("Failed to open root directory");
        try_read_boot_config_failsafe(&mut root_dir, max_menu_bytes, load_options)
    };
    if let Some(ref mut cfg) = boot_cfg {
        if is_live_boot_config(cfg) {
            let boot_services = system_table.boot_services();
            if let Some(installed) =
                discover_installed_os_entry(handle, boot_services, max_menu_bytes, load_options)
            {
                info!(
                    "Detected installed Nilix OS on local disk; defaulting boot entry [1] to {}",
                    installed.title
                );
                if cfg.entries.len() >= MAX_BOOT_ENTRIES {
                    cfg.entries.truncate(MAX_BOOT_ENTRIES - 1);
                }
                cfg.entries.insert(0, installed);
                cfg.default_index = 0;
                cfg.known_good_index = cfg
                    .known_good_index
                    .map(|idx| idx + 1)
                    .filter(|&idx| idx < cfg.entries.len());
                if cfg.timeout_secs > 5 {
                    cfg.timeout_secs = 5;
                }
            }
        }
    }

    let (candidates, legacy_cmdline) = if let Some(ref cfg) = boot_cfg {
        let (idx, cmd, cmd_truncated) = run_boot_menu(&mut system_table, cfg, max_menu_bytes);
        if let Err(err) = system_table
            .boot_services()
            .set_watchdog_timer(300, 0x10000, None)
        {
            warn!("Failed to re-arm firmware watchdog: {:?}", err.status());
        }
        let entry = &cfg.entries[idx];
        info!("Selected boot entry [{}]: {}", idx + 1, entry.title);

        let failed_id = entry
            .id
            .clone()
            .unwrap_or_else(|| format!("entry-{}", idx + 1));
        let rollback_tok = format!("nilix.rollback_from={}", failed_id);
        let decrement_tries = match (&entry.id, entry.effective_tries) {
            (Some(id), Some(rem)) if rem > 0 => Some((id.clone(), rem - 1)),
            _ => None,
        };

        let boot_volume_ids: Vec<String> = cfg
            .entries
            .iter()
            .filter(|e| e.fs_handle.is_none())
            .filter_map(|e| e.id.clone())
            .collect();
        let cand_prune_ids = if entry.fs_handle.is_some() {
            entry.volume_entry_ids.clone()
        } else {
            boot_volume_ids
        };

        let fallback_policy = entry.inherited_policy.unwrap_or_default().after_failure(
            &cmd,
            load_options,
            entry.kernel_sha256.is_some() || entry.initramfs_sha256.is_some(),
        );
        let mut list = Vec::new();
        list.push(BootCandidate {
            label: entry.title.clone(),
            kernel_path: entry.kernel.clone(),
            kernel_sha256: entry.kernel_sha256,
            initramfs_path: entry.initramfs.clone(),
            initramfs_sha256: entry.initramfs_sha256,
            fs_handle: entry.fs_handle,
            cmdline: Some(cmd.clone()),
            cmdline_truncated: cmd_truncated,
            decrement_tries,
            prune_ids: cand_prune_ids,
            fallback_policy: entry.inherited_policy,
        });

        // Helper: validate that a fallback candidate's configured cmdline fits
        // within `max_menu_bytes` without dropping any token; strip any stale
        // `nilix.rollback_from=` marker and append the new marker only if it fits.
        let build_rollback_cmdline = |base: &str| -> (String, bool) {
            let stripped = boot_config::fallback_cmdline(&cmd, base);
            match clamp_cmdline_tokens_checked(&stripped, max_menu_bytes) {
                Err(_) => (String::new(), true),
                Ok(intact_base) => {
                    match try_append_cmdline_token(&intact_base, &rollback_tok, max_menu_bytes) {
                        Ok(with_rb) => (with_rb, false),
                        Err(_) => {
                            warn!(
                                "Omitting {} on rollback candidate to avoid overflowing {}-byte cmdline",
                                rollback_tok, MAX_CMDLINE_BYTES
                            );
                            (intact_base, false)
                        }
                    }
                }
            }
        };

        // Candidate 2: rollback target on the SAME volume (`fallback_entry` for a
        // discovered foreign local disk, or `cfg.known_good_index` for boot volume).
        if let Some(ref foreign_kg) = entry.fallback_entry {
            let (kg_cmd, kg_truncated) = build_rollback_cmdline(&foreign_kg.base_cmdline);
            list.push(BootCandidate {
                label: format!("local-disk known_good ({})", foreign_kg.title),
                kernel_path: foreign_kg.kernel.clone(),
                kernel_sha256: foreign_kg.kernel_sha256,
                initramfs_path: foreign_kg.initramfs.clone(),
                initramfs_sha256: foreign_kg.initramfs_sha256,
                fs_handle: foreign_kg.fs_handle,
                cmdline: Some(kg_cmd),
                cmdline_truncated: kg_truncated,
                decrement_tries: None,
                prune_ids: Vec::new(),
                fallback_policy: Some(fallback_policy),
            });
        } else if entry.fs_handle.is_none() {
            if let Some(kg_idx) = cfg.known_good_index {
                if kg_idx != idx && kg_idx < cfg.entries.len() {
                    let kg = &cfg.entries[kg_idx];
                    let (kg_cmd, kg_truncated) = build_rollback_cmdline(&kg.base_cmdline);
                    list.push(BootCandidate {
                        label: format!("known_good ({})", kg.title),
                        kernel_path: kg.kernel.clone(),
                        kernel_sha256: kg.kernel_sha256,
                        initramfs_path: kg.initramfs.clone(),
                        initramfs_sha256: kg.initramfs_sha256,
                        fs_handle: kg.fs_handle,
                        cmdline: Some(kg_cmd),
                        cmdline_truncated: kg_truncated,
                        decrement_tries: None,
                        prune_ids: Vec::new(),
                        fallback_policy: Some(fallback_policy),
                    });
                }
            }
        }

        // Candidates 3 & 4: emergency fallback kernels on the boot volume.
        for fb_path in ["nilix\\fallback\\kernel.elf", "kernel.elf"] {
            let fb_digest = boot_config::lookup_fat_digest(&cfg.boot_volume_digests, fb_path);
            let existing_boot_volume = list.iter().filter(|c| c.fs_handle.is_none()).map(|c| {
                boot_config::EmergencyCandidateView {
                    kernel_path: c.kernel_path.as_str(),
                    kernel_sha256: c.kernel_sha256,
                    cmdline: c.cmdline.as_deref().unwrap_or(""),
                    cmdline_truncated: c.cmdline_truncated,
                    has_initramfs: c.initramfs_path.is_some(),
                    requires_tries_persistence: c.decrement_tries.is_some(),
                    fallback_policy: c.fallback_policy,
                }
            });
            if boot_config::should_add_emergency_candidate(
                existing_boot_volume,
                load_options,
                fb_path,
                fb_digest,
            ) {
                let (fb_cmd, fb_truncated) = build_rollback_cmdline(RECOVERY_CMDLINE);
                list.push(BootCandidate {
                    label: format!("emergency fallback (\\{})", fb_path),
                    kernel_path: fb_path.to_string(),
                    // Only a configured pin for this path on the boot volume applies
                    // (captured before live-media menu truncation, matched case-insensitively).
                    kernel_sha256: fb_digest,
                    initramfs_path: None,
                    initramfs_sha256: None,
                    fs_handle: None,
                    cmdline: Some(fb_cmd),
                    cmdline_truncated: fb_truncated,
                    decrement_tries: None,
                    prune_ids: Vec::new(),
                    fallback_policy: Some(fallback_policy),
                });
            }
        }

        (list, None)
    } else {
        (
            alloc::vec![BootCandidate {
                label: "legacy default kernel".to_string(),
                kernel_path: "kernel.elf".to_string(),
                kernel_sha256: None,
                initramfs_path: None,
                initramfs_sha256: None,
                fs_handle: None,
                cmdline: None,
                cmdline_truncated: false,
                decrement_tries: None,
                prune_ids: Vec::new(),
                fallback_policy: None,
            }],
            Some(read_uefi_cmdline(
                handle,
                &system_table,
                (uefi_extra_len, uefi_extra_buf),
            )),
        )
    };

    // A legacy volume may supply profile= via cmdline.txt. Check the same
    // bytes that will be passed to the kernel, before loading any payload.
    let legacy_options = legacy_cmdline
        .as_ref()
        .map(|(len, bytes)| String::from_utf8_lossy(&bytes[..*len]));
    let load_options = legacy_options.as_deref().unwrap_or(load_options);

    // Load & verify kernel + optional initramfs across candidates (automatic
    // failover to `known_good` / emergency fallback on read, ELF, or SHA-256 error).
    let (
        entry_point,
        kaslr_slide,
        kernel_size,
        kaslr_randomized,
        actual_phys_base,
        kernel_permissions,
        initramfs_phys_base,
        initramfs_phys_size,
        menu_cmdline,
        menu_cmdline_truncated,
    ) = {
        let boot_services = system_table.boot_services();
        let mut loaded = None;

        for cand in &candidates {
            if cand.cmdline_truncated {
                error!(
                    "Refusing boot candidate '{}': command line exceeds {}-byte limit (would drop trailing tokens such as profile=)",
                    cand.label, MAX_CMDLINE_BYTES
                );
                continue;
            }
            if !cand.fallback_policy.unwrap_or_default().allows(
                cand.cmdline.as_deref().unwrap_or(""),
                load_options,
                cand.kernel_sha256,
                cand.initramfs_path.is_some(),
                cand.initramfs_sha256,
            ) {
                error!(
                    "Refusing boot candidate '{}': missing required kernel or initramfs SHA-256",
                    cand.label
                );
                continue;
            }
            if cand.fallback_policy.is_some() {
                warn!(
                    "P0 fail-safe rollback: attempting {} (\\{})",
                    cand.label, cand.kernel_path
                );
            }
            let mut fs = open_selected_fs(cand.fs_handle, handle, boot_services);
            let Ok(mut root_dir) = fs.open_volume() else {
                error!("Failed to open volume for candidate {}", cand.label);
                continue;
            };

            // Decrement and persist boot-try counter before attempting a staged boot.
            // Prune obsolete volume IDs first and confirm the decrement was recorded.
            // If persistence fails on a writable ESP (e.g. VOLUME_FULL or I/O error),
            // refuse to boot the uncounted staged kernel and fail over to `known_good`.
            if let Some((ref id, new_tries)) = cand.decrement_tries {
                let active_refs: Vec<&str> = cand.prune_ids.iter().map(String::as_str).collect();
                let outcome = if cand.fs_handle.is_none() {
                    if !active_refs.is_empty() {
                        boot_tries_state.prune_to_active_ids(&active_refs);
                    }
                    let recorded = boot_tries_state.set(id, new_tries)
                        && boot_tries_state.get(id) == Some(new_tries);
                    if !recorded {
                        TriesWriteOutcome::Failed(Status::OUT_OF_RESOURCES)
                    } else {
                        write_boot_tries_to_volume(&mut root_dir, &boot_tries_state)
                    }
                } else {
                    let mut foreign_tries = read_boot_tries_from_volume(&mut root_dir);
                    if !active_refs.is_empty() {
                        foreign_tries.prune_to_active_ids(&active_refs);
                    }
                    let recorded = foreign_tries.set(id, new_tries)
                        && foreign_tries.get(id) == Some(new_tries);
                    if !recorded {
                        TriesWriteOutcome::Failed(Status::OUT_OF_RESOURCES)
                    } else {
                        write_boot_tries_to_volume(&mut root_dir, &foreign_tries)
                    }
                };
                match outcome {
                    TriesWriteOutcome::Persisted => {
                        info!("Boot tries updated for {}: remaining={}", id, new_tries);
                    }
                    TriesWriteOutcome::ReadOnlyMedia => {
                        warn!(
                            "Skipping \\loader\\boot-tries.cfg update for {} on read-only media",
                            id
                        );
                    }
                    TriesWriteOutcome::Failed(st) => {
                        error!(
                            "Failed to persist \\loader\\boot-tries.cfg for {} ({:?}); failing over to known_good",
                            id, st
                        );
                        continue;
                    }
                }
            }

            info!("Loading kernel \\{}...", cand.kernel_path);
            let verified = match load_and_verify_kernel_bytes(
                &mut root_dir,
                &cand.kernel_path,
                cand.kernel_sha256,
            ) {
                Ok(data) => data,
                Err(err) => {
                    error!(
                        "Candidate {} failed kernel load/verify (\\{}): {}",
                        cand.label, cand.kernel_path, err
                    );
                    continue;
                }
            };

            let (initrd_base, initrd_size) = if let Some(ref initrd_path) = cand.initramfs_path {
                match try_load_initramfs_from_volume(
                    &mut root_dir,
                    boot_services,
                    initrd_path,
                    cand.initramfs_sha256,
                ) {
                    Ok(span) => span,
                    Err(err) => {
                        error!(
                            "Candidate {} failed initramfs load/verify (\\{}): {}",
                            cand.label, initrd_path, err
                        );
                        continue;
                    }
                }
            } else {
                (0u64, 0u64)
            };

            info!("Kernel loaded: {} bytes", verified.data.len());
            loaded = Some((
                verified,
                initrd_base,
                initrd_size,
                cand.cmdline.clone(),
                cand.cmdline_truncated,
            ));
            break;
        }

        let (
            VerifiedKernel {
                data: kernel_data,
                page_permissions,
            },
            initramfs_phys_base,
            initramfs_phys_size,
            final_cmdline,
            final_cmdline_truncated,
        ) = loaded.expect("All boot candidates (including fallback kernels) failed to load");

        info!("Parsing ELF...");
        let elf = ElfFile::new(&kernel_data).expect("Failed to parse ELF file");

        let entry_point = elf.header.pt2.entry_point();
        info!("Entry point: 0x{:x}", entry_point);

        assert_eq!(
            elf.header.pt1.magic,
            [0x7f, 0x45, 0x4c, 0x46],
            "Invalid ELF magic"
        );

        // 首先，计算内核需要的总内存大小
        let mut min_addr = u64::MAX;
        let mut max_addr = 0u64;

        for program_header in elf.program_iter() {
            if program_header.get_type() != Ok(Type::Load) {
                continue;
            }
            let virt_addr = program_header.virtual_addr();
            // Skip non-kernel LOAD segments (e.g., .rela.dyn metadata at VA 0
            // emitted by PIE linking). Only kernel segments reside in the
            // high-half virtual range.
            if virt_addr < KERNEL_VIRT_BASE {
                continue;
            }
            let mem_size = program_header.mem_size();

            if virt_addr < min_addr {
                min_addr = virt_addr;
            }
            // Use checked arithmetic to detect crafted ELF
            // headers with wrapping virt_addr + mem_size values.
            let end_addr = virt_addr
                .checked_add(mem_size)
                .expect("ELF LOAD segment virt_addr + mem_size overflow");
            if end_addr > max_addr {
                max_addr = end_addr;
            }
        }

        // 分配一块连续的内存来容纳整个内核
        //
        // Text KASLR: The kernel is compiled as a static PIE with
        // `-C relocation-model=pie`. The bootloader:
        //   1. Builds an unbiased random permutation of every 2 MiB slot when
        //      RDRAND is healthy; otherwise uses a deterministic full search
        //   2. Lets exact UEFI allocation choose the first available slot
        //   3. Carries randomization provenance separately from relocation
        //   4. Loads LOAD segments into the allocated region
        //   5. Applies .rela.dyn R_X86_64_RELATIVE relocations with slide as load_bias
        //   6. Jumps to entry_point + slide
        // Use checked subtraction to detect empty LOAD segment set
        // (where no valid high-half segments were found).
        let kernel_size = max_addr
            .checked_sub(min_addr)
            .expect("ELF LOAD: max_addr < min_addr (no valid kernel segments)")
            as usize;
        // Use checked arithmetic for page computation to prevent
        // wrapping on crafted ELF headers with absurd segment sizes.
        let pages = kernel_size
            .checked_add(0xFFF)
            .expect("ELF kernel size + page alignment overflow")
            / 0x1000;
        let alloc_bytes = pages
            .checked_mul(0x1000)
            .expect("Kernel allocation pages * 0x1000 overflow");

        // Gate physical addresses and KASLR slide behind debug_assertions
        #[cfg(debug_assertions)]
        info!(
            "Allocating {} pages ({} bytes) for kernel",
            pages, kernel_size
        );
        #[cfg(not(debug_assertions))]
        info!(
            "Allocating {} pages ({} bytes) for kernel",
            pages, kernel_size
        );

        let (actual_phys_base, kaslr_slide, kaslr_randomized) = allocate_kernel_image_pages(
            boot_services,
            pages,
            u64::try_from(alloc_bytes).expect("kernel allocation size exceeds u64"),
        );

        // Gate allocated address and slide behind debug_assertions
        #[cfg(debug_assertions)]
        info!(
            "Kernel memory allocated at 0x{:x} (final slide=0x{:x}, randomized={})",
            actual_phys_base, kaslr_slide, kaslr_randomized
        );
        #[cfg(not(debug_assertions))]
        info!(
            "Kernel memory allocated ({})",
            if kaslr_randomized {
                "randomized placement"
            } else if kaslr_slide != 0 {
                "deterministic availability relocation"
            } else {
                "fixed placement"
            }
        );

        // Zero the entire page-aligned allocation (alloc_bytes),
        // not just kernel_size. This ensures the tail bytes (up to 4095) in
        // the last page are zeroed, preventing stale UEFI memory from being
        // mapped into the kernel's high-half virtual address range.
        unsafe {
            core::ptr::write_bytes(actual_phys_base as *mut u8, 0, alloc_bytes);
        }

        if !actual_phys_base.is_multiple_of(KERNEL_PAGE_SIZE) {
            panic!("UEFI kernel allocation is not page aligned");
        }
        let kernel_permissions = KernelPagePermissions {
            phys_base: actual_phys_base,
            pages: page_permissions,
        };

        // 加载所有程序段 to the exact UEFI-selected physical address.
        for program_header in elf.program_iter() {
            if program_header.get_type() != Ok(Type::Load) {
                continue;
            }

            let virt_addr = program_header.virtual_addr();
            // Skip non-kernel LOAD segments (e.g., .rela.dyn metadata at VA 0)
            if virt_addr < KERNEL_VIRT_BASE {
                continue;
            }
            let mem_size = program_header.mem_size();
            let file_size = program_header.file_size();
            let file_offset = program_header.offset();

            // A zero-sized LOAD contributes no image bytes or permissions;
            // skip it before the inclusive page-range calculation so
            // `mem_size - 1` cannot accidentally classify the preceding page.
            if mem_size == 0 {
                continue;
            }

            // ELF metadata is attacker-controlled at the boot
            // boundary.  A LOAD segment may not copy more initialized bytes
            // than its destination reservation, and every arithmetic step must
            // remain inside the exact page-aligned image allocation.
            if file_size > mem_size {
                panic!("ELF LOAD file_size exceeds mem_size");
            }
            let mem_size_usize =
                usize::try_from(mem_size).expect("ELF LOAD mem_size does not fit in usize");
            let file_size_usize =
                usize::try_from(file_size).expect("ELF LOAD file_size does not fit in usize");

            // Validate that file_offset + file_size doesn't exceed kernel_data bounds
            // A malformed ELF could have segments pointing beyond the file, causing OOB read
            let file_end = file_offset
                .checked_add(file_size)
                .expect("ELF segment offset+size overflow");
            if file_end as usize > kernel_data.len() {
                panic!(
                    "ELF segment out of bounds: offset=0x{:x}, file_size=0x{:x}, file_len=0x{:x}",
                    file_offset,
                    file_size,
                    kernel_data.len()
                );
            }

            // 计算物理地址：虚拟地址 - 虚拟基址 + 物理基址
            // 虚拟基址是 min_addr (0xffffffff80000000)，物理基址是 actual_phys_base (0x100000)
            let segment_offset = virt_addr
                .checked_sub(min_addr)
                .expect("ELF LOAD virtual address below image base");
            let phys_addr = actual_phys_base
                .checked_add(segment_offset)
                .expect("ELF LOAD physical address overflow");
            let image_end = actual_phys_base
                .checked_add(u64::try_from(alloc_bytes).expect("allocation size overflow"))
                .expect("ELF image allocation end overflow");
            let segment_mem_end = phys_addr
                .checked_add(mem_size)
                .expect("ELF LOAD destination overflow");
            let segment_file_end = phys_addr
                .checked_add(file_size)
                .expect("ELF LOAD file destination overflow");
            if phys_addr < actual_phys_base
                || segment_mem_end > image_end
                || segment_file_end > image_end
            {
                panic!("ELF LOAD destination exceeds allocated image");
            }

            // 清零整个段内存区域（包括.bss）
            unsafe {
                let dest = phys_addr as *mut u8;
                core::ptr::write_bytes(dest, 0, mem_size_usize);
            }

            // 复制段数据（file_size可能小于mem_size，剩余部分已清零）
            if file_size > 0 {
                unsafe {
                    let dest = phys_addr as *mut u8;
                    let src = kernel_data.as_ptr().add(file_offset as usize);
                    core::ptr::copy_nonoverlapping(src, dest, file_size_usize);
                }
            }

            // Physical addresses reveal KASLR slide; gate behind debug_assertions.
            // Virtual addresses are link-time public and safe to log.
            #[cfg(debug_assertions)]
            info!(
                "Loaded segment: virt=0x{:x}, phys=0x{:x}, filesz=0x{:x}, memsz=0x{:x}",
                virt_addr, phys_addr, file_size, mem_size
            );
            #[cfg(not(debug_assertions))]
            info!(
                "Loaded segment: virt=0x{:x}, filesz=0x{:x}, memsz=0x{:x}",
                virt_addr, file_size, mem_size
            );
        }

        // Verification dump reveals physical load address; gate behind
        // debug_assertions. In release, just do a volatile read to confirm accessibility.
        #[cfg(debug_assertions)]
        unsafe {
            let kernel_start = actual_phys_base as *const u8;
            let first_bytes = core::slice::from_raw_parts(kernel_start, 16);
            info!(
                "First 16 bytes at phys 0x{:x}: {:x?}",
                actual_phys_base, first_bytes
            );
        }
        #[cfg(not(debug_assertions))]
        {
            let kernel_start = actual_phys_base as *const u8;
            let _ = unsafe { core::ptr::read_volatile(kernel_start) };
            info!("Kernel image load verified");
        }

        for permissions in &kernel_permissions.pages {
            if permissions & KERNEL_PAGE_EXECUTABLE != 0 && permissions & KERNEL_PAGE_WRITABLE != 0
            {
                panic!("ELF LOAD segments require a writable/executable 4 KiB page");
            }
        }

        // Text KASLR: Apply PIE relocations so absolute addresses in the
        // kernel image point to the correct (slid) virtual addresses.
        // This is a no-op when kaslr_slide == 0 and no .rela.dyn section exists.
        apply_rela_dyn_relocations(
            &elf,
            min_addr,
            kernel_size as u64,
            actual_phys_base,
            kaslr_slide,
        );

        // Apply KASLR slide to entry point
        let adjusted_entry = entry_point + kaslr_slide;
        // Entry point and slide values reveal the kernel memory layout;
        // gate behind debug_assertions to match kernel-side redaction pattern.
        #[cfg(debug_assertions)]
        info!(
            "Using ELF entry point: 0x{:x} (slide applied: 0x{:x}, final: 0x{:x})",
            entry_point, kaslr_slide, adjusted_entry
        );
        #[cfg(not(debug_assertions))]
        info!(
            "ELF entry point resolved ({})",
            if kaslr_randomized {
                "randomized placement"
            } else if kaslr_slide != 0 {
                "deterministic availability relocation"
            } else {
                "fixed placement"
            }
        );
        (
            adjusted_entry,
            kaslr_slide,
            kernel_size,
            kaslr_randomized,
            actual_phys_base,
            kernel_permissions,
            initramfs_phys_base,
            initramfs_phys_size,
            final_cmdline,
            final_cmdline_truncated,
        )
    };

    // 测试 VGA 缓冲区是否可访问 - 在 info! 之前
    unsafe {
        let vga = 0xb8000 as *mut u8;
        let msg = b"BOOT->";
        for (i, &byte) in msg.iter().enumerate() {
            *vga.offset(80 * 24 * 2 + i as isize * 2) = byte;
            *vga.offset(80 * 24 * 2 + i as isize * 2 + 1) = 0x0E;
        }
    }

    info!("Automatically jumping to kernel...");

    // Find ACPI RSDP before exiting boot services (EFI config table won't be accessible after)
    let rsdp_address = find_rsdp_address(&system_table);

    // Compose boot command line before exiting boot services.
    // When `\loader\nilix.cfg` is active, combine the selected entry's cmdline
    // with any explicit UEFI LoadOptions; otherwise keep the legacy fallback
    // (`LoadOptions` -> `\cmdline.txt`).
    let (cmdline_len, cmdline) = if let Some(legacy) = legacy_cmdline {
        legacy
    } else {
        compose_cmdline(
            menu_cmdline.as_deref().unwrap_or(""),
            &uefi_extra_buf[..uefi_extra_len],
            menu_cmdline_truncated,
        )
    };
    if cmdline_len > 0 {
        info!(
            "Boot cmdline ({} bytes): {:?}",
            cmdline_len,
            core::str::from_utf8(&cmdline[..cmdline_len]).unwrap_or("<invalid>")
        );
    }

    // 分配 BootInfo 结构的内存（在低于 4GiB 的位置，便于恒等映射访问）
    let boot_info_ptr = {
        let boot_services = system_table.boot_services();
        // F9: inside the kernel's 1 GiB direct map as well.
        let boot_info_page = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate boot info page");
        // Zero the page so every byte not explicitly written (struct tail,
        // any future appended field) is deterministic. This makes the kernel's
        // `BootInfo.version` guard meaningful — a kernel paired with an older
        // bootloader that never wrote `version` would read 0, not stale garbage.
        unsafe {
            core::ptr::write_bytes(boot_info_page as *mut u8, 0, 4096);
        }
        boot_info_page as *mut BootInfo
    };

    // Size the linear direct map (`PML4[273]`) from UEFI RAM/firmware descriptors.
    let (direct_map_limit, direct_map_ranges) =
        discover_direct_map_plan(system_table.boot_services());
    info!(
        "N3.1a: Linear direct map PML4[{}] covers 0..{} GiB ({} RAM/firmware spans)",
        DIRECT_MAP_PML4_INDEX,
        direct_map_limit / ONE_GIB,
        direct_map_ranges.len()
    );

    // 构建四级页表结构，将物理内核地址映射到高半区虚拟地址
    let (pml4_frame, entry_point_to_jump, transition_stub_phys) = unsafe {
        // 最早的 VGA 写入 - 在任何其他操作之前
        let vga = 0xb8000 as *mut u8;
        let msg = b"SETUP";
        for (i, &byte) in msg.iter().enumerate() {
            *vga.offset(80 * 22 * 2 + i as isize * 2) = byte;
            *vga.offset(80 * 22 * 2 + i as isize * 2 + 1) = 0x09;
        }
        use x86_64::{
            structures::paging::{PageTable, PageTableFlags as Flags},
            PhysAddr,
        };

        let boot_services = system_table.boot_services();

        // Allocate a dedicated 4 KiB LOADER_CODE page for the CR3-switch
        // transition stub so PML4[0] never needs any RWX region or bootloader
        // .text execution after `mov cr3`.
        let transition_stub_phys = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_CODE,
                1,
            )
            .expect("Failed to allocate CR3 transition stub page");
        if !transition_stub_phys.is_multiple_of(KERNEL_PAGE_SIZE)
            || transition_stub_phys >= KERNEL_PHYS_WINDOW_END
        {
            panic!("U55-6: CR3 transition stub allocation is misaligned or outside direct map");
        }
        core::ptr::write_bytes(
            transition_stub_phys as *mut u8,
            0,
            KERNEL_PAGE_SIZE as usize,
        );
        core::ptr::copy_nonoverlapping(
            CR3_TRANSITION_STUB.as_ptr(),
            transition_stub_phys as *mut u8,
            CR3_TRANSITION_STUB.len(),
        );

        // 分配并清零 PML4
        let pml4_frame = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate PML4");
        let pml4_ptr = pml4_frame as *mut PageTable;
        core::ptr::write_bytes(pml4_ptr as *mut u8, 0, 4096);

        // 分配并清零 PDPT（高半区）
        let pdpt_high_frame = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate PDPT");
        let pdpt_high_ptr = pdpt_high_frame as *mut PageTable;
        core::ptr::write_bytes(pdpt_high_ptr as *mut u8, 0, 4096);

        // 分配并清零 PD
        let pd_frame = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate PD");
        let pd_ptr = pd_frame as *mut PageTable;
        core::ptr::write_bytes(pd_ptr as *mut u8, 0, 4096);

        // Map the high-half direct window with huge pages except for the small
        // set of 2 MiB buckets that overlap the kernel image, the first 2 MiB
        // (SMP trampoline / low MMIO), or the CR3 transition stub.  Those
        // buckets use 4 KiB leaves so text/rodata/data boundaries and live
        // aliases enforce exact W^X from the first instruction after CR3 load.
        // 虚拟地址 0xffffffff80000000 映射到物理地址 0
        // 由于使用2MB大页，必须从2MB边界开始，所以实际映射：
        // 虚拟 0xffffffff80000000 → 物理 0x0
        //
        // Text KASLR: With a PIE kernel, the physical load base is
        // KERNEL_PHYS_BASE + kaslr_slide. The 1 GiB high-half mapping
        // (virtual 0xffffffff80000000 → physical 0x0) covers the entire
        // first GB, so the slid kernel is still accessible. NX marking
        // tracks the actual kernel physical extent.
        //
        // The high-half mapping MUST remain at virtual→physical offset 0xffffffff80000000→0
        // because PHYSICAL_MEMORY_OFFSET is used throughout the kernel for phys_to_virt().
        //
        // W^X safety:
        // - LOAD permissions were classified per 4 KiB page before this
        //   transaction.
        // - Executable pages become RX, writable pages become RW+NX, and
        //   read-only/gap pages become R+NX.
        // - The CR3 transition stub's high-half alias is R+NX so it has zero
        //   writable alias while executing in PML4[0].
        // - No final high-half leaf is both writable and executable.
        // use the exact address returned by UEFI allocation,
        // not a recomputation from the requested base and slide.  The latter
        // can diverge on firmware that applies an address adjustment or on a
        // future allocator implementation with a different placement policy.
        let kernel_phys_start = actual_phys_base;
        let kernel_phys_end = kernel_phys_start
            .checked_add(
                u64::try_from(kernel_permissions.pages.len())
                    .expect("kernel page count exceeds u64")
                    .checked_mul(KERNEL_PAGE_SIZE)
                    .expect("kernel page extent overflow"),
            )
            .expect("kernel physical extent overflow");
        if transition_stub_phys >= kernel_phys_start && transition_stub_phys < kernel_phys_end {
            panic!("U55-6: CR3 transition stub overlaps loaded kernel image");
        }
        let start_pd_idx = (kernel_phys_start / 0x200000) as usize;
        // Last PD entry that actually contains kernel bytes (inclusive).
        // saturating_sub(1) handles the edge case where kernel_phys_end is
        // exactly on a 2 MiB boundary — without it the ceil formula would
        // mark one extra 2 MiB page as executable.
        let end_pd_idx = (kernel_phys_end.saturating_sub(1) / 0x200000) as usize;
        let stub_pd_idx = (transition_stub_phys / 0x200000) as usize;

        for i in 0..512usize {
            let bucket_start = (i as u64) * 0x200000;
            // Split PD[0] (0..2 MiB for 4 KiB SMP trampoline alias control),
            // all kernel image buckets, and the CR3 transition stub bucket.
            let split_bucket = i == 0 || (i >= start_pd_idx && i <= end_pd_idx) || i == stub_pd_idx;
            if split_bucket {
                let pt_frame = boot_services
                    .allocate_pages(
                        AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                        MemoryType::LOADER_DATA,
                        1,
                    )
                    .expect("Failed to allocate kernel permission PT");
                let pt_ptr = pt_frame as *mut PageTable;
                core::ptr::write_bytes(pt_ptr as *mut u8, 0, 4096);

                for page_index in 0..512usize {
                    let phys_page = bucket_start
                        .checked_add((page_index as u64) * KERNEL_PAGE_SIZE)
                        .expect("kernel PT physical address overflow");
                    let flags = if phys_page == transition_stub_phys {
                        // High-half alias of the R-X CR3 transition stub
                        // must be non-writable and non-executable (R--).
                        Flags::PRESENT | Flags::NO_EXECUTE
                    } else {
                        match kernel_permissions.get(phys_page) {
                            Some(permissions) if permissions & KERNEL_PAGE_EXECUTABLE != 0 => {
                                Flags::PRESENT
                            }
                            Some(permissions) if permissions & KERNEL_PAGE_WRITABLE != 0 => {
                                Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE
                            }
                            Some(permissions) if permissions & KERNEL_PAGE_CLAIMED != 0 => {
                                Flags::PRESENT | Flags::NO_EXECUTE
                            }
                            Some(_) => Flags::PRESENT | Flags::NO_EXECUTE,
                            None => Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE,
                        }
                    };
                    (&mut *pt_ptr)[page_index].set_addr(PhysAddr::new(phys_page), flags);
                }

                (&mut *pd_ptr)[i]
                    .set_addr(PhysAddr::new(pt_frame), Flags::PRESENT | Flags::WRITABLE);
            } else {
                (&mut *pd_ptr)[i].set_addr(
                    PhysAddr::new(bucket_start),
                    Flags::PRESENT | Flags::WRITABLE | Flags::HUGE_PAGE | Flags::NO_EXECUTE,
                );
            }
        }

        // PDPT的第510项指向PD（对应虚拟地址的第30-38位）
        // Maps virtual 0xffffffff80000000-0xffffffffbfffffff (1GB) to physical 0x0-0x3fffffff
        (&mut *pdpt_high_ptr)[510]
            .set_addr(PhysAddr::new(pd_frame), Flags::PRESENT | Flags::WRITABLE);

        // PML4的第511项指向高半区PDPT（内核镜像 + 0..1 GiB 引导别名）
        (&mut *pml4_ptr)[511].set_addr(
            PhysAddr::new(pdpt_high_frame),
            Flags::PRESENT | Flags::WRITABLE,
        );

        // Build dedicated linear direct map at PML4[273]
        // (`0xffff_8880_0000_0000`), mapping 0..direct_map_limit with RW+NX 2 MiB
        // huge pages for RAM/firmware regions while splitting PD[0], kernel-image
        // buckets, and the CR3 transition stub to 4 KiB leaves (RO+NX on executable
        // frames) so U55-6 zero-cross-alias W^X holds across PML4[0], [273], [511].
        let pdpt_dm_frame = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate direct-map PDPT");
        let pdpt_dm_ptr = pdpt_dm_frame as *mut PageTable;
        core::ptr::write_bytes(pdpt_dm_ptr as *mut u8, 0, 4096);

        let num_gb = (direct_map_limit / ONE_GIB) as usize;
        for gb_idx in 0..num_gb {
            let gb_start = (gb_idx as u64) * ONE_GIB;
            let gb_end = gb_start + ONE_GIB;
            if gb_idx > 0 && !range_overlaps_any(&direct_map_ranges, gb_start, gb_end) {
                continue;
            }
            let pd_dm_frame = boot_services
                .allocate_pages(
                    AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                    MemoryType::LOADER_DATA,
                    1,
                )
                .expect("Failed to allocate direct-map PD");
            let pd_dm_ptr = pd_dm_frame as *mut PageTable;
            core::ptr::write_bytes(pd_dm_ptr as *mut u8, 0, 4096);

            for i in 0..512usize {
                let bucket_start = gb_start + (i as u64) * TWO_MIB;
                let bucket_end = bucket_start + TWO_MIB;
                if gb_idx > 0 && !range_overlaps_any(&direct_map_ranges, bucket_start, bucket_end) {
                    continue;
                }
                let split_bucket = gb_idx == 0
                    && (i == 0 || (i >= start_pd_idx && i <= end_pd_idx) || i == stub_pd_idx);
                if split_bucket {
                    let pt_dm_frame = boot_services
                        .allocate_pages(
                            AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                            MemoryType::LOADER_DATA,
                            1,
                        )
                        .expect("Failed to allocate direct-map W^X PT");
                    let pt_dm_ptr = pt_dm_frame as *mut PageTable;
                    core::ptr::write_bytes(pt_dm_ptr as *mut u8, 0, 4096);

                    for page_index in 0..512usize {
                        let phys_page = bucket_start + (page_index as u64) * KERNEL_PAGE_SIZE;
                        let flags = if phys_page == transition_stub_phys {
                            Flags::PRESENT | Flags::NO_EXECUTE
                        } else if let Some(permissions) = kernel_permissions.get(phys_page) {
                            if permissions & KERNEL_PAGE_WRITABLE != 0 {
                                Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE
                            } else {
                                // Kernel .text / .rodata / gaps: RO+NX (zero writable alias).
                                Flags::PRESENT | Flags::NO_EXECUTE
                            }
                        } else {
                            Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE
                        };
                        (&mut *pt_dm_ptr)[page_index].set_addr(PhysAddr::new(phys_page), flags);
                    }

                    (&mut *pd_dm_ptr)[i].set_addr(
                        PhysAddr::new(pt_dm_frame),
                        Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE,
                    );
                } else {
                    (&mut *pd_dm_ptr)[i].set_addr(
                        PhysAddr::new(bucket_start),
                        Flags::PRESENT | Flags::WRITABLE | Flags::HUGE_PAGE | Flags::NO_EXECUTE,
                    );
                }
            }

            (&mut *pdpt_dm_ptr)[gb_idx].set_addr(
                PhysAddr::new(pd_dm_frame),
                Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE,
            );
        }

        (&mut *pml4_ptr)[DIRECT_MAP_PML4_INDEX].set_addr(
            PhysAddr::new(pdpt_dm_frame),
            Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE,
        );

        // 建立恒等映射以防止切换页表时崩溃
        let pdpt_low_frame = boot_services
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                1,
            )
            .expect("Failed to allocate low PDPT");
        let pdpt_low_ptr = pdpt_low_frame as *mut PageTable;
        core::ptr::write_bytes(pdpt_low_ptr as *mut u8, 0, 4096);

        // Hardened 0..4 GiB early-boot identity map with ZERO RWX leaves
        // and ZERO writable aliases of executable pages:
        // - Every 2 MiB huge page is mapped RW+NX (never executable).
        // - In PDPT[0] (0..1 GiB), PD[0], all kernel-image buckets, and the
        //   CR3 transition stub bucket are split into 4 KiB leaves:
        //   * `transition_stub_phys` is the ONLY executable page in PML4[0],
        //     mapped strictly R-X (and R-- in PML4[511]).
        //   * Kernel `.text`, `.rodata`, and gaps are mapped R-- (RO+NX) so
        //     kernel `.text` has ZERO writable aliases in PML4[0].
        //   * Kernel `.data`/`.bss` and non-kernel pages (bootloader stack,
        //     BootInfo, MMIO, RAM) are mapped RW+NX until kernel
        //     `cleanup_identity_map()` hardens PML4[0] to RO+NX.
        for pdpt_idx in 0..4usize {
            let pd_low_frame = boot_services
                .allocate_pages(
                    AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                    MemoryType::LOADER_DATA,
                    1,
                )
                .expect("Failed to allocate low PD");
            let pd_low_ptr = pd_low_frame as *mut PageTable;
            core::ptr::write_bytes(pd_low_ptr as *mut u8, 0, 4096);

            // 每个PD映射512个2MB页（1GB）
            for i in 0..512usize {
                let bucket_start = ((pdpt_idx * 512 + i) as u64) * 0x200000;
                let split_bucket = pdpt_idx == 0
                    && (i == 0 || (i >= start_pd_idx && i <= end_pd_idx) || i == stub_pd_idx);
                if split_bucket {
                    let pt_frame = boot_services
                        .allocate_pages(
                            AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                            MemoryType::LOADER_DATA,
                            1,
                        )
                        .expect("Failed to allocate low identity PT");
                    let pt_ptr = pt_frame as *mut PageTable;
                    core::ptr::write_bytes(pt_ptr as *mut u8, 0, 4096);

                    for page_index in 0..512usize {
                        let phys_page = bucket_start
                            .checked_add((page_index as u64) * KERNEL_PAGE_SIZE)
                            .expect("low identity PT physical address overflow");
                        let flags = if phys_page == transition_stub_phys {
                            // Strictly R-X for the 8-byte CR3 switch & jump stub.
                            Flags::PRESENT
                        } else if let Some(permissions) = kernel_permissions.get(phys_page) {
                            if permissions & KERNEL_PAGE_WRITABLE != 0 {
                                Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE
                            } else {
                                // Kernel .text / .rodata / gaps: RO+NX (no writable alias).
                                Flags::PRESENT | Flags::NO_EXECUTE
                            }
                        } else {
                            // Bootloader stack, BootInfo, MMIO, RAM: RW+NX.
                            Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE
                        };
                        (&mut *pt_ptr)[page_index].set_addr(PhysAddr::new(phys_page), flags);
                    }

                    (&mut *pd_low_ptr)[i]
                        .set_addr(PhysAddr::new(pt_frame), Flags::PRESENT | Flags::WRITABLE);
                } else {
                    (&mut *pd_low_ptr)[i].set_addr(
                        PhysAddr::new(bucket_start),
                        Flags::PRESENT | Flags::WRITABLE | Flags::HUGE_PAGE | Flags::NO_EXECUTE,
                    );
                }
            }

            (&mut *pdpt_low_ptr)[pdpt_idx].set_addr(
                PhysAddr::new(pd_low_frame),
                Flags::PRESENT | Flags::WRITABLE,
            );
        }

        (&mut *pml4_ptr)[0].set_addr(
            PhysAddr::new(pdpt_low_frame),
            Flags::PRESENT | Flags::WRITABLE,
        );

        // 设置递归页表槽 (PML4[510] → PML4 自身)
        // 这允许通过特殊虚拟地址访问任何页表帧，无论其物理地址在哪里
        // 递归映射虚拟地址计算：
        //   PML4:  0xFFFFFF7FBFDFE000
        //   PDPT:  0xFFFFFF7FBFC00000 + pml4_idx * 0x1000
        //   PD:    0xFFFFFF7F80000000 + pml4_idx * 0x200000 + pdpt_idx * 0x1000
        //   PT:    0xFFFFFF0000000000 + pml4_idx * 0x40000000 + pdpt_idx * 0x200000 + pd_idx * 0x1000
        //
        // Add NO_EXECUTE flag to prevent code execution from page table pages.
        // This is defense-in-depth: even if an attacker can write to page tables via
        // the recursive mapping, they cannot execute code from them.
        (&mut *pml4_ptr)[510].set_addr(
            PhysAddr::new(pml4_frame),
            Flags::PRESENT | Flags::WRITABLE | Flags::NO_EXECUTE,
        );

        // Verify W^X and zero cross-alias W+X before ExitBootServices.
        verify_boot_page_tables(pml4_frame, transition_stub_phys);
        info!("U55-6: Boot page tables verified (0 RWX leaves, 0 cross-alias W+X, 1 R-X handoff page)");

        // F9: the new tables are loaded only after ExitBootServices (below).
        // Boot services run on the active CR3, and OVMF's memory protection
        // edits it (it splits huge pages and allocates the new tables top-down,
        // above the kernel's 1 GiB direct map once the guest has 2 GiB).
        (pml4_frame, entry_point, transition_stub_phys)
    };

    // 获取 GOP 帧缓冲区信息（必须在 exit_boot_services 之前）；
    // 跳过 Blt-only GOP（例如 OVMF virtio-gpu，避免 uefi::GraphicsOutput::frame_buffer 触发 panic），
    // 扫描所有 GOP 句柄寻找线性帧缓冲，若全部为 Blt-only 或无 GOP 则回退为 headless 零值（修复 bootloader-2）。
    let framebuffer_info = {
        let boot_services = system_table.boot_services();
        let mut selected: Option<FramebufferInfo> = None;
        let mut bitmask_fallback: Option<FramebufferInfo> = None;
        let mut graphics_mode_dims: Option<(u32, u32)> = None;

        if let Ok(handles) = boot_services.find_handles::<GraphicsOutput>() {
            for gop_handle in handles {
                let Ok(mut gop) =
                    boot_services.open_protocol_exclusive::<GraphicsOutput>(gop_handle)
                else {
                    continue;
                };

                let mode_info = gop.current_mode_info();
                let (width, height) = mode_info.resolution();
                let stride = mode_info.stride() as u32;

                let pixel_format = match mode_info.pixel_format() {
                    GopPixelFormat::Rgb => PixelFormat::Rgb,
                    GopPixelFormat::Bgr => PixelFormat::Bgr,
                    GopPixelFormat::Bitmask => PixelFormat::Unknown,
                    GopPixelFormat::BltOnly => {
                        info!(
                            "Skipping Blt-only GOP handle ({}x{}, no linear framebuffer)",
                            width, height
                        );
                        if graphics_mode_dims.is_none() && width > 0 && height > 0 {
                            graphics_mode_dims = Some((width as u32, height as u32));
                        }
                        continue;
                    }
                };

                let mut fb = gop.frame_buffer();
                let fb_base = fb.as_mut_ptr() as u64;
                let fb_size = fb.size();
                let required_bytes = (stride as usize)
                    .checked_mul(4)
                    .and_then(|row_bytes| row_bytes.checked_mul(height));
                let geometry_valid = width > 0
                    && height > 0
                    && stride >= width as u32
                    && fb_base != 0
                    && (fb_base & 0xfff) == 0
                    && fb_size != 0
                    && fb_base.checked_add(fb_size as u64).is_some()
                    && required_bytes.is_some_and(|req| req > 0 && req <= fb_size);
                if !geometry_valid {
                    warn!(
                        "Skipping unusable GOP handle ({}x{}, stride={}, base=0x{:x}, size={})",
                        width, height, stride, fb_base, fb_size
                    );
                    if graphics_mode_dims.is_none() && width > 0 && height > 0 {
                        graphics_mode_dims = Some((width as u32, height as u32));
                    }
                    continue;
                }

                let info_entry = FramebufferInfo {
                    base: fb_base,
                    size: fb_size,
                    width: width as u32,
                    height: height as u32,
                    stride,
                    pixel_format,
                };
                if matches!(pixel_format, PixelFormat::Rgb | PixelFormat::Bgr) {
                    selected = Some(info_entry);
                    break;
                } else if bitmask_fallback.is_none() {
                    bitmask_fallback = Some(info_entry);
                }
            }
        }

        if let Some(fb) = selected.or(bitmask_fallback) {
            info!(
                "GOP framebuffer: {}x{}, stride={}, format={:?}",
                fb.width, fb.height, fb.stride, fb.pixel_format
            );
            info!("Framebuffer at 0x{:x}, size {} bytes", fb.base, fb.size);
            fb
        } else if let Some((w, h)) = graphics_mode_dims {
            info!(
                "GOP graphics mode ({}x{}) active without usable linear framebuffer: booting in serial-only mode without legacy VGA writes",
                w, h
            );
            FramebufferInfo {
                base: 0,
                size: 0,
                width: w,
                height: h,
                stride: 0,
                pixel_format: PixelFormat::Unknown,
            }
        } else {
            info!("No linear GOP framebuffer available: booting in headless serial-only mode");
            FramebufferInfo {
                base: 0,
                size: 0,
                width: 0,
                height: 0,
                stride: 0,
                pixel_format: PixelFormat::Unknown,
            }
        }
    };

    // 预先分配一块低地址缓冲区，用于在退出后保存内存映射副本，确保恒等映射可访问
    // Reserve a bounded, substantially larger map snapshot than the former
    // 64-page assumption.  The exact firmware-reported size is checked below.
    let (memory_map_copy_ptr, memory_map_copy_len) = {
        let pages = MEMORY_MAP_COPY_PAGES;
        // F9: the kernel reads this copy through its 1 GiB direct map.
        let addr = system_table
            .boot_services()
            .allocate_pages(
                AllocateType::MaxAddress(DIRECT_MAP_MAX_ADDRESS),
                MemoryType::LOADER_DATA,
                pages,
            )
            .expect("Failed to allocate low memory map copy buffer");
        (addr as *mut u8, pages * 0x1000)
    };

    // 退出 UEFI 引导服务，获取最终的内存映射
    // 这必须在页表设置之后、跳转之前完成
    let memory_map = unsafe {
        // Even a failed first ExitBootServices attempt restricts boot services.
        BOOT_SERVICES_EXITED.store(true, Ordering::Release);
        let (_runtime_system_table, memory_map) =
            system_table.exit_boot_services(MemoryType::LOADER_DATA);
        memory_map
    };

    // 将内存映射信息填充到 BootInfo 结构中
    // 需要将内存映射复制到低于4GiB的缓冲区，因为原始映射可能在高地址
    unsafe {
        let (memory_map_bytes, memory_map_meta) = memory_map.as_raw();

        // 确保预分配的缓冲区足够大
        if memory_map_meta.map_size > memory_map_copy_len {
            // Fail closed before the copy rather than relying
            // on a brittle debug assertion.  Firmware that needs a larger map
            // must increase the explicit bounded budget above.
            panic!("UEFI memory map exceeds the bounded handoff buffer");
        }

        // 复制内存映射到低地址缓冲区
        core::ptr::copy_nonoverlapping(
            memory_map_bytes.as_ptr(),
            memory_map_copy_ptr,
            memory_map_meta.map_size,
        );

        *boot_info_ptr = BootInfo {
            memory_map: MemoryMapInfo {
                buffer: memory_map_copy_ptr as u64,
                size: memory_map_meta.map_size,
                descriptor_size: memory_map_meta.desc_size,
                descriptor_version: memory_map_meta.desc_version,
            },
            framebuffer: framebuffer_info,
            kaslr_slide,  // Pass KASLR slide to kernel
            rsdp_address, // ACPI RSDP for SMP CPU enumeration
            cmdline_len,  // Boot command line
            cmdline,
            // Exact kernel image range for reservation-aware
            // MM. The slide records relocation; flags record whether it was random.
            kernel_phys_base: actual_phys_base,
            kernel_phys_size: kernel_size as u64,
            version: BOOT_INFO_VERSION,
            kaslr_flags: if kaslr_randomized {
                BOOT_INFO_KASLR_RANDOMIZED
            } else {
                0
            },
            direct_map_base: DIRECT_MAP_OFFSET,
            direct_map_limit,
            initramfs_phys_base,
            initramfs_phys_size,
        };
        // 阻止 memory_map 被释放，因为内核需要访问它
        core::mem::forget(memory_map);
    }

    // Switch to the W^X-hardened PML4 and jump directly into high-half
    // kernel `_start` via the single 4 KiB R-X transition stub page.
    // F9: only now, with boot services gone, so firmware never runs on or edits
    // the kernel's tables. Bootloader `.text` is NX under the new PML4, so
    // execution never continues in the bootloader image after `mov cr3, rax`.
    unsafe {
        use x86_64::registers::{
            control::{Cr0, Cr0Flags, Cr3},
            model_specific::{Efer, EferFlags},
        };

        // 在切换前写 VGA 测试
        let vga = 0xb8000 as *mut u8;
        let msg1 = b"B4CR3";
        for (i, &byte) in msg1.iter().enumerate() {
            core::ptr::write_volatile(vga.offset(80 * 23 * 2 + i as isize * 2), byte);
            core::ptr::write_volatile(vga.offset(80 * 23 * 2 + i as isize * 2 + 1), 0x0A);
        }

        // Disable interrupts and ensure both EFER.NXE and CR0.WP are enabled
        // BEFORE loading the W^X page tables so NX bits are honored (never
        // reserved-bit #PF) and Ring-0 writes honor read-only PTEs from
        // instruction 0 of the kernel.
        core::arch::asm!("cli", options(nomem, nostack));
        Efer::update(|flags| flags.insert(EferFlags::NO_EXECUTE_ENABLE));
        Cr0::update(|flags| flags.insert(Cr0Flags::WRITE_PROTECT));

        let (_, cr3_flags) = Cr3::read();
        let new_cr3 = (pml4_frame & 0x000F_FFFF_FFFF_F000) | (cr3_flags.bits() & 0x18);

        // Jump to the 8-byte stub (`mov cr3, rax; jmp r8; ud2`) at
        // `transition_stub_phys`, which is executable in both UEFI's CR3 and
        // our new PML4[0] (strictly R-X, with R-- in PML4[511]).
        core::arch::asm!(
            "jmp {stub}",
            stub = in(reg) transition_stub_phys,
            in("rax") new_cr3,
            in("rdi") boot_info_ptr as u64,
            in("r8") entry_point_to_jump,
            options(noreturn),
        );
    }
}

static BOOT_SERVICES_EXITED: AtomicBool = AtomicBool::new(false);
static PANIC_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    if !BOOT_SERVICES_EXITED.load(Ordering::Acquire)
        && !PANIC_IN_PROGRESS.swap(true, Ordering::AcqRel)
    {
        if let Some(table) = uefi::table::system_table_boot() {
            error!("BOOTLOADER PANIC: {}", info);
            table.boot_services().stall(3_000_000);
            table
                .runtime_services()
                .reset(ResetType::COLD, Status::ABORTED, None);
        }
    }

    // No console, allocator or Stall during/after ExitBootServices.
    for _ in 0..1_000_000 {
        core::hint::spin_loop();
    }
    if let Some(table) = uefi::table::system_table_runtime() {
        // SAFETY: firmware mappings remain active until the noreturn CR3 stub.
        unsafe { table.runtime_services() }.reset(ResetType::COLD, Status::ABORTED, None);
    }
    // A missing runtime table violates the UEFI entry contract.
    unsafe { core::arch::asm!("ud2", options(noreturn)) }
}
