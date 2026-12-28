//! Memory Hardening for Zero-OS
//!
//! This module provides memory protection hardening:
//!
//! - **Identity Map Cleanup**: Remove or restrict the bootloader's identity mapping
//! - **NX Enforcement**: Set the No-Execute bit on data pages
//! - **Section Protection**: Apply appropriate permissions to kernel sections
//!
//! # Security Goals
//!
//! 1. **Prevent Code Injection**: Data regions should not be executable
//! 2. **Prevent Code Modification**: Code regions should be read-only
//! 3. **Minimize Attack Surface**: Remove unnecessary memory mappings

use mm::memory::FrameAllocator;
use mm::page_table::{
    self, ensure_pte_range, map_mmio, mmio_flags, recursive_pd, recursive_pdpt, recursive_pt,
    split_2m_entry, MapError, APIC_MMIO_SIZE, APIC_PHYS_ADDR, VGA_PHYS_ADDR,
};
use x86_64::{
    structures::paging::page_table::PageTableEntry,
    structures::paging::{Page, PageTable, PageTableFlags},
    PhysAddr, VirtAddr,
};

/// Strategy for handling the identity mapping after boot
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityCleanupStrategy {
    /// Completely remove the identity mapping
    Unmap,
    /// Keep mapping but remove WRITABLE flag and add NO_EXECUTE
    RemoveWritable,
    /// Skip identity map cleanup (for debugging only)
    Skip,
}

/// Outcome of identity map cleanup
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleanupOutcome {
    /// Identity mapping was completely removed
    Unmapped,
    /// Identity mapping was made read-only with NX
    ReadOnlyUpdated { updated_entries: usize },
    /// Identity mapping was already absent
    AlreadyAbsent,
    /// Cleanup was skipped
    Skipped,
}

/// Memory hardening errors
#[derive(Debug)]
pub enum HardeningError {
    /// Required page table level is missing
    PageTableMissing(&'static str),
    /// Failed to allocate a frame for page table splitting
    FrameAllocFailed,
    /// Page table structure is inconsistent
    InconsistentTopology,
    /// Invalid virtual or physical address
    InvalidAddress,
    /// Operation would break kernel functionality
    UnsafeOperation(&'static str),
}

/// Summary of NX enforcement
#[derive(Debug, Clone, Copy)]
pub struct NxEnforcementSummary {
    /// Pages marked as R-X (text/code)
    pub text_rx_pages: usize,
    /// Pages marked as R-- (rodata and RELRO)
    pub ro_pages: usize,
    /// Pages marked as RW- with NX (data/bss)
    pub data_nx_pages: usize,
}

// External linker symbols for section boundaries
#[allow(dead_code)]
#[cfg(target_os = "none")]
extern "C" {
    static kernel_start: u8;
    static kernel_end: u8;
    static text_start: u8;
    static text_end: u8;
    static kpti_text_start: u8;
    static kpti_text_end: u8;
    static rodata_start: u8;
    static rodata_end: u8;
    static data_rel_ro_start: u8;
    static data_rel_ro_end: u8;
    static kpti_data_start: u8;
    static kpti_data_end: u8;
    static data_start: u8;
    static data_end: u8;
    static kpti_bss_start: u8;
    static kpti_bss_end: u8;
    static bss_start: u8;
    static bss_end: u8;
}

#[cfg(not(target_os = "none"))]
static kernel_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static kernel_end: u8 = 0;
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
static data_rel_ro_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static data_rel_ro_end: u8 = 0;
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

/// VGA MMIO region size (4 KiB)
const VGA_MMIO_SIZE: usize = 0x1000;

/// Clean up the identity mapping created by the bootloader
///
/// The bootloader creates an identity mapping (physical == virtual) for the
/// first 4GB. After initialization, this mapping should be restricted.
///
/// # Arguments
///
/// * `phys_offset` - Physical memory offset for page table access
/// * `strategy` - How to handle the identity mapping
///
/// # Returns
///
/// Cleanup outcome on success, error if the operation fails
pub fn cleanup_identity_map(
    _phys_offset: VirtAddr,
    strategy: IdentityCleanupStrategy,
) -> Result<CleanupOutcome, HardeningError> {
    // This function uses local-only TLB flush (flush_all_local),
    // which is only safe before SMP bring-up.  Assert single-CPU to prevent
    // future misuse after AP cores are online.
    // Use assert! instead of debug_assert! so the pre-SMP guard
    // is enforced in release builds, preventing silent TLB stale entries.
    assert!(
        cpu_local::num_online_cpus() <= 1,
        "cleanup_identity_map: must be called before SMP bring-up (local TLB flush only)"
    );

    if strategy == IdentityCleanupStrategy::Skip {
        return Ok(CleanupOutcome::Skipped);
    }

    // Ensure MMIO windows stay reachable before altering identity mappings
    let mut frame_allocator = FrameAllocator::new();
    protect_mmio_regions(&mut frame_allocator)?;

    // Get current RSP - we must preserve this region as writable
    // The bootloader sets up a stack in identity-mapped memory
    let current_rsp: u64;
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) current_rsp, options(nomem, nostack));
    }

    unsafe {
        page_table::with_active_level_4_table(|pml4| {
            // PML4[0] covers virtual addresses 0x0 to 0x7FFFFFFFFFFF (low half)
            let entry = &mut pml4[0];

            if entry.is_unused() {
                return Ok(CleanupOutcome::AlreadyAbsent);
            }

            match strategy {
                IdentityCleanupStrategy::Unmap => {
                    // Completely remove the identity mapping
                    // WARNING: May break hardware access (VGA at 0xB8000, etc.)
                    entry.set_unused();
                    // Use PCID-aware flush instead of raw tlb::flush_all()
                    mm::tlb_shootdown::flush_all_local();
                    Ok(CleanupOutcome::Unmapped)
                }

                IdentityCleanupStrategy::RemoveWritable => {
                    // Make the identity mapping read-only with NX
                    // Use recursive page table access to reach page table frames
                    // at any physical address (not limited by high-half mapping)

                    // Verify PML4[510] recursive entry is set
                    let pml4_510 = &pml4[510];
                    if pml4_510.is_unused() {
                        return Err(HardeningError::PageTableMissing(
                            "PML4[510] recursive entry missing",
                        ));
                    }

                    let pdpt = recursive_pdpt(0);
                    let mut updated = 0usize;

                    // Walk PDPT entries (each covers 1GB)
                    for (pdpt_idx, pdpt_entry) in pdpt.iter_mut().enumerate() {
                        if pdpt_entry.is_unused() {
                            continue;
                        }

                        let pdpt_flags = pdpt_entry.flags();

                        // Handle 1GB huge pages - cannot split, error out
                        if pdpt_flags.contains(PageTableFlags::HUGE_PAGE) {
                            return Err(HardeningError::UnsafeOperation(
                                "Cannot harden 1GB identity mapping without splitting",
                            ));
                        }

                        // Walk PD entries (each covers 2MB)
                        let pd = recursive_pd(0, pdpt_idx);

                        for (pd_idx, pd_entry) in pd.iter_mut().enumerate() {
                            if pd_entry.is_unused() {
                                continue;
                            }

                            let pd_base = identity_pd_base(pdpt_idx, pd_idx);
                            match harden_identity_pd_entry_recursive(
                                pd_entry,
                                pd_base,
                                pdpt_idx,
                                pd_idx,
                                current_rsp,
                                &mut frame_allocator,
                            ) {
                                Ok(n) => updated += n,
                                Err(err) => {
                                    if updated > 0 {
                                        mm::tlb_shootdown::flush_all_local();
                                    }
                                    return Err(err);
                                }
                            }
                        }
                    }

                    // Use PCID-aware flush instead of raw tlb::flush_all()
                    mm::tlb_shootdown::flush_all_local();
                    Ok(CleanupOutcome::ReadOnlyUpdated {
                        updated_entries: updated,
                    })
                }

                IdentityCleanupStrategy::Skip => Ok(CleanupOutcome::Skipped),
            }
        })
    }
}

// Silence unused warning for phys_offset parameter (kept for API compatibility)
#[allow(unused_variables)]

/// Enforce NX bit on kernel data sections
///
/// This function walks the high-half kernel mappings and applies proper
/// W^X permissions based on section type:
/// - text: R-X (executable, read-only)
/// - rodata and relocated data.rel.ro: R-- (read-only, non-executable)
/// - data/bss: RW-NX (read-write, non-executable)
///
/// # Arguments
///
/// * `phys_offset` - Physical memory offset for page table access
/// * `frame_allocator` - Frame allocator for page table splitting
///
/// # Returns
///
/// Summary of pages protected on success
pub fn enforce_nx_for_kernel(
    phys_offset: VirtAddr,
    frame_allocator: &mut FrameAllocator,
) -> Result<NxEnforcementSummary, HardeningError> {
    // This function uses local-only TLB flush (flush_all_local),
    // which is only safe before SMP bring-up.  Assert single-CPU to prevent
    // future misuse after AP cores are online.
    // Use assert! instead of debug_assert! so the pre-SMP guard
    // is enforced in release builds, preventing silent NX bypass on remote CPUs.
    assert!(
        cpu_local::num_online_cpus() <= 1,
        "enforce_nx_for_kernel: must be called before SMP bring-up (local TLB flush only)"
    );

    let mut summary = NxEnforcementSummary {
        text_rx_pages: 0,
        ro_pages: 0,
        data_nx_pages: 0,
    };

    // Get kernel section boundaries from linker symbols
    let text = SectionRange::new(unsafe { &text_start as *const u8 as u64 }, unsafe {
        &text_end as *const u8 as u64
    });
    let kpti_text = SectionRange::new(unsafe { &kpti_text_start as *const u8 as u64 }, unsafe {
        &kpti_text_end as *const u8 as u64
    });
    let rodata = SectionRange::new(unsafe { &rodata_start as *const u8 as u64 }, unsafe {
        &rodata_end as *const u8 as u64
    });
    let relro = SectionRange::new(unsafe { &data_rel_ro_start as *const u8 as u64 }, unsafe {
        &data_rel_ro_end as *const u8 as u64
    });
    let kpti_data = SectionRange::new(unsafe { &kpti_data_start as *const u8 as u64 }, unsafe {
        &kpti_data_end as *const u8 as u64
    });
    let data = SectionRange::new(unsafe { &data_start as *const u8 as u64 }, unsafe {
        &data_end as *const u8 as u64
    });
    let kpti_bss = SectionRange::new(unsafe { &kpti_bss_start as *const u8 as u64 }, unsafe {
        &kpti_bss_end as *const u8 as u64
    });
    let bss = SectionRange::new(unsafe { &bss_start as *const u8 as u64 }, unsafe {
        &bss_end as *const u8 as u64
    });

    // Defense in depth (alternate root cause).
    // The single-pass walk below defaults every leaf NOT inside a kernel section
    // to NO_EXECUTE. Under static-PIE text-KASLR the linker `.text` symbols and
    // live code addresses are slid together by the bootloader's R_X86_64_RELATIVE
    // relocations; if they ever diverged, this very code path would lie outside
    // [text.start, text.end) and the walk would mark it NX, bricking the boot with
    // an instruction-fetch #PF storm. Verify the running enforcement code actually
    // falls inside the reported .text range and fail closed otherwise.
    let self_code_addr = apply_wxorx_single_pass as usize as u64;
    if !in_section(self_code_addr, &text) {
        return Err(HardeningError::UnsafeOperation(
            "NX enforcement code lies outside the linker .text range",
        ));
    }

    // Demote huge pages to 4KB granularity across all sections (including KPTI island sections)
    unsafe {
        ensure_pte_range(VirtAddr::new(text.start), text.size(), frame_allocator)
            .map_err(map_error_to_hardening)?;
        if kpti_text.size() > 0 {
            ensure_pte_range(
                VirtAddr::new(kpti_text.start),
                kpti_text.size(),
                frame_allocator,
            )
            .map_err(map_error_to_hardening)?;
        }
        ensure_pte_range(VirtAddr::new(rodata.start), rodata.size(), frame_allocator)
            .map_err(map_error_to_hardening)?;
        ensure_pte_range(VirtAddr::new(relro.start), relro.size(), frame_allocator)
            .map_err(map_error_to_hardening)?;
        if kpti_data.size() > 0 {
            ensure_pte_range(
                VirtAddr::new(kpti_data.start),
                kpti_data.size(),
                frame_allocator,
            )
            .map_err(map_error_to_hardening)?;
        }
        ensure_pte_range(VirtAddr::new(data.start), data.size(), frame_allocator)
            .map_err(map_error_to_hardening)?;
        if kpti_bss.size() > 0 {
            ensure_pte_range(
                VirtAddr::new(kpti_bss.start),
                kpti_bss.size(),
                frame_allocator,
            )
            .map_err(map_error_to_hardening)?;
        }
        ensure_pte_range(VirtAddr::new(bss.start), bss.size(), frame_allocator)
            .map_err(map_error_to_hardening)?;
    }

    // The bootloader maps writable PT_LOAD pages RW+NX in the linear direct
    // map too. Seal this alias before the image walk. Identity aliases were
    // already restricted by cleanup_identity_map.
    if relro.size() > 0 {
        protect_relro_alias(&relro, phys_offset, frame_allocator)?;
    }

    unsafe {
        page_table::with_active_level_4_table(|pml4| {
            // PML4[511] covers the high half (kernel space)
            let pml4_entry = &mut pml4[511];
            if pml4_entry.is_unused() {
                return Err(HardeningError::PageTableMissing("PML4[511] missing"));
            }

            let pdpt = get_table_from_entry(pml4_entry, phys_offset)?;

            // PDPT[510] covers 0xFFFFFFFF80000000 - 0xFFFFFFFFBFFFFFFF
            let pdpt_entry = &mut pdpt[510];
            if pdpt_entry.is_unused() {
                return Err(HardeningError::PageTableMissing("PDPT[510] missing"));
            }

            // Check if this is a huge page
            if pdpt_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
                return Err(HardeningError::UnsafeOperation(
                    "Cannot split 1GB huge page for kernel",
                ));
            }

            let pd = get_table_from_entry(pdpt_entry, phys_offset)?;

            // single-pass W^X enforcement.
            //
            // Apply each leaf's FINAL permission in ONE walk of the kernel PD,
            // classifying by virtual address. Crucially, .text leaves are taken
            // directly RWX -> R-X: NO_EXECUTE is never written to a code page, not
            // even transiently. The previous two-phase code (mark_all_nx set NX on
            // every leaf — including live .text — then re-cleared NX on .text) left
            // a window where the executing code was NX in the page table but not in
            // the stale TLB; a cold instruction fetch or microarchitectural TLB
            // eviction in that window faulted on the kernel's own code (NX i-fetch,
            // CR2==RIP), a layout x KASLR-slide Heisenbug. Single-pass eliminates
            // the window entirely and is also cheaper (one walk instead of five).
            apply_wxorx_single_pass(
                pd,
                phys_offset,
                &text,
                &kpti_text,
                &rodata,
                &relro,
                &kpti_data,
                &data,
                &kpti_bss,
                &bss,
                &mut summary,
            )?;

            // Use PCID-aware flush instead of raw tlb::flush_all()
            mm::tlb_shootdown::flush_all_local();
            Ok(summary)
        })
    }
}

#[inline]
fn relro_phys_start(relro: &SectionRange) -> Result<u64, HardeningError> {
    const KERNEL_IMAGE_WINDOW_BYTES: u64 = 1u64 << 30;
    let window_end = page_table::KERNEL_VIRT_BASE.saturating_add(KERNEL_IMAGE_WINDOW_BYTES);
    if (relro.start & 0xFFF) != 0
        || (relro.end & 0xFFF) != 0
        || relro.end < relro.start
        || relro.end > window_end
    {
        return Err(HardeningError::InvalidAddress);
    }
    relro
        .start
        .checked_sub(page_table::KERNEL_VIRT_BASE)
        .ok_or(HardeningError::InvalidAddress)
}

/// The image window maps KERNEL_VIRT_BASE + physical address even under
/// KASLR: the bootloader slides the physical and virtual bases together.
fn protect_relro_alias(
    relro: &SectionRange,
    phys_offset: VirtAddr,
    frame_allocator: &mut FrameAllocator,
) -> Result<(), HardeningError> {
    let phys_start = relro_phys_start(relro)?;
    let alias = phys_offset + phys_start;
    // SAFETY: pre-SMP, with the bootloader's active kernel mappings.
    unsafe {
        ensure_pte_range(alias, relro.size(), frame_allocator).map_err(map_error_to_hardening)?;
        page_table::with_kernel_manager(phys_offset, |manager| {
            for offset in (0..relro.size()).step_by(4096) {
                let addr = alias + offset as u64;
                let (phys, flags) = manager
                    .translate_with_flags(addr)
                    .ok_or(HardeningError::PageTableMissing("RELRO direct map"))?;
                if phys.as_u64() != phys_start + offset as u64 {
                    return Err(HardeningError::InconsistentTopology);
                }
                manager
                    .update_flags(Page::containing_address(addr), read_only_nx(flags))
                    .map_err(|_| HardeningError::InconsistentTopology)?;
            }
            Ok(())
        })
    }
}

#[inline]
fn read_only_nx(flags: PageTableFlags) -> PageTableFlags {
    (flags | PageTableFlags::NO_EXECUTE) & !PageTableFlags::WRITABLE
}

/// Get child page table from a page table entry
unsafe fn get_table_from_entry(
    entry: &mut PageTableEntry,
    phys_offset: VirtAddr,
) -> Result<&'static mut PageTable, HardeningError> {
    if entry.is_unused() {
        return Err(HardeningError::PageTableMissing("entry is unused"));
    }

    let phys = entry.addr();
    let virt = phys_offset + phys.as_u64();
    Ok(&mut *(virt.as_u64() as *mut PageTable))
}

/// Calculate base virtual address for a PD index (in high half)
#[inline]
fn pd_base_vaddr(pd_idx: usize) -> u64 {
    0xFFFF_FFFF_8000_0000u64 + (pd_idx as u64 * 0x200000)
}

// ============================================================================
// Helper types and functions for per-section W^X enforcement
// ============================================================================

/// Represents a kernel section address range (page-aligned)
#[derive(Clone, Copy)]
struct SectionRange {
    start: u64,
    end: u64,
}

impl SectionRange {
    fn new(start: u64, end: u64) -> Self {
        SectionRange {
            start: align_down(start),
            end: align_up(end),
        }
    }

    fn size(&self) -> usize {
        self.end.saturating_sub(self.start) as usize
    }
}

/// Single-pass W^X enforcement over the kernel Page Directory (PDPT[510]).
///
/// Walks every present leaf under `pd` exactly once and writes each page's
/// FINAL permission based on the section it belongs to:
///
/// - `.text`          -> R-X  (clear WRITABLE, clear NO_EXECUTE)
/// - `.rodata` / `.data.rel.ro` -> R--  (clear WRITABLE, set NO_EXECUTE)
/// - `.data` / `.bss` -> RW- + NX (set WRITABLE, set NO_EXECUTE)
/// - everything else  -> NX, WRITABLE preserved (gaps, page-table frames, heap,
///                       stack — default deny-execute)
///
/// # Why this cannot self-NX the running kernel (the D1 fix)
///
/// This code executes from `.text`. Because `.text` leaves are taken DIRECTLY
/// from RWX to R-X, the `NO_EXECUTE` bit is never asserted on a code page at any
/// instant of the walk. The previous two-phase approach first set `NO_EXECUTE`
/// on every kernel leaf (including live `.text`) and only re-cleared it
/// afterwards; in the window between the two phases the executing code had
/// `NO_EXECUTE=1` in the page table but `=0` in the (stale) TLB. x86 does not
/// invalidate the TLB on a page-table write, so execution survived on the cached
/// entry — until a cold instruction fetch (a call into a not-yet-executed page,
/// or a microarchitectural TLB eviction) forced a hardware walk that observed
/// `NO_EXECUTE=1` and raised an i-fetch `#PF` on the kernel's own code
/// (CR2==RIP, error 0x11), storming to a triple fault. Whether the window was
/// hit depended on `.text` layout and the per-boot KASLR slide, making it a
/// layout-fragile Heisenbug. Single-pass removes the
/// window: a `.text` leaf is never `NO_EXECUTE`, so no instruction fetch can
/// fault regardless of TLB state or slide. It is also strictly cheaper (one walk
/// of the kernel PD, not five).
///
/// All kernel sections were demoted to 4 KiB by `ensure_pte_range`
/// before this runs, so any 2 MiB huge leaf still present here must be a
/// non-section (gap/identity) region. A preflight pass verifies that and refuses
/// (returns `Err` before mutating any PTE) if a section is somehow still mapped
/// by a huge page — NX-ing a whole 2 MiB block could disable execution on live
/// code.
///
/// # Safety
///
/// Must run pre-SMP (single CPU); `pd` must point at the active kernel Page
/// Directory and `phys_offset` must be the correct high-half direct-map offset.
fn apply_wxorx_single_pass(
    pd: &mut PageTable,
    phys_offset: VirtAddr,
    text: &SectionRange,
    kpti_text: &SectionRange,
    rodata: &SectionRange,
    relro: &SectionRange,
    kpti_data: &SectionRange,
    data: &SectionRange,
    kpti_bss: &SectionRange,
    bss: &SectionRange,
    summary: &mut NxEnforcementSummary,
) -> Result<(), HardeningError> {
    // Preflight: a remaining 2 MiB huge leaf overlapping a kernel section means
    // demotion failed. Detect it BEFORE writing any PTE so an error path never
    // leaves the kernel mapping half-rewritten.
    for (pd_idx, pd_entry) in pd.iter().enumerate() {
        if pd_entry.is_unused() {
            continue;
        }
        if pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
            let huge_start = pd_base_vaddr(pd_idx);
            let huge_end = huge_start + 0x20_0000;
            if section_overlaps(huge_start, huge_end, text)
                || section_overlaps(huge_start, huge_end, kpti_text)
                || section_overlaps(huge_start, huge_end, rodata)
                || section_overlaps(huge_start, huge_end, relro)
                || section_overlaps(huge_start, huge_end, kpti_data)
                || section_overlaps(huge_start, huge_end, data)
                || section_overlaps(huge_start, huge_end, kpti_bss)
                || section_overlaps(huge_start, huge_end, bss)
            {
                return Err(HardeningError::UnsafeOperation(
                    "Kernel section still mapped by a 2 MiB huge page after demotion",
                ));
            }
        }
    }

    for (pd_idx, pd_entry) in pd.iter_mut().enumerate() {
        if pd_entry.is_unused() {
            continue;
        }

        let flags = pd_entry.flags();

        // 2 MiB huge leaf (preflight proved it is a non-section gap): deny
        // execute, preserve every other flag.
        if flags.contains(PageTableFlags::HUGE_PAGE) {
            if !flags.contains(PageTableFlags::NO_EXECUTE) {
                let mut new_flags = flags;
                new_flags.insert(PageTableFlags::NO_EXECUTE);
                pd_entry.set_addr(pd_entry.addr(), new_flags);
            }
            continue;
        }

        // 4 KiB leaves: classify each present PTE by its virtual address and
        // commit its final flags in a single store.
        let pt = unsafe { get_table_from_entry(pd_entry, phys_offset)? };
        let pd_base = pd_base_vaddr(pd_idx);

        for (pt_idx, pt_entry) in pt.iter_mut().enumerate() {
            if pt_entry.is_unused() {
                continue;
            }

            let page_vaddr = pd_base + (pt_idx as u64) * 4096;
            let old_flags = pt_entry.flags();
            let mut new_flags = old_flags;

            // Kernel sections are disjoint and page-aligned (linker script), so a
            // page matches at most one range.
            if in_section(page_vaddr, text) || in_section(page_vaddr, kpti_text) {
                // R-X: NO_EXECUTE is CLEARED here and never set — the invariant
                // that makes this walk safe to run from `.text` and `.kpti.text`.
                new_flags.remove(PageTableFlags::WRITABLE);
                new_flags.remove(PageTableFlags::NO_EXECUTE);
                summary.text_rx_pages += 1;
            } else if in_section(page_vaddr, rodata) || in_section(page_vaddr, relro) {
                new_flags = read_only_nx(old_flags);
                summary.ro_pages += 1;
            } else if in_section(page_vaddr, kpti_data)
                || in_section(page_vaddr, data)
                || in_section(page_vaddr, kpti_bss)
                || in_section(page_vaddr, bss)
            {
                // RW-NX: read-write, non-executable.
                new_flags.insert(PageTableFlags::WRITABLE);
                new_flags.insert(PageTableFlags::NO_EXECUTE);
                summary.data_nx_pages += 1;
            } else {
                // Gap / page-table frame / heap / stack: deny execute, keep
                // WRITABLE so kernel page tables remain mutable.
                new_flags.insert(PageTableFlags::NO_EXECUTE);
            }

            if new_flags != old_flags {
                pt_entry.set_addr(pt_entry.addr(), new_flags);
            }
        }
    }

    Ok(())
}

/// True if page-aligned `vaddr` lies within `[range.start, range.end)`.
#[inline]
fn in_section(vaddr: u64, range: &SectionRange) -> bool {
    range.start < range.end && vaddr >= range.start && vaddr < range.end
}

/// True if the non-empty interval `[start, end)` overlaps the non-empty `range`.
/// Empty intervals (on either side) never overlap.
#[inline]
fn section_overlaps(start: u64, end: u64, range: &SectionRange) -> bool {
    start < end && range.start < range.end && start < range.end && range.start < end
}

// ============================================================================
// Identity map hardening helpers
// ============================================================================

/// Harden a single PD entry in the identity mapping
///
/// Note: We do NOT split 2MB huge pages because the frame allocator returns
/// frames that may not be accessible via the high-half mapping (bootloader
/// only maps a limited range). Instead, we mark entire 2MB regions as RO+NX.
///
/// This means MMIO regions in the identity map become read-only (breaking
/// direct identity-map device access), but:
/// - VGA is accessible via high-half: PHYSICAL_MEMORY_OFFSET + 0xB8000
/// - APIC will need dedicated high-half mapping when SMP is implemented
///
/// Note: This function is superseded by `harden_identity_pd_entry_recursive` which
/// properly splits MMIO huge pages. Kept for potential fallback use.
#[allow(dead_code)]
fn harden_identity_pd_entry(
    pd_entry: &mut PageTableEntry,
    pd_base: u64,
    phys_offset: VirtAddr,
    _frame_allocator: &mut FrameAllocator,
) -> Result<usize, HardeningError> {
    if pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
        // Mark entire 2MB huge page as RO+NX
        // We don't split because allocated frames may not be accessible
        let mut flags = pd_entry.flags();
        flags.remove(PageTableFlags::WRITABLE);
        flags.insert(PageTableFlags::NO_EXECUTE);
        pd_entry.set_addr(pd_entry.addr(), flags);
        return Ok(1);
    }

    // Already 4KB pages, harden each entry preserving MMIO access
    // Note: This dead code path doesn't have access to RSP, so stack preservation
    // is not supported. Use harden_identity_pd_entry_recursive instead.
    let pt = unsafe { get_table_from_entry(pd_entry, phys_offset)? };
    Ok(harden_identity_pt(pt, pd_base, 0)) // 0 = no stack preservation
}

/// Harden a page table in the identity mapping, preserving MMIO and stack pages
///
/// # U55-6: Zero Executable Identity Pages After Cleanup
///
/// Both the bootloader CR3 transition stub page and the SMP AP trampoline page
/// (`0x8000`) are hardened to RO+NX here. `arch::smp::start_aps()` transitions
/// `0x8000` cleanly (`RW+NX` write -> `PML4[511]` RO+NX -> `PML4[0]` R-X ->
/// `PML4[0]` RO+NX) only when APs actually exist, eliminating any live
/// writable/executable alias on `0x8000` (and keeping single-core systems
/// permanently NX across all of `PML4[0]`).
///
/// # L-5 FIX Addendum: Stack Preservation
///
/// The bootloader stack must remain writable. When we split MMIO-containing
/// 2MB regions, we must not accidentally mark stack pages read-only.
/// We preserve pages containing the current RSP and a few pages below (stack grows down).
fn harden_identity_pt(pt: &mut PageTable, pd_base: u64, current_rsp: u64) -> usize {
    let mut updated = 0usize;

    for (pt_idx, pt_entry) in pt.iter_mut().enumerate() {
        if pt_entry.is_unused() {
            continue;
        }

        let page_vaddr = pd_base + (pt_idx as u64 * 4096);
        let mut flags = pt_entry.flags();

        if is_mmio_page(page_vaddr) {
            // MMIO pages: keep writable, add NX, add uncached flags
            let mut mmio = mmio_flags();
            if flags.contains(PageTableFlags::GLOBAL) {
                mmio.insert(PageTableFlags::GLOBAL);
            }
            flags = mmio;
        } else if is_stack_page(page_vaddr, current_rsp) {
            // Stack pages: keep writable but add NX (code shouldn't run from stack)
            flags.insert(PageTableFlags::NO_EXECUTE);
            // Explicitly do NOT remove WRITABLE
        } else {
            // Normal pages (including bootloader transition stub & 0x8000): RO+NX
            flags.remove(PageTableFlags::WRITABLE);
            flags.insert(PageTableFlags::NO_EXECUTE);
        }

        pt_entry.set_addr(pt_entry.addr(), flags);
        updated += 1;
    }

    updated
}

/// Check if a page is part of the bootloader stack region
///
/// We conservatively mark pages around RSP (`[rsp_page - 32 KiB ..= rsp_page + 16 KiB]`)
/// as stack pages so both downward stack growth and active caller frames above
/// `rsp_page` stay writable while non-stack identity pages are hardened RO+NX.
///
/// # Arguments
///
/// * `page_vaddr` - Virtual address of the 4KB page to check
/// * `current_rsp` - Current RSP value (0 disables stack preservation)
#[inline]
fn is_stack_page(page_vaddr: u64, current_rsp: u64) -> bool {
    // RSP of 0 means "no stack preservation" (e.g., dead code fallback path)
    if current_rsp == 0 {
        return false;
    }

    const STACK_BELOW_PAGES: u64 = 8; // 32 KiB below RSP for downward growth
    const STACK_ABOVE_PAGES: u64 = 4; // 16 KiB above RSP for active caller frames
    const PAGE_SIZE: u64 = 4096;

    let rsp_page = current_rsp & !0xFFF; // Page containing RSP
    let stack_bottom = rsp_page.saturating_sub(STACK_BELOW_PAGES * PAGE_SIZE);
    let stack_top = rsp_page.saturating_add(STACK_ABOVE_PAGES * PAGE_SIZE);

    // Stack region: from stack_bottom to stack_top (inclusive)
    page_vaddr >= stack_bottom && page_vaddr <= stack_top
}

/// Check if a 2 MiB identity PD region overlaps the preserved bootloader stack window.
#[inline]
fn overlaps_stack_2mb_region(pd_base: u64, current_rsp: u64) -> bool {
    if current_rsp == 0 {
        return false;
    }
    const STACK_BELOW_BYTES: u64 = 8 * 4096;
    const STACK_ABOVE_BYTES: u64 = 4 * 4096;
    let rsp_page = current_rsp & !0xFFF;
    let stack_bottom_pd = rsp_page.saturating_sub(STACK_BELOW_BYTES) & !0x1FFFFF;
    let stack_top_pd = rsp_page.saturating_add(STACK_ABOVE_BYTES) & !0x1FFFFF;
    pd_base >= stack_bottom_pd && pd_base <= stack_top_pd
}

/// Harden a single PD entry using recursive page table access
///
/// This version uses the recursive page table mapping (PML4[510]) to access
/// page table frames at any physical address, bypassing the high-half mapping
/// limitation.
///
/// # L-5 FIX: Split MMIO & Stack Huge Pages
///
/// When a 2MB huge page contains MMIO regions (VGA, APIC, framebuffer) or the
/// active bootloader stack, we split it into 512 4KB PTEs instead of leaving an
/// entire 2MB identity region writable. Only actual MMIO/stack pages remain
/// writable, while all other pages (including kernel .text/.rodata) are RO+NX.
fn harden_identity_pd_entry_recursive(
    pd_entry: &mut PageTableEntry,
    pd_base: u64,
    pdpt_idx: usize,
    pd_idx: usize,
    current_rsp: u64,
    frame_allocator: &mut FrameAllocator,
) -> Result<usize, HardeningError> {
    let flags = pd_entry.flags();
    if flags.contains(PageTableFlags::HUGE_PAGE) {
        // If this 2MB huge page overlaps MMIO or the active bootloader stack,
        // demote it to 512 4KB PTEs so only the exact MMIO/stack pages remain
        // writable and no adjacent kernel text/rodata aliases stay writable.
        if is_mmio_2mb_region(pd_base) || overlaps_stack_2mb_region(pd_base, current_rsp) {
            let pt = unsafe { split_2m_entry(pd_entry, frame_allocator) }
                .map_err(map_error_to_hardening)?;
            return Ok(harden_identity_pt(pt, pd_base, current_rsp));
        }

        // Normal region: make read-only + NX
        let mut new_flags = flags;
        new_flags.remove(PageTableFlags::WRITABLE);
        new_flags.insert(PageTableFlags::NO_EXECUTE);
        pd_entry.set_addr(pd_entry.addr(), new_flags);
        return Ok(1);
    }

    // 4KB pages - need to access PT via recursive mapping
    let pt = unsafe { recursive_pt(0, pdpt_idx, pd_idx) };
    Ok(harden_identity_pt(pt, pd_base, current_rsp))
}

// ============================================================================
// MMIO protection
// ============================================================================

/// Ensure MMIO regions are properly mapped before identity map cleanup
///
/// Note: This function is currently a no-op. MMIO protection in the identity
/// map is handled by harden_identity_pd_entry when it detects MMIO ranges.
/// The high-half VGA access uses PHYSICAL_MEMORY_OFFSET which is already
/// set up by the bootloader.
///
/// TODO: Implement proper high-half APIC mapping when needed for SMP.
fn protect_mmio_regions(_frame_allocator: &mut FrameAllocator) -> Result<(), HardeningError> {
    // MMIO in identity map is preserved by harden_identity_pd_entry
    // VGA high-half access works via PHYSICAL_MEMORY_OFFSET
    // APIC mapping deferred until SMP implementation
    Ok(())
}

/// Map a single MMIO region with proper flags
#[allow(dead_code)]
unsafe fn map_mmio_region(
    virt: VirtAddr,
    phys: PhysAddr,
    size: usize,
    frame_allocator: &mut FrameAllocator,
) -> Result<(), HardeningError> {
    map_mmio(virt, phys, size, frame_allocator).map_err(map_error_to_hardening)
}

// ============================================================================
// Utility functions
// ============================================================================

/// Calculate base address for identity map PD entry
#[inline]
fn identity_pd_base(pdpt_idx: usize, pd_idx: usize) -> u64 {
    (pdpt_idx as u64 * 0x4000_0000) + (pd_idx as u64 * 0x200000)
}

/// Check if two ranges overlap
#[inline]
fn overlaps(start_a: u64, end_a: u64, start_b: u64, end_b: u64) -> bool {
    start_a < end_b && start_b < end_a
}

/// Check if a page address is within an MMIO region
#[inline]
fn is_mmio_page(vaddr: u64) -> bool {
    // Check VGA region
    if overlaps(
        vaddr,
        vaddr.saturating_add(0x1000),
        VGA_PHYS_ADDR,
        VGA_PHYS_ADDR + VGA_MMIO_SIZE as u64,
    ) {
        return true;
    }

    // Check APIC region
    if overlaps(
        vaddr,
        vaddr.saturating_add(0x1000),
        APIC_PHYS_ADDR,
        APIC_PHYS_ADDR + APIC_MMIO_SIZE as u64,
    ) {
        return true;
    }

    // Check GOP framebuffer region (dynamically determined)
    if let Some((fb_base, fb_size)) = drivers::framebuffer::get_framebuffer_region() {
        if overlaps(
            vaddr,
            vaddr.saturating_add(0x1000),
            fb_base,
            fb_base.saturating_add(fb_size as u64),
        ) {
            return true;
        }
    }

    false
}

/// Check if a 2MB region contains any MMIO address
#[inline]
fn is_mmio_2mb_region(pd_base: u64) -> bool {
    let pd_end = pd_base + 0x200000;

    // Check VGA region
    if overlaps(
        pd_base,
        pd_end,
        VGA_PHYS_ADDR,
        VGA_PHYS_ADDR + VGA_MMIO_SIZE as u64,
    ) {
        return true;
    }

    // Check APIC region
    if overlaps(
        pd_base,
        pd_end,
        APIC_PHYS_ADDR,
        APIC_PHYS_ADDR + APIC_MMIO_SIZE as u64,
    ) {
        return true;
    }

    // Check GOP framebuffer region (dynamically determined)
    if let Some((fb_base, fb_size)) = drivers::framebuffer::get_framebuffer_region() {
        if overlaps(
            pd_base,
            pd_end,
            fb_base,
            fb_base.saturating_add(fb_size as u64),
        ) {
            return true;
        }
    }

    false
}

/// Align address down to page boundary
#[inline]
fn align_down(addr: u64) -> u64 {
    addr & !0xfffu64
}

/// Align address up to page boundary
#[inline]
fn align_up(addr: u64) -> u64 {
    (addr + 0xfffu64) & !0xfffu64
}

/// Convert MapError to HardeningError
fn map_error_to_hardening(err: MapError) -> HardeningError {
    match err {
        MapError::FrameAllocationFailed => HardeningError::FrameAllocFailed,
        MapError::ParentEntryHugePage => {
            HardeningError::UnsafeOperation("Cannot demote huge page at requested granularity")
        }
        MapError::PageAlreadyMapped => HardeningError::InconsistentTopology,
        // Handle InvalidRange error from overflow-checked page table operations
        MapError::InvalidRange => HardeningError::InvalidAddress,
        // Hardening never maps into the lower half through `map_page`.
        MapError::KernelOwned => HardeningError::InconsistentTopology,
    }
}

#[cfg(all(test, not(target_os = "none")))]
mod tests {
    use super::*;

    fn apply_test_layout(
        pd: &mut PageTable,
        phys_offset: VirtAddr,
        relro: SectionRange,
    ) -> Result<NxEnforcementSummary, HardeningError> {
        let empty = SectionRange::new(0, 0);
        let data = SectionRange::new(relro.end, relro.end + 4096);
        let mut summary = NxEnforcementSummary {
            text_rx_pages: 0,
            ro_pages: 0,
            data_nx_pages: 0,
        };
        apply_wxorx_single_pass(
            pd,
            phys_offset,
            &empty,
            &empty,
            &empty,
            &relro,
            &empty,
            &data,
            &empty,
            &empty,
            &mut summary,
        )?;
        Ok(summary)
    }

    #[test]
    fn relro_seals_only_its_pages_and_preserves_other_flags() {
        let mut pd = PageTable::new();
        let mut pt = PageTable::new();
        let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::GLOBAL;
        // Model the direct map with the hosted PT at physical offset zero.
        let offset = VirtAddr::from_ptr(&mut pt);
        pd[7].set_addr(PhysAddr::new(0), PageTableFlags::PRESENT);
        for i in 0..4 {
            pt[i].set_addr(PhysAddr::new(i as u64 * 4096), flags);
        }
        let base = pd_base_vaddr(7);
        let relro = SectionRange::new(base + 4096, base + 3 * 4096);
        let summary = apply_test_layout(&mut pd, offset, relro).unwrap();
        let rw_nx = flags | PageTableFlags::NO_EXECUTE;
        assert_eq!(pt[0].flags(), rw_nx);
        assert_eq!(pt[1].flags(), rw_nx - PageTableFlags::WRITABLE);
        assert_eq!(pt[2].flags(), rw_nx - PageTableFlags::WRITABLE);
        assert_eq!(pt[3].flags(), rw_nx);
        assert_eq!(summary.ro_pages, 2);
        assert_eq!(summary.data_nx_pages, 1);
    }

    #[test]
    fn relro_rejects_an_unsplit_huge_page() {
        let mut pd = PageTable::new();
        let flags = PageTableFlags::PRESENT | PageTableFlags::HUGE_PAGE | PageTableFlags::WRITABLE;
        pd[7].set_addr(PhysAddr::new(0), flags);
        // Only RELRO overlaps this leaf. Mutable data starts in the next one.
        let end = pd_base_vaddr(8);
        let relro = SectionRange::new(end - 4096, end);
        assert!(matches!(
            apply_test_layout(&mut pd, VirtAddr::new(0), relro),
            Err(HardeningError::UnsafeOperation(_))
        ));
        assert_eq!(pd[7].flags(), flags);
    }

    #[test]
    fn relro_empty_section_leaves_neighbors_unchanged() {
        let mut pd = PageTable::new();
        let mut pt = PageTable::new();
        let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
        let offset = VirtAddr::from_ptr(&mut pt);
        pd[7].set_addr(PhysAddr::new(0), PageTableFlags::PRESENT);
        pt[0].set_addr(PhysAddr::new(0), flags);
        let base = pd_base_vaddr(7);
        let empty_relro = SectionRange::new(base, base);
        let summary = apply_test_layout(&mut pd, offset, empty_relro).unwrap();
        assert_eq!(pt[0].flags(), flags | PageTableFlags::NO_EXECUTE);
        assert_eq!(summary.ro_pages, 0);
        assert_eq!(summary.data_nx_pages, 1);
    }

    #[test]
    fn relro_phys_start_validates_alignment_and_kernel_window() {
        let valid = SectionRange::new(
            page_table::KERNEL_VIRT_BASE + 0x00d3_0000,
            page_table::KERNEL_VIRT_BASE + 0x00d8_e000,
        );
        assert!(matches!(relro_phys_start(&valid), Ok(0x00d3_0000)));

        let unaligned = SectionRange {
            start: page_table::KERNEL_VIRT_BASE + 0x00d3_0010,
            end: page_table::KERNEL_VIRT_BASE + 0x00d8_e000,
        };
        assert!(matches!(
            relro_phys_start(&unaligned),
            Err(HardeningError::InvalidAddress)
        ));

        let low = SectionRange::new(0x1000, 0x2000);
        assert!(matches!(
            relro_phys_start(&low),
            Err(HardeningError::InvalidAddress)
        ));

        let past_window = SectionRange::new(
            page_table::KERNEL_VIRT_BASE + (1u64 << 30) - 4096,
            page_table::KERNEL_VIRT_BASE + (1u64 << 30) + 4096,
        );
        assert!(matches!(
            relro_phys_start(&past_window),
            Err(HardeningError::InvalidAddress)
        ));
    }
}
