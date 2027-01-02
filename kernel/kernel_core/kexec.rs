//! Linux `kexec_load(246)` & `kexec_file_load(320)` Kernel Image Staging and
//! x86-64 `machine_kexec` Identity-Mapped Relocation Engine
//!
//! Implements validated kexec image staging, unloading, and real x86-64
//! `machine_kexec` execution for both the normal kexec slot
//! (`LINUX_REBOOT_CMD_KEXEC`) and the crashkernel kdump slot
//! (`KEXEC_ON_CRASH` / `KEXEC_FILE_ON_CRASH`):
//! - Full Linux x86-64 ABI validation (`KEXEC_SEGMENT_MAX = 16`, page-aligned
//!   physical destination `mem`/`memsz`, `bufsz <= memsz`, overlap & overflow
//!   rejection, `KEXEC_ARCH_DEFAULT` / `KEXEC_ARCH_X86_64`, bounded total size)
//! - ELF64 `PT_LOAD` segment extraction for `kexec_file_load(2)` with fallback
//!   for header-only test fixtures and full virtual-to-physical `e_entry`
//!   resolution across both lower-half and high-half segments
//! - Physical RAM map verification (`mm::is_usable_ram_range`) rejecting PCI
//!   MMIO holes, firmware tables, and addresses beyond installed RAM
//! - Overlap-safe physical page staging (`alloc_non_overlapping_frame`) ensuring
//!   control page, indirection pages, staged source pages, and identity page
//!   tables never collide with any destination `[seg.mem, seg.mem + seg.memsz)`
//! - Linux-compatible page-by-page indirection list (`IND_DESTINATION`,
//!   `IND_INDIRECTION`, `IND_DONE`, `IND_SOURCE`, plus `IND_ZERO` for BSS tail)
//! - Fresh 4-level x86-64 identity-mapped page table covering the control page,
//!   indirection list, source pages, destination pages, entry point, and the
//!   live kernel's `kexec_switch_and_jump` transition page(s)
//! - Pre-prepared crashkernel plans (`CRASH_PLAN`) so `crash_kexec()` from the
//!   panic handler executes with zero allocator calls
//! - Generation-guarded RAII rollback and strict prepare-before-VFS-shutdown
//!   ordering so any pre-point-of-no-return error leaves the live kernel intact

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

use crate::syscall::SyscallError;

/// Maximum segments permitted by Linux `kexec_load(2)`.
pub const KEXEC_SEGMENT_MAX: usize = 16;

/// `kexec_load` flag: load into the crashkernel (`kdump`) slot.
pub const KEXEC_ON_CRASH: usize = 0x0000_0001;
/// `kexec_load` flag: preserve execution context across kexec.
pub const KEXEC_PRESERVE_CONTEXT: usize = 0x0000_0002;
/// `kexec_load` architecture mask (upper 16 bits of low 32-bit flags).
pub const KEXEC_ARCH_MASK: usize = 0xffff_0000;
/// `kexec_load` default (native) architecture.
pub const KEXEC_ARCH_DEFAULT: usize = 0 << 16;
/// `kexec_load` x86-64 ELF machine (`EM_X86_64 = 62`).
pub const KEXEC_ARCH_X86_64: usize = 62 << 16;

/// `kexec_file_load` flags.
pub const KEXEC_FILE_UNLOAD: usize = 0x0000_0001;
pub const KEXEC_FILE_ON_CRASH: usize = 0x0000_0002;
pub const KEXEC_FILE_NO_INITRAMFS: usize = 0x0000_0004;
pub const KEXEC_FILE_VALID_FLAGS: usize =
    KEXEC_FILE_UNLOAD | KEXEC_FILE_ON_CRASH | KEXEC_FILE_NO_INITRAMFS;

/// Maximum total staged payload bytes per kexec image slot (16 MiB).
pub const KEXEC_MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total destination span across all staged segments (64 MiB).
pub const KEXEC_MAX_MEMSZ_BYTES: usize = 64 * 1024 * 1024;
/// Maximum kernel command line length accepted by `kexec_file_load(2)`.
pub const KEXEC_MAX_CMDLINE_LEN: usize = 4096;

/// Page size used by x86-64 kexec relocation (4 KiB).
pub const KEXEC_PAGE_SIZE: usize = 4096;
/// Number of 64-bit indirection entries per 4 KiB indirection page.
pub const IND_ENTRIES_PER_PAGE: usize = KEXEC_PAGE_SIZE / core::mem::size_of::<u64>();
/// The copied blob includes its RIP-relative boot GDT and null IDTR. Keep
/// the upper half separate for GDTR construction, far return and flags.
pub const KEXEC_CONTROL_CODE_MAX: usize = KEXEC_PAGE_SIZE / 2;
/// Upper bound of canonical lower-half 4-level identity-mapped physical RAM (128 TiB).
pub const KEXEC_MAX_IDENTITY_PHYS: u64 = 0x0000_8000_0000_0000;

/// Linux-compatible indirection entry flags (low 12 bits of each 64-bit entry).
///
/// Matches Linux `include/linux/kexec.h` (`IND_DESTINATION`, `IND_INDIRECTION`,
/// `IND_DONE`, `IND_SOURCE`) plus `IND_ZERO` for zero-filled BSS tail pages.
pub const IND_DESTINATION: u64 = 0x1;
pub const IND_INDIRECTION: u64 = 0x2;
pub const IND_DONE: u64 = 0x4;
pub const IND_SOURCE: u64 = 0x8;
pub const IND_ZERO: u64 = 0x10;
pub const IND_FLAGS_MASK: u64 = 0xfff;
pub const IND_ADDR_MASK: u64 = !IND_FLAGS_MASK;

/// Linux x86-64 `struct kexec_segment` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KexecSegment {
    pub buf: usize,
    pub bufsz: usize,
    pub mem: usize,
    pub memsz: usize,
}

const _: () = assert!(core::mem::size_of::<KexecSegment>() == 32);

/// Staged kexec segment retained in kernel memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedSegment {
    pub mem: usize,
    pub memsz: usize,
    pub data: Vec<u8>,
}

/// Complete validated kexec image staged in either the normal or crash slot.
#[derive(Debug, Clone)]
pub struct StagedKexecImage {
    pub entry: usize,
    /// Physical address of the 4 KiB Linux x86-64 `struct boot_params` zero page
    /// delivered in `rsi` at target entry (`0` for raw ELF64 / `kexec_load` images).
    pub boot_params_phys: u64,
    pub on_crash: bool,
    pub preserve_context: bool,
    pub segments: Vec<StagedSegment>,
    pub cmdline: String,
    pub initrd_bytes: usize,
}

/// Architecture-provided hooks that supply the position-independent x86-64
/// relocation trampoline and perform the final CPU quiesce + CR3 switch.
#[derive(Clone, Copy)]
pub struct MachineKexecHooks {
    /// Returns the position-independent `relocate_kernel` machine-code bytes
    /// copied into the allocated identity-mapped control page.
    pub relocate_code: fn() -> &'static [u8],
    /// Returns `[start_va, end_va)` of the short `kexec_switch_and_jump` stub
    /// in kernel `.text` that loads `CR3` and jumps to the identity control page.
    pub switch_stub_va_range: fn() -> (u64, u64),
    /// Quiesces peer CPUs with explicit halt acknowledgement, masks interrupts,
    /// flushes serial output, switches to `pml4_phys`, and jumps to
    /// `control_page_phys`. Crash handoff may return an error if peers, PCI
    /// bus masters or the IOMMU cannot be stopped. Success never returns.
    pub execute: unsafe fn(
        pml4_phys: u64,
        control_page_phys: u64,
        indirection_head_phys: u64,
        entry_phys: u64,
        boot_params_phys: u64,
        on_crash: bool,
    ) -> SyscallError,
}

static NORMAL_LOADED: AtomicBool = AtomicBool::new(false);
static CRASH_LOADED: AtomicBool = AtomicBool::new(false);
static NORMAL_EXEC_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static NORMAL_GENERATION: AtomicU64 = AtomicU64::new(0);
static CRASH_GENERATION: AtomicU64 = AtomicU64::new(0);
static NORMAL_IMAGE: Mutex<Option<StagedKexecImage>> = Mutex::new(None);
static CRASH_IMAGE: Mutex<Option<StagedKexecImage>> = Mutex::new(None);
static MACHINE_KEXEC_HOOKS: Mutex<Option<MachineKexecHooks>> = Mutex::new(None);

/// Single-coordinator RAII guard for normal `LINUX_REBOOT_CMD_KEXEC` execution.
/// Prevents two CPUs from simultaneously taking replaced `NORMAL_IMAGE` slots
/// and sending permanent stop IPIs to each other; releases automatically on any
/// recoverable preparation error.
struct NormalExecGuard;

impl NormalExecGuard {
    fn try_acquire() -> Result<Self, SyscallError> {
        NORMAL_EXEC_IN_PROGRESS
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| SyscallError::EBUSY)
    }
}

impl Drop for NormalExecGuard {
    fn drop(&mut self) {
        NORMAL_EXEC_IN_PROGRESS.store(false, Ordering::Release);
    }
}

/// Register architecture `machine_kexec` trampoline hooks during kernel init.
pub fn register_machine_kexec_hooks(hooks: MachineKexecHooks) {
    *MACHINE_KEXEC_HOOKS.lock() = Some(hooks);
}

/// Returns `true` if a kexec image is currently staged in the normal (`false`)
/// or crashkernel (`true`) slot.
#[inline]
pub fn has_loaded_image(on_crash: bool) -> bool {
    if on_crash {
        CRASH_LOADED.load(Ordering::Acquire)
    } else {
        NORMAL_LOADED.load(Ordering::Acquire)
    }
}

/// Validate `kexec_load` flags (low flags + upper 16-bit architecture selector).
pub fn validate_kexec_load_flags(flags: usize) -> Result<(bool, bool), SyscallError> {
    let low = flags & 0x0000_ffff;
    if (low & !(KEXEC_ON_CRASH | KEXEC_PRESERVE_CONTEXT)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let arch = flags & KEXEC_ARCH_MASK;
    if (flags & !0xffff_ffff) != 0 || (arch != KEXEC_ARCH_DEFAULT && arch != KEXEC_ARCH_X86_64) {
        return Err(SyscallError::EINVAL);
    }
    Ok((
        (low & KEXEC_ON_CRASH) != 0,
        (low & KEXEC_PRESERVE_CONTEXT) != 0,
    ))
}

/// Validate an array of `KexecSegment` descriptors per Linux `sanity_check_segment_list`.
pub fn validate_segments(segments: &[KexecSegment]) -> Result<usize, SyscallError> {
    if segments.len() > KEXEC_SEGMENT_MAX {
        return Err(SyscallError::EINVAL);
    }
    let mut total_bufsz: usize = 0;
    let mut total_memsz: usize = 0;
    for (i, seg) in segments.iter().enumerate() {
        // Destination physical address and memsz must be page-aligned (4 KiB),
        // memsz must be non-zero, and bufsz must not exceed memsz.
        if (seg.mem & 0xfff) != 0 || (seg.memsz & 0xfff) != 0 || seg.memsz == 0 {
            return Err(SyscallError::EINVAL);
        }
        if seg.bufsz > seg.memsz {
            return Err(SyscallError::EINVAL);
        }
        if seg.bufsz > 0 && seg.buf == 0 {
            return Err(SyscallError::EFAULT);
        }
        let end = seg.mem.checked_add(seg.memsz).ok_or(SyscallError::EINVAL)?;
        if (end as u64) > KEXEC_MAX_IDENTITY_PHYS {
            return Err(SyscallError::EINVAL);
        }
        // Reject overlapping destination ranges.
        for prev in &segments[..i] {
            let prev_end = prev.mem.saturating_add(prev.memsz);
            if seg.mem < prev_end && prev.mem < end {
                return Err(SyscallError::EINVAL);
            }
        }
        total_bufsz = total_bufsz
            .checked_add(seg.bufsz)
            .ok_or(SyscallError::ENOMEM)?;
        if total_bufsz > KEXEC_MAX_IMAGE_BYTES {
            return Err(SyscallError::ENOMEM);
        }
        total_memsz = total_memsz
            .checked_add(seg.memsz)
            .ok_or(SyscallError::ENOMEM)?;
        if total_memsz > KEXEC_MAX_MEMSZ_BYTES {
            return Err(SyscallError::ENOMEM);
        }
    }
    Ok(total_bufsz)
}

/// Generation-guarded rollback helper: restores `image` into `slot` only when
/// no concurrent `install_image` or `unload_image` mutated the slot since
/// `expected_gen` was captured. Returns `true` if the image was restored.
pub fn try_restore_slot_if_unchanged(
    slot: &Mutex<Option<StagedKexecImage>>,
    loaded_flag: &AtomicBool,
    gen_counter: &AtomicU64,
    expected_gen: u64,
    image: StagedKexecImage,
) -> bool {
    let mut guard = slot.lock();
    if gen_counter.load(Ordering::Acquire) == expected_gen && guard.is_none() {
        *guard = Some(image);
        loaded_flag.store(true, Ordering::Release);
        true
    } else {
        false
    }
}

#[inline]
fn bump_slot_generation(counter: &AtomicU64) {
    let next = counter.load(Ordering::Relaxed).wrapping_add(1);
    counter.store(next, Ordering::Release);
}

/// Unload the normal (`on_crash == false`) or crashkernel (`on_crash == true`) image slot.
pub fn unload_image(on_crash: bool) {
    if on_crash {
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        {
            machine::unload_crash_image_and_plan();
            return;
        }
        #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
        {
            let old = {
                let mut slot = CRASH_IMAGE.lock();
                bump_slot_generation(&CRASH_GENERATION);
                CRASH_LOADED.store(false, Ordering::Release);
                slot.take()
            };
            drop(old);
        }
    } else {
        let old = {
            let mut slot = NORMAL_IMAGE.lock();
            bump_slot_generation(&NORMAL_GENERATION);
            NORMAL_LOADED.store(false, Ordering::Release);
            slot.take()
        };
        drop(old);
    }
}

/// Install a validated staged kexec image atomically into its target slot.
pub fn install_image(image: StagedKexecImage) {
    let on_crash = image.on_crash;
    let old = if on_crash {
        let mut slot = CRASH_IMAGE.lock();
        bump_slot_generation(&CRASH_GENERATION);
        let prev = slot.replace(image);
        CRASH_LOADED.store(true, Ordering::Release);
        prev
    } else {
        let mut slot = NORMAL_IMAGE.lock();
        bump_slot_generation(&NORMAL_GENERATION);
        let prev = slot.replace(image);
        NORMAL_LOADED.store(true, Ordering::Release);
        prev
    };
    drop(old);
}

/// Validate and install a kexec image for syscall paths (`kexec_load` /
/// `kexec_file_load`).
///
/// Rejects unsupported `KEXEC_PRESERVE_CONTEXT` loads explicitly with
/// `EOPNOTSUPP` (since `machine_kexec` performs a one-way handoff). For
/// crashkernel images (`image.on_crash == true`), eagerly prepares the physical
/// relocation plan at load time on bare-metal x86-64 so `crash_kexec()` in the
/// panic path executes with zero allocator calls.
pub fn install_image_checked(image: StagedKexecImage) -> Result<(), SyscallError> {
    if image.preserve_context {
        return Err(SyscallError::EOPNOTSUPP);
    }
    validate_image_for_execution(&image)?;
    if image.on_crash {
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        {
            machine::install_crash_image_with_plan(image)?;
            return Ok(());
        }
    }
    install_image(image);
    Ok(())
}

/// Minimal ELF64 x86-64 kernel image header validation for `kexec_file_load(2)`.
/// Returns the ELF64 entry point address (`e_entry`).
pub fn validate_elf64_kernel_header(bytes: &[u8]) -> Result<usize, SyscallError> {
    if bytes.len() < 64 {
        return Err(SyscallError::ENOEXEC);
    }
    // ELF magic + 64-bit little-endian + version 1
    if &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 || bytes[6] != 1 {
        return Err(SyscallError::ENOEXEC);
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    // Accept ET_EXEC (2) or ET_DYN (3) for EM_X86_64 (62).
    if (e_type != 2 && e_type != 3) || e_machine != 62 {
        return Err(SyscallError::ENOEXEC);
    }
    let e_entry = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    Ok(e_entry)
}

#[inline]
fn align_up_4k(val: usize) -> Result<usize, SyscallError> {
    val.checked_add(KEXEC_PAGE_SIZE - 1)
        .map(|v| v & !(KEXEC_PAGE_SIZE - 1))
        .ok_or(SyscallError::EINVAL)
}

/// Parse an ELF64 x86-64 kernel image into page-aligned physical `StagedSegment`s
/// for `kexec_file_load(2)`.
///
/// Direct 64-bit `machine_kexec` enters the image under an identity-mapped
/// PML4 (`va == pa`), so `kexec_file_load` requires:
/// - At least one loadable `PT_LOAD` (`p_type == 1`, `p_memsz > 0`) segment
///   (header-only ELFs with `e_phnum == 0` are rejected with `ENOEXEC`).
/// - Identity-mapped physical addressing for every `PT_LOAD` segment
///   (`p_vaddr < KEXEC_MAX_IDENTITY_PHYS`, and `p_paddr == 0 || p_paddr == p_vaddr`)
///   so linked symbol references match the identity PML4 1:1.
/// - `e_entry` pointing into executable (`PF_X`), file-backed bytes
///   (`p_vaddr <= e_entry < p_vaddr + p_filesz`) of a loaded `PT_LOAD` segment.
pub fn parse_elf64_load_segments(
    bytes: &[u8],
) -> Result<(usize, Vec<StagedSegment>), SyscallError> {
    let raw_entry = validate_elf64_kernel_header(bytes)?;
    let e_phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
    let e_phentsize = u16::from_le_bytes([bytes[54], bytes[55]]) as usize;
    let e_phnum = u16::from_le_bytes([bytes[56], bytes[57]]) as usize;

    // Reject header-only ELF images (no program headers) so kexec_file_load
    // can never stage and jump into raw ELF header bytes.
    if e_phnum == 0 || e_phentsize < 56 {
        return Err(SyscallError::ENOEXEC);
    }
    let ph_table_bytes = e_phnum
        .checked_mul(e_phentsize)
        .ok_or(SyscallError::ENOEXEC)?;
    let ph_table_end = e_phoff
        .checked_add(ph_table_bytes)
        .ok_or(SyscallError::ENOEXEC)?;
    if ph_table_end > bytes.len() {
        return Err(SyscallError::ENOEXEC);
    }

    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const PT_INTERP: u32 = 3;
    const PF_X: u32 = 1;
    let mut staged: Vec<StagedSegment> = Vec::new();
    let mut total_bufsz: usize = 0;
    let mut total_memsz: usize = 0;
    let mut resolved_entry: Option<usize> = None;

    for idx in 0..e_phnum {
        let off = e_phoff + idx * e_phentsize;
        let ph = &bytes[off..off + 56];
        let p_type = u32::from_le_bytes(ph[0..4].try_into().unwrap());
        if p_type == PT_INTERP || p_type == PT_DYNAMIC {
            return Err(SyscallError::ENOEXEC);
        }
        if p_type != PT_LOAD {
            continue;
        }
        let p_flags = u32::from_le_bytes(ph[4..8].try_into().unwrap());
        let p_offset = u64::from_le_bytes(ph[8..16].try_into().unwrap()) as usize;
        let p_vaddr = u64::from_le_bytes(ph[16..24].try_into().unwrap()) as usize;
        let p_paddr = u64::from_le_bytes(ph[24..32].try_into().unwrap()) as usize;
        let p_filesz = u64::from_le_bytes(ph[32..40].try_into().unwrap()) as usize;
        let p_memsz = u64::from_le_bytes(ph[40..48].try_into().unwrap()) as usize;

        if p_memsz == 0 {
            continue;
        }
        if staged.len() >= KEXEC_SEGMENT_MAX {
            return Err(SyscallError::ENOEXEC);
        }
        if p_filesz > p_memsz {
            return Err(SyscallError::ENOEXEC);
        }
        let file_end = p_offset
            .checked_add(p_filesz)
            .ok_or(SyscallError::ENOEXEC)?;
        if file_end > bytes.len() {
            return Err(SyscallError::ENOEXEC);
        }

        // Enforce identity-mapped physical-entry ELF64 contract: the kexec
        // trampoline installs an identity PML4 (`va == pa`), so reject images
        // whose linked `p_vaddr` differs from `p_paddr` or lies in high-half VA.
        if (p_vaddr as u64) >= KEXEC_MAX_IDENTITY_PHYS || (p_paddr != 0 && p_paddr != p_vaddr) {
            return Err(SyscallError::ENOEXEC);
        }
        let raw_phys = p_vaddr;

        // Require `e_entry` to point into executable (`PF_X`), file-backed
        // (`< p_filesz`) bytes rather than non-executable or BSS-only tails.
        if resolved_entry.is_none() && (p_flags & PF_X) != 0 && p_filesz > 0 {
            if let Some(filesz_end) = p_vaddr.checked_add(p_filesz) {
                if raw_entry >= p_vaddr && raw_entry < filesz_end {
                    if raw_entry == 0 || (raw_entry as u64) >= KEXEC_MAX_IDENTITY_PHYS {
                        return Err(SyscallError::ENOEXEC);
                    }
                    resolved_entry = Some(raw_entry);
                }
            }
        }

        let seg_mem = raw_phys & !(KEXEC_PAGE_SIZE - 1);
        let leading_pad = raw_phys - seg_mem;
        let padded_filesz = leading_pad
            .checked_add(p_filesz)
            .ok_or(SyscallError::ENOEXEC)?;
        let padded_memsz = leading_pad
            .checked_add(p_memsz)
            .ok_or(SyscallError::ENOEXEC)?;
        let seg_memsz = align_up_4k(padded_memsz)?;
        let seg_end = seg_mem
            .checked_add(seg_memsz)
            .ok_or(SyscallError::ENOEXEC)?;
        if (seg_end as u64) > KEXEC_MAX_IDENTITY_PHYS {
            return Err(SyscallError::ENOEXEC);
        }

        // Reject overlapping physical destination ranges across PT_LOAD segments.
        for prev in &staged {
            let prev_end = prev.mem.saturating_add(prev.memsz);
            if seg_mem < prev_end && prev.mem < seg_end {
                return Err(SyscallError::ENOEXEC);
            }
        }

        total_bufsz = total_bufsz
            .checked_add(padded_filesz)
            .ok_or(SyscallError::ENOMEM)?;
        if total_bufsz > KEXEC_MAX_IMAGE_BYTES {
            return Err(SyscallError::ENOMEM);
        }
        total_memsz = total_memsz
            .checked_add(seg_memsz)
            .ok_or(SyscallError::ENOMEM)?;
        if total_memsz > KEXEC_MAX_MEMSZ_BYTES {
            return Err(SyscallError::ENOMEM);
        }

        let mut data = Vec::new();
        if padded_filesz > 0 {
            data.try_reserve_exact(padded_filesz)
                .map_err(|_| SyscallError::ENOMEM)?;
            data.resize(leading_pad, 0);
            data.extend_from_slice(&bytes[p_offset..file_end]);
        }

        staged.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        staged.push(StagedSegment {
            mem: seg_mem,
            memsz: seg_memsz,
            data,
        });
    }

    if staged.is_empty() {
        return Err(SyscallError::ENOEXEC);
    }

    // Reject ELF images whose entry point does not map to any loaded PT_LOAD.
    let entry = resolved_entry.ok_or(SyscallError::ENOEXEC)?;
    Ok((entry, staged))
}

// ============================================================================
// Linux x86-64 bzImage parser & `struct boot_params` (zero page) builder
// ============================================================================

/// Size of Linux x86-64 `struct boot_params` (zero page).
pub const BOOT_PARAMS_SIZE: usize = KEXEC_PAGE_SIZE;
/// Maximum number of E820 entries stored inline in `struct boot_params::e820_table`.
pub const E820_MAX_ENTRIES_ZEROPAGE: usize = 128;
/// Linux E820 memory type for usable RAM (`E820_RAM`).
pub const E820_TYPE_RAM: u32 = 1;
/// Linux E820 memory type for reserved regions (`E820_RESERVED`).
pub const E820_TYPE_RESERVED: u32 = 2;
/// Linux E820 memory type for ACPI reclaimable tables (`E820_ACPI`).
pub const E820_TYPE_ACPI: u32 = 3;
/// Linux E820 memory type for ACPI non-volatile storage (`E820_NVS`).
pub const E820_TYPE_NVS: u32 = 4;
/// Linux E820 memory type for unusable memory (`E820_UNUSABLE`).
pub const E820_TYPE_UNUSABLE: u32 = 5;
/// Linux x86-64 64-bit boot protocol entry offset (`startup_64 = load_addr + 0x200`).
pub const BZIMAGE_ENTRY_64_OFFSET: u64 = 0x200;
/// Minimum physical load address for bzImage payloads and boot structures (1 MiB,
/// staying strictly above legacy BIOS/IVT/EBDA low memory).
pub const BZIMAGE_MIN_LOAD_ADDR: u64 = 0x0010_0000;
/// Minimum Linux x86-64 boot protocol version supported (`2.12`, which defines
/// `xloadflags` / `XLF_KERNEL_64` to prove a 64-bit `startup_64` entry exists).
pub const BZIMAGE_MIN_PROTOCOL_VERSION: u16 = 0x020c;

// Linux `arch/x86/include/uapi/asm/bootparam.h` byte offsets.
const BP_OFF_ACPI_RSDP_ADDR: usize = 0x070;
const BP_OFF_EXT_RAMDISK_IMAGE: usize = 0x0c0;
const BP_OFF_EXT_RAMDISK_SIZE: usize = 0x0c4;
const BP_OFF_EXT_CMDLINE_PTR: usize = 0x0c8;
const BP_OFF_E820_ENTRIES: usize = 0x1e8;
const BP_OFF_SETUP_SECTS: usize = 0x1f1;
const BP_OFF_SYSSIZE: usize = 0x1f4;
const BP_OFF_BOOT_FLAG: usize = 0x1fe;
const BP_OFF_JUMP: usize = 0x200;
const BP_OFF_HDR_MAGIC: usize = 0x202;
const BP_OFF_VERSION: usize = 0x206;
const BP_OFF_TYPE_OF_LOADER: usize = 0x210;
const BP_OFF_LOADFLAGS: usize = 0x211;
const BP_OFF_CODE32_START: usize = 0x214;
const BP_OFF_RAMDISK_IMAGE: usize = 0x218;
const BP_OFF_RAMDISK_SIZE: usize = 0x21c;
const BP_OFF_CMDLINE_PTR: usize = 0x228;
const BP_OFF_INITRD_ADDR_MAX: usize = 0x22c;
const BP_OFF_KERNEL_ALIGNMENT: usize = 0x230;
const BP_OFF_RELOCATABLE: usize = 0x234;
const BP_OFF_XLOADFLAGS: usize = 0x236;
const BP_OFF_CMDLINE_SIZE: usize = 0x238;
const BP_OFF_PREF_ADDRESS: usize = 0x258;
const BP_OFF_INIT_SIZE: usize = 0x260;
const BP_SETUP_HEADER_MAX_END: usize = 0x290;
const BP_OFF_E820_TABLE: usize = 0x2d0;

const BZIMAGE_BOOT_FLAG_MAGIC: u16 = 0xAA55;
const BZIMAGE_LOADFLAG_LOADED_HIGH: u8 = 1 << 0;
const BZIMAGE_LOADFLAG_CAN_USE_HEAP: u8 = 1 << 7;
const BZIMAGE_XLF_KERNEL_64: u16 = 1 << 0;
const BZIMAGE_XLF_CAN_BE_LOADED_ABOVE_4G: u16 = 1 << 1;
const BZIMAGE_DEFAULT_INITRD_ADDR_MAX: u32 = 0x37ff_ffff;
const BZIMAGE_DEFAULT_ALIGNMENT: u64 = 0x0020_0000; // 2 MiB
const BZIMAGE_TYPE_OF_LOADER_KEXEC: u8 = 0xff;
const FOUR_GIB: u64 = 0x1_0000_0000;
/// Linux `arch/x86/boot/compressed/pgtable_64.c` low-memory trampoline bounds.
const BZIMAGE_BIOS_START_MIN: u64 = 0x0005_0000;
const BZIMAGE_BIOS_START_MAX: u64 = 0x0009_f000;
/// Exclusive upper bound of legacy conventional low RAM (640 KiB, below VGA/BIOS hole).
const BZIMAGE_LOW_MEM_LIMIT: u64 = 0x000a_0000;
/// Minimum contiguous page-aligned low RAM required for Linux's 32-bit paging
/// trampoline (`0x5000` on Linux 5.15, `0x6000` on Linux 6.x; require `0x8000`
/// for version margin).
const BZIMAGE_TRAMPOLINE_MIN_BYTES: u64 = 0x8000;
/// BIOS Data Area offsets read by Linux `find_trampoline_placement()` when
/// `efi_info.efi_loader_signature` is zero.
const BDA_OFF_EBDA_SEG: u64 = 0x040e;
const BDA_OFF_BASE_MEM_KIB: u64 = 0x0413;

/// Linux x86-64 `struct boot_e820_entry` (20 bytes packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootE820Entry {
    pub addr: u64,
    pub size: u64,
    pub entry_type: u32,
}

const _: () = assert!(core::mem::size_of::<BootE820Entry>() == 20);
const _: () = assert!(
    BP_OFF_E820_TABLE + E820_MAX_ENTRIES_ZEROPAGE * core::mem::size_of::<BootE820Entry>()
        <= BOOT_PARAMS_SIZE
);

/// Result of parsing a Linux x86-64 `bzImage` with optional initrd and command line.
#[derive(Debug, Clone)]
pub struct ParsedBzImage {
    /// Physical 64-bit entry point (`kernel_phys + 0x200`).
    pub entry: usize,
    /// Physical address of the 4 KiB `struct boot_params` zero page (delivered in `rsi`).
    pub boot_params_phys: u64,
    /// Physical load address of the extracted 64-bit kernel payload.
    pub kernel_phys: u64,
    /// Physical load address of the staged initrd (`0` if absent).
    pub initrd_phys: u64,
    /// Physical load address of the NUL-terminated command line (`0` if empty).
    pub cmdline_phys: u64,
    /// Non-overlapping, page-aligned segments ready for `machine_kexec` relocation.
    pub segments: Vec<StagedSegment>,
}

/// Return `true` if `bytes` begins with a Linux x86-64 `bzImage` boot header
/// (`0xAA55` boot flag at `0x1fe` and `"HdrS"` signature at `0x202`).
#[inline]
pub fn is_bzimage_header(bytes: &[u8]) -> bool {
    bytes.len() >= BP_OFF_VERSION + 2
        && u16::from_le_bytes([bytes[BP_OFF_BOOT_FLAG], bytes[BP_OFF_BOOT_FLAG + 1]])
            == BZIMAGE_BOOT_FLAG_MAGIC
        && &bytes[BP_OFF_HDR_MAGIC..BP_OFF_HDR_MAGIC + 4] == b"HdrS"
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

/// Compute the upper physical boundary `bios_start` that Linux's
/// `find_trampoline_placement()` derives from the legacy BDA words at `0x40e`
/// (EBDA segment) and `0x413` (conventional memory size in KiB).
#[inline]
fn bzimage_bios_start_from_bda(ebda_seg: u16, base_mem_kib: u16) -> u64 {
    let ebda_start = (ebda_seg as u64) << 4;
    let mut bios_start = (base_mem_kib as u64) << 10;
    if !(BZIMAGE_BIOS_START_MIN..=BZIMAGE_BIOS_START_MAX).contains(&bios_start) {
        bios_start = BZIMAGE_BIOS_START_MAX;
    }
    if ebda_start > BZIMAGE_BIOS_START_MIN && ebda_start < bios_start {
        bios_start = ebda_start;
    }
    bios_start & !0xfff
}

/// Verify that the E820-visible usable RAM spans contain at least one
/// page-aligned low-memory window of `BZIMAGE_TRAMPOLINE_MIN_BYTES` within
/// `[KEXEC_PAGE_SIZE, bios_start]` for Linux's `paging_prepare()` trampoline.
fn has_bzimage_low_trampoline_ram(ram_spans: &[(u64, u64)], bios_start: u64) -> bool {
    let limit = bios_start.min(BZIMAGE_BIOS_START_MAX) & !0xfff;
    if limit <= KEXEC_PAGE_SIZE as u64 {
        return false;
    }
    for &(span_start, span_end) in ram_spans.iter().take(E820_MAX_ENTRIES_ZEROPAGE) {
        if span_end <= span_start {
            continue;
        }
        let Some(lo) = align_up_u64(
            span_start.max(KEXEC_PAGE_SIZE as u64),
            KEXEC_PAGE_SIZE as u64,
        ) else {
            continue;
        };
        let hi = span_end.min(limit) & !0xfff;
        if hi > lo && (hi - lo) >= BZIMAGE_TRAMPOLINE_MIN_BYTES {
            return true;
        }
    }
    false
}

/// Find the lowest `[cand, cand + size)` window inside `ram_spans` that lies
/// within `[min_addr, max_addr)`, is aligned to `align` (power of two), and
/// does not overlap any range in `occupied`.
pub fn find_free_ram_window(
    ram_spans: &[(u64, u64)],
    min_addr: u64,
    max_addr: u64,
    align: u64,
    size: u64,
    occupied: &[(u64, u64)],
) -> Option<u64> {
    if size == 0 || !align.is_power_of_two() || min_addr >= max_addr {
        return None;
    }
    for &(span_start, span_end) in ram_spans {
        let lo = span_start.max(min_addr);
        let hi = span_end.min(max_addr);
        if lo >= hi {
            continue;
        }
        let Some(mut cand) = align_up_u64(lo, align) else {
            continue;
        };
        loop {
            let Some(cand_end) = cand.checked_add(size) else {
                break;
            };
            if cand_end > hi {
                break;
            }
            let mut bumped = None;
            for &(occ_start, occ_end) in occupied {
                if cand < occ_end && occ_start < cand_end {
                    let next = align_up_u64(occ_end, align)?;
                    bumped = Some(bumped.map_or(next, |cur: u64| cur.max(next)));
                }
            }
            match bumped {
                Some(next) => cand = next,
                None => return Some(cand),
            }
        }
    }
    None
}

/// Parse a Linux x86-64 `bzImage` image, extract its 64-bit protected/long-mode
/// payload, place kernel, 4 KiB `struct boot_params`, optional command line,
/// and optional initrd into non-overlapping usable RAM windows from `ram_spans`,
/// and populate `boot_params` (`acpi_rsdp_addr`, `setup_header`, `e820_table`,
/// initrd, cmdline).
pub fn parse_bzimage_load_segments_with_ram(
    kernel_bytes: &[u8],
    initrd_bytes: &[u8],
    cmdline: &str,
    ram_spans: &[(u64, u64)],
) -> Result<ParsedBzImage, SyscallError> {
    parse_bzimage_load_segments_with_ram_and_rsdp(kernel_bytes, initrd_bytes, cmdline, ram_spans, 0)
}

/// Parse a Linux x86-64 `bzImage` image with explicit usable RAM spans and
/// firmware ACPI RSDP physical address (`0` if absent).
pub fn parse_bzimage_load_segments_with_ram_and_rsdp(
    kernel_bytes: &[u8],
    initrd_bytes: &[u8],
    cmdline: &str,
    ram_spans: &[(u64, u64)],
    acpi_rsdp_addr: u64,
) -> Result<ParsedBzImage, SyscallError> {
    parse_bzimage_load_segments_with_platform(
        kernel_bytes,
        initrd_bytes,
        cmdline,
        ram_spans,
        &[],
        acpi_rsdp_addr,
    )
}

/// Parse a Linux x86-64 `bzImage` image with explicit writable RAM spans (for
/// segment placement), optional typed E820 memory map entries `(start, end, type)`
/// (preserving firmware ACPI/NVS/Reserved ranges in `boot_params.e820_table`),
/// and firmware ACPI RSDP physical address (`0` if absent).
pub fn parse_bzimage_load_segments_with_platform(
    kernel_bytes: &[u8],
    initrd_bytes: &[u8],
    cmdline: &str,
    ram_spans: &[(u64, u64)],
    e820_map: &[(u64, u64, u32)],
    acpi_rsdp_addr: u64,
) -> Result<ParsedBzImage, SyscallError> {
    if !is_bzimage_header(kernel_bytes) {
        return Err(SyscallError::ENOEXEC);
    }
    if cmdline.as_bytes().contains(&0) {
        return Err(SyscallError::EINVAL);
    }

    let raw_setup_sects = kernel_bytes[BP_OFF_SETUP_SECTS];
    let setup_sects = if raw_setup_sects == 0 {
        4usize
    } else {
        raw_setup_sects as usize
    };
    let payload_offset = setup_sects
        .checked_add(1)
        .and_then(|s| s.checked_mul(512))
        .ok_or(SyscallError::ENOEXEC)?;
    if payload_offset < 0x400 || payload_offset >= kernel_bytes.len() {
        return Err(SyscallError::ENOEXEC);
    }

    // Linux boot protocol requires `0xeb <rel8>` at 0x200 bounding `setup_header`.
    // Protocol >= 2.12 mandates `xloadflags`, `pref_address`, and `init_size`
    // inside `setup_header`, so reject truncated headers that omit `init_size`.
    if kernel_bytes[BP_OFF_JUMP] != 0xeb {
        return Err(SyscallError::ENOEXEC);
    }
    let hdr_end = 0x202usize + (kernel_bytes[BP_OFF_JUMP + 1] as usize);
    if hdr_end < BP_OFF_INIT_SIZE + 4 || hdr_end > payload_offset {
        return Err(SyscallError::ENOEXEC);
    }
    let setup_hdr_copy_end = hdr_end.min(BP_SETUP_HEADER_MAX_END);

    let version = u16::from_le_bytes([
        kernel_bytes[BP_OFF_VERSION],
        kernel_bytes[BP_OFF_VERSION + 1],
    ]);
    if version < BZIMAGE_MIN_PROTOCOL_VERSION {
        return Err(SyscallError::ENOEXEC);
    }

    let loadflags = kernel_bytes[BP_OFF_LOADFLAGS];
    if (loadflags & BZIMAGE_LOADFLAG_LOADED_HIGH) == 0 {
        // Legacy low-loaded zImage (0x10000) is not supported in 64-bit kexec.
        return Err(SyscallError::ENOEXEC);
    }

    let xloadflags = u16::from_le_bytes([
        kernel_bytes[BP_OFF_XLOADFLAGS],
        kernel_bytes[BP_OFF_XLOADFLAGS + 1],
    ]);
    if (xloadflags & BZIMAGE_XLF_KERNEL_64) == 0 {
        return Err(SyscallError::ENOEXEC);
    }
    let can_load_above_4g = (xloadflags & BZIMAGE_XLF_CAN_BE_LOADED_ABOVE_4G) != 0;

    let raw_cmdline_size = u32::from_le_bytes(
        kernel_bytes[BP_OFF_CMDLINE_SIZE..BP_OFF_CMDLINE_SIZE + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let max_cmdline_size = if raw_cmdline_size == 0 {
        255usize
    } else {
        raw_cmdline_size
    };
    if !cmdline.is_empty() {
        let with_nul = cmdline.len().checked_add(1).ok_or(SyscallError::EINVAL)?;
        // Per Linux Documentation/arch/x86/boot.rst, `cmdline_size` is the max
        // byte length EXCLUDING the terminating NUL, while `KEXEC_MAX_CMDLINE_LEN`
        // bounds the syscall buffer INCLUDING the terminating NUL.
        if cmdline.len() > max_cmdline_size || with_nul > KEXEC_MAX_CMDLINE_LEN {
            return Err(SyscallError::EINVAL);
        }
    }

    let code32_start = u32::from_le_bytes(
        kernel_bytes[BP_OFF_CODE32_START..BP_OFF_CODE32_START + 4]
            .try_into()
            .unwrap(),
    ) as u64;
    let pref_address = u64::from_le_bytes(
        kernel_bytes[BP_OFF_PREF_ADDRESS..BP_OFF_PREF_ADDRESS + 8]
            .try_into()
            .unwrap(),
    );
    let raw_init_size = u32::from_le_bytes(
        kernel_bytes[BP_OFF_INIT_SIZE..BP_OFF_INIT_SIZE + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let raw_align = u32::from_le_bytes(
        kernel_bytes[BP_OFF_KERNEL_ALIGNMENT..BP_OFF_KERNEL_ALIGNMENT + 4]
            .try_into()
            .unwrap(),
    ) as u64;
    let relocatable = kernel_bytes[BP_OFF_RELOCATABLE] != 0;
    // Linux `startup_64` decrements `boot_params.hdr.kernel_alignment` in EAX
    // when relocating (`decl %eax`), which turns `0` into `0xffffffff` and
    // rounds the base up to a 4 GiB boundary outside the staged segment.
    let kernel_align = if raw_align == 0 {
        if relocatable {
            return Err(SyscallError::ENOEXEC);
        }
        BZIMAGE_DEFAULT_ALIGNMENT
    } else {
        if raw_align < KEXEC_PAGE_SIZE as u64 || !raw_align.is_power_of_two() {
            return Err(SyscallError::ENOEXEC);
        }
        raw_align
    };
    let raw_initrd_max = u32::from_le_bytes(
        kernel_bytes[BP_OFF_INITRD_ADDR_MAX..BP_OFF_INITRD_ADDR_MAX + 4]
            .try_into()
            .unwrap(),
    );
    let initrd_max_excl = if can_load_above_4g {
        KEXEC_MAX_IDENTITY_PHYS
    } else {
        let incl = if raw_initrd_max == 0 {
            BZIMAGE_DEFAULT_INITRD_ADDR_MAX
        } else {
            raw_initrd_max
        };
        (incl as u64).saturating_add(1).min(FOUR_GIB)
    };

    let payload = &kernel_bytes[payload_offset..];
    let syssize_paras = u32::from_le_bytes(
        kernel_bytes[BP_OFF_SYSSIZE..BP_OFF_SYSSIZE + 4]
            .try_into()
            .unwrap(),
    ) as u64;
    let declared_payload_bytes = syssize_paras.checked_mul(16).ok_or(SyscallError::ENOEXEC)?;
    if declared_payload_bytes <= BZIMAGE_ENTRY_64_OFFSET
        || (payload.len() as u64) < declared_payload_bytes
    {
        return Err(SyscallError::ENOEXEC);
    }
    // Linux `startup_64` places its decompression scratch area and early stack
    // relative to `boot_params.hdr.init_size`; require a non-zero `init_size`
    // that covers at least the staged protected-mode payload.
    if raw_init_size == 0 || raw_init_size < payload.len() {
        return Err(SyscallError::ENOEXEC);
    }

    let kernel_memsz = align_up_4k(raw_init_size)?;
    let cmdline_data_len = if cmdline.is_empty() {
        0
    } else {
        cmdline.len() + 1
    };
    let cmdline_memsz = if cmdline_data_len == 0 {
        0
    } else {
        align_up_4k(cmdline_data_len)?
    };
    let initrd_memsz = if initrd_bytes.is_empty() {
        0
    } else {
        align_up_4k(initrd_bytes.len())?
    };

    let total_bufsz = payload
        .len()
        .checked_add(BOOT_PARAMS_SIZE)
        .and_then(|v| v.checked_add(cmdline_data_len))
        .and_then(|v| v.checked_add(initrd_bytes.len()))
        .ok_or(SyscallError::ENOMEM)?;
    if total_bufsz > KEXEC_MAX_IMAGE_BYTES {
        return Err(SyscallError::ENOMEM);
    }
    let total_memsz = kernel_memsz
        .checked_add(BOOT_PARAMS_SIZE)
        .and_then(|v| v.checked_add(cmdline_memsz))
        .and_then(|v| v.checked_add(initrd_memsz))
        .ok_or(SyscallError::ENOMEM)?;
    if total_memsz > KEXEC_MAX_MEMSZ_BYTES {
        return Err(SyscallError::ENOMEM);
    }

    if ram_spans.is_empty() {
        return Err(SyscallError::ENOMEM);
    }
    let max_addr = if can_load_above_4g {
        KEXEC_MAX_IDENTITY_PHYS
    } else {
        FOUR_GIB
    };

    // 1. Place the 64-bit kernel payload: prefer `pref_address` when it lies in
    //    usable RAM (and is aligned); otherwise relocate if `relocatable_kernel != 0`.
    let preferred = if pref_address != 0 {
        pref_address
    } else {
        code32_start
    };
    let preferred_valid = preferred >= BZIMAGE_MIN_LOAD_ADDR
        && (preferred & 0xfff) == 0
        && (!relocatable || (preferred & (kernel_align - 1)) == 0)
        && preferred
            .checked_add(kernel_memsz as u64)
            .is_some_and(|end| {
                end <= max_addr && mm::is_range_covered_by_spans(preferred, end, ram_spans)
            });

    let kernel_phys = if preferred_valid {
        preferred
    } else if relocatable {
        // Linux `startup_64` clamps its decompression base upward to
        // `LOAD_PHYSICAL_ADDR` (`pref_address`) and places its early stack at
        // `base + init_size`; never place a relocatable payload below `preferred`.
        let fallback_min = BZIMAGE_MIN_LOAD_ADDR.max(preferred);
        find_free_ram_window(
            ram_spans,
            fallback_min,
            max_addr,
            kernel_align,
            kernel_memsz as u64,
            &[],
        )
        .ok_or(SyscallError::ENOMEM)?
    } else {
        return Err(SyscallError::ENOMEM);
    };
    let mut occupied = [(0u64, 0u64); 4];
    let mut occ_len = 0usize;
    occupied[occ_len] = (kernel_phys, kernel_phys + kernel_memsz as u64);
    occ_len += 1;

    // 2. Place the 4 KiB `struct boot_params` zero page.
    let boot_params_phys = find_free_ram_window(
        ram_spans,
        BZIMAGE_MIN_LOAD_ADDR,
        max_addr,
        KEXEC_PAGE_SIZE as u64,
        BOOT_PARAMS_SIZE as u64,
        &occupied[..occ_len],
    )
    .ok_or(SyscallError::ENOMEM)?;
    occupied[occ_len] = (boot_params_phys, boot_params_phys + BOOT_PARAMS_SIZE as u64);
    occ_len += 1;

    // 3. Place optional NUL-terminated command line.
    let cmdline_phys = if cmdline_memsz > 0 {
        let addr = find_free_ram_window(
            ram_spans,
            BZIMAGE_MIN_LOAD_ADDR,
            max_addr,
            KEXEC_PAGE_SIZE as u64,
            cmdline_memsz as u64,
            &occupied[..occ_len],
        )
        .ok_or(SyscallError::ENOMEM)?;
        occupied[occ_len] = (addr, addr + cmdline_memsz as u64);
        occ_len += 1;
        addr
    } else {
        0
    };

    // 4. Place optional initrd within `[BZIMAGE_MIN_LOAD_ADDR, initrd_max_excl)`.
    let initrd_phys = if initrd_memsz > 0 {
        let addr = find_free_ram_window(
            ram_spans,
            BZIMAGE_MIN_LOAD_ADDR,
            initrd_max_excl,
            KEXEC_PAGE_SIZE as u64,
            initrd_memsz as u64,
            &occupied[..occ_len],
        )
        .ok_or(SyscallError::ENOMEM)?;
        addr
    } else {
        0
    };

    // 5. Build the 4 KiB Linux x86-64 `struct boot_params` zero page.
    let mut bp = Vec::new();
    bp.try_reserve_exact(BOOT_PARAMS_SIZE)
        .map_err(|_| SyscallError::ENOMEM)?;
    bp.resize(BOOT_PARAMS_SIZE, 0);
    bp[BP_OFF_ACPI_RSDP_ADDR..BP_OFF_ACPI_RSDP_ADDR + 8]
        .copy_from_slice(&acpi_rsdp_addr.to_le_bytes());
    bp[BP_OFF_SETUP_SECTS..setup_hdr_copy_end]
        .copy_from_slice(&kernel_bytes[BP_OFF_SETUP_SECTS..setup_hdr_copy_end]);

    bp[BP_OFF_TYPE_OF_LOADER] = BZIMAGE_TYPE_OF_LOADER_KEXEC;
    bp[BP_OFF_LOADFLAGS] =
        (loadflags | BZIMAGE_LOADFLAG_LOADED_HIGH) & !BZIMAGE_LOADFLAG_CAN_USE_HEAP;
    if kernel_phys < FOUR_GIB {
        bp[BP_OFF_CODE32_START..BP_OFF_CODE32_START + 4]
            .copy_from_slice(&(kernel_phys as u32).to_le_bytes());
    }

    if initrd_memsz > 0 {
        let len_u64 = initrd_bytes.len() as u64;
        bp[BP_OFF_RAMDISK_IMAGE..BP_OFF_RAMDISK_IMAGE + 4]
            .copy_from_slice(&(initrd_phys as u32).to_le_bytes());
        bp[BP_OFF_EXT_RAMDISK_IMAGE..BP_OFF_EXT_RAMDISK_IMAGE + 4]
            .copy_from_slice(&((initrd_phys >> 32) as u32).to_le_bytes());
        bp[BP_OFF_RAMDISK_SIZE..BP_OFF_RAMDISK_SIZE + 4]
            .copy_from_slice(&(len_u64 as u32).to_le_bytes());
        bp[BP_OFF_EXT_RAMDISK_SIZE..BP_OFF_EXT_RAMDISK_SIZE + 4]
            .copy_from_slice(&((len_u64 >> 32) as u32).to_le_bytes());
    } else {
        bp[BP_OFF_RAMDISK_IMAGE..BP_OFF_RAMDISK_IMAGE + 4].fill(0);
        bp[BP_OFF_EXT_RAMDISK_IMAGE..BP_OFF_EXT_RAMDISK_IMAGE + 4].fill(0);
        bp[BP_OFF_RAMDISK_SIZE..BP_OFF_RAMDISK_SIZE + 4].fill(0);
        bp[BP_OFF_EXT_RAMDISK_SIZE..BP_OFF_EXT_RAMDISK_SIZE + 4].fill(0);
    }

    if cmdline_memsz > 0 {
        bp[BP_OFF_CMDLINE_PTR..BP_OFF_CMDLINE_PTR + 4]
            .copy_from_slice(&(cmdline_phys as u32).to_le_bytes());
        bp[BP_OFF_EXT_CMDLINE_PTR..BP_OFF_EXT_CMDLINE_PTR + 4]
            .copy_from_slice(&((cmdline_phys >> 32) as u32).to_le_bytes());
    } else {
        bp[BP_OFF_CMDLINE_PTR..BP_OFF_CMDLINE_PTR + 4].fill(0);
        bp[BP_OFF_EXT_CMDLINE_PTR..BP_OFF_EXT_CMDLINE_PTR + 4].fill(0);
    }

    let mut e820_count = 0usize;
    let mut write_e820 = |addr: u64, size: u64, entry_type: u32| -> bool {
        if e820_count >= E820_MAX_ENTRIES_ZEROPAGE {
            return false;
        }
        if size > 0 {
            let off = BP_OFF_E820_TABLE + e820_count * core::mem::size_of::<BootE820Entry>();
            bp[off..off + 8].copy_from_slice(&addr.to_le_bytes());
            bp[off + 8..off + 16].copy_from_slice(&size.to_le_bytes());
            bp[off + 16..off + 20].copy_from_slice(&entry_type.to_le_bytes());
            e820_count += 1;
        }
        true
    };

    // Linux `append_e820_table` rejects a 1-entry E820 map (`nr_entries < 2`).
    // When a full typed firmware E820 map is available, emit all recorded
    // entries (preserving `E820_TYPE_RAM`, `E820_TYPE_ACPI`, `E820_TYPE_NVS`,
    // `E820_TYPE_RESERVED`, etc.); otherwise synthesize from `ram_spans`.
    // If only a single valid entry exists, include an accurate non-overlapping
    // `E820_RESERVED` region in sorted address order so `e820_entries >= 2`.
    const LEGACY_BIOS_HOLE_START: u64 = 0x000a_0000;
    const LEGACY_BIOS_HOLE_SIZE: u64 = 0x0006_0000;
    let use_typed_e820 = e820_map.iter().any(|&(_, e, _)| e > 0);
    let (valid_entries, single_span) = if use_typed_e820 {
        let cnt = e820_map
            .iter()
            .filter(|&&(s, e, _)| e > s)
            .take(E820_MAX_ENTRIES_ZEROPAGE)
            .count();
        let single = if cnt == 1 {
            e820_map
                .iter()
                .copied()
                .find(|&(s, e, _)| e > s)
                .map(|(s, e, _)| (s, e))
        } else {
            None
        };
        (cnt, single)
    } else {
        let cnt = ram_spans
            .iter()
            .filter(|&&(s, e)| e > s)
            .take(E820_MAX_ENTRIES_ZEROPAGE)
            .count();
        let single = if cnt == 1 {
            ram_spans.iter().copied().find(|&(s, e)| e > s)
        } else {
            None
        };
        (cnt, single)
    };
    let _ = valid_entries;
    let prepend_bios_reserved =
        single_span.is_some_and(|(s, _)| s >= LEGACY_BIOS_HOLE_START + LEGACY_BIOS_HOLE_SIZE);
    if prepend_bios_reserved {
        let _ = write_e820(
            LEGACY_BIOS_HOLE_START,
            LEGACY_BIOS_HOLE_SIZE,
            E820_TYPE_RESERVED,
        );
    }
    if use_typed_e820 {
        for &(span_start, span_end, entry_type) in e820_map {
            if span_end <= span_start {
                continue;
            }
            if !write_e820(span_start, span_end - span_start, entry_type) {
                break;
            }
        }
    } else {
        for &(span_start, span_end) in ram_spans {
            if span_end <= span_start {
                continue;
            }
            if !write_e820(span_start, span_end - span_start, E820_TYPE_RAM) {
                break;
            }
        }
    }
    if let Some((_, span_end)) = single_span.filter(|&(_, end)| {
        !prepend_bios_reserved && end.checked_add(KEXEC_PAGE_SIZE as u64).is_some()
    }) {
        let _ = write_e820(span_end, KEXEC_PAGE_SIZE as u64, E820_TYPE_RESERVED);
    }
    drop(write_e820);
    bp[BP_OFF_E820_ENTRIES] = e820_count as u8;

    // 6. Assemble non-overlapping StagedSegments.
    let seg_count = 2 + usize::from(cmdline_memsz > 0) + usize::from(initrd_memsz > 0);
    let mut segments = Vec::new();
    segments
        .try_reserve_exact(seg_count)
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut kernel_data = Vec::new();
    kernel_data
        .try_reserve_exact(payload.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    kernel_data.extend_from_slice(payload);
    segments.push(StagedSegment {
        mem: kernel_phys as usize,
        memsz: kernel_memsz,
        data: kernel_data,
    });

    segments.push(StagedSegment {
        mem: boot_params_phys as usize,
        memsz: BOOT_PARAMS_SIZE,
        data: bp,
    });

    if cmdline_memsz > 0 {
        let mut cmd_data = Vec::new();
        cmd_data
            .try_reserve_exact(cmdline_data_len)
            .map_err(|_| SyscallError::ENOMEM)?;
        cmd_data.extend_from_slice(cmdline.as_bytes());
        cmd_data.push(0);
        segments.push(StagedSegment {
            mem: cmdline_phys as usize,
            memsz: cmdline_memsz,
            data: cmd_data,
        });
    }

    if initrd_memsz > 0 {
        let mut rd_data = Vec::new();
        rd_data
            .try_reserve_exact(initrd_bytes.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        rd_data.extend_from_slice(initrd_bytes);
        segments.push(StagedSegment {
            mem: initrd_phys as usize,
            memsz: initrd_memsz,
            data: rd_data,
        });
    }

    let entry = kernel_phys
        .checked_add(BZIMAGE_ENTRY_64_OFFSET)
        .ok_or(SyscallError::ENOEXEC)? as usize;

    Ok(ParsedBzImage {
        entry,
        boot_params_phys,
        kernel_phys,
        initrd_phys,
        cmdline_phys,
        segments,
    })
}

/// Parse a Linux x86-64 `bzImage` image using the live kernel's recorded UEFI
/// usable physical RAM spans (`mm::copy_usable_ram_spans`).
pub fn parse_bzimage_load_segments(
    kernel_bytes: &[u8],
    initrd_bytes: &[u8],
    cmdline: &str,
) -> Result<ParsedBzImage, SyscallError> {
    let mut ram_spans = [(0u64, 0u64); E820_MAX_ENTRIES_ZEROPAGE];
    let ram_count = mm::copy_usable_ram_spans(&mut ram_spans);
    let mut e820_map = [(0u64, 0u64, 0u32); E820_MAX_ENTRIES_ZEROPAGE];
    let e820_count = mm::copy_boot_e820_map(&mut e820_map);
    parse_bzimage_load_segments_with_platform(
        kernel_bytes,
        initrd_bytes,
        cmdline,
        &ram_spans[..ram_count],
        &e820_map[..e820_count],
        mm::acpi_rsdp_address(),
    )
}

/// Snapshot metadata about the currently staged image for diagnostics/kdump.
pub fn loaded_image_summary(on_crash: bool) -> Option<(usize, usize, usize)> {
    let guard = if on_crash {
        CRASH_IMAGE.lock()
    } else {
        NORMAL_IMAGE.lock()
    };
    guard.as_ref().map(|img| {
        let total: usize = img.segments.iter().map(|s| s.data.len()).sum();
        (img.entry, img.segments.len(), total)
    })
}

/// Check whether a 4 KiB physical frame `[frame_phys, frame_phys + 4096)`
/// overlaps any destination `[start, end)` range.
#[inline]
pub fn frame_overlaps_destinations(frame_phys: u64, dest_ranges: &[(u64, u64)]) -> bool {
    let Some(frame_end) = frame_phys.checked_add(KEXEC_PAGE_SIZE as u64) else {
        return true;
    };
    dest_ranges
        .iter()
        .any(|&(start, end)| frame_phys < end && start < frame_end)
}

/// Validate a staged image prior to `machine_kexec` execution and return its
/// destination physical address ranges `(start, end)`.
pub fn validate_image_for_execution(
    image: &StagedKexecImage,
) -> Result<Vec<(u64, u64)>, SyscallError> {
    if image.segments.is_empty() || image.segments.len() > KEXEC_SEGMENT_MAX {
        return Err(SyscallError::EINVAL);
    }
    let entry_u64 = image.entry as u64;
    if entry_u64 == 0 || entry_u64 >= KEXEC_MAX_IDENTITY_PHYS {
        return Err(SyscallError::EINVAL);
    }

    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(image.segments.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut total_memsz: usize = 0;
    let mut entry_in_staged_payload = false;
    let need_boot_params = image.boot_params_phys != 0;
    if need_boot_params
        && ((image.boot_params_phys & 0xfff) != 0
            || image.boot_params_phys >= KEXEC_MAX_IDENTITY_PHYS)
    {
        return Err(SyscallError::EINVAL);
    }
    let mut boot_params_in_staged_payload = !need_boot_params;

    for (i, seg) in image.segments.iter().enumerate() {
        if (seg.mem & 0xfff) != 0 || (seg.memsz & 0xfff) != 0 || seg.memsz == 0 {
            return Err(SyscallError::EINVAL);
        }
        if seg.data.len() > seg.memsz {
            return Err(SyscallError::EINVAL);
        }
        let start = seg.mem as u64;
        let end = start
            .checked_add(seg.memsz as u64)
            .ok_or(SyscallError::EINVAL)?;
        if end > KEXEC_MAX_IDENTITY_PHYS {
            return Err(SyscallError::EINVAL);
        }
        for &(prev_start, prev_end) in &ranges[..i] {
            if start < prev_end && prev_start < end {
                return Err(SyscallError::EINVAL);
            }
        }
        total_memsz = total_memsz
            .checked_add(seg.memsz)
            .ok_or(SyscallError::ENOMEM)?;
        if total_memsz > KEXEC_MAX_MEMSZ_BYTES {
            return Err(SyscallError::ENOMEM);
        }
        if let Some(payload_end) = start.checked_add(seg.data.len() as u64) {
            if entry_u64 >= start && entry_u64 < payload_end {
                entry_in_staged_payload = true;
            }
            if need_boot_params {
                if let Some(bp_end) = image.boot_params_phys.checked_add(BOOT_PARAMS_SIZE as u64) {
                    if image.boot_params_phys >= start && bp_end <= payload_end {
                        boot_params_in_staged_payload = true;
                    }
                }
            }
        }
        ranges.push((start, end));
    }

    // Require `entry` (and `boot_params_phys`, when nonzero) to fall inside staged
    // payload bytes of a destination segment so the trampoline never jumps to or
    // passes arbitrary/uninitialized RAM in `rsi`.
    if !entry_in_staged_payload || !boot_params_in_staged_payload {
        return Err(SyscallError::EINVAL);
    }

    Ok(ranges)
}

/// Compute the exact number of 4 KiB indirection pages needed to store
/// `entry_count` 64-bit indirection entries (including the trailing `IND_DONE`).
///
/// Each non-final page stores `IND_ENTRIES_PER_PAGE - 1` (511) entries plus 1
/// trailing `IND_INDIRECTION | next_page_phys` chain pointer. The final page
/// stores up to `IND_ENTRIES_PER_PAGE` (512) entries ending in `IND_DONE`.
#[inline]
pub fn required_indirection_page_count(entry_count: usize) -> usize {
    if entry_count <= IND_ENTRIES_PER_PAGE {
        1
    } else {
        let chain_payload = IND_ENTRIES_PER_PAGE - 1;
        1 + (entry_count - IND_ENTRIES_PER_PAGE).div_ceil(chain_payload)
    }
}

/// Pack a flat stream of indirection commands (ending in `IND_DONE`) into a
/// chain of 4 KiB indirection pages whose physical addresses are given by
/// `page_phys_addrs`.
pub fn pack_indirection_pages(
    entries: &[u64],
    page_phys_addrs: &[u64],
) -> Result<Vec<[u64; IND_ENTRIES_PER_PAGE]>, SyscallError> {
    if entries.is_empty() || *entries.last().unwrap() != IND_DONE {
        return Err(SyscallError::EINVAL);
    }
    let needed = required_indirection_page_count(entries.len());
    if page_phys_addrs.len() != needed {
        return Err(SyscallError::EINVAL);
    }
    for &phys in page_phys_addrs {
        if (phys & IND_FLAGS_MASK) != 0 || phys >= KEXEC_MAX_IDENTITY_PHYS {
            return Err(SyscallError::EINVAL);
        }
    }

    let mut pages = Vec::new();
    pages
        .try_reserve_exact(needed)
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut cursor = 0usize;
    for page_idx in 0..needed {
        let mut page = [0u64; IND_ENTRIES_PER_PAGE];
        let is_last = page_idx + 1 == needed;
        if is_last {
            let remaining = entries.len() - cursor;
            debug_assert!(remaining <= IND_ENTRIES_PER_PAGE);
            page[..remaining].copy_from_slice(&entries[cursor..]);
            cursor += remaining;
        } else {
            let chunk = IND_ENTRIES_PER_PAGE - 1;
            page[..chunk].copy_from_slice(&entries[cursor..cursor + chunk]);
            page[chunk] = page_phys_addrs[page_idx + 1] | IND_INDIRECTION;
            cursor += chunk;
        }
        pages.push(page);
    }
    debug_assert_eq!(cursor, entries.len());

    Ok(pages)
}

/// Pure reference simulator for the x86-64 `kexec_relocate_kernel_start` state
/// machine. Used by hosted unit tests to verify byte-exact copy, zero-fill,
/// overlap avoidance, and multi-page indirection chaining.
#[cfg(test)]
pub fn simulate_indirection_relocation(
    head_phys: u64,
    ram: &mut alloc::collections::BTreeMap<u64, [u8; KEXEC_PAGE_SIZE]>,
) -> Result<usize, SyscallError> {
    let mut list_page_phys = head_phys;
    let mut list_idx: usize = 0;
    let mut dst_phys: Option<u64> = None;
    let mut pages_written: usize = 0;
    let mut steps: usize = 0;
    const MAX_STEPS: usize = 1_000_000;

    loop {
        steps += 1;
        if steps > MAX_STEPS || list_idx >= IND_ENTRIES_PER_PAGE {
            return Err(SyscallError::EINVAL);
        }
        let page_bytes = ram.get(&list_page_phys).ok_or(SyscallError::EFAULT)?;
        let off = list_idx * 8;
        let entry = u64::from_le_bytes(page_bytes[off..off + 8].try_into().unwrap());
        list_idx += 1;

        if (entry & IND_DESTINATION) != 0 {
            dst_phys = Some(entry & IND_ADDR_MASK);
        } else if (entry & IND_INDIRECTION) != 0 {
            list_page_phys = entry & IND_ADDR_MASK;
            list_idx = 0;
        } else if (entry & IND_DONE) != 0 {
            return Ok(pages_written);
        } else if (entry & IND_SOURCE) != 0 {
            let src = entry & IND_ADDR_MASK;
            let dst = dst_phys.ok_or(SyscallError::EINVAL)?;
            let src_copy = *ram.get(&src).ok_or(SyscallError::EFAULT)?;
            ram.insert(dst, src_copy);
            dst_phys = Some(
                dst.checked_add(KEXEC_PAGE_SIZE as u64)
                    .ok_or(SyscallError::EINVAL)?,
            );
            pages_written += 1;
        } else if (entry & IND_ZERO) != 0 {
            let dst = dst_phys.ok_or(SyscallError::EINVAL)?;
            ram.insert(dst, [0u8; KEXEC_PAGE_SIZE]);
            dst_phys = Some(
                dst.checked_add(KEXEC_PAGE_SIZE as u64)
                    .ok_or(SyscallError::EINVAL)?,
            );
            pages_written += 1;
        } else {
            return Err(SyscallError::EINVAL);
        }
    }
}

// ============================================================================
// Bare-metal x86-64 `machine_kexec` implementation
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
mod machine {
    use super::*;
    use x86_64::structures::paging::{PhysFrame, Size4KiB};
    use x86_64::PhysAddr;

    const PTE_PRESENT: u64 = 1 << 0;
    const PTE_WRITABLE: u64 = 1 << 1;
    const PTE_HUGE: u64 = 1 << 7;
    const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    const MAX_COLLISION_RETRIES: usize = 16_384;

    /// Pre-prepared crashkernel relocation plan built at load time so
    /// `crash_kexec()` in the panic path executes with zero allocator calls.
    static CRASH_PLAN: Mutex<Option<PreparedKexecPlan>> = Mutex::new(None);

    /// RAII container owning every physical frame allocated for `machine_kexec`.
    /// If preparation fails before the point of no return (or peer-CPU stop
    /// aborts without halting any peer), `Drop` returns every frame cleanly to
    /// `mm::buddy_allocator`.
    pub(super) struct PreparedKexecPlan {
        control_page: PhysFrame<Size4KiB>,
        ind_pages: Vec<PhysFrame<Size4KiB>>,
        src_pages: Vec<PhysFrame<Size4KiB>>,
        pt_frames: Vec<PhysFrame<Size4KiB>>,
        entry_phys: u64,
        boot_params_phys: u64,
    }

    impl PreparedKexecPlan {
        #[inline]
        fn pml4_phys(&self) -> u64 {
            self.pt_frames[0].start_address().as_u64()
        }

        #[inline]
        fn control_page_phys(&self) -> u64 {
            self.control_page.start_address().as_u64()
        }

        #[inline]
        fn indirection_head_phys(&self) -> u64 {
            self.ind_pages[0].start_address().as_u64()
        }
    }

    impl Drop for PreparedKexecPlan {
        fn drop(&mut self) {
            mm::buddy_allocator::free_physical_pages_batch(&[self.control_page]);
            if !self.ind_pages.is_empty() {
                mm::buddy_allocator::free_physical_pages_batch(&self.ind_pages);
            }
            if !self.src_pages.is_empty() {
                mm::buddy_allocator::free_physical_pages_batch(&self.src_pages);
            }
            if !self.pt_frames.is_empty() {
                mm::buddy_allocator::free_physical_pages_batch(&self.pt_frames);
            }
        }
    }

    /// Atomically remove both `CRASH_IMAGE` and `CRASH_PLAN` under the same
    /// lock order used by `install_crash_image_with_plan`, dropping both
    /// outside the locks so a concurrent install can never leave an orphaned
    /// plan pinned after an unload.
    pub(super) fn unload_crash_image_and_plan() {
        let old_image;
        let old_plan;
        {
            let mut img_guard = CRASH_IMAGE.lock();
            let mut plan_guard = CRASH_PLAN.lock();
            bump_slot_generation(&CRASH_GENERATION);
            CRASH_LOADED.store(false, Ordering::Release);
            old_image = img_guard.take();
            old_plan = plan_guard.take();
        }
        drop(old_plan);
        drop(old_image);
    }

    /// Eagerly prepare the physical relocation plan for a crashkernel image and
    /// install both image and plan atomically so `crash_kexec()` needs zero
    /// allocations during a kernel panic.
    pub(super) fn install_crash_image_with_plan(
        image: StagedKexecImage,
    ) -> Result<(), SyscallError> {
        let hooks = MACHINE_KEXEC_HOOKS.lock().ok_or(SyscallError::ENOSYS)?;
        let plan = prepare_kexec_plan(&image, hooks)?;

        let old_plan;
        let old_image;
        {
            let mut img_guard = CRASH_IMAGE.lock();
            let mut plan_guard = CRASH_PLAN.lock();
            bump_slot_generation(&CRASH_GENERATION);
            old_image = img_guard.replace(image);
            old_plan = plan_guard.replace(plan);
            CRASH_LOADED.store(true, Ordering::Release);
        }
        drop(old_plan);
        drop(old_image);
        Ok(())
    }

    /// Plan-scoped RAII holder for colliding physical frames set aside across
    /// the entire `prepare_kexec_plan` pass. Keeping rejected destination pages
    /// out of the buddy allocator until preparation finishes prevents repeated
    /// alloc/scrub/free thrashing on every subsequent page allocation.
    struct RejectedFramesGuard {
        frames: Vec<PhysFrame<Size4KiB>>,
    }

    impl RejectedFramesGuard {
        fn new() -> Self {
            Self { frames: Vec::new() }
        }
    }

    impl Drop for RejectedFramesGuard {
        fn drop(&mut self) {
            if !self.frames.is_empty() {
                mm::buddy_allocator::free_physical_pages_batch(&self.frames);
            }
        }
    }

    /// Allocate a single 4 KiB physical frame guaranteed not to overlap any
    /// destination segment range and guaranteed accessible via the direct map
    /// and 4-level identity page tables. Colliding frames are retained in
    /// `rejected` for the duration of the preparation pass.
    fn alloc_non_overlapping_frame(
        dest_ranges: &[(u64, u64)],
        rejected: &mut RejectedFramesGuard,
    ) -> Result<PhysFrame<Size4KiB>, SyscallError> {
        for _ in 0..MAX_COLLISION_RETRIES {
            let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) else {
                break;
            };
            let phys = frame.start_address().as_u64();
            let direct_ok = phys.saturating_add(KEXEC_PAGE_SIZE as u64) <= mm::MAX_DIRECT_MAP_LIMIT;
            let identity_ok =
                phys.saturating_add(KEXEC_PAGE_SIZE as u64) <= KEXEC_MAX_IDENTITY_PHYS;
            if direct_ok && identity_ok && !frame_overlaps_destinations(phys, dest_ranges) {
                return Ok(frame);
            }
            if rejected.frames.try_reserve(1).is_err() {
                mm::buddy_allocator::free_physical_pages_batch(&[frame]);
                break;
            }
            rejected.frames.push(frame);
        }
        Err(SyscallError::ENOMEM)
    }

    /// Zero a 4 KiB physical frame through the kernel direct map.
    unsafe fn zero_phys_frame(frame: PhysFrame<Size4KiB>) {
        let ptr = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
        core::ptr::write_bytes(ptr, 0, KEXEC_PAGE_SIZE);
    }

    /// Lockless 4-level page-table walk of the currently active `CR3` to
    /// translate a kernel virtual address to its physical address (KASLR-safe,
    /// handles 4 KiB, 2 MiB, and 1 GiB mappings without taking any MM lock).
    unsafe fn translate_active_va_to_phys(va: u64) -> Option<u64> {
        let (pml4_frame, _) = x86_64::registers::control::Cr3::read();
        let pml4_idx = ((va >> 39) & 0x1ff) as usize;
        let pdpt_idx = ((va >> 30) & 0x1ff) as usize;
        let pd_idx = ((va >> 21) & 0x1ff) as usize;
        let pt_idx = ((va >> 12) & 0x1ff) as usize;

        let read_entry = |table_phys: u64, idx: usize| -> Option<u64> {
            if table_phys >= mm::MAX_DIRECT_MAP_LIMIT {
                return None;
            }
            let ptr = mm::phys_to_virt(PhysAddr::new(table_phys)).as_ptr::<u64>();
            Some(core::ptr::read_volatile(ptr.add(idx)))
        };

        let pml4e = read_entry(pml4_frame.start_address().as_u64(), pml4_idx)?;
        if (pml4e & PTE_PRESENT) == 0 {
            return None;
        }
        let pdpte = read_entry(pml4e & PTE_ADDR_MASK, pdpt_idx)?;
        if (pdpte & PTE_PRESENT) == 0 {
            return None;
        }
        if (pdpte & PTE_HUGE) != 0 {
            return Some((pdpte & 0x000f_ffff_c000_0000) | (va & 0x3fff_ffff));
        }
        let pde = read_entry(pdpte & PTE_ADDR_MASK, pd_idx)?;
        if (pde & PTE_PRESENT) == 0 {
            return None;
        }
        if (pde & PTE_HUGE) != 0 {
            return Some((pde & 0x000f_ffff_ffe0_0000) | (va & 0x1f_ffff));
        }
        let pte = read_entry(pde & PTE_ADDR_MASK, pt_idx)?;
        if (pte & PTE_PRESENT) == 0 {
            return None;
        }
        Some((pte & PTE_ADDR_MASK) | (va & 0xfff))
    }

    /// Map a single 4 KiB page `va -> pa` inside the kexec 4-level page table
    /// rooted at `pt_frames[0]`, allocating intermediate tables from
    /// non-overlapping physical frames.
    unsafe fn map_4k_in_kexec_pml4(
        va: u64,
        pa: u64,
        leaf_flags: u64,
        dest_ranges: &[(u64, u64)],
        pt_frames: &mut Vec<PhysFrame<Size4KiB>>,
        rejected: &mut RejectedFramesGuard,
    ) -> Result<(), SyscallError> {
        debug_assert_eq!(va & 0xfff, 0);
        debug_assert_eq!(pa & 0xfff, 0);

        let indices = [
            ((va >> 39) & 0x1ff) as usize,
            ((va >> 30) & 0x1ff) as usize,
            ((va >> 21) & 0x1ff) as usize,
            ((va >> 12) & 0x1ff) as usize,
        ];

        let mut table_phys = pt_frames[0].start_address().as_u64();
        for &idx in &indices[..3] {
            let entry_ptr = mm::phys_to_virt(PhysAddr::new(table_phys))
                .as_mut_ptr::<u64>()
                .add(idx);
            let cur = core::ptr::read_volatile(entry_ptr);
            if (cur & PTE_PRESENT) != 0 {
                table_phys = cur & PTE_ADDR_MASK;
            } else {
                let next = alloc_non_overlapping_frame(dest_ranges, rejected)?;
                zero_phys_frame(next);
                pt_frames.try_reserve(1).map_err(|_| {
                    mm::buddy_allocator::free_physical_pages_batch(&[next]);
                    SyscallError::ENOMEM
                })?;
                let next_phys = next.start_address().as_u64();
                pt_frames.push(next);
                core::ptr::write_volatile(entry_ptr, next_phys | PTE_PRESENT | PTE_WRITABLE);
                table_phys = next_phys;
            }
        }

        let leaf_ptr = mm::phys_to_virt(PhysAddr::new(table_phys))
            .as_mut_ptr::<u64>()
            .add(indices[3]);
        let existing = core::ptr::read_volatile(leaf_ptr);
        if (existing & PTE_PRESENT) != 0 {
            if (existing & PTE_ADDR_MASK) != pa {
                return Err(SyscallError::EINVAL);
            }
            // Merge flags (e.g. if both code and writable data reference the same frame).
            core::ptr::write_volatile(leaf_ptr, pa | (existing & 0xfff) | leaf_flags);
        } else {
            core::ptr::write_volatile(leaf_ptr, pa | leaf_flags);
        }
        Ok(())
    }

    /// Prepare the complete physical control page, overlap-safe source frames,
    /// indirection page chain, and 4-level identity page table for `image`.
    fn prepare_kexec_plan(
        image: &StagedKexecImage,
        hooks: MachineKexecHooks,
    ) -> Result<PreparedKexecPlan, SyscallError> {
        let dest_ranges = validate_image_for_execution(image)?;

        // Validate every destination segment range AND the target entry page
        // against the machine's UEFI physical RAM map so PCI MMIO holes,
        // firmware tables, and addresses beyond installed RAM are rejected
        // cleanly before any irreversible transition.
        for &(start, end) in &dest_ranges {
            if !mm::is_usable_ram_range(start, end) {
                return Err(SyscallError::EINVAL);
            }
        }
        let entry_page = (image.entry as u64) & !0xfff;
        let entry_page_end = entry_page
            .checked_add(KEXEC_PAGE_SIZE as u64)
            .ok_or(SyscallError::EINVAL)?;
        if !mm::is_usable_ram_range(entry_page, entry_page_end) {
            return Err(SyscallError::EINVAL);
        }

        // For Linux bzImage handoff (`boot_params_phys != 0`), Linux's
        // `paging_prepare()` -> `find_trampoline_placement()` always reads the
        // legacy BDA words at physical `0x40e` and `0x413` when
        // `efi_loader_signature == 0`, then saves/writes its 32-bit trampoline
        // into low usable RAM below `bios_start`. Verify both page-0 access and
        // writable low-RAM trampoline availability BEFORE any irreversible
        // shutdown.
        let mut low_ram_spans = [(0u64, 0u64); E820_MAX_ENTRIES_ZEROPAGE];
        let mut low_ram_count = 0usize;
        let mut alloc_avoid_ranges = Vec::new();
        alloc_avoid_ranges
            .try_reserve_exact(dest_ranges.len() + usize::from(image.boot_params_phys != 0))
            .map_err(|_| SyscallError::ENOMEM)?;
        alloc_avoid_ranges.extend_from_slice(&dest_ranges);
        if image.boot_params_phys != 0 {
            let page0_va = mm::phys_to_virt(PhysAddr::new(0)).as_u64();
            if unsafe { translate_active_va_to_phys(page0_va) } != Some(0) {
                return Err(SyscallError::ENOMEM);
            }
            let (ebda_seg, base_mem_kib) = unsafe {
                let read_bda_u16 = |off: u64| -> u16 {
                    let lo = core::ptr::read_volatile(
                        mm::phys_to_virt(PhysAddr::new(off)).as_ptr::<u8>(),
                    );
                    let hi = core::ptr::read_volatile(
                        mm::phys_to_virt(PhysAddr::new(off + 1)).as_ptr::<u8>(),
                    );
                    u16::from_le_bytes([lo, hi])
                };
                (
                    read_bda_u16(BDA_OFF_EBDA_SEG),
                    read_bda_u16(BDA_OFF_BASE_MEM_KIB),
                )
            };
            let bios_start = bzimage_bios_start_from_bda(ebda_seg, base_mem_kib);
            low_ram_count = mm::copy_usable_ram_spans(&mut low_ram_spans);
            if !has_bzimage_low_trampoline_ram(&low_ram_spans[..low_ram_count], bios_start) {
                return Err(SyscallError::ENOMEM);
            }
            alloc_avoid_ranges.push((0, BZIMAGE_LOW_MEM_LIMIT));
        }

        let code = (hooks.relocate_code)();
        if code.is_empty() || code.len() > KEXEC_CONTROL_CODE_MAX {
            return Err(SyscallError::EINVAL);
        }
        let (switch_start_va, switch_end_va) = (hooks.switch_stub_va_range)();
        if switch_end_va <= switch_start_va {
            return Err(SyscallError::EINVAL);
        }

        // Keep colliding frames set aside across the entire preparation pass;
        // `rejected` frees them cleanly on both success and failure.
        let mut rejected = RejectedFramesGuard::new();

        // 1. Copy the entire position-independent blob at offset zero. Its
        // embedded GDT must remain identity mapped throughout relocation.
        let control_page = alloc_non_overlapping_frame(&alloc_avoid_ranges, &mut rejected)?;
        unsafe {
            zero_phys_frame(control_page);
            let dst = mm::phys_to_virt(control_page.start_address()).as_mut_ptr::<u8>();
            core::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
        }

        // 2. Allocate PML4 root page immediately so PreparedKexecPlan owns everything.
        let pml4_frame = match alloc_non_overlapping_frame(&alloc_avoid_ranges, &mut rejected) {
            Ok(f) => f,
            Err(e) => {
                mm::buddy_allocator::free_physical_pages_batch(&[control_page]);
                return Err(e);
            }
        };
        unsafe { zero_phys_frame(pml4_frame) };

        let mut pt_frames = Vec::new();
        if pt_frames.try_reserve(16).is_err() {
            mm::buddy_allocator::free_physical_pages_batch(&[control_page, pml4_frame]);
            return Err(SyscallError::ENOMEM);
        }
        pt_frames.push(pml4_frame);

        let mut plan = PreparedKexecPlan {
            control_page,
            ind_pages: Vec::new(),
            src_pages: Vec::new(),
            pt_frames,
            entry_phys: image.entry as u64,
            boot_params_phys: image.boot_params_phys,
        };

        // 3. Stage each segment's non-zero pages into overlap-safe physical frames
        //    and build the flat indirection command stream.
        let mut entries: Vec<u64> = Vec::new();
        for seg in &image.segments {
            let num_pages = seg.memsz / KEXEC_PAGE_SIZE;
            entries
                .try_reserve(1 + num_pages)
                .map_err(|_| SyscallError::ENOMEM)?;
            entries.push((seg.mem as u64) | IND_DESTINATION);

            for page_idx in 0..num_pages {
                let start_off = page_idx * KEXEC_PAGE_SIZE;
                let slice: &[u8] = if start_off < seg.data.len() {
                    let end_off = (start_off + KEXEC_PAGE_SIZE).min(seg.data.len());
                    &seg.data[start_off..end_off]
                } else {
                    &[]
                };

                if slice.is_empty() || slice.iter().all(|&b| b == 0) {
                    entries.push(IND_ZERO);
                } else {
                    let src_frame =
                        alloc_non_overlapping_frame(&alloc_avoid_ranges, &mut rejected)?;
                    unsafe {
                        zero_phys_frame(src_frame);
                        let dst = mm::phys_to_virt(src_frame.start_address()).as_mut_ptr::<u8>();
                        core::ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());
                    }
                    let src_phys = src_frame.start_address().as_u64();
                    plan.src_pages.try_reserve(1).map_err(|_| {
                        mm::buddy_allocator::free_physical_pages_batch(&[src_frame]);
                        SyscallError::ENOMEM
                    })?;
                    plan.src_pages.push(src_frame);
                    entries.push(src_phys | IND_SOURCE);
                }
            }
        }
        entries.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        entries.push(IND_DONE);

        // 4. Allocate non-overlapping indirection pages and write packed chain.
        let ind_page_count = required_indirection_page_count(entries.len());
        plan.ind_pages
            .try_reserve_exact(ind_page_count)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut ind_phys_addrs = Vec::new();
        ind_phys_addrs
            .try_reserve_exact(ind_page_count)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..ind_page_count {
            let f = alloc_non_overlapping_frame(&alloc_avoid_ranges, &mut rejected)?;
            unsafe { zero_phys_frame(f) };
            ind_phys_addrs.push(f.start_address().as_u64());
            plan.ind_pages.push(f);
        }

        let packed_pages = pack_indirection_pages(&entries, &ind_phys_addrs)?;
        for (frame, words) in plan.ind_pages.iter().zip(packed_pages.iter()) {
            unsafe {
                let dst = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u64>();
                core::ptr::copy_nonoverlapping(words.as_ptr(), dst, IND_ENTRIES_PER_PAGE);
            }
        }

        // 5. Build 4-level identity page table (va == pa, PRESENT | WRITABLE, executable).
        let rw_exec = PTE_PRESENT | PTE_WRITABLE;
        let ro_exec = PTE_PRESENT;

        unsafe {
            // 5a. Control page identity mapping (trampoline code + stack).
            let ctrl_phys = plan.control_page_phys();
            map_4k_in_kexec_pml4(
                ctrl_phys,
                ctrl_phys,
                rw_exec,
                &alloc_avoid_ranges,
                &mut plan.pt_frames,
                &mut rejected,
            )?;

            // 5b. Indirection pages identity mappings.
            for &ind_phys in &ind_phys_addrs {
                map_4k_in_kexec_pml4(
                    ind_phys,
                    ind_phys,
                    ro_exec,
                    &alloc_avoid_ranges,
                    &mut plan.pt_frames,
                    &mut rejected,
                )?;
            }

            // 5c. Staged source pages identity mappings.
            for frame in &plan.src_pages {
                let p = frame.start_address().as_u64();
                map_4k_in_kexec_pml4(
                    p,
                    p,
                    ro_exec,
                    &alloc_avoid_ranges,
                    &mut plan.pt_frames,
                    &mut rejected,
                )?;
            }

            // 5d. All destination segment pages identity mappings.
            for &(start, end) in &dest_ranges {
                let mut cur = start;
                while cur < end {
                    map_4k_in_kexec_pml4(
                        cur,
                        cur,
                        rw_exec,
                        &alloc_avoid_ranges,
                        &mut plan.pt_frames,
                        &mut rejected,
                    )?;
                    cur += KEXEC_PAGE_SIZE as u64;
                }
            }

            // 5e. Entry-point page identity mapping (in case entry lies outside segments).
            map_4k_in_kexec_pml4(
                entry_page,
                entry_page,
                rw_exec,
                &alloc_avoid_ranges,
                &mut plan.pt_frames,
                &mut rejected,
            )?;

            // 5f. Transition mapping for the live kernel's `kexec_switch_and_jump`
            //     stub at its current KASLR virtual address so the instruction
            //     immediately after `mov cr3, rdi` (`jmp rsi`) fetches cleanly.
            let first_switch_page = switch_start_va & !0xfff;
            let last_switch_page = (switch_end_va - 1) & !0xfff;
            let mut va = first_switch_page;
            loop {
                let pa = translate_active_va_to_phys(va).ok_or(SyscallError::EFAULT)?;
                map_4k_in_kexec_pml4(
                    va,
                    pa & !0xfff,
                    ro_exec,
                    &alloc_avoid_ranges,
                    &mut plan.pt_frames,
                    &mut rejected,
                )?;
                if va >= last_switch_page {
                    break;
                }
                va = va
                    .checked_add(KEXEC_PAGE_SIZE as u64)
                    .ok_or(SyscallError::EINVAL)?;
            }

            // 5g. Low-memory identity mappings for Linux bzImage decompressor:
            //     map physical page 0 (for BDA reads at 0x40e and 0x413) and
            //     every usable low-RAM page below 640 KiB (writable+executable
            //     for `paging_prepare()`'s 32-bit trampoline).
            if image.boot_params_phys != 0 {
                map_4k_in_kexec_pml4(
                    0,
                    0,
                    ro_exec,
                    &alloc_avoid_ranges,
                    &mut plan.pt_frames,
                    &mut rejected,
                )?;
                for &(span_start, span_end) in &low_ram_spans[..low_ram_count] {
                    if span_start >= BZIMAGE_LOW_MEM_LIMIT || span_end <= span_start {
                        continue;
                    }
                    let Some(mut cur) = align_up_u64(span_start, KEXEC_PAGE_SIZE as u64) else {
                        continue;
                    };
                    let hi = span_end.min(BZIMAGE_LOW_MEM_LIMIT) & !0xfff;
                    while cur < hi {
                        map_4k_in_kexec_pml4(
                            cur,
                            cur,
                            rw_exec,
                            &alloc_avoid_ranges,
                            &mut plan.pt_frames,
                            &mut rejected,
                        )?;
                        cur += KEXEC_PAGE_SIZE as u64;
                    }
                }
            }
        }

        Ok(plan)
    }

    /// Execute the staged normal (`on_crash == false`) or crashkernel (`on_crash == true`)
    /// image via the x86-64 identity-mapped relocation trampoline.
    ///
    /// Runs all fallible preparation BEFORE `pre_handoff` (e.g. VFS/FUSE
    /// shutdown sync), and restores the image only if no concurrent unload or
    /// replacement occurred (generation-guarded rollback).
    pub(super) fn execute_staged_image(
        on_crash: bool,
        pre_handoff: Option<fn()>,
    ) -> Result<(), SyscallError> {
        // Ensure normal kexec has at most one active coordinator so two CPUs
        // cannot simultaneously prepare replaced images and stop each other.
        let _normal_guard = if !on_crash {
            Some(NormalExecGuard::try_acquire()?)
        } else {
            None
        };

        let hooks = MACHINE_KEXEC_HOOKS.lock().ok_or(SyscallError::ENOSYS)?;

        let (image, taken_gen) = if on_crash {
            let mut guard = CRASH_IMAGE.try_lock().ok_or(SyscallError::EBUSY)?;
            let gen = CRASH_GENERATION.load(Ordering::Acquire);
            let img = guard.take().ok_or(SyscallError::EINVAL)?;
            CRASH_LOADED.store(false, Ordering::Release);
            (img, gen)
        } else {
            let mut guard = NORMAL_IMAGE.lock();
            let gen = NORMAL_GENERATION.load(Ordering::Acquire);
            let img = guard.take().ok_or(SyscallError::EINVAL)?;
            NORMAL_LOADED.store(false, Ordering::Release);
            (img, gen)
        };

        // For crash slot, reuse the pre-prepared plan if present; otherwise
        // build it now.
        let prebuilt_crash = if on_crash {
            CRASH_PLAN.try_lock().and_then(|mut g| g.take())
        } else {
            None
        };

        let plan = match prebuilt_crash {
            Some(p) => p,
            None => match prepare_kexec_plan(&image, hooks) {
                Ok(p) => p,
                Err(err) => {
                    if on_crash {
                        try_restore_slot_if_unchanged(
                            &CRASH_IMAGE,
                            &CRASH_LOADED,
                            &CRASH_GENERATION,
                            taken_gen,
                            image,
                        );
                    } else {
                        try_restore_slot_if_unchanged(
                            &NORMAL_IMAGE,
                            &NORMAL_LOADED,
                            &NORMAL_GENERATION,
                            taken_gen,
                            image,
                        );
                    }
                    return Err(err);
                }
            },
        };

        // All fallible preparation succeeded; now run pre-handoff hooks
        // (e.g. VFS/FUSE sync) while CPUs & interrupts are still live.
        if let Some(cb) = pre_handoff {
            cb();
        }

        let pml4_phys = plan.pml4_phys();
        let control_page_phys = plan.control_page_phys();
        let indirection_head_phys = plan.indirection_head_phys();
        let entry_phys = plan.entry_phys;
        let boot_params_phys = plan.boot_params_phys;

        // If execute succeeds it transfers control to the new kernel and never
        // returns. If peer-CPU halt times out without halting any peer, it
        // returns an error and `plan` drops cleanly, releasing all frames.
        let err = unsafe {
            (hooks.execute)(
                pml4_phys,
                control_page_phys,
                indirection_head_phys,
                entry_phys,
                boot_params_phys,
                on_crash,
            )
        };
        drop(plan);
        if on_crash {
            try_restore_slot_if_unchanged(
                &CRASH_IMAGE,
                &CRASH_LOADED,
                &CRASH_GENERATION,
                taken_gen,
                image,
            );
        } else {
            try_restore_slot_if_unchanged(
                &NORMAL_IMAGE,
                &NORMAL_LOADED,
                &NORMAL_GENERATION,
                taken_gen,
                image,
            );
        }
        Err(err)
    }

    /// Allocation-free, lock-safe crashkernel handoff for `#[panic_handler]`.
    /// Only runs if a crash plan was pre-prepared at `kexec_load` time.
    pub(super) fn execute_preprepared_crash_kexec() {
        let Some(hooks) = MACHINE_KEXEC_HOOKS.try_lock().and_then(|g| *g) else {
            return;
        };
        let Some(mut plan_guard) = CRASH_PLAN.try_lock() else {
            return;
        };
        let Some(plan) = plan_guard.take() else {
            return;
        };
        drop(plan_guard);
        CRASH_LOADED.store(false, Ordering::Release);

        let pml4_phys = plan.pml4_phys();
        let control_page_phys = plan.control_page_phys();
        let indirection_head_phys = plan.indirection_head_phys();
        let entry_phys = plan.entry_phys;
        let boot_params_phys = plan.boot_params_phys;

        // Avoid touching buddy_allocator in panic context even if peer stop
        // times out and returns.
        core::mem::forget(plan);
        let _ = unsafe {
            (hooks.execute)(
                pml4_phys,
                control_page_phys,
                indirection_head_phys,
                entry_phys,
                boot_params_phys,
                true,
            )
        };
    }
}

/// Execute the staged normal (`on_crash == false`) or crashkernel (`on_crash == true`)
/// kexec image, invoking `pre_handoff` ONLY after all fallible validation and
/// physical relocation-plan preparation succeed.
pub fn machine_kexec_with_pre_handoff(
    on_crash: bool,
    pre_handoff: Option<fn()>,
) -> Result<(), SyscallError> {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        machine::execute_staged_image(on_crash, pre_handoff)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        let _normal_guard = if !on_crash {
            Some(NormalExecGuard::try_acquire()?)
        } else {
            None
        };
        let guard = if on_crash {
            CRASH_IMAGE.lock()
        } else {
            NORMAL_IMAGE.lock()
        };
        let image = guard.as_ref().ok_or(SyscallError::EINVAL)?;
        validate_image_for_execution(image)?;
        drop(guard);
        if let Some(cb) = pre_handoff {
            cb();
        }
        Ok(())
    }
}

/// Convenience wrapper for `machine_kexec_with_pre_handoff(on_crash, None)`.
pub fn machine_kexec(on_crash: bool) -> Result<(), SyscallError> {
    machine_kexec_with_pre_handoff(on_crash, None)
}

/// Panic/kdump entry point: if a crashkernel image is loaded in the
/// `KEXEC_ON_CRASH` slot, attempt allocation-free handoff using its
/// pre-prepared relocation plan. Returns quietly if no crashkernel is loaded or
/// if peer quiesce times out.
pub fn crash_kexec() {
    if !has_loaded_image(true) {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        machine::execute_preprepared_crash_kexec();
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        let _ = machine_kexec(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;

    /// Serialize hosted tests that mutate the global `NORMAL_IMAGE`/`CRASH_IMAGE`
    /// slots under Cargo's default parallel test runner.
    static KEXEC_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn kexec_segment_validation_and_slots() {
        let _serial = KEXEC_TEST_LOCK.lock();
        unload_image(false);
        unload_image(true);
        assert!(!has_loaded_image(false));
        assert!(!has_loaded_image(true));

        assert_eq!(
            validate_kexec_load_flags(KEXEC_ARCH_X86_64),
            Ok((false, false))
        );
        assert_eq!(
            validate_kexec_load_flags(KEXEC_ON_CRASH | KEXEC_ARCH_DEFAULT),
            Ok((true, false))
        );
        assert_eq!(validate_kexec_load_flags(0x80), Err(SyscallError::EINVAL));
        assert_eq!(
            validate_kexec_load_flags(40 << 16), // EM_ARM rejected on x86-64
            Err(SyscallError::EINVAL)
        );

        // Unaligned destination rejected
        let bad_align = [KexecSegment {
            buf: 0x1000,
            bufsz: 64,
            mem: 0x1001,
            memsz: 4096,
        }];
        assert_eq!(validate_segments(&bad_align), Err(SyscallError::EINVAL));

        // Overlapping segments rejected
        let overlap = [
            KexecSegment {
                buf: 0x1000,
                bufsz: 64,
                mem: 0x200000,
                memsz: 0x2000,
            },
            KexecSegment {
                buf: 0x2000,
                bufsz: 64,
                mem: 0x201000,
                memsz: 0x1000,
            },
        ];
        assert_eq!(validate_segments(&overlap), Err(SyscallError::EINVAL));

        // Valid staging + unload
        let valid = [KexecSegment {
            buf: 0x1000,
            bufsz: 128,
            mem: 0x200000,
            memsz: 0x2000,
        }];
        assert_eq!(validate_segments(&valid), Ok(128));

        let mut segs = Vec::new();
        segs.push(StagedSegment {
            mem: 0x200000,
            memsz: 0x2000,
            data: alloc::vec![0u8; 128],
        });
        install_image(StagedKexecImage {
            entry: 0x200000,
            boot_params_phys: 0,
            on_crash: false,
            preserve_context: false,
            segments: segs,
            cmdline: String::from("console=ttyS0"),
            initrd_bytes: 0,
        });
        assert!(has_loaded_image(false));
        assert_eq!(loaded_image_summary(false), Some((0x200000, 1, 128)));
        assert_eq!(machine_kexec(false), Ok(()));
        unload_image(false);
        assert!(!has_loaded_image(false));

        // ELF64 x86-64 header validation
        let mut elf = [0u8; 64];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        elf[24..32].copy_from_slice(&0xffffffff80100000u64.to_le_bytes());
        assert_eq!(
            validate_elf64_kernel_header(&elf),
            Ok(0xffffffff80100000usize)
        );
    }

    #[test]
    fn kexec_indirection_page_count_boundaries() {
        assert_eq!(required_indirection_page_count(1), 1);
        assert_eq!(required_indirection_page_count(511), 1);
        assert_eq!(required_indirection_page_count(512), 1);
        assert_eq!(required_indirection_page_count(513), 2);
        assert_eq!(required_indirection_page_count(1023), 2);
        assert_eq!(required_indirection_page_count(1024), 3);
    }

    #[test]
    fn kexec_overlap_detection_and_execution_validation() {
        let _serial = KEXEC_TEST_LOCK.lock();
        let dests = [(0x10_0000u64, 0x10_3000u64), (0x20_0000u64, 0x20_1000u64)];
        assert!(!frame_overlaps_destinations(0x0f_f000, &dests));
        assert!(frame_overlaps_destinations(0x10_0000, &dests));
        assert!(frame_overlaps_destinations(0x10_2000, &dests));
        assert!(!frame_overlaps_destinations(0x10_3000, &dests));
        assert!(frame_overlaps_destinations(0x20_0000, &dests));
        assert!(!frame_overlaps_destinations(0x20_1000, &dests));

        // High-half virtual entry without physical translation must be rejected
        // before the point of no return.
        let high_entry = StagedKexecImage {
            entry: 0xffff_ffff_8010_0000usize,
            boot_params_phys: 0,
            on_crash: false,
            preserve_context: false,
            segments: alloc::vec![StagedSegment {
                mem: 0x10_0000,
                memsz: 0x1000,
                data: alloc::vec![0x90u8; 64],
            }],
            cmdline: String::new(),
            initrd_bytes: 0,
        };
        assert_eq!(
            validate_image_for_execution(&high_entry),
            Err(SyscallError::EINVAL)
        );

        // Zero entry must be rejected.
        let zero_entry = StagedKexecImage {
            entry: 0,
            ..high_entry.clone()
        };
        assert_eq!(
            validate_image_for_execution(&zero_entry),
            Err(SyscallError::EINVAL)
        );

        // Entry outside every staged segment or inside BSS-only tail rejected.
        let outside_entry = StagedKexecImage {
            entry: 0x30_0000,
            ..high_entry.clone()
        };
        assert_eq!(
            validate_image_for_execution(&outside_entry),
            Err(SyscallError::EINVAL)
        );
        let bss_tail_entry = StagedKexecImage {
            entry: 0x10_0100, // data.len() is 64 (0x40), so 0x10_0100 is in BSS tail
            ..high_entry.clone()
        };
        assert_eq!(
            validate_image_for_execution(&bss_tail_entry),
            Err(SyscallError::EINVAL)
        );

        // Unsupported KEXEC_PRESERVE_CONTEXT rejected with EOPNOTSUPP.
        let preserve_ctx = StagedKexecImage {
            entry: 0x10_0000,
            preserve_context: true,
            ..high_entry
        };
        assert_eq!(
            install_image_checked(preserve_ctx),
            Err(SyscallError::EOPNOTSUPP)
        );

        // Single-coordinator NormalExecGuard rejects concurrent normal kexec.
        let guard1 = NormalExecGuard::try_acquire().unwrap();
        assert!(matches!(
            NormalExecGuard::try_acquire(),
            Err(SyscallError::EBUSY)
        ));
        drop(guard1);
        assert!(NormalExecGuard::try_acquire().is_ok());
    }

    #[test]
    fn kexec_simulate_multipage_indirection_and_bss_zero_fill() {
        const NUM_PAGES: usize = 520;
        let dest_base: u64 = 0x100_0000;
        let src_base: u64 = 0x400_0000;
        let ind_page0: u64 = 0x800_0000;
        let ind_page1: u64 = 0x800_1000;

        let mut ram: BTreeMap<u64, [u8; KEXEC_PAGE_SIZE]> = BTreeMap::new();
        let mut entries: Vec<u64> = Vec::new();
        entries.push(dest_base | IND_DESTINATION);

        for i in 0..NUM_PAGES {
            ram.insert(dest_base + (i as u64) * 4096, [0xAAu8; KEXEC_PAGE_SIZE]);

            if i % 4 == 3 {
                entries.push(IND_ZERO);
            } else {
                let src_phys = src_base + (i as u64) * 4096;
                let mut page = [0u8; KEXEC_PAGE_SIZE];
                let tag = (i as u32).to_le_bytes();
                page[0..4].copy_from_slice(&tag);
                page[KEXEC_PAGE_SIZE - 4..].copy_from_slice(&tag);
                ram.insert(src_phys, page);
                entries.push(src_phys | IND_SOURCE);
            }
        }
        entries.push(IND_DONE);

        assert_eq!(required_indirection_page_count(entries.len()), 2);
        let packed = pack_indirection_pages(&entries, &[ind_page0, ind_page1]).unwrap();
        assert_eq!(packed.len(), 2);
        assert_eq!(
            packed[0][IND_ENTRIES_PER_PAGE - 1],
            ind_page1 | IND_INDIRECTION
        );

        for (&phys, words) in [ind_page0, ind_page1].iter().zip(packed.iter()) {
            let mut raw = [0u8; KEXEC_PAGE_SIZE];
            for (k, &w) in words.iter().enumerate() {
                raw[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
            ram.insert(phys, raw);
        }

        let written = simulate_indirection_relocation(ind_page0, &mut ram).unwrap();
        assert_eq!(written, NUM_PAGES);

        for i in 0..NUM_PAGES {
            let got = ram.get(&(dest_base + (i as u64) * 4096)).unwrap();
            if i % 4 == 3 {
                assert!(got.iter().all(|&b| b == 0), "BSS page {} was not zeroed", i);
            } else {
                let tag = (i as u32).to_le_bytes();
                assert_eq!(&got[0..4], &tag);
                assert_eq!(&got[KEXEC_PAGE_SIZE - 4..], &tag);
            }
        }
    }

    #[test]
    fn kexec_parse_elf64_pt_load_segments_and_entry_translation() {
        // 1. Valid identity-mapped physical-entry ELF64 with two PT_LOAD segments:
        //    Seg 0 (.text, PF_R|PF_X): vaddr=paddr=0x100000, filesz=16, memsz=4096
        //    Seg 1 (.data+.bss, PF_R|PF_W): vaddr=paddr=0x200100, filesz=8, memsz=8192
        let mut elf = alloc::vec![0u8; 512];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        elf[24..32].copy_from_slice(&0x10_0008u64.to_le_bytes()); // e_entry inside filesz
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        let ph0 = 64;
        elf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        elf[ph0 + 8..ph0 + 16].copy_from_slice(&256u64.to_le_bytes());
        elf[ph0 + 16..ph0 + 24].copy_from_slice(&0x10_0000u64.to_le_bytes());
        elf[ph0 + 24..ph0 + 32].copy_from_slice(&0x10_0000u64.to_le_bytes());
        elf[ph0 + 32..ph0 + 40].copy_from_slice(&16u64.to_le_bytes());
        elf[ph0 + 40..ph0 + 48].copy_from_slice(&4096u64.to_le_bytes());
        elf[256..272].copy_from_slice(&[0xCCu8; 16]);

        let ph1 = 120;
        elf[ph1..ph1 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf[ph1 + 4..ph1 + 8].copy_from_slice(&6u32.to_le_bytes()); // PF_R | PF_W (non-exec)
        elf[ph1 + 8..ph1 + 16].copy_from_slice(&320u64.to_le_bytes());
        elf[ph1 + 16..ph1 + 24].copy_from_slice(&0x20_0100u64.to_le_bytes());
        elf[ph1 + 24..ph1 + 32].copy_from_slice(&0x20_0100u64.to_le_bytes());
        elf[ph1 + 32..ph1 + 40].copy_from_slice(&8u64.to_le_bytes());
        elf[ph1 + 40..ph1 + 48].copy_from_slice(&8192u64.to_le_bytes());
        elf[320..328].copy_from_slice(&[0x5Au8; 8]);

        let (entry, segs) = parse_elf64_load_segments(&elf).unwrap();
        assert_eq!(entry, 0x10_0008);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].mem, 0x10_0000);
        assert_eq!(segs[0].memsz, 4096);
        assert_eq!(segs[0].data, alloc::vec![0xCCu8; 16]);
        assert_eq!(segs[1].mem, 0x20_0000);
        assert_eq!(segs[1].memsz, 12288);
        assert_eq!(segs[1].data.len(), 0x100 + 8);
        assert!(segs[1].data[..0x100].iter().all(|&b| b == 0));
        assert_eq!(&segs[1].data[0x100..], &[0x5Au8; 8]);

        // 2. Entry in BSS-only tail (offset >= p_filesz) must be rejected.
        let mut bss_entry = elf.clone();
        bss_entry[24..32].copy_from_slice(&0x10_0100u64.to_le_bytes());
        assert_eq!(
            parse_elf64_load_segments(&bss_entry),
            Err(SyscallError::ENOEXEC)
        );

        // 3. Entry in non-executable (no PF_X) segment must be rejected.
        let mut nx_entry = elf.clone();
        nx_entry[24..32].copy_from_slice(&0x20_0100u64.to_le_bytes());
        assert_eq!(
            parse_elf64_load_segments(&nx_entry),
            Err(SyscallError::ENOEXEC)
        );

        // 4. Non-identity-mapped ELF (p_vaddr != p_paddr or high-half VA) must
        //    be rejected before installation.
        let mut relocated = elf.clone();
        relocated[ph0 + 16..ph0 + 24].copy_from_slice(&0x40_0000u64.to_le_bytes());
        relocated[24..32].copy_from_slice(&0x40_0008u64.to_le_bytes());
        assert_eq!(
            parse_elf64_load_segments(&relocated),
            Err(SyscallError::ENOEXEC)
        );
        let mut high_half = elf.clone();
        high_half[ph0 + 16..ph0 + 24].copy_from_slice(&0xffff_ffff_8010_0000u64.to_le_bytes());
        high_half[24..32].copy_from_slice(&0xffff_ffff_8010_0008u64.to_le_bytes());
        assert_eq!(
            parse_elf64_load_segments(&high_half),
            Err(SyscallError::ENOEXEC)
        );

        // 5. Dynamically linked ELF requesting PT_INTERP must be rejected with ENOEXEC.
        let mut interp_elf = elf.clone();
        interp_elf[ph1..ph1 + 4].copy_from_slice(&3u32.to_le_bytes()); // PT_INTERP
        assert_eq!(
            parse_elf64_load_segments(&interp_elf),
            Err(SyscallError::ENOEXEC)
        );

        // 6. Header-only ELF (e_phnum == 0) must be rejected with ENOEXEC.
        let mut hdr_only = [0u8; 64];
        hdr_only[0..4].copy_from_slice(b"\x7fELF");
        hdr_only[4] = 2;
        hdr_only[5] = 1;
        hdr_only[6] = 1;
        hdr_only[16..18].copy_from_slice(&2u16.to_le_bytes());
        hdr_only[18..20].copy_from_slice(&62u16.to_le_bytes());
        hdr_only[24..32].copy_from_slice(&0x10_0000u64.to_le_bytes());
        assert_eq!(
            parse_elf64_load_segments(&hdr_only),
            Err(SyscallError::ENOEXEC)
        );
    }

    #[test]
    fn kexec_rollback_preserves_concurrent_unload_and_pre_handoff_ordering() {
        let _serial = KEXEC_TEST_LOCK.lock();
        static PRE_HANDOFF_CALLED: AtomicBool = AtomicBool::new(false);
        fn mark_pre_handoff() {
            PRE_HANDOFF_CALLED.store(true, Ordering::SeqCst);
        }

        // Generation-guarded rollback: concurrent unload bumps generation and
        // prevents stale rollback from resurrecting an unloaded image.
        let slot: Mutex<Option<StagedKexecImage>> = Mutex::new(None);
        let loaded = AtomicBool::new(false);
        let gen = AtomicU64::new(7);
        let img = StagedKexecImage {
            entry: 0x20_0000,
            boot_params_phys: 0,
            on_crash: false,
            preserve_context: false,
            segments: alloc::vec![StagedSegment {
                mem: 0x20_0000,
                memsz: 4096,
                data: alloc::vec![1u8; 16],
            }],
            cmdline: String::new(),
            initrd_bytes: 0,
        };

        // Unchanged generation restores the image.
        assert!(try_restore_slot_if_unchanged(
            &slot,
            &loaded,
            &gen,
            7,
            img.clone()
        ));
        assert!(loaded.load(Ordering::Acquire));
        assert!(slot.lock().is_some());

        // Simulate taking image at gen 7, followed by a concurrent unload bumping gen to 8.
        let taken = slot.lock().take().unwrap();
        loaded.store(false, Ordering::Release);
        bump_slot_generation(&gen);
        assert!(!try_restore_slot_if_unchanged(
            &slot, &loaded, &gen, 7, taken
        ));
        assert!(!loaded.load(Ordering::Acquire));
        assert!(slot.lock().is_none());

        // Pre-handoff callback must NOT run if execution validation fails.
        PRE_HANDOFF_CALLED.store(false, Ordering::SeqCst);
        install_image(StagedKexecImage {
            entry: 0, // invalid entry
            ..img.clone()
        });
        assert_eq!(
            machine_kexec_with_pre_handoff(false, Some(mark_pre_handoff)),
            Err(SyscallError::EINVAL)
        );
        assert!(
            !PRE_HANDOFF_CALLED.load(Ordering::SeqCst),
            "pre_handoff must not run when kexec preparation fails"
        );

        // Pre-handoff callback runs once validation succeeds.
        install_image(img);
        assert_eq!(
            machine_kexec_with_pre_handoff(false, Some(mark_pre_handoff)),
            Ok(())
        );
        assert!(PRE_HANDOFF_CALLED.load(Ordering::SeqCst));
        unload_image(false);
    }

    #[test]
    fn kexec_bzimage_parses_payload_builds_boot_params_and_rejects_malformed() {
        let make_bzimage = |setup_sects: u8,
                            version: u16,
                            loadflags: u8,
                            xloadflags: u16,
                            relocatable: u8,
                            pref_addr: u64,
                            init_size: u32,
                            payload_len: usize|
         -> Vec<u8> {
            let sects = if setup_sects == 0 {
                4usize
            } else {
                setup_sects as usize
            };
            let payload_off = (sects + 1) * 512;
            let mut img = alloc::vec![0u8; payload_off + payload_len];
            img[BP_OFF_SETUP_SECTS] = setup_sects;
            let syssize_paras = payload_len.div_ceil(16) as u32;
            img[BP_OFF_SYSSIZE..BP_OFF_SYSSIZE + 4].copy_from_slice(&syssize_paras.to_le_bytes());
            img[BP_OFF_BOOT_FLAG..BP_OFF_BOOT_FLAG + 2]
                .copy_from_slice(&BZIMAGE_BOOT_FLAG_MAGIC.to_le_bytes());
            img[BP_OFF_JUMP] = 0xeb;
            img[BP_OFF_JUMP + 1] = 0x66; // hdr_end = 0x268 (covers init_size at 0x260..0x264)
            img[BP_OFF_HDR_MAGIC..BP_OFF_HDR_MAGIC + 4].copy_from_slice(b"HdrS");
            img[BP_OFF_VERSION..BP_OFF_VERSION + 2].copy_from_slice(&version.to_le_bytes());
            img[BP_OFF_LOADFLAGS] = loadflags;
            img[BP_OFF_CODE32_START..BP_OFF_CODE32_START + 4]
                .copy_from_slice(&0x0010_0000u32.to_le_bytes());
            img[BP_OFF_INITRD_ADDR_MAX..BP_OFF_INITRD_ADDR_MAX + 4]
                .copy_from_slice(&0x37ff_ffffu32.to_le_bytes());
            img[BP_OFF_KERNEL_ALIGNMENT..BP_OFF_KERNEL_ALIGNMENT + 4]
                .copy_from_slice(&0x0020_0000u32.to_le_bytes());
            img[BP_OFF_RELOCATABLE] = relocatable;
            img[BP_OFF_XLOADFLAGS..BP_OFF_XLOADFLAGS + 2]
                .copy_from_slice(&xloadflags.to_le_bytes());
            img[BP_OFF_CMDLINE_SIZE..BP_OFF_CMDLINE_SIZE + 4]
                .copy_from_slice(&2048u32.to_le_bytes());
            img[BP_OFF_PREF_ADDRESS..BP_OFF_PREF_ADDRESS + 8]
                .copy_from_slice(&pref_addr.to_le_bytes());
            img[BP_OFF_INIT_SIZE..BP_OFF_INIT_SIZE + 4].copy_from_slice(&init_size.to_le_bytes());
            for (i, b) in img[payload_off..].iter_mut().enumerate() {
                *b = ((i * 7 + 3) & 0xff) as u8;
            }
            img
        };

        // 1. Valid relocatable 64-bit bzImage (protocol 2.12) with initrd + cmdline + E820 spans.
        let ram_spans = [
            (0x0010_0000u64, 0x0400_0000u64),
            (0x1_0000_0000u64, 0x1_4000_0000u64),
        ];
        let bz = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH | BZIMAGE_LOADFLAG_CAN_USE_HEAP,
            BZIMAGE_XLF_KERNEL_64,
            1,
            0x0100_0000,
            0x0001_0000,
            0x3000,
        );
        let initrd = alloc::vec![0x5au8; 5000];
        let cmdline = "console=ttyS0 root=/dev/vda1 quiet";
        let test_rsdp = 0x0000_0000_7ff8_1000u64;
        let parsed = parse_bzimage_load_segments_with_ram_and_rsdp(
            &bz, &initrd, cmdline, &ram_spans, test_rsdp,
        )
        .unwrap();
        assert_eq!(parsed.kernel_phys, 0x0100_0000);
        assert_eq!(parsed.entry as u64, 0x0100_0000 + BZIMAGE_ENTRY_64_OFFSET);
        assert_eq!(parsed.segments.len(), 4);
        assert_eq!(parsed.segments[0].memsz, 0x0001_0000);
        assert_eq!(parsed.segments[0].data.len(), 0x3000);
        assert_eq!(parsed.boot_params_phys & 0xfff, 0);
        assert_ne!(parsed.cmdline_phys, 0);
        assert_ne!(parsed.initrd_phys, 0);

        // Verify boot_params fields (acpi_rsdp_addr, type_of_loader, loadflags, initrd, cmdline, e820_table).
        let bp = &parsed.segments[1].data;
        assert_eq!(bp.len(), BOOT_PARAMS_SIZE);
        assert_eq!(
            u64::from_le_bytes(
                bp[BP_OFF_ACPI_RSDP_ADDR..BP_OFF_ACPI_RSDP_ADDR + 8]
                    .try_into()
                    .unwrap()
            ),
            test_rsdp
        );
        assert_eq!(bp[BP_OFF_TYPE_OF_LOADER], BZIMAGE_TYPE_OF_LOADER_KEXEC);
        assert_eq!(bp[BP_OFF_LOADFLAGS] & BZIMAGE_LOADFLAG_LOADED_HIGH, 1);
        assert_eq!(bp[BP_OFF_LOADFLAGS] & BZIMAGE_LOADFLAG_CAN_USE_HEAP, 0);
        assert_eq!(
            u32::from_le_bytes(
                bp[BP_OFF_RAMDISK_IMAGE..BP_OFF_RAMDISK_IMAGE + 4]
                    .try_into()
                    .unwrap()
            ) as u64,
            parsed.initrd_phys
        );
        assert_eq!(
            u32::from_le_bytes(
                bp[BP_OFF_RAMDISK_SIZE..BP_OFF_RAMDISK_SIZE + 4]
                    .try_into()
                    .unwrap()
            ) as usize,
            initrd.len()
        );
        assert_eq!(
            u32::from_le_bytes(
                bp[BP_OFF_CMDLINE_PTR..BP_OFF_CMDLINE_PTR + 4]
                    .try_into()
                    .unwrap()
            ) as u64,
            parsed.cmdline_phys
        );
        assert_eq!(bp[BP_OFF_E820_ENTRIES], 2);
        let e0_addr = u64::from_le_bytes(
            bp[BP_OFF_E820_TABLE..BP_OFF_E820_TABLE + 8]
                .try_into()
                .unwrap(),
        );
        let e0_size = u64::from_le_bytes(
            bp[BP_OFF_E820_TABLE + 8..BP_OFF_E820_TABLE + 16]
                .try_into()
                .unwrap(),
        );
        let e0_type = u32::from_le_bytes(
            bp[BP_OFF_E820_TABLE + 16..BP_OFF_E820_TABLE + 20]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            (e0_addr, e0_size, e0_type),
            (0x0010_0000, 0x03f0_0000, E820_TYPE_RAM)
        );

        // Execution validation must accept the staged image and reject an unmapped boot_params_phys.
        let staged_img = StagedKexecImage {
            entry: parsed.entry,
            boot_params_phys: parsed.boot_params_phys,
            on_crash: false,
            preserve_context: false,
            segments: parsed.segments.clone(),
            cmdline: String::from(cmdline),
            initrd_bytes: initrd.len(),
        };
        assert!(validate_image_for_execution(&staged_img).is_ok());
        assert_eq!(
            validate_image_for_execution(&StagedKexecImage {
                boot_params_phys: 0x0300_0000,
                ..staged_img
            }),
            Err(SyscallError::EINVAL)
        );

        // 2. Above-4 GiB loading populates ext_ramdisk_image and ext_cmd_line_ptr.
        let high_only_ram = [(0x1_0000_0000u64, 0x1_1000_0000u64)];
        let bz_above_4g = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            BZIMAGE_XLF_KERNEL_64 | BZIMAGE_XLF_CAN_BE_LOADED_ABOVE_4G,
            1,
            0x0100_0000,
            0x4000,
            0x2000,
        );
        let parsed_hi =
            parse_bzimage_load_segments_with_ram(&bz_above_4g, &initrd, cmdline, &high_only_ram)
                .unwrap();
        assert!(parsed_hi.kernel_phys >= FOUR_GIB);
        assert!(parsed_hi.boot_params_phys >= FOUR_GIB);
        let bp_hi = &parsed_hi.segments[1].data;
        assert_eq!(
            u32::from_le_bytes(
                bp_hi[BP_OFF_EXT_RAMDISK_IMAGE..BP_OFF_EXT_RAMDISK_IMAGE + 4]
                    .try_into()
                    .unwrap()
            ),
            (parsed_hi.initrd_phys >> 32) as u32
        );
        assert_eq!(
            u32::from_le_bytes(
                bp_hi[BP_OFF_EXT_CMDLINE_PTR..BP_OFF_EXT_CMDLINE_PTR + 4]
                    .try_into()
                    .unwrap()
            ),
            (parsed_hi.cmdline_phys >> 32) as u32
        );
        // Single-span RAM map must still emit >= 2 sorted E820 entries (reserved + RAM)
        // so Linux's `append_e820_table` accepts it.
        assert_eq!(bp_hi[BP_OFF_E820_ENTRIES], 2);
        let r0_type = u32::from_le_bytes(
            bp_hi[BP_OFF_E820_TABLE + 16..BP_OFF_E820_TABLE + 20]
                .try_into()
                .unwrap(),
        );
        let r1_type = u32::from_le_bytes(
            bp_hi[BP_OFF_E820_TABLE + 36..BP_OFF_E820_TABLE + 40]
                .try_into()
                .unwrap(),
        );
        assert_eq!((r0_type, r1_type), (E820_TYPE_RESERVED, E820_TYPE_RAM));

        // Relocatable fallback must never place the kernel below `pref_address`
        // (Linux `startup_64` clamps upward to LOAD_PHYSICAL_ADDR).
        let below_pref_only = [(0x0010_0000u64, 0x00ff_0000u64)];
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&bz, &[], "", &below_pref_only),
            Err(SyscallError::ENOMEM)
        ));

        // 3. Reject malformed/unsupported bzImages cleanly.
        // Missing XLF_KERNEL_64 on v2.12+.
        let no_64 = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            0,
            1,
            0x0100_0000,
            0x4000,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&no_64, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Protocol too old (< 2.12, where XLF_KERNEL_64 is undefined).
        let old_proto = make_bzimage(
            4,
            0x020b,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            0,
            1,
            0x0100_0000,
            0x4000,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&old_proto, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Legacy zImage (LOADED_HIGH clear).
        let legacy_z = make_bzimage(
            4,
            0x020c,
            0,
            BZIMAGE_XLF_KERNEL_64,
            1,
            0x0100_0000,
            0x4000,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&legacy_z, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Truncated payload (<= 0x200 bytes cannot contain 64-bit entry).
        let trunc = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            BZIMAGE_XLF_KERNEL_64,
            1,
            0x0100_0000,
            0x4000,
            0x200,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&trunc, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Non-relocatable bzImage whose preferred load address is not in usable RAM.
        let non_reloc = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            BZIMAGE_XLF_KERNEL_64,
            0,
            0x2000_0000,
            0x4000,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&non_reloc, &[], "", &ram_spans),
            Err(SyscallError::ENOMEM)
        ));
        // Truncated mid-payload (file shorter than `syssize * 16` paragraphs).
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&bz[..bz.len() - 512], &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Zero syssize rejected with ENOEXEC.
        let mut zero_syssize = bz.clone();
        zero_syssize[BP_OFF_SYSSIZE..BP_OFF_SYSSIZE + 4].fill(0);
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&zero_syssize, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Setup header too short to cover `init_size` (0x260..0x264).
        let mut short_hdr = bz.clone();
        short_hdr[BP_OFF_JUMP + 1] = 0x3a; // hdr_end = 0x23c
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&short_hdr, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Zero or undersized `init_size` rejected with ENOEXEC.
        let zero_init_size = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            BZIMAGE_XLF_KERNEL_64,
            1,
            0x0100_0000,
            0,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&zero_init_size, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        let small_init_size = make_bzimage(
            4,
            0x020c,
            BZIMAGE_LOADFLAG_LOADED_HIGH,
            BZIMAGE_XLF_KERNEL_64,
            1,
            0x0100_0000,
            0x1000,
            0x2000,
        );
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&small_init_size, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Low-memory trampoline BDA bound & RAM availability helpers.
        assert_eq!(bzimage_bios_start_from_bda(0, 0), BZIMAGE_BIOS_START_MAX);
        assert_eq!(bzimage_bios_start_from_bda(0x9fc0, 640), 0x9f000);
        assert_eq!(bzimage_bios_start_from_bda(0x6000, 636), 0x60000);
        assert_eq!(bzimage_bios_start_from_bda(0x4000, 512), 0x80000);
        assert!(has_bzimage_low_trampoline_ram(
            &[(0x0, 0x9f000), (0x0010_0000, 0x0400_0000)],
            0x9f000
        ));
        assert!(!has_bzimage_low_trampoline_ram(
            &[(0x0010_0000, 0x0400_0000)],
            0x9f000
        ));
        assert!(!has_bzimage_low_trampoline_ram(
            &[(0x0, 0x6000), (0x0010_0000, 0x0400_0000)],
            0x9f000
        ));
        assert!(!has_bzimage_low_trampoline_ram(
            &[(0x70000, 0x9f000), (0x0010_0000, 0x0400_0000)],
            0x60000
        ));
        // Zero kernel_alignment on a relocatable image must be rejected
        // (Linux `startup_64` decrements EAX, turning 0 into 0xffffffff).
        let mut zero_align_reloc = bz.clone();
        zero_align_reloc[BP_OFF_KERNEL_ALIGNMENT..BP_OFF_KERNEL_ALIGNMENT + 4].fill(0);
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&zero_align_reloc, &[], "", &ram_spans),
            Err(SyscallError::ENOEXEC)
        ));
        // Typed firmware E820 map preserves ACPI Reclaim & ACPI NVS ranges while
        // still placing segments strictly in writable `ram_spans`.
        let typed_e820 = [
            (0x0010_0000u64, 0x0400_0000u64, E820_TYPE_RAM),
            (0x0400_0000u64, 0x0401_0000u64, E820_TYPE_ACPI),
            (0x0401_0000u64, 0x0403_0000u64, E820_TYPE_NVS),
        ];
        let parsed_e820 = parse_bzimage_load_segments_with_platform(
            &bz,
            &[],
            "",
            &[(0x0010_0000u64, 0x0400_0000u64)],
            &typed_e820,
            test_rsdp,
        )
        .unwrap();
        let bp_e820 = &parsed_e820.segments[1].data;
        assert_eq!(bp_e820[BP_OFF_E820_ENTRIES], 3);
        let t1 = u32::from_le_bytes(
            bp_e820[BP_OFF_E820_TABLE + 36..BP_OFF_E820_TABLE + 40]
                .try_into()
                .unwrap(),
        );
        let t2 = u32::from_le_bytes(
            bp_e820[BP_OFF_E820_TABLE + 56..BP_OFF_E820_TABLE + 60]
                .try_into()
                .unwrap(),
        );
        assert_eq!((t1, t2), (E820_TYPE_ACPI, E820_TYPE_NVS));
        // Interior NUL or oversized cmdline rejected with EINVAL; exact `cmdline_size`
        // bytes (excluding NUL) is accepted per Linux boot protocol.
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&bz, &[], "abc\0def", &ram_spans),
            Err(SyscallError::EINVAL)
        ));
        let exact_cmd = "a".repeat(2048);
        assert!(parse_bzimage_load_segments_with_ram(&bz, &[], &exact_cmd, &ram_spans).is_ok());
        let long_cmd = "a".repeat(2049);
        assert!(matches!(
            parse_bzimage_load_segments_with_ram(&bz, &[], &long_cmd, &ram_spans),
            Err(SyscallError::EINVAL)
        ));
    }
}
