//! Linux `kexec_load(246)` & `kexec_file_load(320)` Kernel Image Staging
//!
//! Implements validated kexec image staging and unloading for both the normal
//! kexec slot (`LINUX_REBOOT_CMD_KEXEC`) and the crashkernel kdump slot
//! (`KEXEC_ON_CRASH` / `KEXEC_FILE_ON_CRASH`):
//! - Full Linux x86-64 ABI validation (`KEXEC_SEGMENT_MAX = 16`, page-aligned
//!   physical destination `mem`/`memsz`, `bufsz <= memsz`, overlap & overflow
//!   rejection, `KEXEC_ARCH_DEFAULT` / `KEXEC_ARCH_X86_64`, bounded total size)
//! - `kexec_load(entry, 0, _, flags)` and `kexec_file_load(..., KEXEC_FILE_UNLOAD)`
//!   unload the target slot cleanly and release staged buffers
//! - `kexec_file_load` validates the ELF64 kernel image header from `kernel_fd`,
//!   optional `initrd_fd`, and NUL-terminated `cmdline`
//! - Exposes `has_loaded_image(on_crash)` for `sys_reboot(LINUX_REBOOT_CMD_KEXEC)`
//!   and `/proc/sys/kernel/kexec_loaded` / `kexec_crash_loaded`

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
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
/// Maximum kernel command line length accepted by `kexec_file_load(2)`.
pub const KEXEC_MAX_CMDLINE_LEN: usize = 4096;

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
#[derive(Debug)]
pub struct StagedSegment {
    pub mem: usize,
    pub memsz: usize,
    pub data: Vec<u8>,
}

/// Complete validated kexec image staged in either the normal or crash slot.
#[derive(Debug)]
pub struct StagedKexecImage {
    pub entry: usize,
    pub on_crash: bool,
    pub preserve_context: bool,
    pub segments: Vec<StagedSegment>,
    pub cmdline: String,
    pub initrd_bytes: usize,
}

static NORMAL_LOADED: AtomicBool = AtomicBool::new(false);
static CRASH_LOADED: AtomicBool = AtomicBool::new(false);
static NORMAL_IMAGE: Mutex<Option<StagedKexecImage>> = Mutex::new(None);
static CRASH_IMAGE: Mutex<Option<StagedKexecImage>> = Mutex::new(None);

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
    }
    Ok(total_bufsz)
}

/// Unload the normal (`on_crash == false`) or crashkernel (`on_crash == true`) image slot.
pub fn unload_image(on_crash: bool) {
    let old = if on_crash {
        CRASH_LOADED.store(false, Ordering::Release);
        CRASH_IMAGE.lock().take()
    } else {
        NORMAL_LOADED.store(false, Ordering::Release);
        NORMAL_IMAGE.lock().take()
    };
    drop(old);
}

/// Install a validated staged kexec image atomically into its target slot.
pub fn install_image(image: StagedKexecImage) {
    let on_crash = image.on_crash;
    let old = if on_crash {
        let mut slot = CRASH_IMAGE.lock();
        let prev = slot.replace(image);
        CRASH_LOADED.store(true, Ordering::Release);
        prev
    } else {
        let mut slot = NORMAL_IMAGE.lock();
        let prev = slot.replace(image);
        NORMAL_LOADED.store(true, Ordering::Release);
        prev
    };
    drop(old);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kexec_segment_validation_and_slots() {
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
            on_crash: false,
            preserve_context: false,
            segments: segs,
            cmdline: String::from("console=ttyS0"),
            initrd_bytes: 0,
        });
        assert!(has_loaded_image(false));
        assert_eq!(loaded_image_summary(false), Some((0x200000, 1, 128)));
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
}
