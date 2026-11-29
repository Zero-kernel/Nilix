//! N3.5: Extended FPU/SIMD state (`XSAVE`/`XSAVEOPT`/`XRSTOR`) with transparent
//! `FXSAVE`/`FXRSTOR` fallback.
//!
//! Layout of the 64-byte-aligned 832-byte (`0x340`) save buffer:
//! - `[0..512)`   : Legacy FXSAVE area (FCW, FSW, MXCSR, x87/MMX, XMM0..XMM15)
//! - `[512..576)` : 64-byte XSAVE header (`xstate_bv` at +512, `xcomp_bv` at +520,
//!                  reserved zeros at +528..+576)
//! - `[576..832)` : 256-byte AVX `YMM_Hi128` (`YMM0H..YMM15H`)
//!
//! Supported `XCR0` components are bounded to `x87 (bit 0) | SSE (bit 1) | AVX (bit 2)`
//! (`0x7`), which covers x87, SSE..SSE4.2, AVX, and AVX2 (including glibc AVX2 IFUNCs)
//! with zero heap allocation and deterministic 64-byte alignment across `Context`,
//! per-CPU IRQ buffers, syscall kernel stacks, and `rt_sigframe`.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Legacy FXSAVE area size in bytes (512).
pub const FXSAVE_LEGACY_SIZE: usize = 512;

/// Byte offset of the 64-byte XSAVE header within the extended save area.
pub const XSAVE_HEADER_OFFSET: usize = 512;

/// Byte size of the XSAVE header (64 bytes).
pub const XSAVE_HEADER_SIZE: usize = 64;

/// Byte offset of the 256-byte AVX `YMM_Hi128` component within the save area.
pub const XSAVE_YMM_HI_OFFSET: usize = 576;

/// Byte size of the AVX `YMM_Hi128` component (16 x 16 bytes).
pub const XSAVE_YMM_HI_SIZE: usize = 256;

/// Total size of the unified 64-byte-aligned FPU/XSAVE save area:
/// 512 (legacy) + 64 (XSAVE header) + 256 (YMM_Hi128) = 832 bytes (`13 * 64`).
pub const FPU_STATE_SIZE: usize = FXSAVE_LEGACY_SIZE + XSAVE_HEADER_SIZE + XSAVE_YMM_HI_SIZE;

const _: () = {
    assert!(FPU_STATE_SIZE == 832);
    assert!(FPU_STATE_SIZE % 64 == 0);
};

/// `XCR0` feature bits supported by this kernel.
pub const XCR0_X87: u64 = 1 << 0;
pub const XCR0_SSE: u64 = 1 << 1;
pub const XCR0_AVX: u64 = 1 << 2;
pub const XCR0_SUPPORTED_MASK: u64 = XCR0_X87 | XCR0_SSE | XCR0_AVX;

/// Linux x86-64 `struct _fpx_sw_bytes` magic indicating a valid XSAVE extended frame.
pub const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
/// Byte offset of `sw_reserved` (`struct _fpx_sw_bytes`, 48 bytes) inside legacy FXSAVE.
pub const FXSAVE_SW_RESERVED_OFFSET: usize = 464;

/// Safe architectural subset of Linux x86-64 `AT_HWCAP` (`CPUID.01H:EDX` bits):
/// FPU(0), TSC(4), CX8(8), CMOV(15), MMX(23), FXSR(24), SSE(25), SSE2(26).
pub const SAFE_AT_HWCAP_MASK: u64 =
    (1 << 0) | (1 << 4) | (1 << 8) | (1 << 15) | (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26);

/// Active `XCR0` mask (`0` when XSAVE is unavailable and kernel uses legacy FXSAVE).
///
/// Exported as a `#[no_mangle]` 32-bit symbol (`NILIX_FPU_XCR0_LO`) so naked
/// assembly (`arch/syscall.rs`, `arch/context_switch.rs`) can read it with a
/// single RIP-relative `mov eax, dword ptr [rip + ...]` without clobbering
/// extra registers or touching the stack.
#[no_mangle]
pub static NILIX_FPU_XCR0_LO: AtomicU32 = AtomicU32::new(0);

static FPU_XSAVEOPT_ENABLED: AtomicBool = AtomicBool::new(false);
static FPU_AT_HWCAP: AtomicU64 = AtomicU64::new(0);

/// Publish BSP-probed XSAVE/XSAVEOPT/AT_HWCAP capabilities during early boot.
///
/// Called once from `arch::context_switch::init_fpu()`.
pub fn publish_xsave_caps(xcr0: u64, xsaveopt: bool, raw_cpuid1_edx: u64) {
    let clamped_xcr0 = (xcr0 & XCR0_SUPPORTED_MASK) as u32;
    NILIX_FPU_XCR0_LO.store(clamped_xcr0, Ordering::Release);
    FPU_XSAVEOPT_ENABLED.store(clamped_xcr0 != 0 && xsaveopt, Ordering::Release);
    FPU_AT_HWCAP.store(raw_cpuid1_edx & SAFE_AT_HWCAP_MASK, Ordering::Release);
}

/// Active `XCR0` bitmask (`0` = legacy `FXSAVE`/`FXRSTOR`, `0x3` = x87+SSE,
/// `0x7` = x87+SSE+AVX/AVX2).
#[inline]
pub fn xcr0_mask() -> u64 {
    NILIX_FPU_XCR0_LO.load(Ordering::Relaxed) as u64
}

/// True iff hardware `XSAVE`/`XRSTOR` is enabled (`CR4.OSXSAVE = 1`, `XCR0 != 0`).
#[inline]
pub fn xsave_enabled() -> bool {
    NILIX_FPU_XCR0_LO.load(Ordering::Relaxed) != 0
}

/// True iff `XSAVEOPT` is enabled alongside `XSAVE`.
#[inline]
pub fn xsaveopt_enabled() -> bool {
    FPU_XSAVEOPT_ENABLED.load(Ordering::Relaxed)
}

/// Sanitized Linux x86-64 `AT_HWCAP` value advertised in `auxv`.
#[inline]
pub fn at_hwcap() -> u64 {
    FPU_AT_HWCAP.load(Ordering::Relaxed)
}

/// Build a clean architectural default 832-byte FPU/XSAVE state buffer.
///
/// Sets `FCW = 0x037F` and `MXCSR = 0x1F80` in the legacy area and leaves the
/// 64-byte XSAVE header (`xstate_bv = 0, xcomp_bv = 0`) and AVX extension zeroed:
/// - `FXRSTOR64` restores default FCW/MXCSR and zeroed XMM0..15.
/// - `XRSTOR64` interprets `xstate_bv == 0` as architectural init state for all
///   components in `XCR0` (FCW=0x037F, MXCSR=0x1F80, XMM0..15=0, YMM0..15=0).
pub fn default_fpu_state() -> [u8; FPU_STATE_SIZE] {
    let mut area = [0u8; FPU_STATE_SIZE];
    area[0] = 0x7F;
    area[1] = 0x03;
    area[24] = 0x80;
    area[25] = 0x1F;
    area
}

/// Copy a saved FPU/XSAVE image into a freshly default-initialized destination
/// (`default_fpu_state()`), skipping untouched XSAVE components.
///
/// Returns `true` if non-default state was copied (caller should mark `fpu_used`),
/// or `false` when XSAVE reports architectural init state (`xstate_bv == 0`) and
/// the default destination is already exact.
#[inline]
pub fn copy_fpu_state_into_default(
    dst: &mut [u8; FPU_STATE_SIZE],
    src: &[u8; FPU_STATE_SIZE],
) -> bool {
    if xsave_enabled() {
        let mut bv_bytes = [0u8; 8];
        bv_bytes.copy_from_slice(&src[XSAVE_HEADER_OFFSET..XSAVE_HEADER_OFFSET + 8]);
        let xstate_bv = u64::from_le_bytes(bv_bytes);
        if xstate_bv == 0 {
            return false;
        }
        let copy_len = if (xstate_bv & XCR0_AVX) != 0 {
            FPU_STATE_SIZE
        } else {
            XSAVE_YMM_HI_OFFSET
        };
        dst[..copy_len].copy_from_slice(&src[..copy_len]);
        true
    } else {
        dst[..FXSAVE_LEGACY_SIZE].copy_from_slice(&src[..FXSAVE_LEGACY_SIZE]);
        true
    }
}

/// Save live hardware FPU/SIMD/AVX state into a 64-byte-aligned 832-byte kernel
/// stack frame on syscall entry (`arch::syscall::syscall_entry_stub`).
///
/// Unlike [`save_fpu_state`], this helper explicitly zeroes the 64-byte XSAVE
/// header (`[512..576)`) and uses `xsave64` (never `xsaveopt64`) because the
/// target buffer lives on a reusable kernel stack whose header may hold stack
/// residue and whose address may have been overwritten by an intervening IRQ.
///
/// # Safety
/// `ptr` must point to a writable, 64-byte-aligned 832-byte buffer.
#[inline]
pub unsafe fn save_fpu_state_syscall(ptr: *mut u8) {
    debug_assert_eq!(ptr as usize & 63, 0, "FPU save buffer must be 64B-aligned");
    let xcr0_lo = NILIX_FPU_XCR0_LO.load(Ordering::Relaxed);
    if xcr0_lo != 0 {
        core::ptr::write_bytes(ptr.add(XSAVE_HEADER_OFFSET), 0, XSAVE_HEADER_SIZE);
        core::arch::asm!(
            "xsave64 [{ptr}]",
            ptr = in(reg) ptr,
            in("eax") xcr0_lo,
            in("edx") 0u32,
            options(nostack),
        );
    } else {
        core::arch::asm!(
            "fxsave64 [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack),
        );
    }
}

/// Save live hardware FPU/SIMD/AVX state into a 64-byte-aligned 832-byte buffer.
///
/// # Safety
/// - `ptr` must be valid for writes of `FPU_STATE_SIZE` (832) bytes and 64-byte aligned.
/// - `CR0.TS` must be 0 when invoked.
/// - When `xsaveopt_enabled()` is true, `ptr` should already have a clean/zeroed
///   XSAVE header `[520..576)` (true for `Context::fx` and `IrqFpuSaveArea`).
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
#[inline]
pub unsafe fn save_fpu_state(ptr: *mut u8) {
    debug_assert_eq!(
        (ptr as usize) & 63,
        0,
        "FPU save buffer must be 64B aligned"
    );
    let xcr0 = NILIX_FPU_XCR0_LO.load(Ordering::Relaxed);
    if xcr0 != 0 {
        if FPU_XSAVEOPT_ENABLED.load(Ordering::Relaxed) {
            core::arch::asm!(
                "xsaveopt64 [{ptr}]",
                ptr = in(reg) ptr,
                in("eax") xcr0,
                in("edx") 0u32,
                options(nostack)
            );
        } else {
            core::arch::asm!(
                "xsave64 [{ptr}]",
                ptr = in(reg) ptr,
                in("eax") xcr0,
                in("edx") 0u32,
                options(nostack)
            );
        }
    } else {
        core::arch::asm!(
            "fxsave64 [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack)
        );
    }
}

/// Hosted stub for `save_fpu_state`.
#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
#[inline]
pub unsafe fn save_fpu_state(_ptr: *mut u8) {}

/// Restore hardware FPU/SIMD/AVX state from a 64-byte-aligned 832-byte buffer.
///
/// # Safety
/// - `ptr` must be valid for reads of `FPU_STATE_SIZE` (832) bytes and 64-byte aligned.
/// - `CR0.TS` must be 0 when invoked.
/// - Untrusted buffers (e.g. from `rt_sigreturn`) MUST be sanitized first via
///   `signal_frame::sanitize_inbound_fxsave` so `xrstor64`/`fxrstor64` cannot `#GP`.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
#[inline]
pub unsafe fn restore_fpu_state(ptr: *const u8) {
    debug_assert_eq!(
        (ptr as usize) & 63,
        0,
        "FPU restore buffer must be 64B aligned"
    );
    let xcr0 = NILIX_FPU_XCR0_LO.load(Ordering::Relaxed);
    if xcr0 != 0 {
        core::arch::asm!(
            "xrstor64 [{ptr}]",
            ptr = in(reg) ptr,
            in("eax") xcr0,
            in("edx") 0u32,
            options(nostack)
        );
    } else {
        core::arch::asm!(
            "fxrstor64 [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack)
        );
    }
}

/// Hosted stub for `restore_fpu_state`.
#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
#[inline]
pub unsafe fn restore_fpu_state(_ptr: *const u8) {}

/// Pure helper validating a candidate `(cpuid_01_ecx, cpuid_0d_0_eax, cpuid_0d_0_ebx, cpuid_0d_1_eax)`
/// tuple and returning `(xcr0_to_enable, use_xsaveopt)`.
///
/// Extracted for hosted unit testing without executing privileged `XSETBV`.
pub const fn select_xsave_config(
    cpuid_01_ecx: u32,
    cpuid_0d_0_eax: u32,
    cpuid_0d_0_ebx_for_xcr0: u32,
    cpuid_0d_1_eax: u32,
) -> (u64, bool) {
    const CPUID_ECX_XSAVE: u32 = 1 << 26;
    const CPUID_ECX_AVX: u32 = 1 << 28;
    const CPUID_0D_1_EAX_XSAVEOPT: u32 = 1 << 0;

    if (cpuid_01_ecx & CPUID_ECX_XSAVE) == 0 {
        return (0, false);
    }
    let hw_xcr0 = cpuid_0d_0_eax as u64;
    if (hw_xcr0 & (XCR0_X87 | XCR0_SSE)) != (XCR0_X87 | XCR0_SSE) {
        return (0, false);
    }
    let mut xcr0 = XCR0_X87 | XCR0_SSE;
    if (cpuid_01_ecx & CPUID_ECX_AVX) != 0 && (hw_xcr0 & XCR0_AVX) != 0 {
        xcr0 |= XCR0_AVX;
    }
    // Fail-safe: require the hardware-reported save size to fit inside our
    // 832-byte static save buffer (576 for x87+SSE, 832 for x87+SSE+AVX).
    if cpuid_0d_0_ebx_for_xcr0 == 0 || (cpuid_0d_0_ebx_for_xcr0 as usize) > FPU_STATE_SIZE {
        return (0, false);
    }
    let use_xsaveopt = (cpuid_0d_1_eax & CPUID_0D_1_EAX_XSAVEOPT) != 0;
    (xcr0, use_xsaveopt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n3_5_xsave_config_and_default_state_contract() {
        // 1. CPU without XSAVE -> legacy FXSAVE fallback.
        assert_eq!(select_xsave_config(0, 0x7, 832, 1), (0, false));

        // 2. XSAVE + SSE only (no AVX) -> XCR0=0x3, XSAVEOPT enabled.
        let ecx_xsave = 1 << 26;
        assert_eq!(select_xsave_config(ecx_xsave, 0x3, 576, 1), (0x3, true));

        // 3. XSAVE + AVX + XSAVEOPT -> XCR0=0x7, XSAVEOPT enabled.
        let ecx_avx = (1 << 26) | (1 << 28);
        assert_eq!(select_xsave_config(ecx_avx, 0xE7, 832, 1), (0x7, true));

        // 4. Oversized hardware save area (> 832B) fails safe to FXSAVE.
        assert_eq!(select_xsave_config(ecx_avx, 0xE7, 2688, 1), (0, false));

        // 5. Default state has FCW=0x037F, MXCSR=0x1F80, and zeroed XSAVE header/YMM tail.
        let def = default_fpu_state();
        assert_eq!(def.len(), 832);
        assert_eq!(u16::from_le_bytes([def[0], def[1]]), 0x037F);
        assert_eq!(
            u32::from_le_bytes([def[24], def[25], def[26], def[27]]),
            0x1F80
        );
        assert!(def[XSAVE_HEADER_OFFSET..].iter().all(|&b| b == 0));
    }
}
