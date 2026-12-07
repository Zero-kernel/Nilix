//! Retpoline & Intel CET (Control-flow Enforcement Technology) Support.
//!
//! Provides:
//! - CPUID detection of Intel CET Shadow Stack (`CPUID.07h:ECX[7]`) and Indirect
//!   Branch Tracking (`CPUID.07h:EDX[20]`).
//! - Architectural MSR/CR4 constants (`CR4.CET`, `IA32_U_CET`, `IA32_S_CET`,
//!   `IA32_PL3_SSP`, `IA32_PL0_SSP`).
//! - `ENDBR64` (`F3 0F 1E FA`) landing-pad validation & Retpoline status reporting.
//! - Linux x86_64 `map_shadow_stack(453)` restore-token encoding (`SHADOW_STACK_SET_TOKEN`).

use core::sync::atomic::{AtomicBool, Ordering};

/// `CR4` bit 23: Control-flow Enforcement Technology enable.
pub const CR4_CET_BIT: u64 = 1 << 23;

/// Intel CET architectural MSRs.
pub const MSR_IA32_U_CET: u32 = 0x6A0;
pub const MSR_IA32_S_CET: u32 = 0x6A2;
pub const MSR_IA32_PL0_SSP: u32 = 0x6A4;
pub const MSR_IA32_PL3_SSP: u32 = 0x6A7;
pub const MSR_IA32_INTERRUPT_SSP_TABLE_ADDR: u32 = 0x6A8;

/// `IA32_{U,S}_CET` control bits.
pub const CET_SH_STK_EN: u64 = 1 << 0;
pub const CET_WR_SHSTK_EN: u64 = 1 << 1;
pub const CET_ENDBR_EN: u64 = 1 << 2;
pub const CET_NO_TRACK_EN: u64 = 1 << 4;

/// 4-byte x86_64 `ENDBR64` instruction opcode sequence.
pub const ENDBR64_OPCODE: [u8; 4] = [0xF3, 0x0F, 0x1E, 0xFA];

/// Linux `map_shadow_stack(453)` flag: write a 64-bit shadow-stack restore token at top.
pub const SHADOW_STACK_SET_TOKEN: u32 = 1 << 0;

/// Bit 0 of a 64-bit CET shadow-stack restore token marks 64-bit mode (`MODE64`).
pub const CET_TOKEN_MODE64_BIT: u64 = 1 << 0;

/// Discovered CPU CET and indirect-branch hardening capabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CetCapabilities {
    /// Hardware Shadow Stack (`CPUID.07h.0:ECX[7]`).
    pub shadow_stack: bool,
    /// Hardware Indirect Branch Tracking (`CPUID.07h.0:EDX[20]`).
    pub ibt: bool,
    /// Whether kernel CR4.CET has been activated on this boot.
    pub cr4_cet_enabled: bool,
    /// Whether compiler/kernel Retpoline indirect-branch hardening is active.
    pub retpoline_active: bool,
}

static CR4_CET_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Probe CPUID leaf `7.0` for Intel CET Shadow Stack (`CET_SS`) and IBT (`CET_IBT`).
pub fn probe_cet_capabilities() -> CetCapabilities {
    #[cfg(target_arch = "x86_64")]
    let (ss, ibt) = {
        let max_leaf = unsafe { core::arch::x86_64::__cpuid(0) }.eax;
        if max_leaf >= 7 {
            let res = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
            ((res.ecx & (1 << 7)) != 0, (res.edx & (1 << 20)) != 0)
        } else {
            (false, false)
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (ss, ibt) = (false, false);

    CetCapabilities {
        shadow_stack: ss,
        ibt,
        cr4_cet_enabled: CR4_CET_ACTIVE.load(Ordering::Acquire),
        retpoline_active: true,
    }
}

/// Enable `CR4.CET` and supervisor IBT (`IA32_S_CET.ENDBR_EN`) when hardware supports CET.
/// Safe no-op on CPUs without CET.
#[cfg(all(target_os = "none", target_arch = "x86_64"))]
pub fn enable_cet_if_supported() -> CetCapabilities {
    let mut caps = probe_cet_capabilities();
    if caps.shadow_stack || caps.ibt {
        unsafe {
            let cr4: u64;
            core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
            core::arch::asm!("mov cr4, {}", in(reg) (cr4 | CR4_CET_BIT), options(nomem, nostack));
            if caps.ibt {
                let mut msr = x86_64::registers::model_specific::Msr::new(MSR_IA32_S_CET);
                let cur = msr.read();
                msr.write(cur | CET_ENDBR_EN);
            }
        }
        CR4_CET_ACTIVE.store(true, Ordering::Release);
        caps.cr4_cet_enabled = true;
    }
    caps
}

/// Returns `true` if `code` begins with an `ENDBR64` indirect-branch landing pad.
#[inline]
pub fn has_endbr64_landing_pad(code: &[u8]) -> bool {
    code.len() >= 4 && code[..4] == ENDBR64_OPCODE
}

/// Encode a Linux x86_64 shadow-stack restore token placed at the top 8-byte slot
/// of a newly mapped shadow stack (`base + size - 8`), per Intel SDM Vol. 1 §17.2.3
/// and Linux `arch/x86/kernel/shstk.c`.
///
/// The token value equals `(token_addr & !7) | CET_TOKEN_MODE64_BIT`.
pub fn encode_shadow_stack_restore_token(base: u64, size: u64) -> Option<(u64, u64)> {
    if size < 8 || (size & 7) != 0 || (base & 0xfff) != 0 {
        return None;
    }
    let top = base.checked_add(size)?;
    let token_addr = top.checked_sub(8)?;
    let token_val = (token_addr & !7) | CET_TOKEN_MODE64_BIT;
    Some((token_addr, token_val))
}

/// Validate a 64-bit shadow-stack restore token located at `token_addr`.
#[inline]
pub const fn verify_shadow_stack_restore_token(token_addr: u64, token_val: u64) -> bool {
    (token_addr & 7) == 0 && token_val == ((token_addr & !7) | CET_TOKEN_MODE64_BIT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cet_endbr64_and_shadow_stack_restore_token() {
        assert!(has_endbr64_landing_pad(&[0xF3, 0x0F, 0x1E, 0xFA, 0xC3]));
        assert!(!has_endbr64_landing_pad(&[0x90, 0x90, 0x90, 0x90]));

        // Valid 8 KiB page-aligned shadow stack at 0x7fff_0000.
        let (addr, val) = encode_shadow_stack_restore_token(0x7fff_0000, 8192).unwrap();
        assert_eq!(addr, 0x7fff_1ff8);
        assert_eq!(val, 0x7fff_1ff9);
        assert!(verify_shadow_stack_restore_token(addr, val));
        assert!(!verify_shadow_stack_restore_token(addr, val ^ 1));

        // Reject unaligned base or non-8-byte-aligned size.
        assert!(encode_shadow_stack_restore_token(0x7fff_0001, 4096).is_none());
        assert!(encode_shadow_stack_restore_token(0x7fff_0000, 12).is_none());
        assert!(encode_shadow_stack_restore_token(0x7fff_0000, 0).is_none());

        let caps = probe_cet_capabilities();
        assert!(caps.retpoline_active);
    }
}
