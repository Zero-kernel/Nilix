//! TLB Operations Library for x86_64
//!
//! This crate provides low-level TLB invalidation primitives, including INVPCID
//! instruction support for efficient TLB management with Process Context Identifiers.
//!
//! # Architecture
//!
//! This crate is designed to be a minimal, dependency-free foundation that can be
//! used by both architecture-specific code (`arch`) and memory management (`mm`)
//! without creating cyclic dependencies.
//!
//! # INVPCID Types
//!
//! | Type | Name | Description |
//! |------|------|-------------|
//! | 0 | Individual-address | Invalidate single (PCID, linear address) |
//! | 1 | Single-context | Invalidate all mappings for one PCID |
//! | 2 | All-context | Invalidate all non-global mappings (all PCIDs) |
//! | 3 | All-context-global | Invalidate all mappings including globals |
//!
//! # Safety
//!
//! All INVPCID functions are unsafe as they directly modify CPU TLB state.
//! Callers must ensure:
//! - INVPCID is supported (check `invpcid_supported()` first)
//! - PCID values are in range 0-4095
//! - Proper memory barriers are in place

#![no_std]
#![cfg(target_arch = "x86_64")]

use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Global flag indicating INVPCID support (cached after first check).
static INVPCID_CACHED: AtomicBool = AtomicBool::new(false);
static INVPCID_CHECKED: AtomicBool = AtomicBool::new(false);
/// Sticky fail-closed latch: set if any admitted CPU lacks local CPUID INVPCID.
static INVPCID_DISALLOWED: AtomicBool = AtomicBool::new(false);

/// Architectural PCID width is 12 bits (0..=4095).  Keep the check at every
/// public wrapper rather than relying on callers to uphold an unsafe API
/// precondition; an invalid value would otherwise raise #GP in ring 0.
const MAX_PCID: u16 = 0x0fff;

/// Fixed kernel-half PCID used for KPTI dual-root address spaces when
/// [`kpti_pcid_active()`] is enabled.
///
/// Every address-space switch loads `target_kernel_cr3 | KPTI_KERNEL_PCID`
/// with `NOFLUSH=0` (flushing PCID 1) and invalidates `KPTI_USER_PCID` via
/// `invpcid_single_context(2)`, so no CPU ever retains translations for a
/// non-current address space across a context switch.
pub const KPTI_KERNEL_PCID: u16 = 1;

/// Fixed user-half PCID used for KPTI dual-root address spaces when
/// [`kpti_pcid_active()`] is enabled.
pub const KPTI_USER_PCID: u16 = 2;

/// Intel SDM Vol. 3A §4.10.4.1 CR3 bit 63 (`NOFLUSH`): when `CR4.PCIDE == 1`,
/// loading CR3 with bit 63 set suppresses TLB invalidation for the target PCID.
pub const CR3_NOFLUSH: u64 = 1u64 << 63;

/// SMP boot-time intersection state for fixed 2-PCID KPTI:
/// - `0`: uninitialized (fail-closed `false` until BSP finalizes after AP bring-up)
/// - `1`: disabled (sticky: at least one verified CPU lacked `CR4.PCIDE` or `INVPCID`)
/// - `2`: active (BSP and every admitted AP verified `CR4.PCIDE && INVPCID`)
static KPTI_PCID_STATE: AtomicU8 = AtomicU8::new(0);
static KPTI_PCID_CPU_SEEN: AtomicBool = AtomicBool::new(false);

#[inline]
pub const fn is_kpti_reserved_pcid(pcid: u16) -> bool {
    pcid == KPTI_KERNEL_PCID || pcid == KPTI_USER_PCID
}

/// Query the currently executing CPU's CPUID leaf 7 subleaf 0 EBX[10] directly
/// without consulting any global cache. Used during SMP bring-up so every
/// admitted AP verifies its own hardware INVPCID support.
#[inline]
fn detect_current_cpu_invpcid() -> bool {
    let max_leaf = unsafe { core::arch::x86_64::__cpuid_count(0, 0) }.eax;
    if max_leaf < 7 {
        return false;
    }
    let ebx = unsafe { core::arch::x86_64::__cpuid_count(7, 0) }.ebx;
    (ebx & (1 << 10)) != 0
}

/// Record the executing CPU's KPTI dual-PCID eligibility (`CR4.PCIDE == 1` and
/// local CPUID `INVPCID` support) into the SMP capability intersection.
///
/// Must be called on the BSP and every admitted AP before
/// [`finalize_boot_kpti_pcid`]. State transitions are strictly monotonic out of
/// `0` (`0 -> 1` disabled or `0 -> 2` active): once boot finalization publishes
/// `2`, a late/rejected AP arriving after `start_aps()` timeout MUST NOT
/// downgrade `KPTI_PCID_STATE` or clear `INVPCID` support on live CPUs; instead
/// this returns `false` so the AP init hook rejects and halts the incompatible AP.
pub fn record_cpu_kpti_pcid_support(pcide_enabled: bool) -> bool {
    let local_invpcid = detect_current_cpu_invpcid();
    let ok = pcide_enabled && local_invpcid;
    KPTI_PCID_CPU_SEEN.store(true, Ordering::SeqCst);
    if !ok {
        match KPTI_PCID_STATE.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) | Err(1) => {
                // Still pre-finalization (or already disabled): propagate
                // missing INVPCID into the global fail-closed latch.
                if !local_invpcid {
                    INVPCID_DISALLOWED.store(true, Ordering::SeqCst);
                    INVPCID_CACHED.store(false, Ordering::Release);
                    INVPCID_CHECKED.store(true, Ordering::Release);
                }
            }
            Err(_) => {
                // Already finalized as active (2): never downgrade live CPUs.
                // Caller rejects this late incompatible AP.
            }
        }
    }
    ok
}

/// Pure helper mirroring [`record_cpu_kpti_pcid_support`] / [`finalize_boot_kpti_pcid`]
/// monotonic state transitions for deterministic unit testing.
#[cfg(test)]
fn transition_kpti_pcid_record(state: &AtomicU8, seen: &AtomicBool, ok: bool) -> bool {
    seen.store(true, Ordering::SeqCst);
    if !ok {
        let _ = state.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);
    }
    ok
}

#[cfg(test)]
fn transition_kpti_pcid_finalize(state: &AtomicU8, seen: &AtomicBool) -> bool {
    if !seen.load(Ordering::SeqCst) {
        return false;
    }
    let _ = state.compare_exchange(0, 2, Ordering::SeqCst, Ordering::SeqCst);
    state.load(Ordering::Acquire) == 2
}

/// Finalize KPTI dual-PCID activation once BSP and every admitted AP have
/// executed [`record_cpu_kpti_pcid_support`].
pub fn finalize_boot_kpti_pcid() -> bool {
    if !KPTI_PCID_CPU_SEEN.load(Ordering::SeqCst) {
        return false;
    }
    let _ = KPTI_PCID_STATE.compare_exchange(0, 2, Ordering::SeqCst, Ordering::SeqCst);
    KPTI_PCID_STATE.load(Ordering::Acquire) == 2
}

/// Returns `true` iff every online CPU has verified `CR4.PCIDE == 1` and
/// `INVPCID` support and boot finalization has published fixed 2-PCID KPTI.
#[inline]
pub fn kpti_pcid_active() -> bool {
    KPTI_PCID_STATE.load(Ordering::Acquire) == 2
}

/// Encode a canonical page-table physical address with a 12-bit PCID and
/// optional `NOFLUSH` bit (bit 63) for loading into CR3 under `CR4.PCIDE == 1`.
#[inline]
pub const fn encode_cr3_pcid(phys_addr: u64, pcid: u16, noflush: bool) -> u64 {
    let base = phys_addr & 0x000f_ffff_ffff_f000;
    let pcid_bits = (pcid & MAX_PCID) as u64;
    if noflush {
        base | pcid_bits | CR3_NOFLUSH
    } else {
        base | pcid_bits
    }
}

/// Load CR3 with `(phys_addr, pcid, noflush)` under `CR4.PCIDE == 1`.
///
/// # Safety
/// - `phys_addr` must be a valid, 4 KiB-aligned PML4 physical address mapping
///   the currently executing code and stack.
/// - `CR4.PCIDE` must be set when `pcid != 0` or `noflush == true`.
#[inline]
pub unsafe fn write_cr3_pcid(phys_addr: u64, pcid: u16, noflush: bool) {
    debug_assert!(valid_pcid(pcid), "write_cr3_pcid PCID exceeds 12-bit range");
    let raw = encode_cr3_pcid(phys_addr, pcid, noflush);
    asm!("mov cr3, {}", in(reg) raw, options(nostack, preserves_flags));
}

#[inline]
fn valid_pcid(pcid: u16) -> bool {
    pcid <= MAX_PCID
}

/// Check if INVPCID instruction is supported.
///
/// Queries CPUID.(EAX=07H, ECX=0):EBX[10].
///
/// # Returns
///
/// `true` if INVPCID instruction is available.
#[inline]
pub fn invpcid_supported() -> bool {
    if INVPCID_DISALLOWED.load(Ordering::Acquire) {
        return false;
    }
    // Fast path: return cached value if already checked
    // Use Acquire ordering to ensure we see the cached value after the Release store
    if INVPCID_CHECKED.load(Ordering::Acquire) {
        return INVPCID_CACHED.load(Ordering::Acquire);
    }

    let supported = detect_current_cpu_invpcid();
    if !supported {
        INVPCID_DISALLOWED.store(true, Ordering::SeqCst);
    }

    // Cache the result with proper ordering:
    // - Store cached value first (Relaxed is fine, will be read after Acquire of CHECKED)
    // - Then store CHECKED with Release to ensure the value is visible to other CPUs
    INVPCID_CACHED.store(supported, Ordering::Relaxed);
    INVPCID_CHECKED.store(true, Ordering::Release);

    supported && !INVPCID_DISALLOWED.load(Ordering::Acquire)
}

/// INVPCID descriptor structure.
///
/// The descriptor is passed to INVPCID in memory. It contains:
/// - `pcid`: 12-bit PCID value (bits 0-11), upper bits must be 0
/// - `address`: 64-bit linear address for type 0 invalidation
#[repr(C, packed)]
struct InvpcidDescriptor {
    /// PCID value (0-4095). Upper bits must be 0 or #GP occurs.
    pcid: u64,
    /// Linear address for single-address invalidation (type 0).
    address: u64,
}

/// Execute INVPCID instruction with given descriptor and type.
///
/// # Safety
///
/// - Caller must ensure INVPCID is supported
/// - PCID must be in range 0-4095
/// - Type must be 0-3
#[inline(always)]
unsafe fn invpcid(desc: &InvpcidDescriptor, typ: u64) {
    asm!(
        "invpcid {typ}, [{desc}]",
        desc = in(reg) desc,
        typ = in(reg) typ,
        options(nostack, preserves_flags),
    );
}

/// CR4.PCIDE bit position (Intel SDM Vol. 3A §2.5).
const CR4_PCIDE_BIT: u64 = 1 << 17;

/// Read whether `CR4.PCIDE` is currently enabled on this CPU.
#[inline(always)]
unsafe fn cr4_pcide_enabled() -> bool {
    let cr4: u64;
    asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    (cr4 & CR4_PCIDE_BIT) != 0
}

/// Flush all non-global TLB entries across all PCIDs without `INVPCID`.
///
/// Per Intel SDM Vol. 3A §4.10.4.1, when `CR4.PCIDE == 1`, a bare `MOV CR3`
/// only invalidates the currently active PCID (`CR3[11:0]`). Clearing and
/// restoring `CR4.PCIDE` (with `CR3[11:0] == 0` and local IRQs masked)
/// invalidates all non-global entries across all PCIDs.
#[inline]
unsafe fn flush_all_nonglobal_no_invpcid() {
    let cr4: u64;
    asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    if (cr4 & CR4_PCIDE_BIT) == 0 {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nostack, preserves_flags));
        asm!("mov cr3, {}", in(reg) cr3, options(nostack, preserves_flags));
        return;
    }

    let rflags: u64;
    asm!("pushfq", "pop {}", "cli", out(reg) rflags);
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
    let cr3: u64;
    asm!("mov {}, cr3", out(reg) cr3, options(nostack, preserves_flags));
    let cr3_pcid0 = cr3 & !0xfffu64;
    // CR4.PCIDE may only be cleared when CR3[11:0] == 0.
    if (cr3 & 0xfffu64) != 0 {
        asm!("mov cr3, {}", in(reg) cr3_pcid0, options(nostack, preserves_flags));
    }
    asm!("mov cr4, {}", in(reg) (cr4 & !CR4_PCIDE_BIT), options(nostack, preserves_flags));
    asm!("mov cr4, {}", in(reg) cr4, options(nostack, preserves_flags));
    if (cr3 & 0xfffu64) != 0 {
        asm!("mov cr3, {}", in(reg) (cr3 | CR3_NOFLUSH), options(nostack, preserves_flags));
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
    if (rflags & (1 << 9)) != 0 {
        asm!("sti", options(nostack));
    }
}

/// Invalidate a single linear address for a specific PCID (type 0).
///
/// This is the most efficient invalidation when only a single page
/// mapping has changed for a specific address space.
///
/// # Arguments
///
/// * `pcid` - Process Context Identifier (1-4095, 0 is kernel)
/// * `addr` - Linear address to invalidate
///
/// # Safety
///
/// - Caller must ensure INVPCID is supported (check `invpcid_supported()`)
/// - PCID must be valid (0-4095)
///
/// # Performance
///
/// Most efficient for single-page operations like COW resolution or
/// individual page unmapping.
#[inline(always)]
pub unsafe fn invpcid_address(pcid: u16, addr: u64) {
    if !valid_pcid(pcid) {
        debug_assert!(false, "INVPCID address PCID exceeds 12-bit range");
        // Fail closed in release builds instead of leaving stale TLB entries.
        invpcid_all_nonglobal();
        return;
    }
    if pcid != 0 && !cr4_pcide_enabled() {
        asm!("invlpg [{}]", in(reg) addr, options(nostack, preserves_flags));
        return;
    }
    let desc = InvpcidDescriptor {
        pcid: pcid as u64,
        address: addr,
    };
    invpcid(&desc, 0);
}

/// Invalidate all non-global translations for one PCID (type 1).
///
/// Invalidates all TLB entries for the specified PCID except those
/// marked as global (G bit set in PTE).
///
/// # Arguments
///
/// * `pcid` - Process Context Identifier to invalidate
///
/// # Safety
///
/// - Caller must ensure INVPCID is supported
/// - PCID must be valid (0-4095)
///
/// # Use Cases
///
/// - Process exit: invalidate all entries for that process's PCID
/// - Address space destruction
/// - Bulk page table changes
#[inline(always)]
pub unsafe fn invpcid_single_context(pcid: u16) {
    if !valid_pcid(pcid) {
        debug_assert!(false, "INVPCID context PCID exceeds 12-bit range");
        // Fail closed in release builds instead of leaving stale TLB entries.
        invpcid_all_nonglobal();
        return;
    }
    if pcid != 0 && !cr4_pcide_enabled() {
        invpcid_all_nonglobal();
        return;
    }
    let desc = InvpcidDescriptor {
        pcid: pcid as u64,
        address: 0,
    };
    invpcid(&desc, 1);
}

/// Invalidate all non-global translations for all PCIDs (type 2).
///
/// Flushes all TLB entries except those marked as global. This is
/// equivalent to reloading CR3 without the NOFLUSH bit but more efficient.
///
/// # Safety
///
/// Caller must ensure INVPCID is supported.
///
/// # Use Cases
///
/// - Kernel page table changes affecting all address spaces
/// - System-wide TLB shootdown when per-PCID tracking unavailable
#[inline(always)]
pub unsafe fn invpcid_all_nonglobal() {
    let desc = InvpcidDescriptor {
        pcid: 0,
        address: 0,
    };
    invpcid(&desc, 2);
}

/// Invalidate all translations including global entries (type 3).
///
/// Complete TLB flush - invalidates all entries for all PCIDs including
/// entries marked as global.
///
/// # Safety
///
/// Caller must ensure INVPCID is supported.
///
/// # Warning
///
/// This is the most expensive invalidation type. Use sparingly:
/// - After modifying kernel mappings that use the Global bit
/// - When CR4.PGE is toggled
/// - During kernel security transitions
///
/// # Security Note
///
/// Global entries typically contain kernel mappings. Flushing them
/// provides defense-in-depth against Meltdown-style attacks but
/// significantly impacts performance.
#[inline(always)]
pub unsafe fn invpcid_all_global() {
    let desc = InvpcidDescriptor {
        pcid: 0,
        address: 0,
    };
    invpcid(&desc, 3);
}

/// Flush TLB entries for a specific PCID using the best available method.
///
/// This function automatically selects the best invalidation method:
/// - If INVPCID is available: use `invpcid_single_context` (respecting `CR4.PCIDE`)
/// - Otherwise: flush all non-global PCIDs (toggling `CR4.PCIDE` when active)
///
/// # Arguments
///
/// * `pcid` - Process Context Identifier to flush
///
/// # Safety
///
/// This function modifies TLB state. Caller must ensure:
/// - PCID is valid (0-4095)
/// - All necessary memory barriers are in place
pub unsafe fn flush_pcid(pcid: u16) {
    if !valid_pcid(pcid) {
        debug_assert!(false, "flush_pcid PCID exceeds 12-bit range");
        flush_all_nonglobal();
        return;
    }
    if invpcid_supported() {
        invpcid_single_context(pcid);
    } else {
        flush_all_nonglobal_no_invpcid();
    }
}

/// Flush a single TLB entry using the best available method.
///
/// # Arguments
///
/// * `pcid` - Process Context Identifier (0 if PCID disabled)
/// * `addr` - Linear address to invalidate
///
/// # Safety
///
/// Caller must ensure the address and PCID are valid.
pub unsafe fn flush_address(pcid: u16, addr: u64) {
    if !valid_pcid(pcid) {
        debug_assert!(false, "flush_address PCID exceeds 12-bit range");
        flush_all_nonglobal();
        return;
    }
    if invpcid_supported() && cr4_pcide_enabled() {
        // Use INVPCID type 0 even for `pcid == 0` so KPTI-PCID kernels running
        // on `KPTI_KERNEL_PCID` still target the requested PCID accurately.
        invpcid_address(pcid, addr);
    } else if cr4_pcide_enabled() {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        if (cr3 & 0xfff) as u16 == pcid {
            asm!("invlpg [{}]", in(reg) addr, options(nostack, preserves_flags));
        } else {
            flush_all_nonglobal_no_invpcid();
        }
    } else {
        // CR4.PCIDE == 0: INVLPG invalidates the single address in the sole context.
        asm!("invlpg [{}]", in(reg) addr, options(nostack, preserves_flags));
    }
}

/// Flush all non-global TLB entries using the best available method.
///
/// # Safety
///
/// This function modifies TLB state.
pub unsafe fn flush_all_nonglobal() {
    if invpcid_supported() {
        invpcid_all_nonglobal();
    } else {
        flush_all_nonglobal_no_invpcid();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_invpcid_descriptor_size() {
        // Descriptor must be exactly 16 bytes
        assert_eq!(core::mem::size_of::<InvpcidDescriptor>(), 16);
    }

    #[test]
    fn test_invpcid_descriptor_alignment() {
        // Descriptor is packed, no alignment requirement beyond byte
        assert_eq!(core::mem::align_of::<InvpcidDescriptor>(), 1);
    }

    #[test]
    fn pcid_validation_rejects_values_that_would_raise_gp() {
        assert!(valid_pcid(0));
        assert!(valid_pcid(MAX_PCID));
        assert!(!valid_pcid(MAX_PCID.saturating_add(1)));
    }

    #[test]
    fn kpti_cr3_pcid_encoding_preserves_canonical_root_and_flags() {
        let phys = 0x0000_0001_2345_6000u64;
        assert_eq!(
            encode_cr3_pcid(phys, KPTI_KERNEL_PCID, true),
            phys | (KPTI_KERNEL_PCID as u64) | CR3_NOFLUSH
        );
        assert_eq!(
            encode_cr3_pcid(phys, KPTI_USER_PCID, false),
            phys | (KPTI_USER_PCID as u64)
        );
        assert!(is_kpti_reserved_pcid(KPTI_KERNEL_PCID));
        assert!(is_kpti_reserved_pcid(KPTI_USER_PCID));
        assert!(!is_kpti_reserved_pcid(0));
        assert!(!is_kpti_reserved_pcid(3));
    }

    #[test]
    fn kpti_pcid_state_is_immutable_after_activation() {
        // Active (0 -> 2) cannot be downgraded by a late/rejected AP lacking INVPCID.
        let state = AtomicU8::new(0);
        let seen = AtomicBool::new(false);
        assert!(transition_kpti_pcid_record(&state, &seen, true));
        assert!(transition_kpti_pcid_finalize(&state, &seen));
        assert_eq!(state.load(Ordering::Acquire), 2);
        assert!(!transition_kpti_pcid_record(&state, &seen, false));
        assert_eq!(state.load(Ordering::Acquire), 2);

        // Pre-finalization incompatibility (0 -> 1) stays disabled after finalize.
        let state2 = AtomicU8::new(0);
        let seen2 = AtomicBool::new(false);
        assert!(!transition_kpti_pcid_record(&state2, &seen2, false));
        assert!(!transition_kpti_pcid_finalize(&state2, &seen2));
        assert_eq!(state2.load(Ordering::Acquire), 1);
    }
}
