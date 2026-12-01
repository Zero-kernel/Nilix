//! Spectre/Meltdown Mitigations for Zero-OS
//!
//! This module provides detection and enablement of CPU mitigations for
//! speculative execution vulnerabilities:
//!
//! - **IBRS** (Indirect Branch Restricted Speculation)
//! - **IBPB** (Indirect Branch Predictor Barrier)
//! - **STIBP** (Single Thread Indirect Branch Predictors)
//! - **SSBD** (Speculative Store Bypass Disable)
//! - **RSB Stuffing** (Return Stack Buffer filling)
//! - **SWAPGS Fence** (CVE-2019-1125 mitigation in syscall.rs)
//! - **Retpoline** detection
//!
//! # Security Background
//!
//! Spectre and Meltdown are classes of vulnerabilities that exploit CPU
//! speculative execution to leak sensitive data. This module enables
//! hardware mitigations where available.
//!
//! # Implemented Mitigations
//!
//! | Vulnerability | Mitigation | Status |
//! |---------------|------------|--------|
//! | Spectre v1 | LFENCE barriers | Partial (syscall path) |
//! | Spectre v2 | IBRS/IBPB/STIBP | Enabled if supported |
//! | Meltdown | KPTI | Prepared (Phase A.4) |
//! | SSB (Spectre v4) | SSBD | Enabled if supported |
//! | RSB underflow | RSB stuffing | Implemented |
//! | SWAPGS (CVE-2019-1125) | SWAPGS + LFENCE | Implemented in syscall.rs |
//!
//! # CPU Support Detection
//!
//! Uses CPUID leaf 7, subleaf 0 (EDX) to detect:
//! - Bit 26: IBRS/IBPB support
//! - Bit 27: STIBP support
//! - Bit 29: IA32_ARCH_CAPABILITIES MSR support
//!
//! # Usage
//!
//! ```rust,ignore
//! // Initialize mitigations during boot
//! let status = spectre::init()?;
//! if status.hardened() {
//!     println!("Speculative execution hardening enabled");
//! }
//! ```

use core::sync::atomic::{AtomicBool, Ordering};
use spin::Once;
use x86_64::registers::model_specific::Msr;

#[cfg(feature = "retpoline")]
compile_error!("retpoline is unsupported: no verified compiler transformation and final-ELF coverage oracle are configured");

/// RF178-23 FIX: Boot policy is authoritative on every CPU and switch path.
/// Default false prevents AP startup from silently enabling mitigations before
/// the selected profile has explicitly opted in.
static MITIGATIONS_ENABLED: AtomicBool = AtomicBool::new(false);

/// P0-B / RF178-23 FIX: BSP-published Spectre floor used for AP admission.
///
/// `init_cpu` must not apply a *stricter absolute* gate than the BSP actually
/// established. On qemu64 (no IBRS), BSP `init()` soft-fails with
/// `RetpolineRequired` and boot continues; APs with identical hardware must be
/// admitted. True heterogeneous APs that are *weaker* than this floor are still
/// rejected fail-closed.
#[derive(Debug, Clone, Copy)]
struct BspSpectreFloor {
    ibrs_supported: bool,
    ibrs_enabled: bool,
    enhanced_ibrs: bool,
    stibp_supported: bool,
    stibp_enabled: bool,
    ssbd_supported: bool,
    ssbd_enabled: bool,
}

static BSP_SPECTRE_FLOOR: Once<BspSpectreFloor> = Once::new();

fn publish_bsp_spectre_floor(status: &MitigationStatus) {
    let _ = BSP_SPECTRE_FLOOR.call_once(|| BspSpectreFloor {
        ibrs_supported: status.ibrs_supported,
        ibrs_enabled: status.ibrs_enabled,
        enhanced_ibrs: status.enhanced_ibrs,
        stibp_supported: status.stibp_supported,
        stibp_enabled: status.stibp_enabled,
        ssbd_supported: status.ssbd_supported,
        ssbd_enabled: status.ssbd_enabled,
    });
}

fn bsp_spectre_floor() -> Option<BspSpectreFloor> {
    BSP_SPECTRE_FLOOR.get().copied()
}

/// True iff `ap` is at least as strong as the BSP floor (support + enablement).
fn meets_bsp_spectre_floor(ap: &MitigationStatus) -> bool {
    let Some(floor) = bsp_spectre_floor() else {
        // Policy is on but BSP never published a floor — fail closed (wiring bug).
        return false;
    };

    // Capability: AP must not lack a feature the BSP reported as present.
    if floor.ibrs_supported && !ap.ibrs_supported {
        return false;
    }
    if floor.enhanced_ibrs && !ap.enhanced_ibrs {
        return false;
    }
    if floor.stibp_supported && !ap.stibp_supported {
        return false;
    }
    if floor.ssbd_supported && !ap.ssbd_supported {
        return false;
    }

    // Enablement: AP must enable every mitigation the BSP successfully enabled.
    if floor.ibrs_enabled && !ap.ibrs_enabled {
        return false;
    }
    if floor.stibp_enabled && !ap.stibp_enabled {
        return false;
    }
    if floor.ssbd_enabled && !ap.ssbd_enabled {
        return false;
    }

    true
}

pub(crate) fn set_policy_enabled(enabled: bool) {
    MITIGATIONS_ENABLED.store(enabled, Ordering::Release);
}

#[inline]
fn policy_enabled() -> bool {
    MITIGATIONS_ENABLED.load(Ordering::Acquire)
}

/// Status of speculative execution mitigations.
#[derive(Debug, Clone, Copy)]
pub struct MitigationStatus {
    /// IBRS supported by CPU
    pub ibrs_supported: bool,
    /// IBRS currently enabled
    pub ibrs_enabled: bool,
    /// Enhanced IBRS capability (IBRS_ALL); legacy IBRS requires entry writes.
    pub enhanced_ibrs: bool,
    /// IBPB supported by CPU
    pub ibpb_supported: bool,
    /// STIBP supported by CPU
    pub stibp_supported: bool,
    /// STIBP currently enabled
    pub stibp_enabled: bool,
    /// Compiler retpoline verified in the final linked kernel (currently unsupported)
    pub retpoline_compiler: bool,
    /// Retpoline required (no hardware mitigation)
    pub retpoline_required: bool,
    /// SSBD (Speculative Store Bypass Disable) supported
    pub ssbd_supported: bool,
    /// SSBD enabled
    pub ssbd_enabled: bool,
    /// SWAPGS mitigation enabled (CVE-2019-1125)
    /// Always true - implemented unconditionally in syscall entry/exit
    pub swapgs_mitigated: bool,
    /// RSB stuffing enabled for scheduler context-switch barriers.  This is
    /// false while the mitigation policy is disabled because the barrier
    /// intentionally returns before touching the stack.
    pub rsb_stuffing_enabled: bool,
}

impl MitigationStatus {
    /// Create an empty (no mitigations) status.
    pub fn empty() -> Self {
        MitigationStatus {
            ibrs_supported: false,
            ibrs_enabled: false,
            enhanced_ibrs: false,
            ibpb_supported: false,
            stibp_supported: false,
            stibp_enabled: false,
            retpoline_compiler: false,
            retpoline_required: false,
            ssbd_supported: false,
            ssbd_enabled: false,
            // SWAPGS remains unconditional; RSB follows the runtime policy.
            swapgs_mitigated: true,
            rsb_stuffing_enabled: false,
        }
    }

    /// Whether an implemented cross-privilege branch protection path is active.
    /// This is not a claim of complete speculative-execution immunity.
    pub fn hardened(&self) -> bool {
        // Branch prediction protection
        // STIBP isolates sibling predictors; by itself it does not establish
        // cross-privilege branch protection.
        // Legacy IBRS requires a write on each privilege entry; this kernel
        // currently writes SPEC_CTRL only at CPU initialization. eIBRS permits
        // the persistent-enable policy, but still needs observed enablement.
        (self.enhanced_ibrs && self.ibrs_enabled) || self.retpoline_compiler
    }

    /// Check if any mitigation was enabled.
    pub fn any_enabled(&self) -> bool {
        self.ibrs_enabled
            || self.stibp_enabled
            || self.ssbd_enabled
            || self.swapgs_mitigated
            || self.rsb_stuffing_enabled
    }

    /// Get a human-readable summary.
    pub fn summary(&self) -> &'static str {
        if self.hardened() {
            "Branch protection active"
        } else if self.any_enabled() {
            "Partial"
        } else {
            "Vulnerable"
        }
    }
}

/// Errors encountered while enabling mitigations.
#[derive(Debug)]
pub enum SpectreError {
    /// Feature not supported by CPU
    Unsupported(&'static str),
    /// MSR is not available
    MsrUnavailable(&'static str),
    /// Error reading/writing MSR
    MsrIo(&'static str),
    /// Retpoline required but not available
    RetpolineRequired,
}

// ============================================================================
// MSR Constants
// ============================================================================

/// IA32_SPEC_CTRL MSR - Speculation control
const IA32_SPEC_CTRL: u32 = 0x48;
/// IA32_PRED_CMD MSR - Predictor command (write-only)
const IA32_PRED_CMD: u32 = 0x49;
/// IA32_ARCH_CAPABILITIES MSR - Architecture capabilities
const IA32_ARCH_CAPABILITIES: u32 = 0x10A;

// IA32_SPEC_CTRL bits
const SPEC_CTRL_IBRS: u64 = 1 << 0; // Indirect Branch Restricted Speculation
const SPEC_CTRL_STIBP: u64 = 1 << 1; // Single Thread Indirect Branch Predictors
const SPEC_CTRL_SSBD: u64 = 1 << 2; // Speculative Store Bypass Disable

// IA32_PRED_CMD bits
const PRED_CMD_IBPB: u64 = 1 << 0; // Indirect Branch Predictor Barrier

// IA32_ARCH_CAPABILITIES bits
const ARCH_CAP_RDCL_NO: u64 = 1 << 0; // Not susceptible to Meltdown
const ARCH_CAP_IBRS_ALL: u64 = 1 << 1; // IBRS covers all predictors
const ARCH_CAP_RSBA: u64 = 1 << 2; // RSB Alternate (needs mitigation)
const ARCH_CAP_SKIP_L1DFL: u64 = 1 << 3; // Skip L1D flush on VMENTRY
const ARCH_CAP_SSB_NO: u64 = 1 << 4; // Not susceptible to SSB
const ARCH_CAP_MDS_NO: u64 = 1 << 5; // Not susceptible to MDS

// ============================================================================
// Detection Functions
// ============================================================================

/// Detect CPU support for Spectre/Meltdown mitigations.
pub fn detect() -> MitigationStatus {
    let (_, _, _, edx) = cpuid_7_0();

    // IBRS/IBPB support (bit 26)
    let ibrs_ibpb = (edx & (1 << 26)) != 0;
    // STIBP support (bit 27)
    let stibp = (edx & (1 << 27)) != 0;
    // SSBD support (bit 31)
    let ssbd = (edx & (1 << 31)) != 0;
    // IA32_ARCH_CAPABILITIES support (bit 29)
    let has_arch_cap = (edx & (1 << 29)) != 0;

    let mut enhanced_ibrs = false;

    // Check architecture capabilities for better mitigation info
    if has_arch_cap {
        if let Some(capabilities) = read_arch_capabilities() {
            enhanced_ibrs = ibrs_ibpb && capabilities & ARCH_CAP_IBRS_ALL != 0;
            // RDCL_NO means not susceptible to Meltdown
            // SSB_NO means not susceptible to Speculative Store Bypass
            // MDS_NO means not susceptible to Microarchitectural Data Sampling
        }
    }

    MitigationStatus {
        ibrs_supported: ibrs_ibpb,
        ibrs_enabled: false,
        enhanced_ibrs,
        ibpb_supported: ibrs_ibpb,
        stibp_supported: stibp,
        stibp_enabled: false,
        retpoline_compiler: false,
        retpoline_required: !enhanced_ibrs,
        ssbd_supported: ssbd,
        ssbd_enabled: false,
        // SWAPGS is unconditional; RSB stuffing is policy-gated.
        swapgs_mitigated: true,
        rsb_stuffing_enabled: policy_enabled(),
    }
}

/// Observe enablement on the current CPU. Capability discovery alone reports
/// no enabled MSR bits. Native observation stays on one CPU with IRQs masked;
/// hosted builds never execute the privileged reads.
pub fn current_cpu_status() -> MitigationStatus {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut status = detect();
            if status.ibrs_supported || status.stibp_supported || status.ssbd_supported {
                let value = unsafe { Msr::new(IA32_SPEC_CTRL).read() };
                status.ibrs_enabled = status.ibrs_supported && value & SPEC_CTRL_IBRS != 0;
                status.stibp_enabled = status.stibp_supported && value & SPEC_CTRL_STIBP != 0;
                status.ssbd_enabled = status.ssbd_supported && value & SPEC_CTRL_SSBD != 0;
            }
            status
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        detect()
    }
}

/// Pure, testable Linux-aligned Meltdown immunity decision.
///
/// Matches Linux `arch/x86/kernel/cpu/common.c`: a CPU is considered Meltdown-
/// immune ONLY when it explicitly advertises CPUID leaf 7, subleaf 0, EDX[29]
/// (`IA32_ARCH_CAPABILITIES`) AND MSR `0x10A` bit 0 (`RDCL_NO == 1`). Any
/// missing leaf, missing MSR bit, or unreadable MSR fails closed (`false`),
/// keeping KPTI enabled (including on `qemu64` and all pre-Whiskey Lake Intel CPUs).
#[inline]
pub const fn meltdown_immune_from_cpuid_and_msr(
    max_basic_leaf: u32,
    cpuid7_edx: u32,
    arch_capabilities: Option<u64>,
) -> bool {
    if max_basic_leaf < 7 || (cpuid7_edx & (1 << 29)) == 0 {
        return false;
    }
    match arch_capabilities {
        Some(cap) => (cap & ARCH_CAP_RDCL_NO) != 0,
        None => false,
    }
}

/// Returns `true` iff the current CPU hardware explicitly reports
/// `IA32_ARCH_CAPABILITIES.RDCL_NO == 1` (architecturally immune to Meltdown).
///
/// Fail-closed: returns `false` on `qemu64`, unknown CPUs, and hosted builds.
pub fn is_meltdown_immune() -> bool {
    let max_leaf = cpuid_max_basic_leaf();
    if max_leaf < 7 {
        return false;
    }
    let (_, _, _, edx) = cpuid_7_0();
    let cap = if (edx & (1 << 29)) != 0 {
        read_arch_capabilities()
    } else {
        None
    };
    meltdown_immune_from_cpuid_and_msr(max_leaf, edx, cap)
}

/// Get detailed CPU vulnerability information.
pub fn get_vulnerabilities() -> VulnerabilityInfo {
    let max_leaf = cpuid_max_basic_leaf();
    let (_, _, _, edx) = if max_leaf >= 7 {
        cpuid_7_0()
    } else {
        (0, 0, 0, 0)
    };
    let has_arch_cap = max_leaf >= 7 && (edx & (1 << 29)) != 0;

    let mut info = VulnerabilityInfo {
        meltdown_susceptible: true,
        spectre_v1_susceptible: true, // Always assume susceptible
        spectre_v2_susceptible: true,
        ssb_susceptible: true,
        mds_susceptible: true,
    };

    if has_arch_cap {
        if let Some(cap) = read_arch_capabilities() {
            info.meltdown_susceptible = (cap & ARCH_CAP_RDCL_NO) == 0;
            info.ssb_susceptible = (cap & ARCH_CAP_SSB_NO) == 0;
            info.mds_susceptible = (cap & ARCH_CAP_MDS_NO) == 0;
            // IBRS_ALL describes an available mechanism that still requires
            // enablement; it is not an architectural immunity bit.
        }
    }

    info
}

/// CPU vulnerability information.
#[derive(Debug, Clone, Copy)]
pub struct VulnerabilityInfo {
    pub meltdown_susceptible: bool,
    pub spectre_v1_susceptible: bool,
    pub spectre_v2_susceptible: bool,
    pub ssb_susceptible: bool,
    pub mds_susceptible: bool,
}

// ============================================================================
// Initialization and Control Functions
// ============================================================================

/// Initialize available Spectre/Meltdown mitigations.
///
/// This function:
/// 1. Detects CPU capabilities
/// 2. Enables IBRS if supported
/// 3. Enables STIBP if supported
/// 4. Issues IBPB to clear predictor state
/// 5. Enables SSBD if supported
///
/// # Returns
///
/// `MitigationStatus` on success, `SpectreError` if critical mitigation fails.
///
/// # Note
///
/// R65-25 FIX: This function applies mitigations to the calling CPU only.
/// For SMP systems, call `init_cpu()` on each Application Processor (AP)
/// during their initialization sequence.
pub fn init() -> Result<MitigationStatus, SpectreError> {
    let mut status = detect();

    // Enable IBRS (Indirect Branch Restricted Speculation)
    if status.ibrs_supported {
        if enable_ibrs().is_ok() {
            status.ibrs_enabled = true;
        }
    }

    // Enable STIBP (Single Thread Indirect Branch Predictors)
    if status.stibp_supported {
        if enable_stibp().is_ok() {
            status.stibp_enabled = true;
        }
    }

    // Issue IBPB to clear any existing predictor state
    if status.ibpb_supported {
        let _ = issue_ibpb();
    }

    // Enable SSBD (Speculative Store Bypass Disable)
    if status.ssbd_supported {
        if enable_ssbd().is_ok() {
            status.ssbd_enabled = true;
        }
    }

    // P0-B VT-1 FIX: publish the *actual* BSP floor before any Ok/Err return so
    // AP admission can compare against what this boot established — including
    // soft-fail (RetpolineRequired) boots that still continue on the BSP.
    publish_bsp_spectre_floor(&status);

    // Check if we have adequate protection
    if !status.hardened() {
        return Err(SpectreError::RetpolineRequired);
    }

    Ok(status)
}

/// R65-25 FIX: Initialize Spectre mitigations for the current CPU.
///
/// This function should be called by each Application Processor (AP) during
/// its initialization sequence. The BSP (Bootstrap Processor) should call
/// `init()` during early boot.
///
/// # Why Per-CPU Initialization is Required
///
/// IBRS, STIBP, and SSBD are per-logical-processor settings stored in the
/// IA32_SPEC_CTRL MSR. Each CPU must configure its own MSR independently.
/// Without per-CPU initialization, secondary cores run without mitigations,
/// leaving them vulnerable to cross-core speculative attacks.
///
/// # Usage
///
/// Call this function in the AP boot sequence after the CPU is in protected
/// mode with access to MSRs:
///
/// ```rust,ignore
/// // In AP startup code:
/// fn ap_start() {
///     // ... early AP initialization ...
///     spectre::init_cpu();
///     // ... continue AP initialization ...
/// }
/// ```
pub fn init_cpu() -> bool {
    if !policy_enabled() {
        return true;
    }
    let mut status = detect();

    // Enable IBRS if supported on this CPU
    if status.ibrs_supported {
        status.ibrs_enabled = enable_ibrs().is_ok();
    }

    // Enable STIBP if supported on this CPU
    if status.stibp_supported {
        status.stibp_enabled = enable_stibp().is_ok();
    }

    // Issue IBPB to clear predictor state for this CPU
    if status.ibpb_supported {
        let _ = issue_ibpb();
    }

    // Enable SSBD if supported on this CPU
    if status.ssbd_supported {
        status.ssbd_enabled = enable_ssbd().is_ok();
    }

    // Fail-closed heterogeneous SMP guard: if the BSP skipped KPTI based on
    // hardware RDCL_NO immunity, every AP must also advertise RDCL_NO == 1.
    if !crate::kaslr::is_kpti_enabled() && !is_meltdown_immune() {
        return false;
    }

    // P0-B / RF178-23 FIX: AP admission is relative to the BSP-published floor,
    // not a second absolute RetpolineRequired gate that the BSP itself soft-
    // failed past. Homogeneous soft-fail (qemu64, no IBRS, no retpoline codegen)
    // admits; a weaker heterogeneous AP is still rejected fail-closed.
    meets_bsp_spectre_floor(&status)
}

/// Enable IBRS by setting IA32_SPEC_CTRL.IBRS.
///
/// IBRS restricts indirect branch prediction to prevent cross-privilege
/// speculation attacks.
pub fn enable_ibrs() -> Result<(), SpectreError> {
    let status = detect();
    if !status.ibrs_supported {
        return Err(SpectreError::Unsupported("IBRS not supported"));
    }

    unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        msr.write(current | SPEC_CTRL_IBRS);
        if msr.read() & SPEC_CTRL_IBRS == 0 {
            return Err(SpectreError::MsrIo("IBRS enable readback failed"));
        }
    }

    Ok(())
}

/// Disable IBRS (not recommended for production).
pub fn disable_ibrs() -> Result<(), SpectreError> {
    unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        msr.write(current & !SPEC_CTRL_IBRS);
    }
    Ok(())
}

/// Enable STIBP for single-threaded indirect branch prediction isolation.
///
/// STIBP prevents one logical processor from controlling the branch
/// prediction of a sibling logical processor.
pub fn enable_stibp() -> Result<(), SpectreError> {
    let status = detect();
    if !status.stibp_supported {
        return Err(SpectreError::Unsupported("STIBP not supported"));
    }

    unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        msr.write(current | SPEC_CTRL_STIBP);
        if msr.read() & SPEC_CTRL_STIBP == 0 {
            return Err(SpectreError::MsrIo("STIBP enable readback failed"));
        }
    }

    Ok(())
}

/// Enable SSBD (Speculative Store Bypass Disable).
///
/// Prevents speculative bypass of store operations that could leak data.
pub fn enable_ssbd() -> Result<(), SpectreError> {
    let status = detect();
    if !status.ssbd_supported {
        return Err(SpectreError::Unsupported("SSBD not supported"));
    }

    unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        msr.write(current | SPEC_CTRL_SSBD);
        if msr.read() & SPEC_CTRL_SSBD == 0 {
            return Err(SpectreError::MsrIo("SSBD enable readback failed"));
        }
    }

    Ok(())
}

/// Issue an Indirect Branch Predictor Barrier.
///
/// Clears all indirect branch predictors, preventing cross-context
/// speculation attacks. Should be called on context switches to
/// untrusted code.
pub fn issue_ibpb() -> Result<(), SpectreError> {
    let status = detect();
    if !status.ibpb_supported {
        return Err(SpectreError::Unsupported("IBPB not supported"));
    }

    unsafe {
        let mut msr = Msr::new(IA32_PRED_CMD);
        msr.write(PRED_CMD_IBPB);
    }

    Ok(())
}

/// Issue IBPB if supported (no error on unsupported).
///
/// Convenience function for context switch code that wants to
/// issue IBPB when available without handling errors.
#[inline]
pub fn try_ibpb() {
    let _ = issue_ibpb();
}

// ============================================================================
// RSB (Return Stack Buffer) Stuffing
// ============================================================================

/// Check if RSB stuffing is required for this CPU.
///
/// RSB stuffing is needed when:
/// - CPU has RSBA (RSB Alternate) set in IA32_ARCH_CAPABILITIES, or
/// - CPU doesn't have IBRS_ALL (full hardware mitigation), or
/// - No hardware mitigation is available
pub fn rsb_stuffing_required() -> bool {
    let (_, _, _, edx) = cpuid_7_0();
    let has_arch_cap = (edx & (1 << 29)) != 0;

    if has_arch_cap {
        if let Some(cap) = read_arch_capabilities() {
            // IBRS_ALL means hardware fully handles branch prediction
            if (cap & ARCH_CAP_IBRS_ALL) != 0 {
                return false;
            }
            // RSBA means RSB needs mitigation
            if (cap & ARCH_CAP_RSBA) != 0 {
                return true;
            }
        }
    }

    // Conservative: stuff RSB if no definitive hardware protection
    true
}

/// Stuff the Return Stack Buffer (RSB) with safe return addresses.
///
/// This prevents RSB underflow attacks where a malicious program could
/// train the RSB with attacker-controlled return addresses that persist
/// across context switches.
///
/// The RSB is typically 16-32 entries deep on modern CPUs. We fill it
/// with 32 entries to be safe across all microarchitectures.
///
/// # Safety
///
/// This function executes assembly that manipulates the stack. It must
/// only be called from kernel context with a valid kernel stack.
#[inline]
pub unsafe fn rsb_fill() {
    // This sequence fills the RSB with safe return addresses by executing
    // 32 CALL instructions that push return addresses onto the RSB.
    // The LFENCE ensures the CPU doesn't speculate past each call.
    // Finally, we fix up the stack by adding back the space used by
    // the 32 pushed return addresses.
    // R108-1 FIX: Removed `options(nostack)` — the `call` instructions push
    // 32 return addresses (256 bytes) onto the stack and `add rsp, 256` adjusts
    // it back.  Declaring `nostack` was unsound because the compiler may assume
    // RSP is untouched (including red-zone placement of local variables),
    // leading to potential stack corruption or miscompilation.
    core::arch::asm!(
        // Fill RSB with 32 entries
        "mov ecx, 32",
        "2:",
        "call 3f",  // Push return address to RSB
        "3:",
        "lfence",   // Speculation barrier
        "dec ecx",
        "jnz 2b",
        // Clean up stack (32 * 8 bytes of return addresses)
        "add rsp, 256",
        out("ecx") _,
    );
}

/// Perform RSB stuffing on context switch to untrusted code.
///
/// This is a higher-level wrapper that checks if RSB stuffing is needed
/// before performing it. Use this in context switch paths.
///
/// # Safety
///
/// Must be called from kernel context with a valid kernel stack.
#[inline]
pub unsafe fn rsb_fill_on_context_switch() {
    // Check if we need RSB stuffing (could be cached per-CPU for performance)
    // For now, we call rsb_fill unconditionally since the check is cheap
    // and the operation is only called on context switches
    rsb_fill();
}

/// Wrapper for calling RSB fill that handles the safety internally.
///
/// This is intended to be called from the scheduler when switching
/// to user-mode code.
///
/// # Safety
///
/// R109-5 FIX: Marked `unsafe` because this function executes stack-manipulating
/// assembly (`rsb_fill`) that pushes 32 return addresses and adjusts RSP.
/// Callers must ensure a valid kernel stack is active.  Visibility restricted to
/// `pub(crate)` because external crates should use `rsb_fill_on_context_switch()`
/// which documents the same safety requirement at a higher abstraction level.
#[inline]
pub(crate) unsafe fn fill_rsb_if_needed() {
    rsb_fill();
}

/// R178-27 FIX: Issue IBPB on context switch between address spaces.
///
/// Called by the scheduler before switching to a different trust domain (process).
/// Flushes indirect branch predictor state to prevent Spectre-v2 cross-process
/// attacks. Only issues IBPB if the CPU supports it; silently no-ops otherwise.
///
/// # Safety
///
/// Safe to call from any context. Uses non-blocking MSR write. Scheduler ensures
/// this is only called when switching between different address spaces (same-process
/// threads skip the barrier).
#[inline]
pub fn issue_ibpb_on_switch() {
    let status = detect();
    if status.ibpb_supported {
        let _ = issue_ibpb();
    }
}

/// RF178-23 FIX: Complete the switch mitigation contract at one hook used by
/// both fresh-user and resumed-context scheduler branches.
pub fn context_switch_barrier(address_space_changed: bool) {
    if !policy_enabled() {
        return;
    }
    if address_space_changed {
        issue_ibpb_on_switch();
    }
    // SAFETY: scheduler callers invoke this before changing RSP, and exec calls
    // it on the current task's valid kernel stack after address-space commit.
    unsafe { rsb_fill_on_context_switch() };
}

// ============================================================================
// Internal Helper Functions
// ============================================================================

/// Read IA32_ARCH_CAPABILITIES MSR if available.
#[cfg(target_os = "none")]
fn read_arch_capabilities() -> Option<u64> {
    let (_, _, _, edx) = cpuid_7_0();
    if (edx & (1 << 29)) == 0 {
        return None;
    }

    unsafe {
        let msr = Msr::new(IA32_ARCH_CAPABILITIES);
        Some(msr.read())
    }
}

#[cfg(not(target_os = "none"))]
fn read_arch_capabilities() -> Option<u64> {
    None
}

/// Execute CPUID leaf 0 to query maximum supported basic leaf.
fn cpuid_max_basic_leaf() -> u32 {
    let eax: u32;
    unsafe {
        core::arch::asm!(
            "push rbx",
            "cpuid",
            "pop rbx",
            inout("eax") 0u32 => eax,
            lateout("ecx") _,
            lateout("edx") _,
        );
    }
    eax
}

/// Execute CPUID leaf 7, subleaf 0.
///
/// R72-4 FIX: Remove nostack and nomem since push/pop uses stack memory.
fn cpuid_7_0() -> (u32, u32, u32, u32) {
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
            inout("eax") 7u32 => eax,
            ebx_out = out(reg) ebx,
            inout("ecx") 0u32 => ecx,
            lateout("edx") edx,
            // No options - push/pop uses both stack and memory
        );
    }

    (eax, ebx, ecx, edx)
}

/// Check current SPEC_CTRL MSR value.
pub fn read_spec_ctrl() -> u64 {
    unsafe {
        let msr = Msr::new(IA32_SPEC_CTRL);
        msr.read()
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;

    #[test]
    fn supported_hardware_does_not_imply_active_protection() {
        let mut status = MitigationStatus::empty();
        status.ibrs_supported = true;
        status.stibp_supported = true;
        assert!(!status.hardened());
        status.ibrs_enabled = true;
        assert!(!status.hardened()); // boot-only legacy IBRS is insufficient
        status.enhanced_ibrs = true;
        assert!(status.hardened());
    }

    #[test]
    fn sibling_thread_isolation_alone_is_partial() {
        let mut status = MitigationStatus::empty();
        status.stibp_supported = true;
        status.stibp_enabled = true;
        assert!(status.any_enabled());
        assert!(!status.hardened());
        assert_eq!(status.summary(), "Partial");
    }

    #[test]
    #[cfg(not(target_os = "none"))]
    fn hosted_observation_does_not_execute_or_guess_msr_state() {
        let status = current_cpu_status();
        assert!(!status.ibrs_enabled && !status.stibp_enabled && !status.ssbd_enabled);
        assert!(!status.retpoline_compiler);
    }

    #[test]
    fn rdcl_no_meltdown_immunity_is_fail_closed() {
        const ARCH_CAP_BIT: u32 = 1 << 29;
        // Missing leaf 7 -> not immune
        assert!(!meltdown_immune_from_cpuid_and_msr(
            6,
            ARCH_CAP_BIT,
            Some(ARCH_CAP_RDCL_NO)
        ));
        // Missing IA32_ARCH_CAPABILITIES CPUID bit (e.g. qemu64) -> not immune
        assert!(!meltdown_immune_from_cpuid_and_msr(
            13,
            0,
            Some(ARCH_CAP_RDCL_NO)
        ));
        // Unreadable MSR -> not immune
        assert!(!meltdown_immune_from_cpuid_and_msr(13, ARCH_CAP_BIT, None));
        // RDCL_NO == 0 (pre-Whiskey Lake vulnerable Intel CPU) -> not immune
        assert!(!meltdown_immune_from_cpuid_and_msr(
            13,
            ARCH_CAP_BIT,
            Some(ARCH_CAP_IBRS_ALL | ARCH_CAP_MDS_NO)
        ));
        // Leaf >= 7, ARCH_CAP bit set, and RDCL_NO == 1 -> Meltdown-immune
        assert!(meltdown_immune_from_cpuid_and_msr(
            13,
            ARCH_CAP_BIT,
            Some(ARCH_CAP_RDCL_NO)
        ));
    }
}
