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

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use spin::Once;
use x86_64::registers::model_specific::Msr;

#[cfg(all(feature = "retpoline", not(all(target_os = "none", nilix_retpoline))))]
compile_error!(
    "retpoline feature requires verified compiler codegen (-Z retpoline and --cfg nilix_retpoline)"
);

/// Returns `true` when this bare-metal kernel build was compiled with verified
/// compiler retpoline codegen (`-Z retpoline --cfg nilix_retpoline`) and the
/// `retpoline` feature enabled.
#[inline]
pub const fn is_retpoline_compiled() -> bool {
    cfg!(all(
        feature = "retpoline",
        target_os = "none",
        nilix_retpoline
    ))
}

/// Boot policy is authoritative on every CPU and switch path.
/// Default false prevents AP startup from silently enabling mitigations before
/// the selected profile has explicitly opted in.
static MITIGATIONS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Bit flags passed by the scheduler to [`context_switch_barrier_ex`].
///
/// Mirrors Linux's `arch/x86/mm/tlb.c` `cond_mitigation()` and per-task
/// `TIF_SSBD` / `TIF_SPEC_IB` `IA32_SPEC_CTRL` switching.
pub const SWITCH_FLAG_ADDR_SPACE_CHANGED: u8 = 1 << 0;
pub const SWITCH_FLAG_CROSS_DOMAIN: u8 = 1 << 1;
pub const SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB: u8 = 1 << 2;
pub const SWITCH_FLAG_NEXT_SSBD: u8 = 1 << 3;
pub const SWITCH_FLAG_NEXT_STIBP: u8 = 1 << 4;

// Cached capability/policy bits packed into `CACHED_SPEC_CAPS`.
const CAP_IBPB_SUPPORTED: u8 = 1 << 0;
const CAP_STIBP_SUPPORTED: u8 = 1 << 1;
const CAP_SSBD_SUPPORTED: u8 = 1 << 2;
const CAP_SSB_NO: u8 = 1 << 3;
const CAP_EIBRS_ACTIVE: u8 = 1 << 4;
const CAP_INITIALIZED: u8 = 1 << 5;

/// Packed boot-time hardware Spectre capability/policy summary published by BSP
/// `spectre::init()`. Eliminates per-switch `CPUID(7, 0)` VM-exits on every CPU
/// while retaining a fail-closed `detect()` fallback if `CAP_INITIALIZED` is 0.
static CACHED_SPEC_CAPS: AtomicU8 = AtomicU8::new(0);

/// Boot-time baseline `IA32_SPEC_CTRL` value applied to normal (unrestricted) tasks
/// (e.g. `SPEC_CTRL_IBRS` on eIBRS CPUs; `IBRS | STIBP | SSBD` as supported on
/// legacy CPUs).
static CACHED_BASE_SPEC_CTRL: AtomicU64 = AtomicU64::new(0);

/// Bitmask flags returned by [`speculation_ctrl_caps`] for `prctl(PR_GET/SET_SPECULATION_CTRL)`.
pub const SPEC_CAP_POLICY_ENABLED: u8 = 1 << 0;
pub const SPEC_CAP_SSBD_SUPPORTED: u8 = 1 << 1;
pub const SPEC_CAP_SSB_NO: u8 = 1 << 2;
pub const SPEC_CAP_SSBD_GLOBAL: u8 = 1 << 3;
pub const SPEC_CAP_STIBP_SUPPORTED: u8 = 1 << 4;
pub const SPEC_CAP_IBPB_SUPPORTED: u8 = 1 << 5;
pub const SPEC_CAP_IB_GLOBAL: u8 = 1 << 6;

/// Cache-line-isolated per-CPU `IA32_SPEC_CTRL` shadow (eliminates false sharing
/// across CPUs when toggling per-task `SSBD`/`STIBP` on seccomp/prctl tasks).
#[repr(align(64))]
struct CacheAlignedSpecCtrl(AtomicU64);

impl CacheAlignedSpecCtrl {
    const fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }
}

/// Per-CPU shadow of the live `IA32_SPEC_CTRL` MSR value.
///
/// Updated strictly under `interrupts::without_interrupts` on the owning CPU so
/// context switches between tasks with identical mitigation requirements execute
/// zero `WRMSR IA32_SPEC_CTRL` instructions, while seccomp/pledge/`prctl` tasks
/// toggle `SPEC_CTRL_SSBD` / `SPEC_CTRL_STIBP` dynamically in hardware.
static PER_CPU_SPEC_CTRL: [CacheAlignedSpecCtrl; cpu_local::MAX_CPUS] =
    [const { CacheAlignedSpecCtrl::new(0) }; cpu_local::MAX_CPUS];

/// BSP-published Spectre floor used for AP admission.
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
    ibpb_supported: bool,
    stibp_supported: bool,
    stibp_enabled: bool,
    ssbd_supported: bool,
    ssbd_enabled: bool,
    ssb_no: bool,
}

static BSP_SPECTRE_FLOOR: Once<BspSpectreFloor> = Once::new();

fn publish_bsp_spectre_floor(status: &MitigationStatus, ssb_no: bool) {
    let _ = BSP_SPECTRE_FLOOR.call_once(|| BspSpectreFloor {
        ibrs_supported: status.ibrs_supported,
        ibrs_enabled: status.ibrs_enabled,
        enhanced_ibrs: status.enhanced_ibrs,
        ibpb_supported: status.ibpb_supported,
        stibp_supported: status.stibp_supported,
        stibp_enabled: status.stibp_enabled,
        ssbd_supported: status.ssbd_supported,
        ssbd_enabled: status.ssbd_enabled,
        ssb_no,
    });
}

fn bsp_spectre_floor() -> Option<BspSpectreFloor> {
    BSP_SPECTRE_FLOOR.get().copied()
}

/// True iff `ap` is at least as strong as the BSP floor (support + enablement).
fn meets_bsp_spectre_floor(ap: &MitigationStatus, ap_ssb_no: bool) -> bool {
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
    if floor.ibpb_supported && !ap.ibpb_supported {
        return false;
    }
    if floor.stibp_supported && !ap.stibp_supported {
        return false;
    }
    if floor.ssbd_supported && !ap.ssbd_supported {
        return false;
    }
    if floor.ssb_no && !ap_ssb_no {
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
    /// Compiler retpoline compiled into the bare-metal kernel (`-Z retpoline`)
    /// and verified by the final-ELF indirect-branch coverage oracle.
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
const ARCH_CAP_RRSBA: u64 = 1 << 19; // Restricted RSB Alternate (eIBRS still needs RSB stuffing)

// ============================================================================
// Detection Functions
// ============================================================================

/// Detect CPU support for Spectre/Meltdown mitigations.
pub fn detect() -> MitigationStatus {
    let max_leaf = cpuid_max_basic_leaf();
    let (_, _, _, edx) = if max_leaf >= 7 {
        cpuid_7_0()
    } else {
        (0, 0, 0, 0)
    };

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
        retpoline_compiler: is_retpoline_compiled(),
        retpoline_required: !enhanced_ibrs,
        ssbd_supported: ssbd,
        ssbd_enabled: false,
        // SWAPGS is unconditional; RSB stuffing is policy-gated.
        swapgs_mitigated: true,
        rsb_stuffing_enabled: policy_enabled(),
    }
}

/// Pure Linux-aligned policy: enable global STIBP on boot only when STIBP is
/// supported and persistent hardware eIBRS is NOT active.
///
/// On eIBRS CPUs, STIBP is toggled dynamically per-task in `IA32_SPEC_CTRL`
/// for seccomp/pledge/`prctl(PR_SET_SPECULATION_CTRL)` tasks (matching Linux's
/// `STIBP: conditional` policy); on legacy CPUs it remains globally enabled.
#[inline]
pub const fn should_enable_global_stibp(stibp_supported: bool, eibrs_active: bool) -> bool {
    stibp_supported && !eibrs_active
}

/// Pure Linux-aligned policy: enable global SSBD on boot only when SSBD is
/// supported, the CPU does not advertise hardware `SSB_NO` immunity, and
/// persistent hardware eIBRS is NOT active.
///
/// On eIBRS CPUs, SSBD is toggled dynamically per-task in `IA32_SPEC_CTRL` for
/// seccomp/pledge/`prctl(PR_SET_SPECULATION_CTRL)` tasks (matching Linux's
/// `spec_store_bypass: prctl` + seccomp mitigation policy); on legacy CPUs
/// without `SSB_NO` it remains globally enabled.
#[inline]
pub const fn should_enable_global_ssbd(
    ssbd_supported: bool,
    eibrs_active: bool,
    ssb_no: bool,
) -> bool {
    ssbd_supported && !ssb_no && !eibrs_active
}

/// Pure Linux-aligned per-task `IA32_SPEC_CTRL` target computation.
///
/// Starts from the CPU's boot-time baseline MSR bits and layers per-task
/// `SPEC_CTRL_SSBD` (when supported and `!ssb_no`) and `SPEC_CTRL_STIBP`
/// (when supported) for seccomp/pledge/`prctl(PR_SET_SPECULATION_CTRL)` tasks.
#[inline]
pub const fn desired_task_spec_ctrl(
    base_msr: u64,
    stibp_supported: bool,
    ssbd_supported: bool,
    ssb_no: bool,
    task_ssbd: bool,
    task_stibp: bool,
) -> u64 {
    let mut msr = base_msr;
    if task_ssbd && ssbd_supported && !ssb_no {
        msr |= SPEC_CTRL_SSBD;
    }
    if task_stibp && stibp_supported {
        msr |= SPEC_CTRL_STIBP;
    }
    msr
}

/// Pure Linux-aligned conditional switch-IBPB predicate (`cond_mitigation`).
///
/// - No address-space change or no hardware IBPB -> `false`.
/// - Legacy CPU (`!eibrs_active`) -> `true` (unconditional IBPB on every CR3 switch).
/// - Active hardware eIBRS -> `true` iff the switch crosses security domains
///   (different effective UID/GID or unknown outgoing task) or either outgoing
///   or incoming task has `TIF_SPEC_IB` (seccomp/pledge/`PR_SPEC_INDIRECT_BRANCH`).
#[inline]
pub const fn should_issue_conditional_switch_ibpb(
    ibpb_supported: bool,
    eibrs_active: bool,
    address_space_changed: bool,
    cross_domain_or_spec_ib: bool,
) -> bool {
    if !address_space_changed || !ibpb_supported {
        return false;
    }
    !eibrs_active || cross_domain_or_spec_ib
}

/// Returns `true` iff the current CPU advertises `IA32_ARCH_CAPABILITIES.SSB_NO == 1`.
fn cpu_has_ssb_no() -> bool {
    if cpuid_max_basic_leaf() < 7 {
        return false;
    }
    let (_, _, _, edx) = cpuid_7_0();
    if (edx & (1 << 29)) == 0 {
        return false;
    }
    read_arch_capabilities().is_some_and(|cap| (cap & ARCH_CAP_SSB_NO) != 0)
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
/// This function applies mitigations to the calling CPU only.
/// For SMP systems, call `init_cpu()` on each Application Processor (AP)
/// during their initialization sequence.
pub fn init() -> Result<MitigationStatus, SpectreError> {
    let mut status = detect();
    let ssb_no = cpu_has_ssb_no();

    // Enable IBRS (Indirect Branch Restricted Speculation)
    if status.ibrs_supported {
        if enable_ibrs().is_ok() {
            status.ibrs_enabled = true;
        }
    }

    // Evaluate Linux-aligned eIBRS policy AFTER attempting `enable_ibrs()` so
    // an unexpected MSR failure fails closed to legacy STIBP/SSBD/IBPB.
    let eibrs_active = status.enhanced_ibrs && status.ibrs_enabled;

    // Enable STIBP (Single Thread Indirect Branch Predictors)
    if should_enable_global_stibp(status.stibp_supported, eibrs_active) {
        if enable_stibp().is_ok() {
            status.stibp_enabled = true;
        }
    }

    // Issue IBPB to clear any existing predictor state
    if status.ibpb_supported {
        let _ = issue_ibpb();
    }

    // Enable SSBD (Speculative Store Bypass Disable)
    if should_enable_global_ssbd(status.ssbd_supported, eibrs_active, ssb_no) {
        if enable_ssbd().is_ok() {
            status.ssbd_enabled = true;
        }
    }

    let base_msr = (if status.ibrs_enabled {
        SPEC_CTRL_IBRS
    } else {
        0
    }) | (if status.stibp_enabled {
        SPEC_CTRL_STIBP
    } else {
        0
    }) | (if status.ssbd_enabled {
        SPEC_CTRL_SSBD
    } else {
        0
    });
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    PER_CPU_SPEC_CTRL[cpu].0.store(base_msr, Ordering::Release);
    CACHED_BASE_SPEC_CTRL.store(base_msr, Ordering::Release);

    let mut caps = CAP_INITIALIZED;
    if status.ibpb_supported {
        caps |= CAP_IBPB_SUPPORTED;
    }
    if status.stibp_supported {
        caps |= CAP_STIBP_SUPPORTED;
    }
    if status.ssbd_supported {
        caps |= CAP_SSBD_SUPPORTED;
    }
    if ssb_no {
        caps |= CAP_SSB_NO;
    }
    if eibrs_active {
        caps |= CAP_EIBRS_ACTIVE;
    }
    CACHED_SPEC_CAPS.store(caps, Ordering::Release);

    // Publish the *actual* BSP floor before any Ok/Err return so
    // AP admission can compare against what this boot established — including
    // soft-fail (RetpolineRequired) boots that still continue on the BSP.
    publish_bsp_spectre_floor(&status, ssb_no);

    // Check if we have adequate protection
    if !status.hardened() {
        return Err(SpectreError::RetpolineRequired);
    }

    Ok(status)
}

/// Initialize Spectre mitigations for the current CPU.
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
    // Fail-closed heterogeneous SMP guard (unconditional across all hardening
    // profiles, strictly BEFORE `!policy_enabled()`): if the BSP skipped KPTI
    // based on hardware RDCL_NO immunity, every AP must also advertise RDCL_NO == 1.
    if !crate::kaslr::is_kpti_enabled() && !is_meltdown_immune() {
        return false;
    }

    if !policy_enabled() {
        return true;
    }
    let mut status = detect();
    let ssb_no = cpu_has_ssb_no();
    let floor = bsp_spectre_floor();

    // Enable IBRS if supported on this CPU
    if status.ibrs_supported {
        status.ibrs_enabled = enable_ibrs().is_ok();
    }

    let eibrs_active = status.enhanced_ibrs && status.ibrs_enabled;

    // Enable STIBP per the Linux-aligned policy (also honoring any BSP-enabled
    // floor bit so a stronger heterogeneous AP matches the BSP baseline).
    let need_stibp = should_enable_global_stibp(status.stibp_supported, eibrs_active)
        || (status.stibp_supported && floor.is_some_and(|f| f.stibp_enabled));
    if need_stibp {
        status.stibp_enabled = enable_stibp().is_ok();
    }

    // Issue IBPB to clear predictor state for this CPU
    if status.ibpb_supported {
        let _ = issue_ibpb();
    }

    // Enable SSBD per the Linux-aligned policy (also honoring any BSP-enabled
    // floor bit for stronger heterogeneous APs).
    let need_ssbd = should_enable_global_ssbd(status.ssbd_supported, eibrs_active, ssb_no)
        || (status.ssbd_supported && floor.is_some_and(|f| f.ssbd_enabled));
    if need_ssbd {
        status.ssbd_enabled = enable_ssbd().is_ok();
    }

    let ap_msr = (if status.ibrs_enabled {
        SPEC_CTRL_IBRS
    } else {
        0
    }) | (if status.stibp_enabled {
        SPEC_CTRL_STIBP
    } else {
        0
    }) | (if status.ssbd_enabled {
        SPEC_CTRL_SSBD
    } else {
        0
    });
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    PER_CPU_SPEC_CTRL[cpu].0.store(ap_msr, Ordering::Release);

    // AP admission is relative to the BSP-published floor,
    // not a second absolute RetpolineRequired gate that the BSP itself soft-
    // failed past. Homogeneous soft-fail (qemu64, no IBRS, no retpoline codegen)
    // admits; a weaker heterogeneous AP is still rejected fail-closed.
    meets_bsp_spectre_floor(&status, ssb_no)
}

/// Execute `f` with hardware interrupts disabled on bare metal so `IA32_SPEC_CTRL`
/// MSR read-modify-write and `PER_CPU_SPEC_CTRL` shadow updates remain atomic
/// against context switches and CPU migration.
#[inline]
fn with_spec_ctrl_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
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

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        let next = current | SPEC_CTRL_IBRS;
        msr.write(next);
        let readback = msr.read();
        if readback & SPEC_CTRL_IBRS == 0 {
            return Err(SpectreError::MsrIo("IBRS enable readback failed"));
        }
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        PER_CPU_SPEC_CTRL[cpu].0.store(readback, Ordering::Release);
        Ok(())
    })
}

/// Disable IBRS (not recommended for production).
pub fn disable_ibrs() -> Result<(), SpectreError> {
    let status = detect();
    if !status.ibrs_supported {
        return Err(SpectreError::Unsupported("IBRS not supported"));
    }

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        let next = current & !SPEC_CTRL_IBRS;
        msr.write(next);
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        PER_CPU_SPEC_CTRL[cpu].0.store(next, Ordering::Release);
    });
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

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        let next = current | SPEC_CTRL_STIBP;
        msr.write(next);
        let readback = msr.read();
        if readback & SPEC_CTRL_STIBP == 0 {
            return Err(SpectreError::MsrIo("STIBP enable readback failed"));
        }
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        PER_CPU_SPEC_CTRL[cpu].0.store(readback, Ordering::Release);
        Ok(())
    })
}

/// Enable SSBD (Speculative Store Bypass Disable).
///
/// Prevents speculative bypass of store operations that could leak data.
pub fn enable_ssbd() -> Result<(), SpectreError> {
    let status = detect();
    if !status.ssbd_supported {
        return Err(SpectreError::Unsupported("SSBD not supported"));
    }

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        let next = current | SPEC_CTRL_SSBD;
        msr.write(next);
        let readback = msr.read();
        if readback & SPEC_CTRL_SSBD == 0 {
            return Err(SpectreError::MsrIo("SSBD enable readback failed"));
        }
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        PER_CPU_SPEC_CTRL[cpu].0.store(readback, Ordering::Release);
        Ok(())
    })
}

/// Write `IA32_PRED_CMD.IBPB` on bare-metal x86-64 (no-op on hosted builds).
#[inline]
fn write_ibpb_msr() {
    #[cfg(target_os = "none")]
    unsafe {
        let mut msr = Msr::new(IA32_PRED_CMD);
        msr.write(PRED_CMD_IBPB);
    }
}

/// Fast cached IBPB support check (zero CPUID after `spectre::init()`).
#[inline]
fn ibpb_supported_fast() -> bool {
    let caps = CACHED_SPEC_CAPS.load(Ordering::Acquire);
    if (caps & CAP_INITIALIZED) != 0 {
        (caps & CAP_IBPB_SUPPORTED) != 0
    } else {
        detect().ibpb_supported
    }
}

/// Issue an Indirect Branch Predictor Barrier.
///
/// Clears all indirect branch predictors, preventing cross-context
/// speculation attacks. Should be called on context switches to
/// untrusted code.
pub fn issue_ibpb() -> Result<(), SpectreError> {
    if !ibpb_supported_fast() {
        return Err(SpectreError::Unsupported("IBPB not supported"));
    }

    write_ibpb_msr();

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

/// Pure decision helper for [`rsb_stuffing_required`] (unit-testable).
#[inline]
fn rsb_stuffing_required_from_arch_cap(arch_cap: Option<u64>) -> bool {
    if let Some(cap) = arch_cap {
        // Check RSBA / RRSBA BEFORE IBRS_ALL: eIBRS CPUs with RSBA or RRSBA
        // can still fall back to alternate predictors on RSB underflow and
        // therefore still require RSB stuffing on context switch.
        if (cap & (ARCH_CAP_RSBA | ARCH_CAP_RRSBA)) != 0 {
            return true;
        }
        // IBRS_ALL without RSBA/RRSBA means hardware fully handles RSB underflow.
        if (cap & ARCH_CAP_IBRS_ALL) != 0 {
            return false;
        }
    }
    // Conservative: stuff RSB if no definitive hardware protection.
    true
}

/// Check if RSB stuffing is required for this CPU.
///
/// RSB stuffing is needed when:
/// - CPU has RSBA or RRSBA set in IA32_ARCH_CAPABILITIES (even with eIBRS), or
/// - CPU doesn't have IBRS_ALL (full hardware mitigation), or
/// - No hardware mitigation is available
pub fn rsb_stuffing_required() -> bool {
    if cpuid_max_basic_leaf() < 7 {
        return true;
    }
    let (_, _, _, edx) = cpuid_7_0();
    let has_arch_cap = (edx & (1 << 29)) != 0;
    if !has_arch_cap {
        return true;
    }
    rsb_stuffing_required_from_arch_cap(read_arch_capabilities())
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
    // Removed `options(nostack)` — the `call` instructions push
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
/// Marked `unsafe` because this function executes stack-manipulating
/// assembly (`rsb_fill`) that pushes 32 return addresses and adjusts RSP.
/// Callers must ensure a valid kernel stack is active.  Visibility restricted to
/// `pub(crate)` because external crates should use `rsb_fill_on_context_switch()`
/// which documents the same safety requirement at a higher abstraction level.
#[inline]
pub(crate) unsafe fn fill_rsb_if_needed() {
    rsb_fill();
}

/// Return a `SPEC_CAP_*` bitmask describing active boot policy, hardware
/// capabilities (`SSBD`, `SSB_NO`, `STIBP`, `IBPB`), and whether boot policy
/// already forced global `SSBD` or indirect-branch mitigations on.
///
/// Used by `prctl(PR_GET_SPECULATION_CTRL / PR_SET_SPECULATION_CTRL)` so
/// userspace queries and mutations accurately match Linux `bugs.c` semantics.
pub fn speculation_ctrl_caps() -> u8 {
    let mut out = if policy_enabled() {
        SPEC_CAP_POLICY_ENABLED
    } else {
        0
    };
    let caps = CACHED_SPEC_CAPS.load(Ordering::Acquire);
    if (caps & CAP_INITIALIZED) != 0 {
        let base_msr = CACHED_BASE_SPEC_CTRL.load(Ordering::Acquire);
        if (caps & CAP_SSBD_SUPPORTED) != 0 {
            out |= SPEC_CAP_SSBD_SUPPORTED;
        }
        if (caps & CAP_SSB_NO) != 0 {
            out |= SPEC_CAP_SSB_NO;
        }
        if (base_msr & SPEC_CTRL_SSBD) != 0 {
            out |= SPEC_CAP_SSBD_GLOBAL;
        }
        if (caps & CAP_STIBP_SUPPORTED) != 0 {
            out |= SPEC_CAP_STIBP_SUPPORTED;
        }
        if (caps & CAP_IBPB_SUPPORTED) != 0 {
            out |= SPEC_CAP_IBPB_SUPPORTED;
        }
        if (base_msr & SPEC_CTRL_STIBP) != 0
            || ((caps & CAP_IBPB_SUPPORTED) != 0 && (caps & CAP_EIBRS_ACTIVE) == 0)
        {
            out |= SPEC_CAP_IB_GLOBAL;
        }
    } else {
        let st = detect();
        if st.ssbd_supported {
            out |= SPEC_CAP_SSBD_SUPPORTED;
        }
        if cpu_has_ssb_no() {
            out |= SPEC_CAP_SSB_NO;
        }
        if st.stibp_supported {
            out |= SPEC_CAP_STIBP_SUPPORTED;
        }
        if st.ibpb_supported {
            out |= SPEC_CAP_IBPB_SUPPORTED;
        }
    }
    out
}

/// Synchronize the current CPU's `IA32_SPEC_CTRL` MSR for a task's per-task
/// `SSBD` and `STIBP` requirements (`seccomp`, `pledge`, `PR_SET_SPECULATION_CTRL`).
///
/// Executes ZERO `WRMSR` instructions when the desired MSR value matches the
/// CPU's cached `PER_CPU_SPEC_CTRL[cpu]` value (the common case for normal tasks).
#[inline]
pub fn sync_current_task_spec_ctrl(task_ssbd: bool, task_stibp: bool) {
    if !policy_enabled() {
        return;
    }
    let caps = CACHED_SPEC_CAPS.load(Ordering::Acquire);
    if (caps & CAP_INITIALIZED) == 0 {
        return;
    }
    let desired = desired_task_spec_ctrl(
        CACHED_BASE_SPEC_CTRL.load(Ordering::Acquire),
        (caps & CAP_STIBP_SUPPORTED) != 0,
        (caps & CAP_SSBD_SUPPORTED) != 0,
        (caps & CAP_SSB_NO) != 0,
        task_ssbd,
        task_stibp,
    );
    let update = || {
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        if PER_CPU_SPEC_CTRL[cpu].0.load(Ordering::Relaxed) != desired {
            #[cfg(target_os = "none")]
            unsafe {
                let mut msr = Msr::new(IA32_SPEC_CTRL);
                msr.write(desired);
            }
            PER_CPU_SPEC_CTRL[cpu].0.store(desired, Ordering::Release);
        }
    };
    #[cfg(target_os = "none")]
    x86_64::instructions::interrupts::without_interrupts(update);
    #[cfg(not(target_os = "none"))]
    update();
}

/// Issue IBPB on context switch between address spaces.
///
/// Conservative helper that treats the switch as cross-domain (`SWITCH_FLAG_CROSS_DOMAIN`),
/// using the boot-cached capability summary (zero per-switch `CPUID`) with a
/// fail-closed `detect()` fallback before `spectre::init()`.
#[inline]
pub fn issue_ibpb_on_switch() {
    issue_ibpb_on_switch_flags(SWITCH_FLAG_ADDR_SPACE_CHANGED | SWITCH_FLAG_CROSS_DOMAIN);
}

#[inline]
fn issue_ibpb_on_switch_flags(flags: u8) {
    let address_space_changed = (flags & SWITCH_FLAG_ADDR_SPACE_CHANGED) != 0;
    if !address_space_changed {
        return;
    }
    let caps = CACHED_SPEC_CAPS.load(Ordering::Acquire);
    if (caps & CAP_INITIALIZED) == 0 {
        // Degraded/pre-init fallback: fail closed by probing hardware IBPB.
        if detect().ibpb_supported {
            write_ibpb_msr();
        }
        return;
    }
    let cross_domain_or_spec_ib =
        (flags & (SWITCH_FLAG_CROSS_DOMAIN | SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB)) != 0;
    if should_issue_conditional_switch_ibpb(
        (caps & CAP_IBPB_SUPPORTED) != 0,
        (caps & CAP_EIBRS_ACTIVE) != 0,
        true,
        cross_domain_or_spec_ib,
    ) {
        write_ibpb_msr();
    }
}

/// Full Linux-aligned context-switch mitigation hook invoked by the scheduler.
///
/// 1. Synchronizes per-task `IA32_SPEC_CTRL` (`SSBD`/`STIBP`) with zero `WRMSR`
///    when unchanged.
/// 2. Issues conditional `IBPB` on address-space switches when crossing security
///    domains (different UID/GID or unknown outgoing task), when either task has
///    `TIF_SPEC_IB` (`seccomp`/`pledge`/`PR_SPEC_INDIRECT_BRANCH`), or on legacy
///    non-eIBRS CPUs.
/// 3. Performs RSB stuffing before switching stacks.
pub fn context_switch_barrier_ex(flags: u8) {
    if !policy_enabled() {
        return;
    }
    sync_current_task_spec_ctrl(
        (flags & SWITCH_FLAG_NEXT_SSBD) != 0,
        (flags & SWITCH_FLAG_NEXT_STIBP) != 0,
    );
    if (flags & SWITCH_FLAG_ADDR_SPACE_CHANGED) != 0 {
        issue_ibpb_on_switch_flags(flags);
    }
    // SAFETY: scheduler callers invoke this on the outgoing task's valid kernel
    // stack before changing RSP.
    unsafe { rsb_fill_on_context_switch() };
}

/// Compatibility wrapper for callers without domain metadata
/// (fails closed by treating address-space changes as cross-domain).
pub fn context_switch_barrier(address_space_changed: bool) {
    let flags = if address_space_changed {
        SWITCH_FLAG_ADDR_SPACE_CHANGED | SWITCH_FLAG_CROSS_DOMAIN
    } else {
        0
    };
    context_switch_barrier_ex(flags);
}

/// Execve trust-domain replacement barrier.
///
/// Always issues IBPB when hardware supports it (zero per-call `CPUID` via the
/// boot-cached flag) plus RSB stuffing, even on eIBRS CPUs where same-domain
/// scheduler switches elide unconditional IBPB.
pub fn exec_barrier() {
    if !policy_enabled() {
        return;
    }
    try_ibpb();
    // SAFETY: invoked on the current task's valid kernel stack after exec
    // address-space commit.
    unsafe { rsb_fill_on_context_switch() };
}

// ============================================================================
// Internal Helper Functions
// ============================================================================

/// Read IA32_ARCH_CAPABILITIES MSR if available.
#[cfg(target_os = "none")]
fn read_arch_capabilities() -> Option<u64> {
    if cpuid_max_basic_leaf() < 7 {
        return None;
    }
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

/// Execute CPUID leaf 0 to query maximum supported basic leaf without touching
/// the stack (safe on both bare-metal no-red-zone and hosted red-zone targets).
#[inline]
fn cpuid_max_basic_leaf() -> u32 {
    unsafe { core::arch::x86_64::__cpuid(0).eax }
}

/// Execute CPUID leaf 7, subleaf 0 safely without touching the stack red-zone.
#[inline]
fn cpuid_7_0() -> (u32, u32, u32, u32) {
    let res = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
    (res.eax, res.ebx, res.ecx, res.edx)
}

/// Check current SPEC_CTRL MSR value, returning `0` if the CPU does not
/// implement `IA32_SPEC_CTRL` (avoiding `#GP` on CPUs like `qemu64`).
pub fn read_spec_ctrl() -> u64 {
    let status = detect();
    if !(status.ibrs_supported || status.stibp_supported || status.ssbd_supported) {
        return 0;
    }
    #[cfg(target_os = "none")]
    unsafe {
        let msr = Msr::new(IA32_SPEC_CTRL);
        msr.read()
    }
    #[cfg(not(target_os = "none"))]
    {
        0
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

    #[test]
    fn linux_aligned_spectre_policy_matches_eibrs_and_legacy_modes() {
        // Active eIBRS: boot baseline skips global STIBP/SSBD (toggled per-task)
        assert!(!should_enable_global_stibp(true, true));
        assert!(!should_enable_global_ssbd(true, true, false));
        assert!(!should_enable_global_ssbd(true, true, true));

        // Legacy CPU (eIBRS inactive) or failed eIBRS enablement: fail-closed
        // to full global STIBP + SSBD (unless SSB_NO).
        assert!(should_enable_global_stibp(true, false));
        assert!(!should_enable_global_stibp(false, false));
        assert!(should_enable_global_ssbd(true, false, false));
        assert!(!should_enable_global_ssbd(true, false, true)); // hardware SSB_NO
        assert!(!should_enable_global_ssbd(false, false, false));

        // Per-task SPEC_CTRL layering on eIBRS base (IBRS=1):
        // Normal task keeps baseline; seccomp/prctl task layers SSBD & STIBP
        // (except SSBD when hardware advertises SSB_NO).
        assert_eq!(
            desired_task_spec_ctrl(SPEC_CTRL_IBRS, true, true, false, false, false),
            SPEC_CTRL_IBRS
        );
        assert_eq!(
            desired_task_spec_ctrl(SPEC_CTRL_IBRS, true, true, false, true, true),
            SPEC_CTRL_IBRS | SPEC_CTRL_SSBD | SPEC_CTRL_STIBP
        );
        assert_eq!(
            desired_task_spec_ctrl(SPEC_CTRL_IBRS, true, true, true, true, true),
            SPEC_CTRL_IBRS | SPEC_CTRL_STIBP
        );

        // Conditional switch IBPB (cond_mitigation):
        // - Active eIBRS + same domain + normal tasks -> skip IBPB
        assert!(!should_issue_conditional_switch_ibpb(
            true, true, true, false
        ));
        // - Active eIBRS + cross-UID or seccomp/spec_ib -> MUST issue IBPB
        assert!(should_issue_conditional_switch_ibpb(true, true, true, true));
        // - Same address space (threads) -> skip IBPB
        assert!(!should_issue_conditional_switch_ibpb(
            true, true, false, true
        ));
        // - Legacy non-eIBRS + address space change -> ALWAYS issue IBPB
        assert!(should_issue_conditional_switch_ibpb(
            true, false, true, false
        ));
        // - CPU without IBPB -> never issue IBPB
        assert!(!should_issue_conditional_switch_ibpb(
            false, false, true, true
        ));
    }

    #[test]
    fn rsb_stuffing_checks_rsba_and_rrsba_before_ibrs_all() {
        assert!(rsb_stuffing_required_from_arch_cap(None));
        assert!(rsb_stuffing_required_from_arch_cap(Some(0)));
        assert!(rsb_stuffing_required_from_arch_cap(Some(
            ARCH_CAP_IBRS_ALL | ARCH_CAP_RSBA
        )));
        assert!(rsb_stuffing_required_from_arch_cap(Some(
            ARCH_CAP_IBRS_ALL | ARCH_CAP_RRSBA
        )));
        assert!(!rsb_stuffing_required_from_arch_cap(Some(
            ARCH_CAP_IBRS_ALL | ARCH_CAP_RDCL_NO
        )));
    }

    #[test]
    fn compiler_retpoline_satisfies_spectre_v2_hardening() {
        let mut status = MitigationStatus::empty();
        assert!(!status.hardened());
        assert!(!is_retpoline_compiled());
        status.retpoline_required = true;
        status.retpoline_compiler = true;
        assert!(status.hardened());
        assert_eq!(status.summary(), "Branch protection active");
    }
}
