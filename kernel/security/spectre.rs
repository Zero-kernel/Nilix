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
const CAP_SPEC_CTRL_SUPPORTED: u8 = 1 << 6;

/// Recognized x86 CPU vendors for speculation/Meltdown capability decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuVendor {
    Intel,
    Amd,
    Hygon,
    Other,
}

impl CpuVendor {
    #[inline]
    pub const fn from_signature(ebx: u32, edx: u32, ecx: u32) -> Self {
        let mut sig = [0u8; 12];
        let b = ebx.to_le_bytes();
        let d = edx.to_le_bytes();
        let c = ecx.to_le_bytes();
        sig[0] = b[0];
        sig[1] = b[1];
        sig[2] = b[2];
        sig[3] = b[3];
        sig[4] = d[0];
        sig[5] = d[1];
        sig[6] = d[2];
        sig[7] = d[3];
        sig[8] = c[0];
        sig[9] = c[1];
        sig[10] = c[2];
        sig[11] = c[3];
        match &sig {
            b"GenuineIntel" => Self::Intel,
            b"AuthenticAMD" => Self::Amd,
            b"HygonGenuine" => Self::Hygon,
            _ => Self::Other,
        }
    }

    #[inline]
    pub const fn is_amd_or_hygon(self) -> bool {
        matches!(self, Self::Amd | Self::Hygon)
    }
}

/// Active cross-privilege Spectre v2 mitigation mode selected for the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectreV2Mode {
    /// No effective cross-privilege branch protection active for this CPU model.
    None,
    /// Compiler retpoline (`-Z retpoline`) on a CPU where RET is not exposed to
    /// RSBA/RRSBA fallback or AMD Zen 1/2 Retbleed.
    Retpoline,
    /// Intel Enhanced IBRS (`IA32_ARCH_CAPABILITIES.IBRS_ALL` + `SPEC_CTRL.IBRS`).
    EnhancedIbrs,
    /// AMD Automatic IBRS (`CPUID 0x80000021 EAX[8]` + `IA32_EFER.AUTOIBRS`).
    AutoIbrs,
}

/// Pure, unit-testable snapshot of raw CPUID and MSR values used to decode
/// Spectre/Meltdown hardware capabilities across Intel, AMD, and Hygon CPUs.
#[derive(Debug, Clone, Copy)]
pub struct CpuSpecFeatures {
    pub vendor: CpuVendor,
    pub max_basic_leaf: u32,
    pub leaf1_eax: u32,
    pub leaf7_max_subleaf: u32,
    pub leaf7_0_edx: u32,
    pub leaf7_2_edx: u32,
    pub max_ext_leaf: u32,
    pub ext_8000_0008_ebx: u32,
    pub ext_8000_0021_eax: u32,
    pub arch_capabilities: Option<u64>,
    /// True when the CPU brand string identifies a generic synthetic virtual
    /// CPU (`QEMU Virtual CPU`, `Common KVM processor`) that may run atop a
    /// Meltdown-vulnerable host despite advertising `AuthenticAMD`.
    pub generic_virtual_cpu: bool,
}

impl CpuSpecFeatures {
    /// Compute the x86 display family from CPUID leaf 1 EAX.
    #[inline]
    pub const fn display_family(&self) -> u32 {
        if self.max_basic_leaf < 1 {
            return 0;
        }
        let base_family = (self.leaf1_eax >> 8) & 0xF;
        if base_family == 0xF {
            base_family + ((self.leaf1_eax >> 20) & 0xFF)
        } else {
            base_family
        }
    }

    /// Compute the x86 display model from CPUID leaf 1 EAX.
    #[inline]
    pub const fn display_model(&self) -> u32 {
        if self.max_basic_leaf < 1 {
            return 0;
        }
        let base_family = (self.leaf1_eax >> 8) & 0xF;
        let base_model = (self.leaf1_eax >> 4) & 0xF;
        let ext_model = (self.leaf1_eax >> 16) & 0xF;
        if base_family == 6 || base_family == 0xF {
            (ext_model << 4) | base_model
        } else {
            base_model
        }
    }

    /// True on Intel Skylake-class / Ice Lake-L / Lakefield / Rocket Lake models
    /// that suffer from RSB Alternate (RSBA) / Retbleed fallback even when
    /// firmware or a hypervisor omits `IA32_ARCH_CAPABILITIES.RSBA`.
    #[inline]
    pub const fn is_intel_skylake_rsba(&self) -> bool {
        if !matches!(self.vendor, CpuVendor::Intel) || self.display_family() != 6 {
            return false;
        }
        matches!(
            self.display_model(),
            0x4E | 0x5E | 0x55 | 0x66 | 0x7E | 0x8A | 0x8E | 0x9E | 0xA5 | 0xA6 | 0xA7
        )
    }

    /// True when the CPU is architecturally immune to MDS:
    /// - `IA32_ARCH_CAPABILITIES.MDS_NO == 1`, or
    /// - Genuine AMD / Hygon CPUs (excluding generic synthetic `QEMU Virtual CPU`
    ///   / `Common KVM processor` models, which may run on an MDS-vulnerable host).
    #[inline]
    pub const fn is_mds_immune(&self) -> bool {
        let arch_mds_no = if self.max_basic_leaf >= 7 && (self.leaf7_0_edx & (1 << 29)) != 0 {
            match self.arch_capabilities {
                Some(cap) => (cap & ARCH_CAP_MDS_NO) != 0,
                None => false,
            }
        } else {
            false
        };
        arch_mds_no || (self.vendor.is_amd_or_hygon() && !self.generic_virtual_cpu)
    }

    /// True on AMD families 0x15 (Bulldozer), 0x16 (Jaguar), 0x17 (Zen 1/Zen 2)
    /// and Hygon Dhyana (family 0x18), where `RET` instructions are predicted by
    /// the BTB (Retbleed) and compiler retpoline alone is insufficient.
    #[inline]
    pub const fn is_retbleed_zen12(&self) -> bool {
        let family = self.display_family();
        match self.vendor {
            CpuVendor::Amd => matches!(family, 0x15 | 0x16 | 0x17),
            CpuVendor::Hygon => family == 0x18,
            _ => false,
        }
    }

    /// True when hardware explicitly guarantees Speculative Store Bypass
    /// immunity via Intel `IA32_ARCH_CAPABILITIES.SSB_NO` or AMD/Hygon
    /// `CPUID 0x80000008 EBX[26]`.
    #[inline]
    pub const fn has_ssb_no(&self) -> bool {
        let intel_ssb_no = if self.max_basic_leaf >= 7 && (self.leaf7_0_edx & (1 << 29)) != 0 {
            match self.arch_capabilities {
                Some(cap) => (cap & ARCH_CAP_SSB_NO) != 0,
                None => false,
            }
        } else {
            false
        };
        let amd_ssb_no = self.vendor.is_amd_or_hygon()
            && self.max_ext_leaf >= 0x8000_0008
            && (self.ext_8000_0008_ebx & AMD_EXT8_SSB_NO) != 0;
        intel_ssb_no || amd_ssb_no
    }

    /// True when the CPU is architecturally immune to Meltdown:
    /// - Intel/any vendor advertising `IA32_ARCH_CAPABILITIES.RDCL_NO == 1`, or
    /// - AuthenticAMD / HygonGenuine CPUs (excluding generic synthetic
    ///   `QEMU Virtual CPU` / `Common KVM processor` models, which may run on
    ///   a Meltdown-vulnerable Intel host and must keep KPTI enabled).
    #[inline]
    pub const fn is_meltdown_immune(&self) -> bool {
        if meltdown_immune_from_cpuid_and_msr(
            self.max_basic_leaf,
            self.leaf7_0_edx,
            self.arch_capabilities,
        ) {
            return true;
        }
        self.vendor.is_amd_or_hygon() && !self.generic_virtual_cpu
    }
}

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
const SPEC_CTRL_BASE_UNINIT: u64 = u64::MAX;

#[repr(align(64))]
struct CacheAlignedSpecCtrl {
    current: AtomicU64,
    base: AtomicU64,
    caps: AtomicU8,
}

impl CacheAlignedSpecCtrl {
    const fn new(val: u64) -> Self {
        Self {
            current: AtomicU64::new(val),
            base: AtomicU64::new(SPEC_CTRL_BASE_UNINIT),
            caps: AtomicU8::new(0),
        }
    }
}

#[inline]
const fn pack_cpu_spec_caps(status: &MitigationStatus, ssb_no: bool, hw_ibrs_active: bool) -> u8 {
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
    if hw_ibrs_active {
        caps |= CAP_EIBRS_ACTIVE;
    }
    if status.spec_ctrl_supported {
        caps |= CAP_SPEC_CTRL_SUPPORTED;
    }
    caps
}

/// Capture the current CPU's live `IA32_SPEC_CTRL` baseline after boot-time
/// enablement. On bare metal this reads the hardware MSR directly so any
/// pre-existing bits (e.g. `BHI_DIS_S` bit 10) are preserved across task
/// switches instead of being cleared on the first STIBP/SSBD update.
fn read_spec_ctrl_baseline(status: &MitigationStatus) -> u64 {
    let fallback = (if status.ibrs_enabled {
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
    }) | (if status.rrsba_dis_s_enabled {
        SPEC_CTRL_RRSBA_DIS_S
    } else {
        0
    });
    #[cfg(target_os = "none")]
    {
        if status.spec_ctrl_supported {
            return with_spec_ctrl_irqs_disabled(|| unsafe { Msr::new(IA32_SPEC_CTRL).read() });
        }
    }
    fallback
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
    spec_ctrl_supported: bool,
    ibrs_supported: bool,
    ibrs_enabled: bool,
    enhanced_ibrs: bool,
    auto_ibrs_supported: bool,
    auto_ibrs_enabled: bool,
    rrsba_dis_s_enabled: bool,
    retpoline_safe: bool,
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
        spec_ctrl_supported: status.spec_ctrl_supported,
        ibrs_supported: status.ibrs_supported,
        ibrs_enabled: status.ibrs_enabled,
        enhanced_ibrs: status.enhanced_ibrs,
        auto_ibrs_supported: status.auto_ibrs_supported,
        auto_ibrs_enabled: status.auto_ibrs_enabled,
        rrsba_dis_s_enabled: status.rrsba_dis_s_enabled,
        retpoline_safe: status.retpoline_safe,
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
    if floor.spec_ctrl_supported && !ap.spec_ctrl_supported {
        return false;
    }
    if floor.ibrs_supported && !ap.ibrs_supported {
        return false;
    }
    if floor.enhanced_ibrs && !ap.enhanced_ibrs {
        return false;
    }
    if floor.auto_ibrs_supported && !ap.auto_ibrs_supported {
        return false;
    }
    let ap_hw_ibrs =
        (ap.enhanced_ibrs && ap.ibrs_enabled) || (ap.auto_ibrs_supported && ap.auto_ibrs_enabled);
    if floor.retpoline_safe && !ap.retpoline_safe && !ap_hw_ibrs {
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
    if floor.auto_ibrs_enabled && !ap.auto_ibrs_enabled {
        return false;
    }
    if floor.rrsba_dis_s_enabled && ap.rrsba && !ap.rrsba_dis_s_enabled {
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
    /// CPU vendor decoded from CPUID leaf 0.
    pub vendor: CpuVendor,
    /// `IA32_SPEC_CTRL` MSR (0x48) is implemented by this CPU.
    /// Tracked separately from `ibpb_supported` because some AMD CPUs
    /// implement `IA32_PRED_CMD` (IBPB) without `IA32_SPEC_CTRL`.
    pub spec_ctrl_supported: bool,
    /// Intel IBRS supported by CPU (`CPUID.(7,0):EDX[26]`).
    pub ibrs_supported: bool,
    /// `IA32_SPEC_CTRL.IBRS` currently enabled (used only for eIBRS).
    pub ibrs_enabled: bool,
    /// Enhanced IBRS capability (`IBRS_ALL`); legacy IBRS requires entry writes
    /// and is NOT enabled persistently in user mode.
    pub enhanced_ibrs: bool,
    /// AMD Automatic IBRS supported (`CPUID 0x80000021 EAX[8]`).
    pub auto_ibrs_supported: bool,
    /// AMD Automatic IBRS currently enabled (`IA32_EFER[21]`).
    pub auto_ibrs_enabled: bool,
    /// `IA32_ARCH_CAPABILITIES.RSBA` reported by CPU.
    pub rsba: bool,
    /// `IA32_ARCH_CAPABILITIES.RRSBA` reported by CPU.
    pub rrsba: bool,
    /// `CPUID.(7,2):EDX[2]` (`RRSBA_CTRL`) supported (`SPEC_CTRL.RRSBA_DIS_S`).
    pub rrsba_dis_s_supported: bool,
    /// `IA32_SPEC_CTRL.RRSBA_DIS_S` (bit 6) currently enabled.
    pub rrsba_dis_s_enabled: bool,
    /// True iff compiler retpoline provides safe Spectre v2 protection on this
    /// CPU (false on RSBA/RRSBA Intel CPUs and AMD Zen 1/2 Retbleed CPUs).
    pub retpoline_safe: bool,
    /// Active Spectre v2 mitigation mode selected for this CPU.
    pub spectre_v2_mode: SpectreV2Mode,
    /// IBPB supported by CPU (`CPUID.(7,0):EDX[26]` or AMD `0x80000008 EBX[12]`).
    pub ibpb_supported: bool,
    /// STIBP supported by CPU (`CPUID.(7,0):EDX[27]` or AMD `0x80000008 EBX[15]`).
    pub stibp_supported: bool,
    /// STIBP currently enabled globally in `IA32_SPEC_CTRL`.
    pub stibp_enabled: bool,
    /// Compiler retpoline compiled into the bare-metal kernel (`-Z retpoline`)
    /// and verified by the final-ELF indirect-branch coverage oracle.
    pub retpoline_compiler: bool,
    /// Retpoline required (no persistent hardware eIBRS / AutoIBRS mitigation)
    pub retpoline_required: bool,
    /// SSBD (Speculative Store Bypass Disable) supported
    pub ssbd_supported: bool,
    /// SSBD enabled globally in `IA32_SPEC_CTRL`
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
            vendor: CpuVendor::Other,
            spec_ctrl_supported: false,
            ibrs_supported: false,
            ibrs_enabled: false,
            enhanced_ibrs: false,
            auto_ibrs_supported: false,
            auto_ibrs_enabled: false,
            rsba: false,
            rrsba: false,
            rrsba_dis_s_supported: false,
            rrsba_dis_s_enabled: false,
            retpoline_safe: true,
            spectre_v2_mode: SpectreV2Mode::None,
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

    /// Compute the effective cross-privilege Spectre v2 protection mode active
    /// for this CPU status.
    #[inline]
    pub const fn active_spectre_v2_mode(&self) -> SpectreV2Mode {
        if self.enhanced_ibrs && self.ibrs_enabled {
            SpectreV2Mode::EnhancedIbrs
        } else if self.auto_ibrs_supported && self.auto_ibrs_enabled {
            SpectreV2Mode::AutoIbrs
        } else if self.retpoline_compiler && self.retpoline_safe {
            SpectreV2Mode::Retpoline
        } else {
            SpectreV2Mode::None
        }
    }

    /// Whether an implemented cross-privilege branch protection path matching
    /// this CPU's microarchitecture is active.
    ///
    /// - Intel eIBRS (`IBRS_ALL` + `SPEC_CTRL.IBRS=1`): active.
    /// - AMD Automatic IBRS (`CPUID 0x80000021 EAX[8]` + `EFER.AUTOIBRS=1`): active.
    /// - Compiler retpoline (`-Z retpoline`): active ONLY when `retpoline_safe`
    ///   is true (i.e. CPU does not report `RSBA`/`RRSBA` and is not AMD Zen 1/2
    ///   or Hygon Dhyana Retbleed where `RET` is predicted by the BTB).
    /// - Legacy boot-only IBRS and STIBP alone do NOT satisfy this check.
    pub fn hardened(&self) -> bool {
        self.active_spectre_v2_mode() != SpectreV2Mode::None
    }

    /// Check if any mitigation was enabled.
    pub fn any_enabled(&self) -> bool {
        self.ibrs_enabled
            || self.auto_ibrs_enabled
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
/// IA32_EFER MSR - Extended Feature Enable Register (AMD AutoIBRS bit 21)
const IA32_EFER: u32 = 0xC000_0080;

// IA32_SPEC_CTRL bits
const SPEC_CTRL_IBRS: u64 = 1 << 0; // Indirect Branch Restricted Speculation
const SPEC_CTRL_STIBP: u64 = 1 << 1; // Single Thread Indirect Branch Predictors
const SPEC_CTRL_SSBD: u64 = 1 << 2; // Speculative Store Bypass Disable
const SPEC_CTRL_RRSBA_DIS_S: u64 = 1 << 6; // Disable RRSBA fallback in supervisor mode

// IA32_EFER bits
const EFER_AUTOIBRS: u64 = 1 << 21; // AMD Automatic IBRS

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

// CPUID.(7,2):EDX bits
const LEAF7_2_EDX_RRSBA_CTRL: u32 = 1 << 2; // IA32_SPEC_CTRL.RRSBA_DIS_S/U supported

// AMD / Hygon CPUID 0x80000008 EBX bits
const AMD_EXT8_IBPB: u32 = 1 << 12;
const AMD_EXT8_IBRS: u32 = 1 << 14;
const AMD_EXT8_STIBP: u32 = 1 << 15;
const AMD_EXT8_SSBD: u32 = 1 << 24;
const AMD_EXT8_SSB_NO: u32 = 1 << 26;

// AMD / Hygon CPUID 0x80000021 EAX bits
const AMD_EXT21_AUTO_IBRS: u32 = 1 << 8;

// ============================================================================
// Detection Functions
// ============================================================================

/// Pure, unit-testable CPUID + MSR decoder for Spectre/Meltdown capabilities.
pub fn decode_mitigation_status(
    features: &CpuSpecFeatures,
    retpoline_compiler: bool,
    rsb_policy_enabled: bool,
) -> MitigationStatus {
    let edx = if features.max_basic_leaf >= 7 {
        features.leaf7_0_edx
    } else {
        0
    };

    // Intel leaf 7, subleaf 0 EDX bits
    let intel_ibrs_ibpb = (edx & (1 << 26)) != 0;
    let intel_stibp = (edx & (1 << 27)) != 0;
    let has_arch_cap = features.max_basic_leaf >= 7 && (edx & (1 << 29)) != 0;
    let intel_ssbd = (edx & (1 << 31)) != 0;

    // Intel leaf 7, subleaf 2 EDX bit 2: RRSBA_CTRL (SPEC_CTRL.RRSBA_DIS_S)
    let rrsba_dis_s_supported = features.max_basic_leaf >= 7
        && features.leaf7_max_subleaf >= 2
        && (features.leaf7_2_edx & LEAF7_2_EDX_RRSBA_CTRL) != 0;

    // AMD / Hygon extended leaves 0x80000008 EBX and 0x80000021 EAX.
    // Do NOT OR AMD legacy IBRS (EBX[14]) into `ibrs_supported`: AMD legacy
    // IBRS is not an eIBRS equivalent and must not be left set persistently.
    let (amd_ibpb, amd_ibrs, amd_stibp, amd_ssbd, auto_ibrs_supported) =
        if features.vendor.is_amd_or_hygon() {
            let ext8 = if features.max_ext_leaf >= 0x8000_0008 {
                features.ext_8000_0008_ebx
            } else {
                0
            };
            let ext21 = if features.max_ext_leaf >= 0x8000_0021 {
                features.ext_8000_0021_eax
            } else {
                0
            };
            (
                (ext8 & AMD_EXT8_IBPB) != 0,
                (ext8 & AMD_EXT8_IBRS) != 0,
                (ext8 & AMD_EXT8_STIBP) != 0,
                (ext8 & AMD_EXT8_SSBD) != 0,
                (ext21 & AMD_EXT21_AUTO_IBRS) != 0,
            )
        } else {
            (false, false, false, false, false)
        };

    let ibpb_supported = intel_ibrs_ibpb || amd_ibpb;
    let stibp_supported = intel_stibp || amd_stibp;
    let ssbd_supported = intel_ssbd || amd_ssbd;
    // Track IA32_SPEC_CTRL MSR presence separately from IBPB-only AMD parts.
    let spec_ctrl_supported = intel_ibrs_ibpb
        || intel_stibp
        || intel_ssbd
        || rrsba_dis_s_supported
        || amd_ibrs
        || amd_stibp
        || amd_ssbd;

    let mut enhanced_ibrs = false;
    let mut rsba = false;
    let mut rrsba = false;

    if has_arch_cap {
        if let Some(capabilities) = features.arch_capabilities {
            enhanced_ibrs = intel_ibrs_ibpb && (capabilities & ARCH_CAP_IBRS_ALL) != 0;
            rsba = (capabilities & ARCH_CAP_RSBA) != 0;
            rrsba = (capabilities & ARCH_CAP_RRSBA) != 0;
        }
    }
    // Skylake-class Intel CPUs are RSBA-susceptible even when firmware or a
    // hypervisor omits IA32_ARCH_CAPABILITIES.RSBA.
    if features.is_intel_skylake_rsba() {
        rsba = true;
    }

    // Retpoline relies on RET being predicted exclusively from the RSB.
    // On Intel RSBA/RRSBA parts without eIBRS and on AMD Zen 1/2 (family 0x17)
    // / Hygon Dhyana (family 0x18) Retbleed parts, RET can fall back to the
    // indirect branch predictor / BTB, so retpoline alone is not sufficient.
    let retpoline_safe = !rsba && !rrsba && !features.is_retbleed_zen12();

    let mut status = MitigationStatus {
        vendor: features.vendor,
        spec_ctrl_supported,
        ibrs_supported: intel_ibrs_ibpb,
        ibrs_enabled: false,
        enhanced_ibrs,
        auto_ibrs_supported,
        auto_ibrs_enabled: false,
        rsba,
        rrsba,
        rrsba_dis_s_supported,
        rrsba_dis_s_enabled: false,
        retpoline_safe,
        spectre_v2_mode: SpectreV2Mode::None,
        ibpb_supported,
        stibp_supported,
        stibp_enabled: false,
        retpoline_compiler,
        retpoline_required: !enhanced_ibrs && !auto_ibrs_supported,
        ssbd_supported,
        ssbd_enabled: false,
        // SWAPGS is unconditional; RSB stuffing is policy-gated.
        swapgs_mitigated: true,
        rsb_stuffing_enabled: rsb_policy_enabled,
    };
    status.spectre_v2_mode = status.active_spectre_v2_mode();
    status
}

/// Detect CPU support for Spectre/Meltdown mitigations.
pub fn detect() -> MitigationStatus {
    let features = probe_cpu_spec_features();
    decode_mitigation_status(&features, is_retpoline_compiled(), policy_enabled())
}

/// Pure Linux-aligned policy: enable global STIBP on boot only when STIBP is
/// supported and persistent hardware eIBRS is NOT active.
///
/// On eIBRS CPUs, STIBP is toggled dynamically per-task in `IA32_SPEC_CTRL`
/// for seccomp/pledge/`prctl(PR_SET_SPECULATION_CTRL)` tasks (matching Linux's
/// `STIBP: conditional` policy); on legacy Intel CPUs it remains globally enabled.
#[inline]
pub const fn should_enable_global_stibp(stibp_supported: bool, eibrs_active: bool) -> bool {
    stibp_supported && !eibrs_active
}

/// Vendor-aware STIBP boot policy: on AMD and Hygon CPUs, STIBP is decided
/// per-task (`prctl`/`seccomp`) rather than forced globally on boot.
#[inline]
pub const fn should_enable_global_stibp_for_vendor(
    stibp_supported: bool,
    hw_ibrs_active: bool,
    is_amd_or_hygon: bool,
) -> bool {
    stibp_supported && !hw_ibrs_active && !is_amd_or_hygon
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

/// Returns `true` iff the current CPU advertises hardware SSB immunity
/// (`IA32_ARCH_CAPABILITIES.SSB_NO == 1` or AMD/Hygon `CPUID 0x80000008 EBX[26]`).
fn cpu_has_ssb_no() -> bool {
    probe_cpu_spec_features().has_ssb_no()
}

/// Observe enablement on the current CPU. Capability discovery alone reports
/// no enabled MSR bits. Native observation stays on one CPU with IRQs masked;
/// hosted builds never execute the privileged reads.
pub fn current_cpu_status() -> MitigationStatus {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut status = detect();
            if status.spec_ctrl_supported {
                let value = unsafe { Msr::new(IA32_SPEC_CTRL).read() };
                status.ibrs_enabled = status.ibrs_supported && (value & SPEC_CTRL_IBRS) != 0;
                status.stibp_enabled = status.stibp_supported && (value & SPEC_CTRL_STIBP) != 0;
                status.ssbd_enabled = status.ssbd_supported && (value & SPEC_CTRL_SSBD) != 0;
                status.rrsba_dis_s_enabled =
                    status.rrsba_dis_s_supported && (value & SPEC_CTRL_RRSBA_DIS_S) != 0;
            }
            if status.auto_ibrs_supported {
                let efer = unsafe { Msr::new(IA32_EFER).read() };
                status.auto_ibrs_enabled = (efer & EFER_AUTOIBRS) != 0;
            }
            status.spectre_v2_mode = status.active_spectre_v2_mode();
            status
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        detect()
    }
}

/// Pure, testable Linux-aligned Meltdown immunity decision for `IA32_ARCH_CAPABILITIES`.
///
/// Matches Linux `arch/x86/kernel/cpu/common.c`: on Intel/generic CPUs,
/// Meltdown immunity requires CPUID leaf 7, subleaf 0, EDX[29]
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

/// Returns `true` iff the current CPU hardware is architecturally immune to
/// Meltdown: either `IA32_ARCH_CAPABILITIES.RDCL_NO == 1` or a genuine
/// AMD/Hygon processor (excluding generic synthetic `QEMU Virtual CPU` /
/// `Common KVM processor` models, which fail closed and keep KPTI enabled).
pub fn is_meltdown_immune() -> bool {
    probe_cpu_spec_features().is_meltdown_immune()
}

/// Get detailed CPU vulnerability information.
pub fn get_vulnerabilities() -> VulnerabilityInfo {
    let features = probe_cpu_spec_features();

    VulnerabilityInfo {
        meltdown_susceptible: !features.is_meltdown_immune(),
        spectre_v1_susceptible: true, // Always assume susceptible
        spectre_v2_susceptible: true,
        ssb_susceptible: !features.has_ssb_no(),
        mds_susceptible: !features.is_mds_immune(),
    }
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
    let features = probe_cpu_spec_features();
    let mut status = decode_mitigation_status(&features, is_retpoline_compiled(), policy_enabled());
    let ssb_no = features.has_ssb_no();

    // Enable persistent hardware IBRS ONLY for Enhanced IBRS (IBRS_ALL).
    // Legacy Intel IBRS requires an MSR write on every kernel entry; setting it
    // once at boot leaves IBRS=1 in user mode (hurting performance) without
    // protecting kernel returns/indirect branches.
    if status.enhanced_ibrs {
        if enable_ibrs().is_ok() {
            status.ibrs_enabled = true;
        }
    }

    // On Intel CPUs with RRSBA + RRSBA_CTRL, disable supervisor RRSBA fallback
    // via IA32_SPEC_CTRL.RRSBA_DIS_S (bit 6).
    if status.spec_ctrl_supported && status.rrsba && status.rrsba_dis_s_supported {
        if enable_rrsba_dis_s().is_ok() {
            status.rrsba_dis_s_enabled = true;
        }
    }

    // On AMD CPUs with Automatic IBRS (CPUID 0x80000021 EAX[8]), enable
    // IA32_EFER.AUTOIBRS (bit 21) as the eIBRS equivalent.
    if status.auto_ibrs_supported && !(status.enhanced_ibrs && status.ibrs_enabled) {
        if enable_auto_ibrs().is_ok() {
            status.auto_ibrs_enabled = true;
        }
    }

    // Evaluate persistent hardware IBRS policy AFTER attempting enablement so
    // an unexpected MSR failure fails closed to legacy STIBP/SSBD/IBPB.
    let hw_ibrs_active = (status.enhanced_ibrs && status.ibrs_enabled)
        || (status.auto_ibrs_supported && status.auto_ibrs_enabled);

    // Enable global STIBP on legacy Intel CPUs; on eIBRS/AutoIBRS and AMD/Hygon
    // CPUs, STIBP is decided per task via IA32_SPEC_CTRL.
    if status.spec_ctrl_supported
        && should_enable_global_stibp_for_vendor(
            status.stibp_supported,
            hw_ibrs_active,
            status.vendor.is_amd_or_hygon(),
        )
    {
        if enable_stibp().is_ok() {
            status.stibp_enabled = true;
        }
    }

    // Issue IBPB to clear any existing predictor state (directly from this CPU's
    // probed capability, without consulting BSP-only `CACHED_SPEC_CAPS`).
    if status.ibpb_supported {
        write_ibpb_msr();
    }

    // Enable SSBD (Speculative Store Bypass Disable)
    if status.spec_ctrl_supported
        && should_enable_global_ssbd(status.ssbd_supported, hw_ibrs_active, ssb_no)
    {
        if enable_ssbd().is_ok() {
            status.ssbd_enabled = true;
        }
    }

    let base_msr = read_spec_ctrl_baseline(&status);
    // Reflect any firmware-inherited IA32_SPEC_CTRL bits into `status` BEFORE
    // publishing `BSP_SPECTRE_FLOOR` so AP admission enforces the same baseline
    // that `speculation_ctrl_caps()` advertises to userspace `prctl`.
    if status.spec_ctrl_supported {
        status.ibrs_enabled |= status.ibrs_supported && (base_msr & SPEC_CTRL_IBRS) != 0;
        status.stibp_enabled |= status.stibp_supported && (base_msr & SPEC_CTRL_STIBP) != 0;
        status.ssbd_enabled |= status.ssbd_supported && (base_msr & SPEC_CTRL_SSBD) != 0;
        status.rrsba_dis_s_enabled |=
            status.rrsba_dis_s_supported && (base_msr & SPEC_CTRL_RRSBA_DIS_S) != 0;
    }
    status.spectre_v2_mode = status.active_spectre_v2_mode();
    let hw_ibrs_active = (status.enhanced_ibrs && status.ibrs_enabled)
        || (status.auto_ibrs_supported && status.auto_ibrs_enabled);

    let caps = pack_cpu_spec_caps(&status, ssb_no, hw_ibrs_active);
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    PER_CPU_SPEC_CTRL[cpu]
        .current
        .store(base_msr, Ordering::Release);
    PER_CPU_SPEC_CTRL[cpu]
        .base
        .store(base_msr, Ordering::Release);
    PER_CPU_SPEC_CTRL[cpu].caps.store(caps, Ordering::Release);
    CACHED_BASE_SPEC_CTRL.store(base_msr, Ordering::Release);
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
    // based on hardware Meltdown immunity, every AP must also be Meltdown-immune.
    if !crate::kaslr::is_kpti_enabled() && !is_meltdown_immune() {
        return false;
    }

    if !policy_enabled() {
        return true;
    }
    let features = probe_cpu_spec_features();
    let mut status = decode_mitigation_status(&features, is_retpoline_compiled(), policy_enabled());
    let ssb_no = features.has_ssb_no();
    let floor = bsp_spectre_floor();

    // Enable persistent SPEC_CTRL.IBRS only for Enhanced IBRS (IBRS_ALL)
    if status.enhanced_ibrs {
        status.ibrs_enabled = enable_ibrs().is_ok();
    }

    if status.spec_ctrl_supported && status.rrsba && status.rrsba_dis_s_supported {
        status.rrsba_dis_s_enabled = enable_rrsba_dis_s().is_ok();
    }

    if status.auto_ibrs_supported && !(status.enhanced_ibrs && status.ibrs_enabled) {
        status.auto_ibrs_enabled = enable_auto_ibrs().is_ok();
    }

    let hw_ibrs_active = (status.enhanced_ibrs && status.ibrs_enabled)
        || (status.auto_ibrs_supported && status.auto_ibrs_enabled);

    // Enable STIBP per the Linux-aligned policy (also honoring any BSP-enabled
    // floor bit so a stronger heterogeneous AP matches the BSP baseline).
    let need_stibp = status.spec_ctrl_supported
        && (should_enable_global_stibp_for_vendor(
            status.stibp_supported,
            hw_ibrs_active,
            status.vendor.is_amd_or_hygon(),
        ) || (status.stibp_supported && floor.is_some_and(|f| f.stibp_enabled)));
    if need_stibp {
        status.stibp_enabled = enable_stibp().is_ok();
    }

    // Issue IBPB to clear predictor state for this AP directly using its own
    // probed capability (even if the BSP lacked IBPB).
    if status.ibpb_supported {
        write_ibpb_msr();
    }

    // Enable SSBD per the Linux-aligned policy (also honoring any BSP-enabled
    // floor bit for stronger heterogeneous APs).
    let need_ssbd = status.spec_ctrl_supported
        && (should_enable_global_ssbd(status.ssbd_supported, hw_ibrs_active, ssb_no)
            || (status.ssbd_supported && floor.is_some_and(|f| f.ssbd_enabled)));
    if need_ssbd {
        status.ssbd_enabled = enable_ssbd().is_ok();
    }

    let ap_msr = read_spec_ctrl_baseline(&status);
    if status.spec_ctrl_supported {
        status.ibrs_enabled |= status.ibrs_supported && (ap_msr & SPEC_CTRL_IBRS) != 0;
        status.stibp_enabled |= status.stibp_supported && (ap_msr & SPEC_CTRL_STIBP) != 0;
        status.ssbd_enabled |= status.ssbd_supported && (ap_msr & SPEC_CTRL_SSBD) != 0;
        status.rrsba_dis_s_enabled |=
            status.rrsba_dis_s_supported && (ap_msr & SPEC_CTRL_RRSBA_DIS_S) != 0;
    }
    status.spectre_v2_mode = status.active_spectre_v2_mode();
    let hw_ibrs_active = (status.enhanced_ibrs && status.ibrs_enabled)
        || (status.auto_ibrs_supported && status.auto_ibrs_enabled);

    let ap_caps = pack_cpu_spec_caps(&status, ssb_no, hw_ibrs_active);
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    PER_CPU_SPEC_CTRL[cpu]
        .current
        .store(ap_msr, Ordering::Release);
    PER_CPU_SPEC_CTRL[cpu].base.store(ap_msr, Ordering::Release);
    PER_CPU_SPEC_CTRL[cpu]
        .caps
        .store(ap_caps, Ordering::Release);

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
        PER_CPU_SPEC_CTRL[cpu]
            .current
            .store(readback, Ordering::Release);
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
        PER_CPU_SPEC_CTRL[cpu]
            .current
            .store(next, Ordering::Release);
    });
    Ok(())
}

/// Enable AMD Automatic IBRS by setting `IA32_EFER.AUTOIBRS` (bit 21).
pub fn enable_auto_ibrs() -> Result<(), SpectreError> {
    let status = detect();
    if !status.auto_ibrs_supported {
        return Err(SpectreError::Unsupported("AutoIBRS not supported"));
    }

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_EFER);
        let current = msr.read();
        let next = current | EFER_AUTOIBRS;
        msr.write(next);
        let readback = msr.read();
        if (readback & EFER_AUTOIBRS) == 0 {
            return Err(SpectreError::MsrIo("AutoIBRS enable readback failed"));
        }
        Ok(())
    })
}

/// Enable `IA32_SPEC_CTRL.RRSBA_DIS_S` (bit 6) on CPUs with `RRSBA_CTRL`.
pub fn enable_rrsba_dis_s() -> Result<(), SpectreError> {
    let status = detect();
    if !status.spec_ctrl_supported || !status.rrsba_dis_s_supported {
        return Err(SpectreError::Unsupported("RRSBA_DIS_S not supported"));
    }

    with_spec_ctrl_irqs_disabled(|| unsafe {
        let mut msr = Msr::new(IA32_SPEC_CTRL);
        let current = msr.read();
        let next = current | SPEC_CTRL_RRSBA_DIS_S;
        msr.write(next);
        let readback = msr.read();
        if (readback & SPEC_CTRL_RRSBA_DIS_S) == 0 {
            return Err(SpectreError::MsrIo("RRSBA_DIS_S enable readback failed"));
        }
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        PER_CPU_SPEC_CTRL[cpu]
            .current
            .store(readback, Ordering::Release);
        Ok(())
    })
}

/// Enable STIBP for single-threaded indirect branch prediction isolation.
///
/// STIBP prevents one logical processor from controlling the branch
/// prediction of a sibling logical processor.
pub fn enable_stibp() -> Result<(), SpectreError> {
    let status = detect();
    if !status.spec_ctrl_supported || !status.stibp_supported {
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
        PER_CPU_SPEC_CTRL[cpu]
            .current
            .store(readback, Ordering::Release);
        Ok(())
    })
}

/// Enable SSBD (Speculative Store Bypass Disable).
///
/// Prevents speculative bypass of store operations that could leak data.
pub fn enable_ssbd() -> Result<(), SpectreError> {
    let status = detect();
    if !status.spec_ctrl_supported || !status.ssbd_supported {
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
        PER_CPU_SPEC_CTRL[cpu]
            .current
            .store(readback, Ordering::Release);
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

/// Read the calling CPU's cached Spectre capability flags, falling back to
/// BSP-published `CACHED_SPEC_CAPS` only if this CPU has not initialized yet.
#[inline]
fn current_cpu_spec_caps() -> u8 {
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    let local_caps = PER_CPU_SPEC_CTRL[cpu].caps.load(Ordering::Acquire);
    if (local_caps & CAP_INITIALIZED) != 0 {
        local_caps
    } else {
        CACHED_SPEC_CAPS.load(Ordering::Acquire)
    }
}

/// Fast cached IBPB support check (zero CPUID after `spectre::init()`/`init_cpu()`).
#[inline]
fn ibpb_supported_fast() -> bool {
    let caps = current_cpu_spec_caps();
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
    with_spec_ctrl_irqs_disabled(|| {
        if !ibpb_supported_fast() {
            return Err(SpectreError::Unsupported("IBPB not supported"));
        }

        write_ibpb_msr();

        Ok(())
    })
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
        let stibp_supported = (caps & CAP_STIBP_SUPPORTED) != 0;
        let ibpb_supported = (caps & CAP_IBPB_SUPPORTED) != 0;
        if stibp_supported {
            out |= SPEC_CAP_STIBP_SUPPORTED;
        }
        if ibpb_supported {
            out |= SPEC_CAP_IBPB_SUPPORTED;
        }
        let stibp_globally_forced = !stibp_supported || (base_msr & SPEC_CTRL_STIBP) != 0;
        let ibpb_globally_forced = !ibpb_supported || (caps & CAP_EIBRS_ACTIVE) == 0;
        if (ibpb_supported || stibp_supported) && stibp_globally_forced && ibpb_globally_forced {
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
    let update = || {
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        let local_caps = PER_CPU_SPEC_CTRL[cpu].caps.load(Ordering::Acquire);
        let caps = if (local_caps & CAP_INITIALIZED) != 0 {
            local_caps
        } else {
            CACHED_SPEC_CAPS.load(Ordering::Acquire)
        };
        if (caps & CAP_INITIALIZED) == 0 || (caps & CAP_SPEC_CTRL_SUPPORTED) == 0 {
            return;
        }
        let stibp_supported = (caps & CAP_STIBP_SUPPORTED) != 0;
        let ssbd_supported = (caps & CAP_SSBD_SUPPORTED) != 0;
        let ssb_no = (caps & CAP_SSB_NO) != 0;
        let per_cpu_base = PER_CPU_SPEC_CTRL[cpu].base.load(Ordering::Acquire);
        let base_msr = if per_cpu_base != SPEC_CTRL_BASE_UNINIT {
            per_cpu_base
        } else {
            CACHED_BASE_SPEC_CTRL.load(Ordering::Acquire)
        };
        let desired = desired_task_spec_ctrl(
            base_msr,
            stibp_supported,
            ssbd_supported,
            ssb_no,
            task_ssbd,
            task_stibp,
        );
        if PER_CPU_SPEC_CTRL[cpu].current.load(Ordering::Relaxed) != desired {
            #[cfg(target_os = "none")]
            unsafe {
                let mut msr = Msr::new(IA32_SPEC_CTRL);
                msr.write(desired);
            }
            PER_CPU_SPEC_CTRL[cpu]
                .current
                .store(desired, Ordering::Release);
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
    with_spec_ctrl_irqs_disabled(|| {
        let caps = current_cpu_spec_caps();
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
    });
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

/// Execute CPUID leaf 0 to query maximum supported basic leaf and vendor ID
/// without touching the stack (safe on both bare-metal and hosted targets).
#[inline]
fn cpuid_0() -> (u32, CpuVendor) {
    let res = unsafe { core::arch::x86_64::__cpuid(0) };
    (
        res.eax,
        CpuVendor::from_signature(res.ebx, res.edx, res.ecx),
    )
}

#[inline]
fn cpuid_max_basic_leaf() -> u32 {
    cpuid_0().0
}

/// Execute CPUID leaf 7, subleaf 0 safely without touching the stack red-zone.
#[inline]
fn cpuid_7_0() -> (u32, u32, u32, u32) {
    let res = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
    (res.eax, res.ebx, res.ecx, res.edx)
}

/// Execute CPUID leaf 7, subleaf 2 safely without touching the stack red-zone.
#[inline]
fn cpuid_7_2() -> (u32, u32, u32, u32) {
    let res = unsafe { core::arch::x86_64::__cpuid_count(7, 2) };
    (res.eax, res.ebx, res.ecx, res.edx)
}

/// Execute CPUID extended leaf `0x8000_0000` to obtain max extended leaf.
#[inline]
fn cpuid_max_ext_leaf() -> u32 {
    let eax = unsafe { core::arch::x86_64::__cpuid(0x8000_0000).eax };
    if eax >= 0x8000_0000 {
        eax
    } else {
        0
    }
}

/// Return `true` when the 48-byte CPUID brand string is empty or identifies a
/// generic synthetic virtual CPU (`QEMU Virtual CPU`, `Common KVM processor`,
/// `Common 32-bit KVM processor`).
#[inline]
pub fn is_generic_virtual_cpu_brand(brand: &[u8]) -> bool {
    let mut start = 0;
    while start < brand.len() && (brand[start] == b' ' || brand[start] == 0) {
        start += 1;
    }
    let trimmed = &brand[start..];
    trimmed.is_empty()
        || trimmed.starts_with(b"QEMU Virtual CPU")
        || trimmed.starts_with(b"Common KVM processor")
        || trimmed.starts_with(b"Common 32-bit KVM processor")
}

/// Probe CPUID brand string leaves `0x8000_0002..=0x8000_0004` to detect
/// empty or generic synthetic QEMU/KVM virtual CPU models. Missing brand
/// leaves fail closed (`true`).
fn detect_generic_virtual_cpu(max_ext_leaf: u32) -> bool {
    if max_ext_leaf < 0x8000_0004 {
        return true;
    }
    let mut brand = [0u8; 48];
    for (idx, leaf) in [0x8000_0002u32, 0x8000_0003u32, 0x8000_0004u32]
        .iter()
        .enumerate()
    {
        let res = unsafe { core::arch::x86_64::__cpuid(*leaf) };
        let off = idx * 16;
        brand[off..off + 4].copy_from_slice(&res.eax.to_le_bytes());
        brand[off + 4..off + 8].copy_from_slice(&res.ebx.to_le_bytes());
        brand[off + 8..off + 12].copy_from_slice(&res.ecx.to_le_bytes());
        brand[off + 12..off + 16].copy_from_slice(&res.edx.to_le_bytes());
    }
    is_generic_virtual_cpu_brand(&brand)
}

/// Probe all basic/extended CPUID leaves and `IA32_ARCH_CAPABILITIES` needed
/// for Spectre/Meltdown detection.
fn probe_cpu_spec_features() -> CpuSpecFeatures {
    let (max_basic_leaf, vendor) = cpuid_0();
    let (leaf1_eax, leaf1_ecx) = if max_basic_leaf >= 1 {
        let res = unsafe { core::arch::x86_64::__cpuid(1) };
        (res.eax, res.ecx)
    } else {
        (0, 0)
    };
    let (leaf7_max_subleaf, _, _, leaf7_0_edx) = if max_basic_leaf >= 7 {
        cpuid_7_0()
    } else {
        (0, 0, 0, 0)
    };
    let leaf7_2_edx = if max_basic_leaf >= 7 && leaf7_max_subleaf >= 2 {
        cpuid_7_2().3
    } else {
        0
    };
    let max_ext_leaf = cpuid_max_ext_leaf();
    let ext_8000_0008_ebx = if max_ext_leaf >= 0x8000_0008 {
        unsafe { core::arch::x86_64::__cpuid(0x8000_0008).ebx }
    } else {
        0
    };
    let ext_8000_0021_eax = if max_ext_leaf >= 0x8000_0021 {
        unsafe { core::arch::x86_64::__cpuid(0x8000_0021).eax }
    } else {
        0
    };
    let arch_capabilities = if max_basic_leaf >= 7 && (leaf7_0_edx & (1 << 29)) != 0 {
        read_arch_capabilities()
    } else {
        None
    };
    // Under any hypervisor (CPUID.1:ECX[31] == 1), vendor signatures and brand
    // strings can be overridden for cross-vendor migration; require explicit
    // architectural RDCL_NO/MDS_NO rather than trusting vendor-only exemptions.
    let hypervisor_present = (leaf1_ecx & (1 << 31)) != 0;
    let generic_virtual_cpu = hypervisor_present || detect_generic_virtual_cpu(max_ext_leaf);

    CpuSpecFeatures {
        vendor,
        max_basic_leaf,
        leaf1_eax,
        leaf7_max_subleaf,
        leaf7_0_edx,
        leaf7_2_edx,
        max_ext_leaf,
        ext_8000_0008_ebx,
        ext_8000_0021_eax,
        arch_capabilities,
        generic_virtual_cpu,
    }
}

/// Check current SPEC_CTRL MSR value, returning `0` if the CPU does not
/// implement `IA32_SPEC_CTRL` (avoiding `#GP` on CPUs like `qemu64` or
/// IBPB-only AMD processors).
pub fn read_spec_ctrl() -> u64 {
    let status = detect();
    if !status.spec_ctrl_supported {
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

    /// Encode x86 CPUID leaf 1 EAX from display family (works for families <= 0xFF).
    const fn leaf1_eax_for_family(family: u32) -> u32 {
        if family >= 0xF {
            (0xF << 8) | ((family - 0xF) << 20)
        } else {
            family << 8
        }
    }

    #[test]
    fn amd_extended_cpuid_decodes_zen2_zen3_zen4_and_ibpb_only() {
        // AMD Zen 2 (EPYC Rome, family 0x17): IBPB/IBRS/STIBP/SSBD in 0x80000008 EBX,
        // no Intel leaf-7 speculation bits, no AutoIBRS.
        let zen2 = CpuSpecFeatures {
            vendor: CpuVendor::Amd,
            max_basic_leaf: 16,
            leaf1_eax: leaf1_eax_for_family(0x17),
            leaf7_max_subleaf: 0,
            leaf7_0_edx: 0,
            leaf7_2_edx: 0,
            max_ext_leaf: 0x8000_001F,
            ext_8000_0008_ebx: AMD_EXT8_IBPB | AMD_EXT8_IBRS | AMD_EXT8_STIBP | AMD_EXT8_SSBD,
            ext_8000_0021_eax: 0,
            arch_capabilities: None,
            generic_virtual_cpu: false,
        };
        assert!(zen2.is_meltdown_immune());
        assert!(!zen2.has_ssb_no());
        assert!(zen2.is_retbleed_zen12());
        let st2 = decode_mitigation_status(&zen2, true, true);
        assert!(st2.ibpb_supported);
        assert!(st2.stibp_supported);
        assert!(st2.ssbd_supported);
        assert!(st2.spec_ctrl_supported);
        // AMD legacy IBRS must NOT be OR'd into persistent ibrs_supported.
        assert!(!st2.ibrs_supported);
        assert!(!st2.auto_ibrs_supported);
        // Zen 2 is Retbleed-susceptible: retpoline alone cannot mark hardened().
        assert!(!st2.retpoline_safe);
        assert!(!st2.hardened());
        assert_eq!(st2.spectre_v2_mode, SpectreV2Mode::None);
        // AMD STIBP is per-task, not globally forced on boot.
        assert!(!should_enable_global_stibp_for_vendor(
            st2.stibp_supported,
            false,
            st2.vendor.is_amd_or_hygon()
        ));

        // AMD Zen 3 (EPYC Milan, family 0x19): IBPB/STIBP/SSBD + SSB_NO in 0x80000008 EBX.
        let zen3 = CpuSpecFeatures {
            vendor: CpuVendor::Amd,
            max_basic_leaf: 16,
            leaf1_eax: leaf1_eax_for_family(0x19),
            leaf7_max_subleaf: 0,
            leaf7_0_edx: 0,
            leaf7_2_edx: 0,
            max_ext_leaf: 0x8000_0021,
            ext_8000_0008_ebx: AMD_EXT8_IBPB
                | AMD_EXT8_IBRS
                | AMD_EXT8_STIBP
                | AMD_EXT8_SSBD
                | AMD_EXT8_SSB_NO,
            ext_8000_0021_eax: 0,
            arch_capabilities: None,
            generic_virtual_cpu: false,
        };
        assert!(zen3.is_meltdown_immune());
        assert!(zen3.has_ssb_no());
        assert!(!zen3.is_retbleed_zen12());
        let st3 = decode_mitigation_status(&zen3, true, true);
        assert!(st3.ibpb_supported && st3.stibp_supported && st3.ssbd_supported);
        assert!(st3.retpoline_safe);
        assert!(st3.hardened());
        assert_eq!(st3.spectre_v2_mode, SpectreV2Mode::Retpoline);

        // AMD Zen 4 (EPYC Genoa, family 0x19): adds AutoIBRS in 0x80000021 EAX[8].
        let zen4 = CpuSpecFeatures {
            ext_8000_0021_eax: AMD_EXT21_AUTO_IBRS,
            ..zen3
        };
        let mut st4 = decode_mitigation_status(&zen4, false, true);
        assert!(st4.auto_ibrs_supported);
        assert!(!st4.retpoline_required);
        assert!(!st4.hardened()); // requires EFER.AUTOIBRS observed enabled
        st4.auto_ibrs_enabled = true;
        st4.spectre_v2_mode = st4.active_spectre_v2_mode();
        assert!(st4.hardened());
        assert_eq!(st4.spectre_v2_mode, SpectreV2Mode::AutoIbrs);

        // AMD IBPB-only processor: must NOT claim IA32_SPEC_CTRL is present.
        let ibpb_only = CpuSpecFeatures {
            vendor: CpuVendor::Amd,
            max_basic_leaf: 13,
            leaf1_eax: leaf1_eax_for_family(0x19),
            leaf7_max_subleaf: 0,
            leaf7_0_edx: 0,
            leaf7_2_edx: 0,
            max_ext_leaf: 0x8000_0008,
            ext_8000_0008_ebx: AMD_EXT8_IBPB,
            ext_8000_0021_eax: 0,
            arch_capabilities: None,
            generic_virtual_cpu: false,
        };
        let st_ibpb_only = decode_mitigation_status(&ibpb_only, true, true);
        assert!(st_ibpb_only.ibpb_supported);
        assert!(!st_ibpb_only.spec_ctrl_supported);
        assert!(!st_ibpb_only.stibp_supported);
        assert!(!st_ibpb_only.ssbd_supported);
    }

    #[test]
    fn spectre_v2_mode_rejects_retpoline_on_rsba_and_accepts_eibrs_and_qemu64() {
        const INTEL_SPEC_LEAF7: u32 = (1 << 26) | (1 << 27) | (1 << 29) | (1 << 31);

        // Intel Skylake (RSBA set, legacy IBRS only, no IBRS_ALL):
        // retpoline is unsafe and legacy boot-only IBRS is insufficient.
        let skylake = CpuSpecFeatures {
            vendor: CpuVendor::Intel,
            max_basic_leaf: 22,
            leaf1_eax: leaf1_eax_for_family(6),
            leaf7_max_subleaf: 0,
            leaf7_0_edx: INTEL_SPEC_LEAF7,
            leaf7_2_edx: 0,
            max_ext_leaf: 0x8000_0008,
            ext_8000_0008_ebx: 0,
            ext_8000_0021_eax: 0,
            arch_capabilities: Some(ARCH_CAP_RSBA),
            generic_virtual_cpu: false,
        };
        assert!(!skylake.is_meltdown_immune());
        let st_skl = decode_mitigation_status(&skylake, true, true);
        assert!(st_skl.rsba);
        assert!(!st_skl.enhanced_ibrs);
        assert!(!st_skl.retpoline_safe);
        assert!(!st_skl.hardened());
        assert_eq!(st_skl.spectre_v2_mode, SpectreV2Mode::None);

        // Intel Ice Lake (IBRS_ALL + RDCL_NO, no RSBA): eIBRS active when enabled.
        let icelake = CpuSpecFeatures {
            arch_capabilities: Some(ARCH_CAP_IBRS_ALL | ARCH_CAP_RDCL_NO | ARCH_CAP_MDS_NO),
            ..skylake
        };
        assert!(icelake.is_meltdown_immune());
        let mut st_icl = decode_mitigation_status(&icelake, true, true);
        assert!(st_icl.enhanced_ibrs);
        assert!(!st_icl.retpoline_required);
        st_icl.ibrs_enabled = true;
        st_icl.spectre_v2_mode = st_icl.active_spectre_v2_mode();
        assert!(st_icl.hardened());
        assert_eq!(st_icl.spectre_v2_mode, SpectreV2Mode::EnhancedIbrs);

        // Intel Alder Lake (IBRS_ALL + RRSBA + RRSBA_CTRL in leaf 7.2 EDX[2]):
        // retpoline alone is unsafe; requires eIBRS enabled (+ RRSBA_DIS_S).
        let alderlake = CpuSpecFeatures {
            leaf7_max_subleaf: 2,
            leaf7_2_edx: LEAF7_2_EDX_RRSBA_CTRL,
            arch_capabilities: Some(ARCH_CAP_IBRS_ALL | ARCH_CAP_RDCL_NO | ARCH_CAP_RRSBA),
            ..skylake
        };
        let mut st_adl = decode_mitigation_status(&alderlake, true, true);
        assert!(st_adl.rrsba && st_adl.rrsba_dis_s_supported);
        assert!(!st_adl.retpoline_safe);
        assert!(!st_adl.hardened()); // eIBRS not yet enabled -> cannot fall back to retpoline
        st_adl.ibrs_enabled = true;
        st_adl.rrsba_dis_s_enabled = true;
        st_adl.spectre_v2_mode = st_adl.active_spectre_v2_mode();
        assert!(st_adl.hardened());
        assert_eq!(st_adl.spectre_v2_mode, SpectreV2Mode::EnhancedIbrs);

        // Generic QEMU Virtual CPU (`-cpu qemu64`, AuthenticAMD family 15) and
        // empty/whitespace brands fail closed for Meltdown AND MDS immunity.
        assert!(is_generic_virtual_cpu_brand(b"\0\0\0\0"));
        assert!(is_generic_virtual_cpu_brand(b"    \0"));
        assert!(is_generic_virtual_cpu_brand(
            b"QEMU Virtual CPU version 2.5+\0"
        ));
        assert!(!is_generic_virtual_cpu_brand(
            b"AMD EPYC 7763 64-Core Processor\0"
        ));
        let qemu64 = CpuSpecFeatures {
            vendor: CpuVendor::Amd,
            max_basic_leaf: 13,
            leaf1_eax: leaf1_eax_for_family(15),
            leaf7_max_subleaf: 0,
            leaf7_0_edx: 0,
            leaf7_2_edx: 0,
            max_ext_leaf: 0x8000_0008,
            ext_8000_0008_ebx: 0,
            ext_8000_0021_eax: 0,
            arch_capabilities: None,
            generic_virtual_cpu: true,
        };
        assert!(!qemu64.is_meltdown_immune());
        assert!(!qemu64.is_mds_immune());
        let st_qemu = decode_mitigation_status(&qemu64, true, true);
        assert!(st_qemu.retpoline_safe);
        assert!(st_qemu.hardened());
        assert_eq!(st_qemu.spectre_v2_mode, SpectreV2Mode::Retpoline);

        // AMD families 0x15 (Bulldozer) and 0x16 (Jaguar) are Retbleed-affected.
        for fam in [0x15u32, 0x16, 0x17] {
            let amd_retbleed = CpuSpecFeatures {
                vendor: CpuVendor::Amd,
                leaf1_eax: leaf1_eax_for_family(fam),
                generic_virtual_cpu: false,
                ..qemu64
            };
            assert!(amd_retbleed.is_retbleed_zen12());
            let st = decode_mitigation_status(&amd_retbleed, true, true);
            assert!(!st.retpoline_safe);
            assert!(!st.hardened());
        }

        // Intel Skylake (0x5E), Ice Lake-L (0x7E), Lakefield (0x8A), and Rocket Lake (0xA7)
        // without IA32_ARCH_CAPABILITIES.RSBA must classify RSBA=true and retpoline_safe=false.
        for model in [0x5Eu32, 0x7E, 0x8A, 0xA7] {
            let intel_rsba = CpuSpecFeatures {
                vendor: CpuVendor::Intel,
                max_basic_leaf: 22,
                leaf1_eax: leaf1_eax_for_family(6)
                    | (((model >> 4) & 0xF) << 16)
                    | ((model & 0xF) << 4),
                leaf7_max_subleaf: 0,
                leaf7_0_edx: (1 << 26) | (1 << 27),
                leaf7_2_edx: 0,
                max_ext_leaf: 0x8000_0008,
                ext_8000_0008_ebx: 0,
                ext_8000_0021_eax: 0,
                arch_capabilities: None,
                generic_virtual_cpu: false,
            };
            assert_eq!(intel_rsba.display_model(), model);
            assert!(intel_rsba.is_intel_skylake_rsba());
            let st_no_cap = decode_mitigation_status(&intel_rsba, true, true);
            assert!(st_no_cap.rsba);
            assert!(!st_no_cap.retpoline_safe);
            assert!(!st_no_cap.hardened());
        }

        // CPUID.7.2:EDX[2] (RRSBA_CTRL) independently enumerates IA32_SPEC_CTRL.
        let rrsba_ctrl_only = CpuSpecFeatures {
            vendor: CpuVendor::Intel,
            max_basic_leaf: 22,
            leaf1_eax: leaf1_eax_for_family(6),
            leaf7_max_subleaf: 2,
            leaf7_0_edx: 0,
            leaf7_2_edx: LEAF7_2_EDX_RRSBA_CTRL,
            max_ext_leaf: 0x8000_0008,
            ext_8000_0008_ebx: 0,
            ext_8000_0021_eax: 0,
            arch_capabilities: None,
            generic_virtual_cpu: false,
        };
        let st_rrsba_ctrl = decode_mitigation_status(&rrsba_ctrl_only, true, true);
        assert!(st_rrsba_ctrl.rrsba_dis_s_supported);
        assert!(st_rrsba_ctrl.spec_ctrl_supported);

        // Per-CPU SPEC_CTRL baseline preserves pre-existing bits such as BHI_DIS_S (bit 10)
        // and AP-only RRSBA_DIS_S across task switches.
        const SPEC_CTRL_BHI_DIS_S: u64 = 1 << 10;
        assert_eq!(
            desired_task_spec_ctrl(
                SPEC_CTRL_IBRS | SPEC_CTRL_RRSBA_DIS_S | SPEC_CTRL_BHI_DIS_S,
                true,
                true,
                false,
                true,
                true
            ),
            SPEC_CTRL_IBRS
                | SPEC_CTRL_RRSBA_DIS_S
                | SPEC_CTRL_BHI_DIS_S
                | SPEC_CTRL_SSBD
                | SPEC_CTRL_STIBP
        );
    }
}
