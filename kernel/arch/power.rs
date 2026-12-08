//! CPU Power Management: ACPI S3 Suspend Context, P-State (`cpufreq`), and C-State (`cpuidle`).
//!
//! Complements `crate::acpi` (FADT `\_S5` poweroff & ACPI reset) with:
//! - ACPI `\_S3` sleep-type AML package parsing and `S3SuspendContext` save/restore framing.
//! - Intel P-state (`IA32_PERF_CTL` `0x199` / `IA32_HWP_REQUEST` `0x774`) frequency scaling
//!   with `Performance`, `Powersave`, and `Schedutil` governors.
//! - `cpuidle` C-state selection (`C0`, `C1`, `C1E`, `C3`, `C6`) with x86 `MWAIT` hint encoding
//!   based on expected idle duration and latency constraints.

use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Intel SpeedStep / P-state control MSR (`IA32_PERF_CTL`).
pub const MSR_IA32_PERF_CTL: u32 = 0x199;
/// Intel Hardware P-States request MSR (`IA32_HWP_REQUEST`).
pub const MSR_IA32_HWP_REQUEST: u32 = 0x774;

/// Saved architectural state required to resume from ACPI S3 suspend-to-RAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S3SuspendContext {
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub star: u64,
    pub lstar: u64,
    pub sfmask: u64,
    pub kernel_gs_base: u64,
    pub resume_rip: u64,
    pub resume_rsp: u64,
    pub slp_typa: u8,
    pub slp_typb: u8,
    pub valid: bool,
}

impl S3SuspendContext {
    /// Validate that a captured S3 resume context has canonical page-table and stack pointers.
    pub const fn is_resumable(&self) -> bool {
        self.valid
            && self.cr3 != 0
            && (self.cr3 & 0xfff) == 0
            && self.resume_rip != 0
            && self.resume_rsp != 0
    }
}

/// Scan DSDT/SSDT AML bytecode for the `_S3_` sleep-type package `(SLP_TYPa, SLP_TYPb)`.
pub fn parse_dsdt_s3_sleep_types(aml: &[u8]) -> Option<(u8, u8)> {
    const NEEDLE: &[u8; 4] = b"_S3_";
    let mut i = 0usize;
    while i + 8 <= aml.len() {
        if &aml[i..i + 4] == NEEDLE {
            // AML NameOp (0x08) optional before "_S3_", followed by PackageOp (0x12).
            let mut p = i + 4;
            if aml.get(p) == Some(&0x12) {
                p += 1;
                // Decode AML PkgLength (1..=4 bytes).
                let lead = *aml.get(p)?;
                let extra = (lead >> 6) as usize;
                p += 1 + extra;
                // Skip NumElements byte.
                p += 1;
                let typa = decode_aml_integer(aml, &mut p)?;
                let typb = decode_aml_integer(aml, &mut p).unwrap_or(typa);
                if typa <= 7 && typb <= 7 {
                    return Some((typa, typb));
                }
            }
        }
        i += 1;
    }
    None
}

fn decode_aml_integer(aml: &[u8], pos: &mut usize) -> Option<u8> {
    let op = *aml.get(*pos)?;
    *pos += 1;
    match op {
        0x00 => Some(0), // ZeroOp
        0x01 => Some(1), // OneOp
        0x0A => {
            // BytePrefix
            let v = *aml.get(*pos)?;
            *pos += 1;
            Some(v)
        }
        0x0B => {
            // WordPrefix
            let lo = *aml.get(*pos)?;
            *pos += 2;
            Some(lo)
        }
        0x0C => {
            // DWordPrefix
            let lo = *aml.get(*pos)?;
            *pos += 4;
            Some(lo)
        }
        _ => None,
    }
}

/// `cpufreq` P-state scaling governor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PStateGovernor {
    /// Pin to maximum non-turbo/turbo P-state ratio.
    Performance = 0,
    /// Pin to minimum energy-saving P-state ratio.
    Powersave = 1,
    /// Scale linearly with scheduler utilization (`0..=1024`).
    Schedutil = 2,
}

impl PStateGovernor {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Powersave,
            2 => Self::Schedutil,
            _ => Self::Performance,
        }
    }
}

/// Supported P-state ratio limits (in 100 MHz bus-clock multipliers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PStateLimits {
    pub min_ratio: u8,
    pub max_ratio: u8,
}

impl Default for PStateLimits {
    fn default() -> Self {
        Self {
            min_ratio: 8,  // 800 MHz
            max_ratio: 36, // 3.6 GHz
        }
    }
}

static ACTIVE_GOVERNOR: AtomicU8 = AtomicU8::new(PStateGovernor::Schedutil as u8);
static LAST_PERF_CTL: AtomicU64 = AtomicU64::new(0);
/// Encoded ACPI `_S3_` sleep types: bit 16 = valid, bits 8..16 = slp_typb, bits 0..8 = slp_typa.
static S3_SLEEP_TYPES: AtomicU64 = AtomicU64::new(0);

/// Record ACPI DSDT `_S3_` sleep-type values discovered at boot.
pub fn set_s3_sleep_types(slp_typa: u8, slp_typb: u8) {
    let encoded = (1u64 << 16) | ((slp_typb as u64) << 8) | (slp_typa as u64);
    S3_SLEEP_TYPES.store(encoded, Ordering::Release);
}

/// Return cached ACPI `_S3_` `(slp_typa, slp_typb)` if discovered in DSDT.
pub fn s3_sleep_types() -> Option<(u8, u8)> {
    let v = S3_SLEEP_TYPES.load(Ordering::Acquire);
    if (v & (1u64 << 16)) == 0 {
        None
    } else {
        Some(((v & 0xFF) as u8, ((v >> 8) & 0xFF) as u8))
    }
}

/// Select the global P-state governor.
pub fn set_pstate_governor(gov: PStateGovernor) {
    ACTIVE_GOVERNOR.store(gov as u8, Ordering::Release);
    let _ = update_pstate_for_util(PStateLimits::default(), 512);
}

/// Read the active P-state governor.
pub fn pstate_governor() -> PStateGovernor {
    PStateGovernor::from_u8(ACTIVE_GOVERNOR.load(Ordering::Acquire))
}

/// Return Linux `cpufreq` sysfs name for the active P-state governor.
pub fn pstate_governor_name() -> &'static str {
    match pstate_governor() {
        PStateGovernor::Performance => "performance",
        PStateGovernor::Powersave => "powersave",
        PStateGovernor::Schedutil => "schedutil",
    }
}

/// Update P-state governor from a sysfs write (`"performance"`, `"powersave"`, or `"schedutil"`).
pub fn set_pstate_governor_name(raw: &str) -> Result<(), ()> {
    let gov = match raw.trim() {
        "performance" => PStateGovernor::Performance,
        "powersave" => PStateGovernor::Powersave,
        "schedutil" => PStateGovernor::Schedutil,
        _ => return Err(()),
    };
    set_pstate_governor(gov);
    Ok(())
}

/// Return current nominal CPU frequency in kHz based on `LAST_PERF_CTL` or active governor.
pub fn current_freq_khz() -> u32 {
    let ctl = LAST_PERF_CTL.load(Ordering::Acquire);
    let ratio = if ctl != 0 {
        ((ctl >> 8) & 0xFF) as u32
    } else {
        select_pstate_ratio(pstate_governor(), PStateLimits::default(), 512) as u32
    };
    ratio.saturating_mul(100_000)
}

/// Compute the target P-state multiplier ratio for utilization `util` (`0..=1024`).
pub fn select_pstate_ratio(gov: PStateGovernor, limits: PStateLimits, util: u32) -> u8 {
    let min_r = limits.min_ratio.min(limits.max_ratio);
    let max_r = limits.max_ratio.max(min_r);
    match gov {
        PStateGovernor::Performance => max_r,
        PStateGovernor::Powersave => min_r,
        PStateGovernor::Schedutil => {
            let clamped = util.min(1024) as u64;
            let span = (max_r - min_r) as u64;
            // Apply 1.25x headroom (matching Linux schedutil) capped at max_r.
            let boosted = ((clamped * 5) / 4).min(1024);
            let delta = (span * boosted + 512) / 1024;
            (min_r as u64 + delta).min(max_r as u64) as u8
        }
    }
}

/// Encode `IA32_PERF_CTL` value (`ratio << 8`).
#[inline]
pub const fn encode_ia32_perf_ctl(ratio: u8) -> u64 {
    (ratio as u64) << 8
}

/// Encode `IA32_HWP_REQUEST` (`min_perf[7:0] | max_perf[15:8] | desired[23:16] | epp[31:24]`).
#[inline]
pub const fn encode_hwp_request(min_r: u8, max_r: u8, desired_r: u8, epp: u8) -> u64 {
    (min_r as u64) | ((max_r as u64) << 8) | ((desired_r as u64) << 16) | ((epp as u64) << 24)
}

/// Record target P-state selection (writes `IA32_PERF_CTL` on bare metal if enabled).
pub fn update_pstate_for_util(limits: PStateLimits, util: u32) -> u8 {
    let ratio = select_pstate_ratio(pstate_governor(), limits, util);
    LAST_PERF_CTL.store(encode_ia32_perf_ctl(ratio), Ordering::Release);
    ratio
}

/// x86 CPU idle C-state level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CState {
    /// Active polling (no sleep).
    C0,
    /// Halt (`HLT` / `MWAIT 0x00`), ~1 us exit latency.
    C1,
    /// Enhanced Halt (`MWAIT 0x01`), ~10 us exit latency.
    C1E,
    /// Sleep / L1-L2 flush (`MWAIT 0x10`), ~60 us exit latency.
    C3,
    /// Deep Power Down (`MWAIT 0x20`), ~150 us exit latency.
    C6,
}

impl CState {
    /// x86 `MWAIT` EAX hint encoding (`bits[7:4] = C-state - 1`, `bits[3:0] = sub-state`).
    pub const fn mwait_hint(self) -> u32 {
        match self {
            Self::C0 => 0x00,
            Self::C1 => 0x00,
            Self::C1E => 0x01,
            Self::C3 => 0x10,
            Self::C6 => 0x20,
        }
    }

    /// Approximate exit latency in microseconds.
    pub const fn exit_latency_us(self) -> u32 {
        match self {
            Self::C0 => 0,
            Self::C1 => 1,
            Self::C1E => 10,
            Self::C3 => 60,
            Self::C6 => 150,
        }
    }

    /// Target residency threshold in microseconds (break-even idle duration).
    pub const fn target_residency_us(self) -> u32 {
        match self {
            Self::C0 => 0,
            Self::C1 => 2,
            Self::C1E => 20,
            Self::C3 => 150,
            Self::C6 => 400,
        }
    }
}

/// Select the deepest C-state whose `target_residency_us <= expected_idle_us` and
/// `exit_latency_us <= max_latency_us`.
pub const fn select_cstate(expected_idle_us: u32, max_latency_us: u32) -> CState {
    let candidates = [CState::C6, CState::C3, CState::C1E, CState::C1];
    let mut i = 0;
    while i < candidates.len() {
        let st = candidates[i];
        if expected_idle_us >= st.target_residency_us() && st.exit_latency_us() <= max_latency_us {
            return st;
        }
        i += 1;
    }
    CState::C0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acpi_s3_aml_pstate_governors_and_cstate_selector() {
        // Synthetic DSDT AML Name(_S3_, Package(4) { 0x05, 0x05, 0, 0 })
        let aml = [
            0x08, b'_', b'S', b'3', b'_', // NameOp "_S3_"
            0x12, 0x08, 0x04, // PackageOp, pkg_len=8, num_elem=4
            0x0A, 0x05, // BytePrefix 5 (SLP_TYPa)
            0x0A, 0x05, // BytePrefix 5 (SLP_TYPb)
            0x00, 0x00,
        ];
        assert_eq!(parse_dsdt_s3_sleep_types(&aml), Some((5, 5)));

        let ctx = S3SuspendContext {
            cr3: 0x0020_0000,
            resume_rip: 0xffff_ffff_8010_0000,
            resume_rsp: 0xffff_8880_0010_0000,
            slp_typa: 5,
            slp_typb: 5,
            valid: true,
            ..S3SuspendContext::default()
        };
        assert!(ctx.is_resumable());

        // P-state governors
        let limits = PStateLimits {
            min_ratio: 8,
            max_ratio: 36,
        };
        assert_eq!(
            select_pstate_ratio(PStateGovernor::Performance, limits, 0),
            36
        );
        assert_eq!(
            select_pstate_ratio(PStateGovernor::Powersave, limits, 1024),
            8
        );
        let mid = select_pstate_ratio(PStateGovernor::Schedutil, limits, 512);
        assert!(mid > 8 && mid <= 36);
        assert_eq!(encode_ia32_perf_ctl(24), 0x1800);
        assert_eq!(encode_hwp_request(8, 36, 24, 0x80), 0x8018_2408);

        // C-state selector respects both residency and latency cap
        assert_eq!(select_cstate(500, 200), CState::C6);
        assert_eq!(select_cstate(500, 100), CState::C3);
        assert_eq!(select_cstate(50, 100), CState::C1E);
        assert_eq!(select_cstate(5, 100), CState::C1);
        assert_eq!(select_cstate(1, 100), CState::C0);
        assert_eq!(CState::C6.mwait_hint(), 0x20);
    }
}
