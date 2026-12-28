//! Compliance: Hardening Profiles and FIPS Mode
//!
//! This module provides:
//! - **Hardening profiles**: Secure/Balanced/Performance security configurations
//! - **FIPS mode**: Sticky flag for FIPS 140-2/140-3 compliance preparation
//! - **Policy enforcement**: Centralized crypto policy decisions
//!
//! # Hardening Profiles
//!
//! | Profile | W^X | Spectre | kptr | Audit | Use Case |
//! |---------|-----|---------|------|-------|----------|
//! | Secure | strict | full | yes | 288 | Production, high-security |
//! | Balanced | warn | full | yes | 224 | Development, general use |
//! | Performance | off | partial | no | 160 | Benchmarking, low-latency |
//!
//! # FIPS Mode
//!
//! Once enabled, FIPS mode is **sticky** and cannot be disabled until reboot.
//! In FIPS mode:
//! - Cryptographic Known Answer Tests (SHA-256 including SHA-NI, HMAC-SHA256
//!   including midstate SHA-NI and software batch paths, and ECDSA P-256) run
//!   before entering `Enabled`
//! - Non-FIPS algorithms (ChaCha20 RNG / keystream, non-FIPS kdump fallback)
//!   are blocked or replaced with FIPS-approved hardware entropy in `Enabled`,
//!   and fail closed in `Failed`
//! - FIPS state transitions (enable success / failure) are logged to audit
//! - If FIPS enters `Failed`, fail-closed enforcement refuses `livepatch`
//!   signature verification and `lsm::ima` enforce-mode appraisal while keeping
//!   the audit log chain available so failure records are not dropped

#![no_std]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::derivable_impls)]
#![allow(clippy::manual_range_contains)]

use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use security::SecurityConfig;
use spin::Once;

// FipsState and fips_state() now live in security::fips so that
// the RNG module can enforce FIPS policy without a circular dependency.
pub use security::fips::{fips_state, FipsState};

// ============================================================================
// Hardening Profiles
// ============================================================================

/// System hardening profile levels.
///
/// Profiles are boot-time selected and affect security vs performance tradeoffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HardeningProfile {
    /// Maximum security - strict W^X, all mitigations, large audit buffer.
    ///
    /// Recommended for production deployments handling sensitive data.
    Secure = 0,

    /// Balanced security and performance - W^X warnings, full mitigations.
    ///
    /// Suitable for general-purpose use and development.
    Balanced = 1,

    /// Performance-optimized - minimal security overhead.
    ///
    /// Only for controlled environments (benchmarking, testing).
    /// **NOT recommended for production.**
    Performance = 2,
}

impl HardeningProfile {
    /// Parse profile from string (case-insensitive).
    ///
    /// Accepts various aliases for each profile level.
    pub fn from_str(s: &str) -> Option<Self> {
        Self::from_str_internal(s.as_bytes())
    }

    /// Get profile name for display.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Secure => "Secure",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
        }
    }

    /// Get recommended audit ring capacity for this profile.
    pub const fn audit_capacity(&self) -> usize {
        match self {
            Self::Secure => audit::DEFAULT_CAPACITY,
            Self::Balanced => 224,
            Self::Performance => 160,
        }
    }

    /// Generate SecurityConfig for this profile.
    ///
    /// The `phys_offset` must be provided from the memory subsystem.
    pub fn security_config(&self, phys_offset: x86_64::VirtAddr) -> SecurityConfig {
        match self {
            Self::Secure => SecurityConfig {
                phys_offset,
                cleanup_strategy: security::IdentityCleanupStrategy::RemoveWritable,
                enforce_nx: true,
                validate_wxorx: true,
                initialize_rng: true,
                strict_wxorx: true, // Panic on W^X violation
                enable_kptr_guard: true,
                enable_spectre_mitigations: true,
                run_security_tests: true,
            },
            Self::Balanced => SecurityConfig {
                phys_offset,
                cleanup_strategy: security::IdentityCleanupStrategy::RemoveWritable,
                enforce_nx: true,
                validate_wxorx: true,
                initialize_rng: true,
                strict_wxorx: false, // Warn but don't panic
                enable_kptr_guard: true,
                enable_spectre_mitigations: true,
                run_security_tests: false,
            },
            Self::Performance => SecurityConfig {
                phys_offset,
                cleanup_strategy: security::IdentityCleanupStrategy::RemoveWritable,
                enforce_nx: true, // Always keep NX for basic safety
                validate_wxorx: false,
                initialize_rng: true,
                strict_wxorx: false,
                enable_kptr_guard: false,
                enable_spectre_mitigations: false, // Disable for max performance
                run_security_tests: false,
            },
        }
    }

    /// Check if this profile enables Spectre mitigations.
    pub const fn spectre_mitigations_enabled(&self) -> bool {
        match self {
            Self::Secure | Self::Balanced => true,
            Self::Performance => false,
        }
    }

    /// Check if this profile enables kernel pointer obfuscation.
    pub const fn kptr_guard_enabled(&self) -> bool {
        match self {
            Self::Secure | Self::Balanced => true,
            Self::Performance => false,
        }
    }
}

impl Default for HardeningProfile {
    fn default() -> Self {
        Self::Balanced
    }
}

// ============================================================================
// G.fin.1 Policy Surface (boot-time locked)
// ============================================================================

/// Origin of the selected [`HardeningProfile`].
///
/// Used for audit/attestation to distinguish defaults from explicit operator
/// intent (boot cmdline) or runtime changes (privileged control plane / tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProfileSource {
    /// Built-in kernel default (no explicit selection).
    Default = 0,
    /// Selected via boot command line / bootloader configuration.
    BootCmdline = 1,
    /// Selected at runtime (tests / privileged control plane).
    Runtime = 2,
}

/// Read-only, boot-time policy surface derived from a [`HardeningProfile`].
///
/// Initialised exactly once during early boot via [`init_policy_surface`] and
/// intended to be the **single source of truth** consulted by all subsystems
/// for security policy decisions. The struct is `Copy` and all fields are
/// immutable after initialisation.
///
/// # Field Semantics
///
/// | Field | Secure | Balanced | Performance |
/// |-------|--------|----------|-------------|
/// | `panic_redact_details` | true | false | false |
/// | `kaslr_fail_closed` | true | false | false |
/// | `kpti_fail_closed` | true | false | false |
/// | `audit_fail_closed` | true | false | false |
/// | `audit_ring_capacity` | 288 | 224 | 160 |
/// | `debug_interfaces_enabled` | false | true | true |
/// | `spectre_mitigations` | true | true | false |
/// | `kptr_guard` | true | true | false |
/// | `strict_wxorx` | true | false | false |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicySurface {
    /// Active hardening profile.
    pub profile: HardeningProfile,
    /// How the profile was selected (audit trail).
    pub source: ProfileSource,
    /// If `true`, the panic handler must redact details (file paths, pointers).
    pub panic_redact_details: bool,
    /// If `true`, KASLR initialisation failures are fatal.
    pub kaslr_fail_closed: bool,
    /// If `true`, KPTI initialisation failures are fatal.
    pub kpti_fail_closed: bool,
    /// D-1 / D2-OPS-AUDIT-MANDATORY: if `true`, audit ring init and boot-time
    /// HMAC-SHA256 key installation are mandatory — failure halts boot.
    /// Secure: fail-closed. Balanced/Performance: explicit degraded mode
    /// (log and continue with plain SHA-256 chain or no audit).
    pub audit_fail_closed: bool,
    /// Audit ring buffer capacity to use during `audit::init()`.
    pub audit_ring_capacity: usize,
    /// If `true`, debug interfaces (serial debug, test hooks) may be exposed.
    pub debug_interfaces_enabled: bool,
    /// If `true`, Spectre-class mitigations (IBRS, STIBP, retpolines) are active.
    pub spectre_mitigations: bool,
    /// If `true`, kernel pointer guarding/obfuscation is active.
    pub kptr_guard: bool,
    /// If `true`, W^X violations are fatal (panic instead of warn).
    pub strict_wxorx: bool,
}

impl PolicySurface {
    /// Build a policy surface from a hardening profile and its source.
    pub const fn from_profile(profile: HardeningProfile, source: ProfileSource) -> Self {
        let is_secure = matches!(profile, HardeningProfile::Secure);
        Self {
            profile,
            source,
            panic_redact_details: is_secure,
            kaslr_fail_closed: is_secure,
            kpti_fail_closed: is_secure,
            audit_fail_closed: is_secure,
            audit_ring_capacity: profile.audit_capacity(),
            debug_interfaces_enabled: !is_secure,
            spectre_mitigations: profile.spectre_mitigations_enabled(),
            kptr_guard: profile.kptr_guard_enabled(),
            strict_wxorx: is_secure,
        }
    }
}

/// Boot-time locked policy surface (initialised exactly once).
static POLICY_SURFACE: Once<PolicySurface> = Once::new();

/// Initialise the global [`PolicySurface`] from a hardening profile.
///
/// This must be called **exactly once** during early boot, before any subsystem
/// queries [`policy()`]. It:
/// 1. Sets the global `ACTIVE_PROFILE` atomically.
/// 2. Builds and stores the immutable `PolicySurface`.
/// 3. Emits a profile validation audit event (tolerated if audit is not yet
///    initialised — the event is silently dropped).
///
/// # Panics
///
/// Panics if called a second time with a **different** profile (configuration
/// conflict indicates a boot-time programming error).
pub fn init_policy_surface(
    profile: HardeningProfile,
    source: ProfileSource,
) -> &'static PolicySurface {
    // If already initialised, only allow idempotent calls with the same profile
    // and source. Mismatched source would silently degrade attestation accuracy.
    if let Some(existing) = POLICY_SURFACE.get() {
        if existing.profile != profile || existing.source != source {
            panic!(
                "PolicySurface already initialised ({}/{:?}), cannot re-init with ({}/{:?})",
                existing.profile.name(),
                existing.source,
                profile.name(),
                source,
            );
        }
        return existing;
    }

    // Set the underlying atomic profile. After PolicySurface exists, set_profile()
    // is rejected to prevent policy/profile divergence.
    let set_ok = set_profile(profile);
    let active = current_profile();
    if !set_ok && active != profile {
        panic!(
            "Hardening profile is locked to {}, cannot set requested {}",
            active.name(),
            profile.name(),
        );
    }

    let surface = PolicySurface::from_profile(profile, source);
    let surface_ref = POLICY_SURFACE.call_once(|| surface);

    // Validate internal consistency: stored surface must agree with atomic profile.
    let validated = surface_ref.profile == profile && current_profile() == profile;
    emit_profile_validation_audit_event(surface_ref, validated);

    if !validated {
        panic!("Hardening profile validation failed (fail-closed)");
    }

    surface_ref
}

/// Get the boot-time locked policy surface.
///
/// This is the primary accessor for all subsystems that need policy decisions.
///
/// # Panics
///
/// Panics if called before [`init_policy_surface`].
#[inline]
pub fn policy() -> &'static PolicySurface {
    POLICY_SURFACE
        .get()
        .expect("PolicySurface accessed before init_policy_surface()")
}

/// Check whether the policy surface has been initialised.
///
/// Useful in early boot paths that may run before `init_policy_surface()`.
#[inline]
pub fn is_policy_initialized() -> bool {
    POLICY_SURFACE.get().is_some()
}

// ============================================================================
// Global Profile State
// ============================================================================

/// Currently active hardening profile (set at boot, read-only afterward).
static ACTIVE_PROFILE: AtomicU8 = AtomicU8::new(HardeningProfile::Balanced as u8);

/// Flag indicating profile has been locked (cannot be changed after boot).
static PROFILE_LOCKED: AtomicBool = AtomicBool::new(false);

/// Set the active hardening profile.
///
/// This can only be called during early boot before `lock_profile()` and
/// before [`init_policy_surface`] stores the policy surface. Returns `false`
/// if the profile is locked or a `PolicySurface` already exists.
pub fn set_profile(profile: HardeningProfile) -> bool {
    if PROFILE_LOCKED.load(Ordering::Acquire) {
        return false;
    }
    // Once the policy surface exists, reject changes to prevent divergence.
    if POLICY_SURFACE.get().is_some() {
        return false;
    }
    ACTIVE_PROFILE.store(profile as u8, Ordering::Release);
    true
}

/// Lock the profile, preventing further changes.
///
/// Should be called after kernel initialization is complete.
pub fn lock_profile() {
    PROFILE_LOCKED.store(true, Ordering::Release);
}

/// Get the currently active hardening profile.
///
/// # R94-4 FIX: Fail-Closed Fallback
///
/// Unknown/corrupted atomic values now fall back to `Secure` instead of `Balanced`.
/// In memory corruption scenarios, this tightens security posture rather than
/// relaxing it. The principle: an indeterminate state must never weaken defenses.
pub fn current_profile() -> HardeningProfile {
    match ACTIVE_PROFILE.load(Ordering::Acquire) {
        0 => HardeningProfile::Secure,
        1 => HardeningProfile::Balanced,
        2 => HardeningProfile::Performance,
        // Fail-closed — corrupted value falls back to most restrictive profile.
        _ => HardeningProfile::Secure,
    }
}

/// Check if the profile has been locked.
///
/// Returns `true` if either `lock_profile()` was called explicitly **or**
/// a [`PolicySurface`] has been initialised (which implicitly prevents further
/// profile changes via `set_profile()`).
pub fn is_profile_locked() -> bool {
    PROFILE_LOCKED.load(Ordering::Acquire) || POLICY_SURFACE.get().is_some()
}

// ============================================================================
// FIPS Mode
// ============================================================================

/// Serialize FIPS enable attempts to avoid races between callers.
static FIPS_ENABLING: AtomicBool = AtomicBool::new(false);

/// Maximum number of bounded waits for another FIPS enable attempt.  FIPS
/// enable is a privileged, cold-path operation; a bounded wait is preferable
/// to allowing a stalled caller to pin a CPU forever.
const FIPS_ENABLE_SPIN_LIMIT: usize = 1 << 20;

/// Error type for FIPS operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FipsError {
    /// FIPS mode is already enabled.
    AlreadyEnabled,
    /// FIPS mode enable failed.
    EnableFailed,
    /// Operation not permitted in FIPS mode.
    NotPermitted,
    /// Self-test failed.
    SelfTestFailed,
    /// Access denied (requires privilege).
    AccessDenied,
    /// Another enable attempt has not completed within the bounded wait.
    Busy,
}

/// Enable FIPS mode.
///
/// Once enabled, FIPS mode is **sticky** and cannot be disabled until reboot.
/// This function:
/// 1. Runs required cryptographic self-tests
/// 2. Sets the global FIPS flag
/// 3. Emits an audit event
///
/// # Errors
///
/// Returns `FipsError::AlreadyEnabled` if FIPS mode is already active.
/// Returns `FipsError::SelfTestFailed` if cryptographic self-tests fail.
/// Returns `FipsError::EnableFailed` if FIPS mode previously failed.
pub fn enable_fips_mode() -> Result<(), FipsError> {
    enable_fips_mode_for(audit::AuditSubject::kernel())
}

/// Record the subject captured by the syscall's host authorization check.
/// Kernel-internal callers retain the kernel subject via `enable_fips_mode`.
pub fn enable_fips_mode_for(subject: audit::AuditSubject) -> Result<(), FipsError> {
    // Fast-path: already enabled or permanently failed.
    match fips_state() {
        FipsState::Enabled => return Err(FipsError::AlreadyEnabled),
        FipsState::Failed => return Err(FipsError::EnableFailed),
        FipsState::Disabled => {}
    }

    // Serialize enable attempts (prevents races between self-tests and state updates).
    let mut waits = 0usize;
    while FIPS_ENABLING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        // Re-check the terminal state while waiting so a concurrent caller
        // that completed the transition is observed without another lock.
        match fips_state() {
            FipsState::Enabled => return Err(FipsError::AlreadyEnabled),
            FipsState::Failed => return Err(FipsError::EnableFailed),
            FipsState::Disabled => {}
        }
        waits = waits.saturating_add(1);
        if waits >= FIPS_ENABLE_SPIN_LIMIT {
            return Err(FipsError::Busy);
        }
        core::hint::spin_loop();
    }

    // Guard to ensure FIPS_ENABLING is released on all exit paths.
    struct EnableGuard;
    impl Drop for EnableGuard {
        fn drop(&mut self) {
            FIPS_ENABLING.store(false, Ordering::Release);
        }
    }
    let _guard = EnableGuard;

    // Re-check after acquiring the enable lock to avoid TOCTOU races.
    match fips_state() {
        FipsState::Enabled => return Err(FipsError::AlreadyEnabled),
        FipsState::Failed => return Err(FipsError::EnableFailed),
        FipsState::Disabled => {}
    }

    // Run FIPS Known Answer Tests covering SHA-256 (software + SHA-NI),
    // HMAC-SHA256 (streaming + midstate SHA-NI + midstate SW batch), and ECDSA P-256.
    if !run_fips_self_tests() {
        // Ensure any faulty hardware SHA-NI path is disabled BEFORE emitting the
        // failure audit record so the audit chain executes on portable software SHA-256.
        audit::crypto::disable_sha_ni();
        let _ = security::fips::set_fips_state(FipsState::Failed);
        emit_fips_audit_event(subject, false);
        return Err(FipsError::SelfTestFailed);
    }

    // Enable FIPS mode (sticky) and verify the actually published state:
    // `security::fips::GLOBAL_FIPS` writes directly to the canonical
    // `kernel_crypto::fips` atomic, so `Failed` publishes atomically to
    // `security`, `livepatch`, and `lsm::ima` with zero race window.
    let resulting = security::fips::set_fips_state(FipsState::Enabled);
    if resulting != FipsState::Enabled {
        emit_fips_audit_event(subject, false);
        return Err(FipsError::EnableFailed);
    }
    emit_fips_audit_event(subject, true);

    Ok(())
}

/// Check if FIPS mode is currently enabled.
///
/// # R94-3 FIX (v2): Consistent Fail-Closed Behavior
///
/// Uses `fips_state()` to get fail-closed semantics. If FIPS_MODE is corrupted
/// to an unknown value, `fips_state()` returns `Failed`, and this function
/// returns `false`. However, callers checking `!is_fips_enabled()` to allow
/// non-FIPS algorithms should use `is_algorithm_permitted()` instead, which
/// properly blocks all algorithms when FIPS state is `Failed`.
///
/// Returns `true` only when FIPS is explicitly Enabled, `false` otherwise.
#[inline]
pub fn is_fips_enabled() -> bool {
    fips_state() == FipsState::Enabled
}

/// Check if an algorithm is permitted under current FIPS policy.
///
/// In FIPS mode, only FIPS-approved algorithms are allowed.
/// Fail closed if FIPS self-tests failed.
pub fn is_algorithm_permitted(algorithm: CryptoAlgorithm) -> bool {
    match fips_state() {
        FipsState::Disabled => return true, // All algorithms permitted when FIPS is off
        FipsState::Enabled => {}
        // Fail closed if FIPS self-tests failed.
        FipsState::Failed => return false,
    }

    match algorithm {
        // FIPS-approved algorithms backed by implemented, passing KATs in `fips_kat::run_all()`.
        CryptoAlgorithm::Sha256 => true,
        CryptoAlgorithm::HmacSha256 => true,
        CryptoAlgorithm::EcdsaP256 => true,
        // Algorithms without an implemented and validated KAT in this build
        // MUST fail closed under FIPS policy until a KAT is added to `run_all()`.
        CryptoAlgorithm::Sha384 => false,
        CryptoAlgorithm::Sha512 => false,
        CryptoAlgorithm::EcdsaP384 => false,
        CryptoAlgorithm::Aes128Gcm => false,
        CryptoAlgorithm::Aes256Gcm => false,

        // Non-FIPS algorithms
        CryptoAlgorithm::ChaCha20 => false,
        CryptoAlgorithm::ChaCha20Poly1305 => false,
        CryptoAlgorithm::Ed25519 => false,
        CryptoAlgorithm::Blake2b => false,
    }
}

/// Cryptographic algorithm identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CryptoAlgorithm {
    // Hash functions
    Sha256,
    Sha384,
    Sha512,
    Blake2b,

    // MACs
    HmacSha256,

    // Signatures
    EcdsaP256,
    EcdsaP384,
    Ed25519,

    // Encryption
    Aes128Gcm,
    Aes256Gcm,
    ChaCha20,
    ChaCha20Poly1305,
}

// ============================================================================
// FIPS Self-Tests (Placeholder)
// ============================================================================

/// Run FIPS cryptographic self-tests.
///
/// # R93-14 FIX: Real FIPS 140-2/140-3 Known Answer Tests
///
/// This function runs NIST-specified Known Answer Tests (KAT) to verify
/// correct implementation of cryptographic algorithms before enabling FIPS mode.
///
/// Tests include:
/// - SHA-256: NIST FIPS 180-4 / CAVP test vectors
/// - HMAC-SHA256: NIST CSRC example values
///
/// # Returns
///
/// `true` if all self-tests pass, `false` if any test fails.
/// A failure means FIPS mode cannot be enabled.
fn run_fips_self_tests() -> bool {
    fips_kat::run_all()
}

// ============================================================================
// FIPS Known Answer Tests (KAT)
// ============================================================================

mod fips_kat {
    use audit::crypto;

    // Architectural note:
    // - We avoid duplicating cryptographic implementations in `compliance`.
    // - Instead, `compliance` orchestrates KATs implemented by the owning subsystem.
    //   This keeps a single source of truth (and avoids drift) at the cost of a
    //   cross-crate dependency.
    // - If ECDSA becomes broadly used outside `livepatch`, consider extracting the
    //   verifier/KAT into a shared kernel crypto crate (to decouple from livepatch).

    /// Constant-time byte slice comparison to prevent timing attacks.
    ///
    /// Always compares all bytes regardless of early mismatch.
    #[inline]
    fn ct_eq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let mut diff = 0u8;
        for i in 0..a.len() {
            diff |= a[i] ^ b[i];
        }
        diff == 0
    }

    /// Run all FIPS KAT tests.
    ///
    /// Returns `true` only if ALL tests pass. Fail-closed design.
    pub(super) fn run_all() -> bool {
        // Add additional KATs here as crypto primitives are added:
        // - AES-GCM: When kernel AES implementation exists
        // - ECDSA P-256: via livepatch::ecdsa_p256 (RFC 6979 A.2.5 KAT)
        kat_sha256() && kat_hmac_sha256() && kat_ecdsa_p256()
    }

    // ------------------------------------------------------------------------
    // SHA-256 KAT (NIST FIPS 180-4 / CAVP)
    // ------------------------------------------------------------------------

    /// SHA-256 Known Answer Tests using NIST test vectors.
    ///
    /// Test vectors from FIPS 180-4 and NIST CAVP:
    /// - Empty message
    /// - "abc"
    /// - 1,000,000 repetitions of 'a' (streaming test)
    fn kat_sha256() -> bool {
        // NIST SHA-256 test vector: SHA-256("")
        const EXPECT_EMPTY: [u8; 32] = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];

        // NIST SHA-256 test vector: SHA-256("abc")
        const EXPECT_ABC: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];

        // NIST FIPS 180-4 example: SHA-256("a" x 1,000,000)
        const EXPECT_1M_A: [u8; 32] = [
            0xcd, 0xc7, 0x6e, 0x5c, 0x99, 0x14, 0xfb, 0x92, 0x81, 0xa1, 0xc7, 0xe2, 0x84, 0xd7,
            0x3e, 0x67, 0xf1, 0x80, 0x9a, 0x48, 0xa4, 0x97, 0x20, 0x0e, 0x04, 0x6d, 0x39, 0xcc,
            0xc7, 0x11, 0x2c, 0xd0,
        ];

        // Test 1: Empty message
        if !ct_eq(&crypto::sha256_digest(b""), &EXPECT_EMPTY) {
            return false;
        }

        // Test 2: Short message "abc"
        if !ct_eq(&crypto::sha256_digest(b"abc"), &EXPECT_ABC) {
            return false;
        }

        // Test 3a: Long message (streaming, 64-byte blocks -> exercises portable compressor)
        let mut hasher = crypto::StreamingSha256::new();
        let block = [b'a'; 64];
        let mut remaining = 1_000_000usize;
        while remaining >= block.len() {
            hasher.update(&block);
            remaining -= block.len();
        }
        if remaining != 0 {
            hasher.update(&block[..remaining]);
        }
        if !ct_eq(&hasher.finalize(), &EXPECT_1M_A) {
            return false;
        }

        // Test 3b: Long message fed in 4096-byte slices -> crosses the 128-byte
        // threshold and exercises hardware `sha_ni::try_compress_blocks` when
        // SHA-NI is active (and multi-block `compress_blocks_sw` otherwise).
        static A_SLICE_4096: [u8; 4096] = [b'a'; 4096];
        let mut hw_hasher = crypto::RawSha256::new();
        let mut used_hw = false;
        let mut rem_4k = 1_000_000usize;
        while rem_4k >= A_SLICE_4096.len() {
            used_hw |= hw_hasher.update_report_hw(&A_SLICE_4096);
            rem_4k -= A_SLICE_4096.len();
        }
        if rem_4k != 0 {
            used_hw |= hw_hasher.update_report_hw(&A_SLICE_4096[..rem_4k]);
        }
        if crypto::sha_ni_active() && !used_hw {
            crypto::disable_sha_ni();
            return false;
        }
        if !ct_eq(&hw_hasher.finalize(), &EXPECT_1M_A) {
            if used_hw {
                crypto::disable_sha_ni();
            }
            return false;
        }

        true
    }

    #[inline]
    fn with_kat_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::without_interrupts(f)
        }
        #[cfg(not(target_os = "none"))]
        {
            f()
        }
    }

    // ------------------------------------------------------------------------
    // HMAC-SHA256 KAT (NIST CSRC / RFC 4231)
    // ------------------------------------------------------------------------

    /// HMAC-SHA256 Known Answer Tests using NIST CSRC example values.
    ///
    /// Exercises ALL production HMAC-SHA256 code paths:
    /// - Streaming `audit::crypto::hmac_sha256_digest`
    /// - Midstate hardware SHA-NI `with_sha_ni_batch_irqs_disabled` +
    ///   `try_hmac_from_midstates_padded_into` (fails KAT if `sha_ni_active()`
    ///   is true yet hardware execution did not occur)
    /// - Midstate batched software `hmac_from_midstates_padded_with_session_sw_batch`
    ///   with token `None`
    ///
    /// Test vectors from NIST CSRC HMAC_SHA256.pdf:
    /// - Key length = block length (64 bytes)
    /// - Key length < block length (32 bytes)
    /// - Key length > block length (100 bytes, triggers key hashing)
    fn kat_hmac_sha256() -> bool {
        // NIST CSRC Test Vector 1:
        // Key = 0x00..0x3f (64 bytes), Msg = "Sample message for keylen=blocklen"
        const EXPECTED_HMAC_KEY_EQ_BLOCK: [u8; 32] = [
            0x8b, 0xb9, 0xa1, 0xdb, 0x98, 0x06, 0xf2, 0x0d, 0xf7, 0xf7, 0x7b, 0x82, 0x13, 0x8c,
            0x79, 0x14, 0xd1, 0x74, 0xd5, 0x9e, 0x13, 0xdc, 0x4d, 0x01, 0x69, 0xc9, 0x05, 0x7b,
            0x13, 0x3e, 0x1d, 0x62,
        ];

        // NIST CSRC Test Vector 2:
        // Key = 0x00..0x1f (32 bytes), Msg = "Sample message for keylen<blocklen"
        const EXPECTED_HMAC_KEY_LT_BLOCK: [u8; 32] = [
            0xa2, 0x8c, 0xf4, 0x31, 0x30, 0xee, 0x69, 0x6a, 0x98, 0xf1, 0x4a, 0x37, 0x67, 0x8b,
            0x56, 0xbc, 0xfc, 0xbd, 0xd9, 0xe5, 0xcf, 0x69, 0x71, 0x7f, 0xec, 0xf5, 0x48, 0x0f,
            0x0e, 0xbd, 0xf7, 0x90,
        ];

        // NIST CSRC Test Vector 3:
        // Key = 0x00..0x63 (100 bytes), Msg = "Sample message for keylen=blocklen"
        // This tests the HMAC key > blocksize path (key gets hashed first)
        const EXPECTED_HMAC_KEY_GT_BLOCK: [u8; 32] = [
            0xbd, 0xcc, 0xb6, 0xc7, 0x2d, 0xde, 0xad, 0xb5, 0x00, 0xae, 0x76, 0x83, 0x86, 0xcb,
            0x38, 0xcc, 0x41, 0xc6, 0x3d, 0xbb, 0x08, 0x78, 0xdd, 0xb9, 0xc7, 0xa3, 0x8a, 0x43,
            0x1b, 0x78, 0x37, 0x8d,
        ];

        let mut key_64 = [0u8; 64];
        for (i, b) in key_64.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut key_32 = [0u8; 32];
        for (i, b) in key_32.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut key_100 = [0u8; 100];
        for (i, b) in key_100.iter_mut().enumerate() {
            *b = i as u8;
        }

        let vectors: [(&[u8], &[u8], &[u8; 32]); 3] = [
            (
                &key_64,
                b"Sample message for keylen=blocklen",
                &EXPECTED_HMAC_KEY_EQ_BLOCK,
            ),
            (
                &key_32,
                b"Sample message for keylen<blocklen",
                &EXPECTED_HMAC_KEY_LT_BLOCK,
            ),
            (
                &key_100,
                b"Sample message for keylen=blocklen",
                &EXPECTED_HMAC_KEY_GT_BLOCK,
            ),
        ];

        let sha_ni_expected = crypto::sha_ni_active();
        let mut sw_scratch = crypto::SwHmacBatchScratch::new();

        for (key, msg, expected) in vectors {
            // 1) Streaming path
            let mac = crypto::hmac_sha256_digest(key, msg);
            if !ct_eq(&mac, expected) {
                return false;
            }

            // Derive RFC 2104 ipad/opad midstates and 64-byte padded inner block.
            let mut key_block = [0u8; 64];
            if key.len() > 64 {
                let kh = crypto::sha256_digest(key);
                key_block[..32].copy_from_slice(&kh);
            } else {
                key_block[..key.len()].copy_from_slice(key);
            }
            let mut ipad_blk = [0x36u8; 64];
            let mut opad_blk = [0x5cu8; 64];
            for i in 0..64 {
                ipad_blk[i] ^= key_block[i];
                opad_blk[i] ^= key_block[i];
            }
            let mut ipad_state = [0u32; 8];
            let mut opad_state = [0u32; 8];
            crypto::RawSha256::compute_block_midstate(&ipad_blk, &mut ipad_state);
            crypto::RawSha256::compute_block_midstate(&opad_blk, &mut opad_state);

            let mut padded = [0u8; 64];
            padded[..msg.len()].copy_from_slice(msg);
            padded[msg.len()] = 0x80;
            let inner_bits = (64u64 + msg.len() as u64) * 8;
            padded[56..64].copy_from_slice(&inner_bits.to_be_bytes());

            // 2) Hardware SHA-NI midstate batch path (under without_interrupts)
            let mut hw_mac = [0u8; 32];
            let mut sha_scratch = crypto::ShaNiScratch::uninit();
            let used_hw = with_kat_irqs_disabled(|| {
                // SAFETY: Interrupts are masked on bare metal and the closure
                // performs only pure in-memory SHA-NI HMAC instructions.
                unsafe {
                    crypto::with_sha_ni_batch_irqs_disabled(|token| match token {
                        Some(t) => t.try_hmac_from_midstates_padded_into(
                            &ipad_state,
                            &opad_state,
                            &padded,
                            &mut hw_mac,
                            &mut sha_scratch,
                        ),
                        None => false,
                    })
                }
            });
            if used_hw {
                crypto::ShaNiScratch::scrub(&mut sha_scratch);
                if !ct_eq(&hw_mac, expected) {
                    crypto::disable_sha_ni();
                    return false;
                }
            } else if sha_ni_expected {
                crypto::disable_sha_ni();
                return false;
            }

            // 3) Batched software midstate path with token = None
            let (sw_mac, sw_used_hw) =
                crypto::RawSha256::hmac_from_midstates_padded_with_session_sw_batch(
                    &ipad_state,
                    &opad_state,
                    &padded,
                    None,
                    &mut sha_scratch,
                    &mut sw_scratch,
                );
            if sw_used_hw || !ct_eq(&sw_mac, expected) {
                return false;
            }
        }

        true
    }

    // ------------------------------------------------------------------------
    // ECDSA P-256 KAT (RFC 6979 Appendix A.2.5)
    // ------------------------------------------------------------------------

    /// ECDSA P-256 Known Answer Test.
    ///
    /// Delegates to the kernel's existing ECDSA P-256 verifier KAT in
    /// `livepatch::ecdsa_p256` (RFC 6979 Appendix A.2.5).
    ///
    /// The livepatch module uses a deterministic ECDSA test vector:
    /// - Private key d = 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721
    /// - Message: "sample"
    /// - Prehash: SHA-256("sample")
    /// - The signature (r||s) is verified against the public key derived from d.
    fn kat_ecdsa_p256() -> bool {
        livepatch::ecdsa_p256::run_kat_if_needed()
    }
}

// ============================================================================
// Audit Integration
// ============================================================================

/// Emit hardening profile / policy surface validation audit event.
///
/// Emitted once during early boot after [`init_policy_surface`]. If the audit
/// subsystem is not yet initialised the event is silently dropped (the
/// `audit::emit` call returns `Err(Uninitialized)`).
fn emit_profile_validation_audit_event(surface: &PolicySurface, validated: bool) {
    // args layout (Internal kind):
    //   [0] event discriminator (2 = policy surface validation)
    //   [1] profile (HardeningProfile repr)
    //   [2] audit ring capacity
    //   [3] flags bitset (see constants below)
    //   [4] profile source (ProfileSource repr)
    //   [5] validated flag (1 = pass, 0 = fail)
    const EVENT_ID: u64 = 2;
    const FLAG_PANIC_REDACT: u64 = 1 << 0;
    const FLAG_KASLR_FAIL_CLOSED: u64 = 1 << 1;
    const FLAG_KPTI_FAIL_CLOSED: u64 = 1 << 2;
    const FLAG_DEBUG_INTERFACES: u64 = 1 << 3;
    const FLAG_SPECTRE: u64 = 1 << 4;
    const FLAG_KPTR_GUARD: u64 = 1 << 5;
    const FLAG_STRICT_WXORX: u64 = 1 << 6;
    // D-1: audit fail-closed bit (must not collide with existing flags).
    const FLAG_AUDIT_FAIL_CLOSED: u64 = 1 << 7;

    let mut flags = 0u64;
    if surface.panic_redact_details {
        flags |= FLAG_PANIC_REDACT;
    }
    if surface.kaslr_fail_closed {
        flags |= FLAG_KASLR_FAIL_CLOSED;
    }
    if surface.kpti_fail_closed {
        flags |= FLAG_KPTI_FAIL_CLOSED;
    }
    if surface.debug_interfaces_enabled {
        flags |= FLAG_DEBUG_INTERFACES;
    }
    if surface.spectre_mitigations {
        flags |= FLAG_SPECTRE;
    }
    if surface.kptr_guard {
        flags |= FLAG_KPTR_GUARD;
    }
    if surface.strict_wxorx {
        flags |= FLAG_STRICT_WXORX;
    }
    if surface.audit_fail_closed {
        flags |= FLAG_AUDIT_FAIL_CLOSED;
    }

    let outcome = if validated {
        audit::AuditOutcome::Info
    } else {
        audit::AuditOutcome::Error
    };

    let event_args: [u64; 6] = [
        EVENT_ID,
        surface.profile as u64,
        surface.audit_ring_capacity as u64,
        flags,
        surface.source as u64,
        if validated { 1 } else { 0 },
    ];

    let _ = audit::emit(
        audit::AuditKind::Internal,
        outcome,
        audit::AuditSubject::kernel(),
        audit::AuditObject::None,
        &event_args,
        0,
        0, // Timestamp 0 = early boot
    );
}

/// Re-emit the policy surface validation audit event.
///
/// The initial emission during [`init_policy_surface`] is typically dropped
/// because the audit subsystem is not yet initialised at that point. This
/// function should be called **once** after `audit::init()` succeeds to
/// ensure the profile validation event is recorded in the audit ring.
pub fn emit_deferred_policy_audit() {
    if let Some(surface) = POLICY_SURFACE.get() {
        emit_profile_validation_audit_event(surface, true);
    }
}

/// Emit FIPS-related audit event.
fn emit_fips_audit_event(subject: audit::AuditSubject, success: bool) {
    // Use audit subsystem to log FIPS state changes
    let outcome = if success {
        audit::AuditOutcome::Success
    } else {
        audit::AuditOutcome::Error
    };

    // Encode FIPS event type in args:
    // args[0] = event type: 1 = enable attempt, 2 = self-test
    // args[1] = success flag: 1 = success, 0 = failure
    let event_args: [u64; 2] = [
        1, // FIPS enable event
        if success { 1 } else { 0 },
    ];

    let _ = audit::emit(
        audit::AuditKind::Security,
        outcome,
        subject,
        audit::AuditObject::None,
        &event_args,
        0, // No errno
        0, // Timestamp will be filled by audit subsystem
    );
}

// ============================================================================
// Compliance Status
// ============================================================================

/// Compliance status summary.
#[derive(Debug, Clone, Copy)]
pub struct ComplianceStatus {
    /// Active hardening profile.
    pub profile: HardeningProfile,
    /// Whether profile is locked.
    pub profile_locked: bool,
    /// Current FIPS state.
    pub fips_state: FipsState,
}

/// Get current compliance status.
pub fn status() -> ComplianceStatus {
    ComplianceStatus {
        profile: current_profile(),
        profile_locked: is_profile_locked(),
        fips_state: fips_state(),
    }
}

// ============================================================================
// Internal Helper: Case-insensitive string matching (no_std compatible)
// ============================================================================

impl HardeningProfile {
    /// Internal case-insensitive byte slice matching.
    fn from_str_internal(s: &[u8]) -> Option<Self> {
        // Convert to lowercase in fixed-size buffer
        let lower: [u8; 16] = {
            let mut buf = [0u8; 16];
            for (i, &b) in s.iter().take(16).enumerate() {
                buf[i] = if b >= b'A' && b <= b'Z' { b + 32 } else { b };
            }
            buf
        };
        let len = s.len().min(16);
        let lower_slice = &lower[..len];

        if lower_slice == b"secure" || lower_slice == b"strict" || lower_slice == b"hardened" {
            Some(Self::Secure)
        } else if lower_slice == b"balanced"
            || lower_slice == b"default"
            || lower_slice == b"normal"
        {
            Some(Self::Balanced)
        } else if lower_slice == b"performance" || lower_slice == b"perf" || lower_slice == b"fast"
        {
            Some(Self::Performance)
        } else {
            None
        }
    }
}

/// Parse the explicitly supplied boot policy without silently weakening it.
/// The last valid token wins; any malformed profile token rejects the command
/// line, even if a later token is valid. Missing profile keeps the boot default.
pub fn parse_boot_profile(
    cmdline: &[u8],
    declared_len: usize,
) -> Result<Option<HardeningProfile>, &'static str> {
    let bytes = cmdline
        .get(..declared_len)
        .ok_or("boot command line truncated")?;
    let bytes = bytes.split(|byte| *byte == 0).next().unwrap_or(&[]);
    let mut profile = None;
    for token in bytes
        .split(u8::is_ascii_whitespace)
        .filter(|token| !token.is_empty())
    {
        if token
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"profile="))
        {
            let value =
                core::str::from_utf8(&token[8..]).map_err(|_| "invalid boot profile encoding")?;
            profile = Some(HardeningProfile::from_str(value).ok_or("unrecognized boot profile")?);
        }
    }
    Ok(profile)
}

#[cfg(test)]
mod boot_profile_tests {
    use super::*;
    use spin::Mutex;

    static FIPS_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct FipsTestResetGuard;
    impl Drop for FipsTestResetGuard {
        fn drop(&mut self) {
            audit::crypto::set_sha_ni_compress_fault_for_test(false);
            audit::crypto::set_sha_ni_hmac_fault_for_test(false);
            audit::crypto::reset_sha_ni_state_for_test();
            security::fips::reset_fips_state_for_test();
            audit::crypto::reset_fips_state_for_test();
        }
    }

    #[test]
    fn larger_audit_profiles_fit_the_boot_heap_budget() {
        for (profile, capacity) in [
            (HardeningProfile::Secure, 288),
            (HardeningProfile::Balanced, 224),
            (HardeningProfile::Performance, 160),
        ] {
            let policy = PolicySurface::from_profile(profile, ProfileSource::Default);
            assert_eq!(policy.audit_ring_capacity, capacity);
            assert!(
                capacity * core::mem::size_of::<Option<audit::AuditEvent>>()
                    <= mm::AUDIT_RING_HARD_BYTES
            );
            assert!(audit::ring_storage_bytes(capacity) <= mm::AUDIT_RING_HARD_BYTES);
        }
    }

    #[test]
    fn malformed_profiles_cannot_fall_back_to_balanced() {
        for input in [
            b"profile=".as_slice(),
            b"profile=secur",
            b"profile=\xff",
            b"profile=invalid profile=secure",
        ] {
            assert!(parse_boot_profile(input, input.len()).is_err());
        }
        assert!(parse_boot_profile(b"profile=secure", 257).is_err());
        assert_eq!(parse_boot_profile(b"quiet", 5), Ok(None));
        assert_eq!(
            parse_boot_profile(b"PROFILE=secure", 14),
            Ok(Some(HardeningProfile::Secure))
        );
        let input = b"profile=balanced profile=secure";
        assert_eq!(
            parse_boot_profile(input, input.len()),
            Ok(Some(HardeningProfile::Secure))
        );
    }

    #[test]
    fn fips_policy_only_permits_kat_verified_algorithms() {
        let _lock = FIPS_TEST_LOCK.lock();
        let _reset = FipsTestResetGuard;
        security::fips::reset_fips_state_for_test();
        audit::crypto::reset_fips_state_for_test();

        assert_eq!(enable_fips_mode(), Ok(()));
        assert!(is_algorithm_permitted(CryptoAlgorithm::Sha256));
        assert!(is_algorithm_permitted(CryptoAlgorithm::HmacSha256));
        assert!(is_algorithm_permitted(CryptoAlgorithm::EcdsaP256));
        for unverified in [
            CryptoAlgorithm::Sha384,
            CryptoAlgorithm::Sha512,
            CryptoAlgorithm::EcdsaP384,
            CryptoAlgorithm::Aes128Gcm,
            CryptoAlgorithm::Aes256Gcm,
            CryptoAlgorithm::ChaCha20,
            CryptoAlgorithm::ChaCha20Poly1305,
            CryptoAlgorithm::Ed25519,
            CryptoAlgorithm::Blake2b,
        ] {
            assert!(
                !is_algorithm_permitted(unverified),
                "FIPS must fail closed for unverified/non-FIPS algorithm {:?}",
                unverified
            );
        }
    }

    #[test]
    fn fips_kat_catches_sha_ni_compress_and_hmac_bit_flips() {
        let _lock = FIPS_TEST_LOCK.lock();
        let _reset = FipsTestResetGuard;

        // Warm up SHA-NI detection with fault hooks disabled.
        let active = audit::crypto::sha_ni_active();
        assert!(fips_kat::run_all(), "baseline FIPS KAT must pass");
        if !active {
            return;
        }

        audit::crypto::set_sha_ni_compress_fault_for_test(true);
        assert!(
            !fips_kat::run_all(),
            "run_all() must return false when try_compress_blocks flips a bit"
        );
        assert!(
            !audit::crypto::sha_ni_active(),
            "SHA-NI must be disabled after a compress KAT failure"
        );
        audit::crypto::set_sha_ni_compress_fault_for_test(false);
        audit::crypto::reset_sha_ni_state_for_test();
        assert!(audit::crypto::sha_ni_active());

        audit::crypto::set_sha_ni_hmac_fault_for_test(true);
        assert!(
            !fips_kat::run_all(),
            "run_all() must return false when hmac_from_midstates_padded_asm_into flips a bit"
        );
        assert!(
            !audit::crypto::sha_ni_active(),
            "SHA-NI must be disabled after an HMAC KAT failure"
        );
        audit::crypto::set_sha_ni_hmac_fault_for_test(false);
        audit::crypto::reset_sha_ni_state_for_test();

        assert!(fips_kat::run_all(), "KAT must pass again once faults clear");
    }

    #[test]
    fn enable_fips_mode_returns_enable_failed_when_state_drains_to_failed() {
        let _lock = FIPS_TEST_LOCK.lock();
        let _reset = FipsTestResetGuard;
        security::fips::reset_fips_state_for_test();
        audit::crypto::reset_fips_state_for_test();

        security::fips::set_gate_spin_limit_for_test(64);
        let active_guard = security::fips::acquire_non_fips_guard_for_test()
            .expect("must acquire active non-FIPS guard while Disabled");

        // Self-tests pass, then set_fips_state(Enabled) times out draining the
        // held guard and publishes Failed; enable_fips_mode must report EnableFailed.
        assert_eq!(enable_fips_mode(), Err(FipsError::EnableFailed));
        assert_eq!(fips_state(), FipsState::Failed);
        assert!(audit::crypto::is_fips_failed());
        assert!(!is_algorithm_permitted(CryptoAlgorithm::Sha256));
        assert!(!is_algorithm_permitted(CryptoAlgorithm::HmacSha256));
        assert!(!is_algorithm_permitted(CryptoAlgorithm::EcdsaP256));

        // Subsequent calls also observe Failed and return EnableFailed.
        assert_eq!(enable_fips_mode(), Err(FipsError::EnableFailed));
        drop(active_guard);
    }
}
