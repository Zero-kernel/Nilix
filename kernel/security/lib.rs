//! Security Hardening Module for Zero-OS
//!
//! This module provides enterprise-grade security hardening features:
//!
//! - **W^X Enforcement**: Validates that no memory pages are both writable and executable
//! - **Identity Map Cleanup**: Removes or hardens the bootloader's identity mapping
//! - **NX Enforcement**: Ensures data pages have the No-Execute bit set
//! - **Hardware RNG**: RDRAND/RDSEED integration with CSPRNG (ChaCha20)
//! - **kptr Guard**: Obfuscates kernel pointers before logging to prevent KASLR bypass
//! - **Spectre/Meltdown Mitigations**: IBRS/IBPB/STIBP initialization
//! - **Runtime Security Tests**: Lightweight self-tests for core protections
//!
//! # Security Design Principles
//!
//! 1. **Defense in Depth**: Multiple layers of protection
//! 2. **Fail-Secure**: Errors result in more restrictive states
//! 3. **Least Privilege**: Minimal permissions by default
//! 4. **Audit Trail**: All security events are logged
//!
//! # Usage
//!
//! ```rust,ignore
//! let config = SecurityConfig::default();
//! let mut allocator = FrameAllocator::new();
//! let mut report = security::init(config, &mut allocator)?;
//! // Initialize KASLR and enable CPU protections before qualifying the report.
//! report.run_post_configuration_tests();
//! ```

#![no_std]
#![allow(clippy::empty_line_after_doc_comments)]
#![allow(clippy::empty_line_after_outer_attr)]
#![allow(unused_doc_comments)]
#![allow(dead_code)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::fn_to_numeric_cast)]
#![allow(clippy::identity_op)]
#![allow(clippy::derivable_impls)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::manual_memcpy)]
#![allow(function_casts_as_integer)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::doc_overindented_list_items)]
#![allow(clippy::needless_range_loop)]
#![feature(abi_x86_interrupt)]

extern crate alloc;

extern crate drivers;
#[macro_use]
extern crate klog;

pub mod fips;
pub mod kaslr;
pub mod kptr;
pub mod memory_hardening;
pub mod rng;
pub mod spectre;
pub mod tests;
pub mod wxorx;

use mm::memory::FrameAllocator;
use x86_64::VirtAddr;

// Re-export public types
pub use kaslr::{
    bsp_ist_stack_top, enable_partial_kaslr, get_kernel_layout, init as init_kaslr,
    install_kpti_context, is_kaslr_enabled, is_kpti_bss_guard_page, is_kpti_enabled,
    is_partial_kaslr_enabled, kernel_stack_slide, kpti_island_ranges, partial_kaslr_status,
    randomized_interp_base, randomized_mmap_base, randomized_pie_base, randomized_user_stack_top,
    randomized_vdso_vvar_base, record_bsp_ist_stack_top, register_kpti_bss_guard_predicate,
    text_kaslr_status, BootKaslrState, KernelLayout, KptiContext, KptiIslandRanges,
    PartialKaslrFeature, PartialKaslrStatus, TextKaslrStatus, TrampolineDesc,
    INTERP_ASLR_MAX_OFFSET, KERNEL_PHYS_BASE, KERNEL_VIRT_BASE, KPTI_USER_ENTRY_STACK_PAGES,
    KPTI_USER_ENTRY_STACK_PDPT_INDEX, KPTI_USER_ENTRY_STACK_PD_INDEX,
    KPTI_USER_ENTRY_STACK_SLOT_BYTES, KPTI_USER_ENTRY_STACK_VA_BASE, KSTACK_MAX_SLIDE,
    PIE_ASLR_MAX_OFFSET, USER_STACK_ASLR_GRANULARITY, USER_STACK_ASLR_MAX_OFFSET,
    VDSO_VVAR_PAIR_SIZE,
};
pub use kptr::{kptr_strongly_seeded, KptrGuard};
pub use memory_hardening::{
    CleanupOutcome, HardeningError, IdentityCleanupStrategy, NxEnforcementSummary,
};
// Removed ChaCha20Rng and rdrand64_early from public exports to
// enforce the FIPS boundary. External callers use fill_random() for random bytes
// and chacha20_xor_keystream() for keyed encryption.
// Removed random_u32, random_u64 from public re-exports to match
// FIPS boundary (INV-FIPS-01). External callers use fill_random() instead.
pub use rng::{
    bump_reseed_generation, chacha20_poly1305_open, chacha20_poly1305_seal, chacha20_xor_keystream,
    fill_random, is_ready as rng_is_ready, mix_boot_entropy, rdrand_available,
    register_monotonic_ns_clock, reseed_generation, try_fill_random, RngError,
};
pub use spectre::{CpuVendor, MitigationStatus, SpectreError, SpectreV2Mode, VulnerabilityInfo};
pub use tests::{run_security_tests, SecurityTest, TestContext, TestReport, TestResult};
pub use wxorx::{PageLevel, ValidationSummary, Violation, ViolationKind, WxorxError};

/// Snapshot of the early-boot (pre-hardening) W^X + cross-alias audit
/// recorded at the start of `security::init()`, BEFORE `cleanup_identity_map()`
/// or `enforce_nx_for_kernel()` modifies a single PTE.
#[derive(Debug, Clone, Copy)]
pub struct EarlyBootWxorxSnapshot {
    pub audited: bool,
    pub violations: usize,
    pub alias_violations: usize,
    pub low_identity_exec_pages: usize,
}

static EARLY_BOOT_WX_AUDITED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static EARLY_BOOT_WX_VIOLATIONS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static EARLY_BOOT_WX_ALIAS_VIOLATIONS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static EARLY_BOOT_LOW_EXEC_PAGES: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Return the recorded early-boot (pre-hardening) W^X + alias audit snapshot.
pub fn early_boot_wxorx_snapshot() -> EarlyBootWxorxSnapshot {
    use core::sync::atomic::Ordering;
    let audited = EARLY_BOOT_WX_AUDITED.load(Ordering::Acquire);
    EarlyBootWxorxSnapshot {
        audited,
        violations: EARLY_BOOT_WX_VIOLATIONS.load(Ordering::Relaxed),
        alias_violations: EARLY_BOOT_WX_ALIAS_VIOLATIONS.load(Ordering::Relaxed),
        low_identity_exec_pages: EARLY_BOOT_LOW_EXEC_PAGES.load(Ordering::Relaxed),
    }
}

fn record_early_boot_wxorx(summary: &ValidationSummary) {
    use core::sync::atomic::Ordering;
    EARLY_BOOT_WX_VIOLATIONS.store(summary.violations, Ordering::Relaxed);
    EARLY_BOOT_WX_ALIAS_VIOLATIONS.store(summary.alias_violations, Ordering::Relaxed);
    EARLY_BOOT_LOW_EXEC_PAGES.store(summary.low_identity_exec_pages, Ordering::Relaxed);
    EARLY_BOOT_WX_AUDITED.store(true, Ordering::Release);
}

/// Security subsystem error types
#[derive(Debug)]
pub enum SecurityError {
    /// Memory hardening error (identity map, NX enforcement)
    Memory(HardeningError),
    /// W^X validation error
    Wxorx(WxorxError),
    /// Random number generator error
    Rng(RngError),
    /// Spectre/Meltdown mitigation error
    Spectre(SpectreError),
}

impl From<HardeningError> for SecurityError {
    fn from(err: HardeningError) -> Self {
        SecurityError::Memory(err)
    }
}

impl From<WxorxError> for SecurityError {
    fn from(err: WxorxError) -> Self {
        SecurityError::Wxorx(err)
    }
}

impl From<RngError> for SecurityError {
    fn from(err: RngError) -> Self {
        SecurityError::Rng(err)
    }
}

impl From<SpectreError> for SecurityError {
    fn from(err: SpectreError) -> Self {
        SecurityError::Spectre(err)
    }
}

/// Security hardening configuration
#[derive(Debug, Clone, Copy)]
pub struct SecurityConfig {
    /// Physical memory offset for page table access
    pub phys_offset: VirtAddr,
    /// Strategy for cleaning up identity mapping
    pub cleanup_strategy: IdentityCleanupStrategy,
    /// Whether to enforce NX bit on data pages
    pub enforce_nx: bool,
    /// Whether to validate W^X policy
    pub validate_wxorx: bool,
    /// Whether to initialize hardware RNG and CSPRNG
    pub initialize_rng: bool,
    /// Whether to panic on W^X violation (strict mode)
    pub strict_wxorx: bool,
    /// Whether to enable kernel pointer obfuscation
    pub enable_kptr_guard: bool,
    /// Whether to enable Spectre/Meltdown mitigations
    pub enable_spectre_mitigations: bool,
    /// Whether to run security self-tests
    pub run_security_tests: bool,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        SecurityConfig {
            phys_offset: VirtAddr::new(mm::page_table::PHYSICAL_MEMORY_OFFSET),
            cleanup_strategy: IdentityCleanupStrategy::RemoveWritable,
            enforce_nx: true,
            validate_wxorx: true,
            initialize_rng: true,
            strict_wxorx: false, // Don't panic by default, just warn
            enable_kptr_guard: true,
            enable_spectre_mitigations: true,
            run_security_tests: false, // Disable by default, enable in strict mode
        }
    }
}

impl SecurityConfig {
    /// Create a strict security configuration (production recommended)
    pub fn strict() -> Self {
        SecurityConfig {
            strict_wxorx: true,
            run_security_tests: true,
            ..Self::default()
        }
    }

    /// Create a permissive configuration (for debugging)
    pub fn permissive() -> Self {
        SecurityConfig {
            enforce_nx: false,
            validate_wxorx: false,
            strict_wxorx: false,
            enable_kptr_guard: false,
            enable_spectre_mitigations: false,
            run_security_tests: false,
            ..Self::default()
        }
    }
}

/// Security hardening report
#[derive(Debug)]
pub struct SecurityReport {
    /// Identity map cleanup outcome
    pub identity_cleanup: CleanupOutcome,
    /// NX enforcement summary (if enabled)
    pub nx_summary: Option<NxEnforcementSummary>,
    /// Pre-hardening (early-boot handoff) W^X validation summary
    pub early_wxorx_summary: Option<ValidationSummary>,
    /// Post-hardening W^X validation summary (if enabled)
    pub wxorx_summary: Option<ValidationSummary>,
    /// Whether CSPRNG is ready
    pub rng_ready: bool,
    /// Whether kptr guard is active
    pub kptr_guard_active: bool,
    /// Spectre/Meltdown mitigation status
    pub spectre_status: Option<MitigationStatus>,
    /// Captured during early setup and consumed exactly once after CR4 setup.
    pending_tests: Option<TestContext>,
    /// Security test report (if tests were run)
    pub test_report: Option<TestReport>,
    /// Total security violations detected (0 = secure)
    pub total_violations: usize,
}

impl SecurityReport {
    fn new(config: &SecurityConfig) -> Self {
        SecurityReport {
            identity_cleanup: CleanupOutcome::Skipped,
            nx_summary: None,
            early_wxorx_summary: None,
            wxorx_summary: None,
            rng_ready: false,
            kptr_guard_active: false,
            spectre_status: None,
            pending_tests: config.run_security_tests.then_some(TestContext {
                phys_offset: config.phys_offset,
            }),
            test_report: None,
            total_violations: 0,
        }
    }

    /// Finish boot qualification after KASLR initialization and CR4.SMEP/SMAP/UMIP
    /// enablement. Until then even an otherwise clean report fails `is_secure`.
    pub fn run_post_configuration_tests(&mut self) {
        self.run_pending_tests_with(tests::run_security_tests);
    }

    fn run_pending_tests_with(&mut self, run: impl FnOnce(&TestContext) -> TestReport) {
        let Some(ctx) = self.pending_tests.take() else {
            return;
        };
        klog_always!("    [7/7] Running security self-tests...");
        let test_report = run(&ctx);
        if test_report.failed > 0 {
            klog!(
                Warn,
                "      WARNING: {} security tests failed",
                test_report.failed
            );
            self.total_violations += test_report.failed;
        } else if test_report.ok() {
            klog_always!("      All {} tests passed", test_report.passed);
        } else {
            klog_always!("      Security tests: {} passed, {} warnings, {} deferred, {} skipped, {} not applicable, {} out of scope, {} covered; qualification pending", test_report.passed, test_report.warnings, test_report.deferred, test_report.skipped, test_report.not_applicable, test_report.out_of_scope, test_report.covered);
        }
        test_report.emit_evidence("SECURITY-BOOT");

        self.test_report = Some(test_report);
    }

    /// Secure requires active hardware eIBRS/AutoIBRS when compiler retpoline
    /// is absent or unsafe on this CPU (e.g. RSBA or Retbleed). Legacy IBRS
    /// alone cannot qualify. Failed mitigation setup leaves no status.
    pub fn spectre_v2_protected(&self) -> bool {
        self.spectre_status
            .as_ref()
            .is_some_and(MitigationStatus::hardened)
    }

    /// Check if the system is in a secure state
    /// Consider skipped protections and test warnings
    pub fn is_secure(&self) -> bool {
        // An early snapshot cannot substitute for the pass over live CR4.
        let tests_ok =
            self.pending_tests.is_none() && self.test_report.as_ref().is_some_and(TestReport::ok);

        // Identity cleanup must not be skipped
        let identity_ok = !matches!(self.identity_cleanup, CleanupOutcome::Skipped);

        // NX/W^X must be enabled (not None)
        let nx_enabled = self.nx_summary.is_some();
        let wxorx_enabled = self.wxorx_summary.is_some();

        self.total_violations == 0
            && self.rng_ready
            && self.kptr_guard_active
            && tests_ok
            && identity_ok
            && nx_enabled
            && wxorx_enabled
            && self.spectre_v2_protected()
    }

    /// Print the security report to console
    pub fn print(&self) {
        klog!(Info, "=== Security Hardening Report ===");
        klog!(Info, "Identity Map: {:?}", self.identity_cleanup);

        if let Some(ref nx) = self.nx_summary {
            klog!(Info, "NX Enforcement:");
            klog!(Info, "  Text (R-X): {} pages", nx.text_rx_pages);
            klog!(Info, "  RoData (R--): {} pages", nx.ro_pages);
            klog!(Info, "  Data (RW-): {} pages", nx.data_nx_pages);
        }

        if let Some(ref wx) = self.wxorx_summary {
            klog!(Info, "W^X Validation:");
            klog!(Info, "  Scanned: {} entries", wx.scanned_entries);
            klog!(Info, "  Violations: {}", wx.violations);
        }

        klog!(
            Info,
            "CSPRNG: {}",
            if self.rng_ready { "Ready" } else { "Not Ready" }
        );
        klog!(
            Info,
            "kptr Guard: {}",
            if self.kptr_guard_active {
                "Active"
            } else {
                "Disabled"
            }
        );

        if let Some(ref spectre) = self.spectre_status {
            klog!(Info, "Spectre/Meltdown Mitigations:");
            klog!(
                Info,
                "  IBRS: {} (supported: {})",
                if spectre.ibrs_enabled {
                    "enabled"
                } else {
                    "disabled"
                },
                spectre.ibrs_supported
            );
            klog!(
                Info,
                "  AutoIBRS: {} (supported: {})",
                if spectre.auto_ibrs_enabled {
                    "enabled"
                } else {
                    "disabled"
                },
                spectre.auto_ibrs_supported
            );
            klog!(
                Info,
                "  STIBP: {} (supported: {})",
                if spectre.stibp_enabled {
                    "enabled"
                } else {
                    "disabled"
                },
                spectre.stibp_supported
            );
            klog!(Info, "  IBPB: supported: {}", spectre.ibpb_supported);
            klog!(Info, "  Spectre v2 Mode: {:?}", spectre.spectre_v2_mode);
            klog!(Info, "  Status: {}", spectre.summary());
        }

        if let Some(ref tests) = self.test_report {
            klog!(Info, "Security Self-Tests:");
            klog!(
                Info,
                "  Passed: {}, Failed: {}, Warnings: {}, Deferred: {}, Skipped: {}",
                tests.passed,
                tests.failed,
                tests.warnings,
                tests.deferred,
                tests.skipped
            );
        }

        klog!(Info, "Total Violations: {}", self.total_violations);
        klog!(
            Info,
            "Overall Status: {}",
            if self.is_secure() {
                "SECURE"
            } else {
                "WARNINGS"
            }
        );
    }
}

/// Initialize the security subsystem
///
/// This function performs the following hardening steps:
/// 1. Initialize kptr guard for pointer obfuscation
/// 2. Clean up or harden the identity mapping
/// 3. Enforce NX bit on data pages (if enabled)
/// 4. Validate W^X policy (if enabled)
/// 5. Initialize hardware RNG and CSPRNG (if enabled)
/// 6. Enable Spectre/Meltdown mitigations (if enabled)
///
/// Step 7 is deferred. Call [`SecurityReport::run_post_configuration_tests`]
/// once KASLR and CPU protections are configured, before checking `is_secure`.
///
/// # Arguments
///
/// * `config` - Security configuration
/// * `frame_allocator` - Physical frame allocator for page table modifications
///
/// # Returns
///
/// A security report on success, or an error if critical hardening fails.
///
/// # Security Note
///
/// This function should be called early in kernel initialization,
/// after memory management but before enabling interrupts.
pub fn init(
    config: SecurityConfig,
    frame_allocator: &mut FrameAllocator,
) -> Result<SecurityReport, SecurityError> {
    let mut report = SecurityReport::new(&config);

    // Publish the selected boot policy before BSP/AP or
    // scheduler mitigation hooks can run.
    spectre::set_policy_enabled(config.enable_spectre_mitigations);

    klog_always!("  Initializing security hardening...");

    // Step 1: Initialize kptr guard (early, to protect all subsequent logs)
    if config.enable_kptr_guard {
        klog_always!("    [1/7] Enabling kptr guard...");
        kptr::init();
        kptr::enable();
        report.kptr_guard_active = true;
    } else {
        klog_always!("    [1/7] kptr guard: SKIPPED (disabled)");
        kptr::disable();
    }

    // Pre-hardening early-boot handoff W^X + cross-alias audit.
    // Runs BEFORE cleanup_identity_map() and enforce_nx_for_kernel() to prove
    // that the bootloader handed over zero RWX leaves, zero cross-alias W+X
    // frames, and at most one 4 KiB R-X CR3 transition stub page in PML4[0].
    {
        match wxorx::validate_active(config.phys_offset) {
            Ok(summary) => {
                record_early_boot_wxorx(&summary);
                report.early_wxorx_summary = Some(summary);
                if summary.low_identity_exec_pages > 1 {
                    klog!(
                        Warn,
                        "      WARNING: early-boot handoff has {} executable pages in PML4[0] (expected <= 1)",
                        summary.low_identity_exec_pages
                    );
                    report.total_violations += summary.low_identity_exec_pages - 1;
                    if config.strict_wxorx {
                        return Err(SecurityError::Wxorx(WxorxError::PolicyViolation(summary)));
                    }
                } else {
                    klog_always!(
                        "    [0/7] Early-boot W^X handoff verified (0 violations, 0 alias W+X, {} low-exec page)",
                        summary.low_identity_exec_pages
                    );
                }
            }
            Err(WxorxError::PolicyViolation(summary)) => {
                record_early_boot_wxorx(&summary);
                report.early_wxorx_summary = Some(summary);
                report.total_violations += summary.violations;
                if config.strict_wxorx {
                    klog!(
                        Error,
                        "      Early-boot W^X handoff violation: {} total ({} alias) (strict mode)",
                        summary.violations,
                        summary.alias_violations
                    );
                    return Err(SecurityError::Wxorx(WxorxError::PolicyViolation(summary)));
                }
                klog!(
                    Warn,
                    "      WARNING: Early-boot W^X handoff violation: {} total ({} alias)",
                    summary.violations,
                    summary.alias_violations
                );
            }
            Err(e) => {
                if config.strict_wxorx {
                    klog!(
                        Error,
                        "      Early-boot W^X handoff validation error: {:?} (strict mode)",
                        e
                    );
                    return Err(SecurityError::Wxorx(e));
                }
                klog!(
                    Warn,
                    "      WARNING: Early-boot W^X handoff validation error: {:?}",
                    e
                );
            }
        }
    }

    // Step 2: Clean up identity mapping
    klog_always!(
        "    [2/7] Cleaning identity map ({:?})...",
        config.cleanup_strategy
    );
    let cleanup =
        memory_hardening::cleanup_identity_map(config.phys_offset, config.cleanup_strategy)?;
    report.identity_cleanup = cleanup;

    // Step 3: Enforce NX on kernel data sections
    if config.enforce_nx {
        klog_always!("    [3/7] Enforcing NX bit on data pages...");
        let nx_summary =
            memory_hardening::enforce_nx_for_kernel(config.phys_offset, frame_allocator)?;
        report.nx_summary = Some(nx_summary);
    } else {
        klog_always!("    [3/7] NX enforcement: SKIPPED (disabled)");
    }

    // Step 4: Validate W^X policy
    if config.validate_wxorx {
        klog_always!("    [4/7] Validating W^X policy...");
        match wxorx::validate_active(config.phys_offset) {
            Ok(summary) => {
                // X-3 FIX: Ok now means zero violations by contract
                // After identity-map cleanup, PML4[0] must have 0 executable pages.
                report.wxorx_summary = Some(summary);
                if !matches!(report.identity_cleanup, CleanupOutcome::Skipped)
                    && summary.low_identity_exec_pages > 0
                {
                    report.total_violations += summary.low_identity_exec_pages;
                    if config.strict_wxorx {
                        klog!(
                            Error,
                            "      {} executable page(s) remain in PML4[0] after identity cleanup (strict mode)",
                            summary.low_identity_exec_pages
                        );
                        return Err(SecurityError::Wxorx(WxorxError::PolicyViolation(summary)));
                    }
                    klog!(
                        Warn,
                        "      WARNING: {} executable page(s) remain in PML4[0] after identity cleanup",
                        summary.low_identity_exec_pages
                    );
                }
            }
            Err(WxorxError::PolicyViolation(summary)) => {
                // X-3 FIX: PolicyViolation now contains the full summary
                report.wxorx_summary = Some(summary);
                report.total_violations += summary.violations;
                if config.strict_wxorx {
                    klog!(
                        Error,
                        "      {} W^X violation(s) detected ({} alias) (strict mode)",
                        summary.violations,
                        summary.alias_violations
                    );
                    return Err(SecurityError::Wxorx(WxorxError::PolicyViolation(summary)));
                }
                klog!(
                    Warn,
                    "      WARNING: {} W^X violation(s) detected ({} alias)",
                    summary.violations,
                    summary.alias_violations
                );
            }
            Err(WxorxError::Violation(v)) => {
                report.total_violations += 1;
                report.wxorx_summary = Some(ValidationSummary {
                    scanned_entries: 0,
                    violations: 1,
                    alias_violations: usize::from(v.kind == ViolationKind::CrossAliasWx),
                    low_identity_exec_pages: 0,
                    first_violation: Some(v),
                });

                if config.strict_wxorx {
                    klog!(
                        Error,
                        "      W^X violation at {:?} (strict mode)",
                        v.virt_base
                    );
                    return Err(SecurityError::Wxorx(WxorxError::Violation(v)));
                }
                klog!(Warn, "      WARNING: W^X violation at {:?}", v.virt_base);
            }
            Err(e) => {
                if config.strict_wxorx {
                    klog!(Error, "      W^X validation error: {:?} (strict mode)", e);
                    return Err(SecurityError::Wxorx(e));
                }
                klog!(Warn, "      WARNING: W^X validation error: {:?}", e);
            }
        }
    } else {
        klog_always!("    [4/7] W^X validation: SKIPPED (disabled)");
    }

    // Step 5: Initialize hardware RNG and CSPRNG
    if config.initialize_rng {
        klog_always!("    [5/7] Initializing hardware RNG and CSPRNG...");
        match rng::init_global() {
            Ok(()) => {
                report.rng_ready = true;

                // Verify RNG is working with a test read
                match rng::random_u64() {
                    Ok(_) => {
                        klog_always!("      CSPRNG verified operational");
                        // Reseed kptr guard with strong entropy
                        if config.enable_kptr_guard {
                            kptr::reseed_from_entropy();
                        }
                    }
                    Err(e) => {
                        klog!(Warn, "      WARNING: CSPRNG verification failed: {:?}", e);
                        report.rng_ready = false;
                    }
                }
            }
            Err(e) => {
                klog!(Warn, "      WARNING: RNG initialization failed: {:?}", e);
                report.rng_ready = false;
            }
        }
    } else {
        klog_always!("    [5/7] RNG initialization: SKIPPED (disabled)");
    }

    // Step 6: Enable Spectre/Meltdown mitigations
    if config.enable_spectre_mitigations {
        klog_always!("    [6/7] Enabling Spectre/Meltdown mitigations...");
        match spectre::init() {
            Ok(status) => {
                klog_always!("      Mitigations: {}", status.summary());
                if !status.hardened() {
                    klog!(Warn, "      WARNING: Retpoline required but not available");
                    report.total_violations += 1;
                }
                report.spectre_status = Some(status);
            }
            Err(e) => {
                klog!(Warn, "      WARNING: Spectre mitigations failed: {:?}", e);
                // Don't increment violations for unsupported CPUs
                if !matches!(e, SpectreError::Unsupported(_)) {
                    report.total_violations += 1;
                }
            }
        }
    } else {
        klog_always!("    [6/7] Spectre mitigations: SKIPPED (disabled)");
    }

    if !config.run_security_tests {
        klog_always!("    [7/7] Security self-tests: SKIPPED (disabled)");
    }

    Ok(report)
}

/// Quick security check (for runtime validation)
///
/// This function performs a lightweight W^X check on the current page tables.
/// It can be called periodically to detect runtime violations.
pub fn quick_check(phys_offset: VirtAddr) -> Result<bool, SecurityError> {
    match wxorx::validate_active(phys_offset) {
        // X-3 FIX: Ok now means zero violations by contract
        Ok(_) => Ok(true),
        // X-3 FIX: PolicyViolation means violations found
        Err(WxorxError::PolicyViolation(_)) => Ok(false),
        Err(e) => Err(SecurityError::Wxorx(e)),
    }
}
