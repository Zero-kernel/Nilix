//! Runtime Security Test Infrastructure for Zero-OS
//!
//! This module provides a lightweight testing framework for validating
//! security mitigations at runtime. Tests can be run during boot or
//! periodically to verify the system's security posture.
//!
//! # Test Categories
//!
//! - **W^X Validation**: Verify no pages are both writable and executable
//! - **RNG Health**: Ensure the CSPRNG is producing diverse output
//! - **kptr Guard**: Verify pointer obfuscation is working
//! - **Spectre Mitigations**: Check mitigation status
//!
//! # Usage
//!
//! ```rust,ignore
//! let ctx = TestContext { phys_offset: VirtAddr::new(0) };
//! let report = run_security_tests(&ctx);
//! if report.failed > 0 {
//!     println!("Security tests failed!");
//! }
//! ```

extern crate alloc;

use alloc::vec::Vec;
use x86_64::VirtAddr;

use crate::{kptr, quick_check, rng, spectre, wxorx, KptrGuard};

/// Result of a security test.
#[derive(Debug, Clone)]
pub enum TestResult {
    /// Test passed successfully
    Pass,
    /// Test executed with unresolved warnings (not a pass)
    Warning(&'static str),
    /// Test could not execute because a prerequisite or fixture is missing.
    Deferred(&'static str),
    /// Test explicitly excluded by the selected test policy.
    Skipped(&'static str),
    /// Test failed (security issue detected)
    Fail(&'static str),
    /// STRICT-Q: the test needs more online CPUs than this boot has.
    NotApplicable(&'static str),
    /// STRICT-Q: deferred, and declared outside strict scope until a milestone.
    OutOfScope(&'static str),
    /// STRICT-Q: deferred, and declared covered by another gate's oracle.
    Covered(&'static str),
}

impl TestResult {
    /// Only an unqualified Pass is a passing result.
    pub fn is_ok(&self) -> bool {
        matches!(self, TestResult::Pass)
    }

    /// Check if this is a failure.
    pub fn is_fail(&self) -> bool {
        matches!(self, TestResult::Fail(_))
    }

    /// The status and reason written to the suite's case record.
    pub fn record(&self) -> (&'static str, &'static str) {
        match self {
            TestResult::Pass => ("pass", ""),
            TestResult::Warning(reason) => ("warning", reason),
            TestResult::Deferred(reason) => ("deferred", reason),
            TestResult::Skipped(reason) => ("skipped", reason),
            TestResult::Fail(reason) => ("failed", reason),
            TestResult::NotApplicable(reason) => ("not_applicable", reason),
            TestResult::OutOfScope(reason) => ("out_of_scope", reason),
            TestResult::Covered(reason) => ("covered", reason),
        }
    }
}

/// STRICT-Q (#64): a test's declared strict scope.
///
/// The runner applies it; the test body is unchanged. A test below its CPU
/// requirement is not run. An out-of-scope or covered test still runs, and
/// only a `Deferred` result is reported under its declaration, so a pass or a
/// failure on capable hardware stands. `gate_log.py` accepts the three
/// resulting statuses in strict mode only when `scripts/ci/strict_scope.txt`
/// lists them, and that list must equal these declarations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestScope {
    /// Part of the strict scope (the default).
    InScope,
    /// Needs at least this many online CPUs; below that it is not applicable.
    NeedsCpus(u8),
    /// Outside the strict scope until `milestone`.
    OutOfScope {
        milestone: &'static str,
        reason: &'static str,
    },
    /// Covered by `gate`, whose oracle prints `marker`.
    CoveredBy {
        gate: &'static str,
        marker: &'static str,
    },
}

impl TestScope {
    /// The `scope=` token of a case record, for example `needs_cpus:2`.
    pub fn write_token(&self, out: &mut dyn core::fmt::Write) -> core::fmt::Result {
        match self {
            TestScope::InScope => out.write_str("in_scope"),
            TestScope::NeedsCpus(cpus) => write!(out, "needs_cpus:{}", cpus),
            TestScope::OutOfScope { milestone, .. } => write!(out, "out_of_scope:{}", milestone),
            TestScope::CoveredBy { gate, .. } => write!(out, "covered_by:{}", gate),
        }
    }

    /// Whether this boot has fewer online CPUs than the test needs.
    pub fn lacks_cpus(&self, online: usize) -> bool {
        matches!(self, TestScope::NeedsCpus(cpus) if online < usize::from(*cpus))
    }
}

/// Display adapter for `TestScope::write_token`.
pub struct ScopeToken(pub TestScope);

impl core::fmt::Display for ScopeToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.0.write_token(f)
    }
}

/// Outcome of a single test execution.
#[derive(Debug, Clone)]
pub struct TestOutcome {
    /// Name of the test
    pub name: &'static str,
    pub owner: &'static str,
    /// Declared strict scope (STRICT-Q)
    pub scope: TestScope,
    /// Result of the test
    pub result: TestResult,
}

/// Aggregate report for all executed tests.
#[derive(Debug, Clone)]
pub struct TestReport {
    /// Number of tests that passed
    pub passed: usize,
    /// Number of tests that failed
    pub failed: usize,
    /// Number of tests with warnings
    pub warnings: usize,
    pub deferred: usize,
    pub skipped: usize,
    /// STRICT-Q declared-scope outcomes, counted apart from deferrals
    pub not_applicable: usize,
    pub out_of_scope: usize,
    pub covered: usize,
    /// Individual test outcomes
    pub outcomes: Vec<TestOutcome>,
}

impl TestReport {
    /// Create an empty report.
    pub fn empty() -> Self {
        TestReport {
            passed: 0,
            failed: 0,
            warnings: 0,
            deferred: 0,
            skipped: 0,
            not_applicable: 0,
            out_of_scope: 0,
            covered: 0,
            outcomes: Vec::new(),
        }
    }

    /// Check if every executed test passed without qualifications.
    pub fn ok(&self) -> bool {
        self.is_secure()
    }

    /// Check if the system is in a secure state.
    pub fn is_secure(&self) -> bool {
        !self.outcomes.is_empty() && self.outcomes.iter().all(|outcome| outcome.result.is_ok())
    }

    /// Print a summary of the test results.
    /// Note: This method is intentionally empty as logging is handled by the caller.
    /// Use the struct fields directly for reporting.
    pub fn print_summary(&self) {
        // Logging handled by the boot or runtime test runner.
        // Access self.passed, self.failed, self.warnings, self.outcomes for details
    }

    /// Emit owned cases and counters for the caller's boot or runtime suite.
    pub fn emit_evidence(&self, suite: &str) {
        for outcome in &self.outcomes {
            let (status, reason) = outcome.result.record();
            klog::klog_always!(
                "{}-CASE name={} status={} scope={} owner={} reason={:?}",
                suite,
                outcome.name,
                status,
                ScopeToken(outcome.scope),
                outcome.owner,
                reason
            );
        }
        klog::klog_always!(
            "{}-COUNTS passed={} warning={} deferred={} skipped={} failed={} not_applicable={} out_of_scope={} covered={}",
            suite,
            self.passed,
            self.warnings,
            self.deferred,
            self.skipped,
            self.failed,
            self.not_applicable,
            self.out_of_scope,
            self.covered
        );
    }
}

/// Trait for implementing security tests.
pub trait SecurityTest {
    /// Name of the test (for reporting).
    fn name(&self) -> &'static str;

    fn owner(&self) -> &'static str {
        core::any::type_name::<Self>()
    }

    /// Run the test and return the result.
    fn run(&self, ctx: &TestContext) -> TestResult;

    /// STRICT-Q declared scope; see `TestScope`.
    fn scope(&self) -> TestScope {
        TestScope::InScope
    }

    /// Description of what this test validates.
    fn description(&self) -> &'static str {
        "Security validation test"
    }
}

/// Context shared across all security tests.
#[derive(Debug, Clone, Copy)]
pub struct TestContext {
    /// Physical memory offset for page table access.
    pub phys_offset: VirtAddr,
}

// ============================================================================
// Test Execution
// ============================================================================

/// Execute all built-in security tests.
///
/// Boot callers must first initialize KASLR and enable CPU protections.
/// The enforcement tests inspect live CR4 bits, not just CPUID support.
///
/// # Arguments
///
/// * `ctx` - Test context with configuration parameters
///
/// # Returns
///
/// A `TestReport` summarizing all test results.
pub fn run_security_tests(ctx: &TestContext) -> TestReport {
    let tests: [&dyn SecurityTest; 10] = [
        &QuickValidationTest,
        &WxorxFullValidationTest,
        &EarlyBootWxorxHandoffTest,
        &RngEntropyTest,
        &KptrGuardTest,
        &SpectreStatusTest,
        &SpectreV1BoundsCheckTest,
        &SpectreV2RetpolineTest,
        &SmapEnforcementTest,
        &SmepEnforcementTest,
    ];

    let mut outcomes = Vec::with_capacity(tests.len());
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut warnings = 0usize;
    let mut deferred = 0usize;
    let mut skipped = 0usize;
    let mut not_applicable = 0usize;
    let mut out_of_scope = 0usize;
    let mut covered = 0usize;

    for test in tests {
        let result = run_scoped(test, ctx);

        match &result {
            TestResult::Pass => {
                passed += 1;
            }
            TestResult::Warning(_) => {
                warnings += 1;
            }
            TestResult::Deferred(_) => deferred += 1,
            TestResult::Skipped(_) => skipped += 1,
            TestResult::Fail(_) => {
                failed += 1;
            }
            TestResult::NotApplicable(_) => not_applicable += 1,
            TestResult::OutOfScope(_) => out_of_scope += 1,
            TestResult::Covered(_) => covered += 1,
        }

        outcomes.push(TestOutcome {
            name: test.name(),
            owner: test.owner(),
            scope: test.scope(),
            result,
        });
    }

    TestReport {
        passed,
        failed,
        warnings,
        deferred,
        skipped,
        not_applicable,
        out_of_scope,
        covered,
        outcomes,
    }
}

/// Run one test under its declared scope (STRICT-Q).
fn run_scoped(test: &dyn SecurityTest, ctx: &TestContext) -> TestResult {
    let scope = test.scope();
    if scope.lacks_cpus(cpu_local::online_cpu_mask().count_ones() as usize) {
        return TestResult::NotApplicable("fewer online CPUs than the test needs");
    }
    match (scope, test.run(ctx)) {
        (TestScope::OutOfScope { reason, .. }, TestResult::Deferred(_)) => {
            TestResult::OutOfScope(reason)
        }
        (TestScope::CoveredBy { marker, .. }, TestResult::Deferred(_)) => {
            TestResult::Covered(marker)
        }
        (_, result) => result,
    }
}

/// Execute a single test by name.
pub fn run_test(name: &str, ctx: &TestContext) -> Option<TestOutcome> {
    let tests: [&dyn SecurityTest; 10] = [
        &QuickValidationTest,
        &WxorxFullValidationTest,
        &EarlyBootWxorxHandoffTest,
        &RngEntropyTest,
        &KptrGuardTest,
        &SpectreStatusTest,
        &SpectreV1BoundsCheckTest,
        &SpectreV2RetpolineTest,
        &SmapEnforcementTest,
        &SmepEnforcementTest,
    ];

    for test in tests {
        if test.name() == name {
            return Some(TestOutcome {
                name: test.name(),
                owner: test.owner(),
                scope: test.scope(),
                result: run_scoped(test, ctx),
            });
        }
    }

    None
}

// ============================================================================
// Built-in Security Tests
// ============================================================================

/// Quick W^X validation test using the fast-path checker.
struct QuickValidationTest;

impl SecurityTest for QuickValidationTest {
    fn name(&self) -> &'static str {
        "quick_wxorx_check"
    }

    fn description(&self) -> &'static str {
        "Quick W^X policy validation using fast-path checker"
    }

    fn run(&self, ctx: &TestContext) -> TestResult {
        match quick_check(ctx.phys_offset) {
            Ok(true) => TestResult::Pass,
            Ok(false) => TestResult::Fail("W^X violation detected by quick_check"),
            Err(_) => TestResult::Deferred(
                "quick_check could not execute; page-table validation prerequisite unavailable",
            ),
        }
    }
}

/// Full W^X validation test that walks all page tables.
struct WxorxFullValidationTest;

impl SecurityTest for WxorxFullValidationTest {
    fn name(&self) -> &'static str {
        "full_wxorx_validation"
    }

    fn description(&self) -> &'static str {
        "Full page table walk to validate W^X policy"
    }

    fn run(&self, ctx: &TestContext) -> TestResult {
        match wxorx::validate_active(ctx.phys_offset) {
            // X-3 FIX: Ok now means zero violations by contract
            Ok(_) => TestResult::Pass,
            // X-3 FIX: PolicyViolation means violations found
            Err(wxorx::WxorxError::PolicyViolation(_)) => {
                TestResult::Fail("Active page tables violate W^X policy")
            }
            Err(_) => TestResult::Deferred("W^X validation could not complete its page-table walk"),
        }
    }
}

/// Verify early-boot (pre-hardening) W^X + cross-alias handoff and
/// post-cleanup/post-SMP zero low-identity executable pages + CR0.WP + EFER.NXE.
struct EarlyBootWxorxHandoffTest;

impl SecurityTest for EarlyBootWxorxHandoffTest {
    fn name(&self) -> &'static str {
        "early_boot_wxorx_handoff"
    }

    fn description(&self) -> &'static str {
        "Verify early-boot W^X/alias handoff and zero post-cleanup PML4[0] exec pages (U55-6)"
    }

    fn run(&self, ctx: &TestContext) -> TestResult {
        use x86_64::registers::{
            control::{Cr0, Cr0Flags},
            model_specific::{Efer, EferFlags},
        };

        if !Efer::read().contains(EferFlags::NO_EXECUTE_ENABLE) {
            return TestResult::Fail("IA32_EFER.NXE is not enabled");
        }
        if !Cr0::read().contains(Cr0Flags::WRITE_PROTECT) {
            return TestResult::Fail("CR0.WP is not enabled");
        }

        let early = crate::early_boot_wxorx_snapshot();
        if !early.audited {
            return TestResult::Fail("Early-boot pre-hardening W^X audit did not run");
        }
        if early.violations != 0 || early.alias_violations != 0 {
            return TestResult::Fail("Early-boot handoff had W^X or cross-alias violations");
        }
        if early.low_identity_exec_pages > 1 {
            return TestResult::Fail(
                "Early-boot handoff exposed more than one executable page in PML4[0]",
            );
        }

        match wxorx::validate_active(ctx.phys_offset) {
            Ok(summary) => {
                if summary.alias_violations != 0 {
                    TestResult::Fail("Active page tables have cross-alias W+X violations")
                } else if summary.low_identity_exec_pages != 0 {
                    TestResult::Fail("Executable page(s) remain in PML4[0] after boot hardening")
                } else {
                    TestResult::Pass
                }
            }
            Err(wxorx::WxorxError::PolicyViolation(_)) => {
                TestResult::Fail("Active page tables violate W^X or cross-alias policy")
            }
            Err(_) => {
                TestResult::Deferred("W^X handoff validation could not complete page-table walk")
            }
        }
    }
}

/// RNG entropy and health test.
struct RngEntropyTest;

impl SecurityTest for RngEntropyTest {
    fn name(&self) -> &'static str {
        "rng_entropy_health"
    }

    fn description(&self) -> &'static str {
        "Verify CSPRNG is producing diverse, non-zero output"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        // Test 1: Can we get random numbers?
        let (a, b, c, d) = match (
            rng::random_u64(),
            rng::random_u64(),
            rng::random_u64(),
            rng::random_u64(),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            _ => return TestResult::Fail("RNG not initialized or failed"),
        };

        // Test 2: Check for all zeros (catastrophic failure)
        if a == 0 && b == 0 && c == 0 && d == 0 {
            return TestResult::Fail("RNG producing all zeros");
        }

        // Test 3: Check for identical consecutive values
        if a == b && b == c && c == d {
            return TestResult::Fail("RNG producing identical values");
        }

        // Test 4: Check for sequential patterns
        if b == a.wrapping_add(1) && c == b.wrapping_add(1) {
            return TestResult::Warning("RNG output appears sequential");
        }

        // Test 5: Basic bit distribution check
        let combined = a ^ b ^ c ^ d;
        let ones = combined.count_ones();
        // Expect roughly 32 bits set (with some tolerance)
        if ones < 16 || ones > 48 {
            return TestResult::Warning("RNG bit distribution appears skewed");
        }

        TestResult::Pass
    }
}

/// kptr guard obfuscation test.
struct KptrGuardTest;

impl SecurityTest for KptrGuardTest {
    fn name(&self) -> &'static str {
        "kptr_guard_obfuscation"
    }

    fn description(&self) -> &'static str {
        "Verify kernel pointer obfuscation is working"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        // Test with a known kernel-like address without mutating the global
        // `KPTR_GUARD_ENABLED` toggle (mutating it would temporarily expose
        // raw pointers on concurrent SMP CPUs).
        let sample_addr = 0xFFFF_FFFF_8010_0000u64;
        let guard = KptrGuard::from_addr(sample_addr);

        let obfuscated = guard.obfuscated_value();
        let guarded = guard.guarded_value();

        // Verify obfuscation occurred
        if obfuscated == sample_addr {
            return TestResult::Fail("kptr guard did not obfuscate address");
        }

        if kptr::is_enabled() && guarded == sample_addr {
            return TestResult::Fail("kptr guard not masking when enabled");
        }

        // Verify NULL stays 0 (matches Linux %p semantics)
        if KptrGuard::from_addr(0).obfuscated_value() != 0 {
            return TestResult::Fail("kptr guard must preserve NULL address as 0");
        }

        // Verify consistency
        let guard2 = KptrGuard::from_addr(sample_addr);
        if guard2.obfuscated_value() != obfuscated {
            return TestResult::Warning("kptr guard obfuscation is not consistent");
        }

        TestResult::Pass
    }
}

/// Spectre/Meltdown mitigation status test.
struct SpectreStatusTest;

impl SecurityTest for SpectreStatusTest {
    fn name(&self) -> &'static str {
        "spectre_mitigation_status"
    }

    fn description(&self) -> &'static str {
        "Check Spectre/Meltdown mitigation effectiveness"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        let status = spectre::current_cpu_status();

        // Check if we have any mitigation
        if !status.hardened() {
            // Check if hardware doesn't support mitigations
            if !status.ibrs_supported
                && !status.auto_ibrs_supported
                && !status.stibp_supported
                && !status.ibpb_supported
                && status.retpoline_safe
            {
                return TestResult::Deferred("CPU lacks hardware Spectre mitigations");
            }

            if !status.retpoline_safe {
                return TestResult::Fail(
                    "CPU requires hardware eIBRS/AutoIBRS (retpoline unsafe on RSBA/Retbleed)",
                );
            }

            // Mitigations supported but not enabled
            if status.retpoline_required && !status.retpoline_compiler {
                return TestResult::Fail("Retpoline required but not compiled in");
            }

            return TestResult::Warning("Spectre mitigations not fully active");
        }

        TestResult::Pass
    }
}

// ============================================================================
// Additional Test Utilities
// ============================================================================

/// Spectre V1 bounds check enforcement test.
struct SpectreV1BoundsCheckTest;

impl SecurityTest for SpectreV1BoundsCheckTest {
    fn name(&self) -> &'static str {
        "spectre_v1_bounds_check"
    }

    fn description(&self) -> &'static str {
        "Verify bounds checks prevent speculative execution attacks"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        // Exercise a runtime bounds-check + LFENCE speculation barrier using
        // `black_box` so the compiler cannot constant-fold away the check.
        let test_array = core::hint::black_box([1u8, 2, 3, 4, 5]);
        let safe_index = core::hint::black_box(2usize);
        let unsafe_index = core::hint::black_box(10usize);

        let array_index_nospec = |idx: usize, len: usize| -> Option<usize> {
            if idx < len {
                // SAFETY: LFENCE is always supported on x86-64 (SSE2 baseline).
                unsafe {
                    core::arch::asm!("lfence", options(nostack, preserves_flags));
                }
                Some(idx)
            } else {
                None
            }
        };

        match array_index_nospec(safe_index, test_array.len()) {
            Some(idx) if test_array[idx] == 3 => {}
            _ => return TestResult::Fail("Bounds check + LFENCE failed for valid index"),
        }

        if array_index_nospec(unsafe_index, test_array.len()).is_some() {
            return TestResult::Fail("Bounds check + LFENCE did not reject out-of-bounds index");
        }

        TestResult::Pass
    }
}

/// Spectre V2 retpoline mitigation test.
struct SpectreV2RetpolineTest;

impl SecurityTest for SpectreV2RetpolineTest {
    fn name(&self) -> &'static str {
        "spectre_v2_retpoline"
    }

    fn description(&self) -> &'static str {
        "Verify retpoline mitigation for indirect calls"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        let status = spectre::current_cpu_status();
        if status.hardened() {
            return TestResult::Pass;
        }
        TestResult::Fail("Neither eIBRS, AutoIBRS, nor safe compiler retpoline is active")
    }
}

/// SMAP (Supervisor Mode Access Prevention) enforcement test.
struct SmapEnforcementTest;

impl SecurityTest for SmapEnforcementTest {
    fn name(&self) -> &'static str {
        "smap_enforcement"
    }

    fn description(&self) -> &'static str {
        "Verify SMAP prevents kernel from accessing user memory"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        // Check if SMAP is supported by CPU
        use raw_cpuid::CpuId;
        let cpuid = CpuId::new();

        if let Some(features) = cpuid.get_extended_feature_info() {
            if features.has_smap() {
                // SMAP is supported and should be enabled
                // CR4.SMAP should be set (bit 21)
                let cr4: u64;
                unsafe {
                    core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
                }

                let smap_bit = 1u64 << 21;
                if cr4 & smap_bit != 0 {
                    return TestResult::Pass;
                } else {
                    return TestResult::Fail("SMAP supported but not enabled in CR4");
                }
            }
        }

        TestResult::Deferred("SMAP not supported by CPU")
    }
}

/// SMEP (Supervisor Mode Execution Prevention) enforcement test.
struct SmepEnforcementTest;

impl SecurityTest for SmepEnforcementTest {
    fn name(&self) -> &'static str {
        "smep_enforcement"
    }

    fn description(&self) -> &'static str {
        "Verify SMEP prevents kernel from executing user code"
    }

    fn run(&self, _ctx: &TestContext) -> TestResult {
        // Check if SMEP is supported by CPU
        use raw_cpuid::CpuId;
        let cpuid = CpuId::new();

        if let Some(features) = cpuid.get_extended_feature_info() {
            if features.has_smep() {
                // SMEP is supported and should be enabled
                // CR4.SMEP should be set (bit 20)
                let cr4: u64;
                unsafe {
                    core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
                }

                let smep_bit = 1u64 << 20;
                if cr4 & smep_bit != 0 {
                    return TestResult::Pass;
                } else {
                    return TestResult::Fail("SMEP supported but not enabled in CR4");
                }
            }
        }

        TestResult::Deferred("SMEP not supported by CPU")
    }
}

/// Run a simple self-test to verify the testing infrastructure works.
pub fn self_test() -> bool {
    // Create a minimal test
    struct AlwaysPassTest;
    impl SecurityTest for AlwaysPassTest {
        fn name(&self) -> &'static str {
            "self_test"
        }
        fn run(&self, _ctx: &TestContext) -> TestResult {
            TestResult::Pass
        }
    }

    let ctx = TestContext {
        phys_offset: VirtAddr::new(0),
    };

    let result = AlwaysPassTest.run(&ctx);
    matches!(result, TestResult::Pass)
}

/// Assert a security invariant (for use in debug builds).
#[macro_export]
macro_rules! security_assert {
    ($cond:expr, $msg:expr) => {
        if !$cond {
            #[cfg(debug_assertions)]
            panic!("Security assertion failed: {}", $msg);
        }
    };
}

#[cfg(test)]
mod boot_qualification {
    use super::*;
    use crate::{
        CleanupOutcome, MitigationStatus, NxEnforcementSummary, SecurityConfig, SecurityReport,
        ValidationSummary,
    };

    fn hardened_report() -> SecurityReport {
        let mut report = SecurityReport::new(&SecurityConfig::strict());
        report.identity_cleanup = CleanupOutcome::AlreadyAbsent;
        report.nx_summary = Some(NxEnforcementSummary {
            text_rx_pages: 1,
            ro_pages: 1,
            data_nx_pages: 1,
        });
        report.wxorx_summary = Some(ValidationSummary {
            scanned_entries: 3,
            violations: 0,
            alias_violations: 0,
            low_identity_exec_pages: 0,
            first_violation: None,
        });
        report.rng_ready = true;
        report.kptr_guard_active = true;
        report.spectre_status = Some(MitigationStatus {
            retpoline_compiler: true,
            ..MitigationStatus::empty()
        });
        report
    }

    fn outcome(result: TestResult) -> TestReport {
        let mut tests = TestReport::empty();
        tests.passed = usize::from(result.is_ok());
        tests.failed = usize::from(result.is_fail());
        tests.deferred = usize::from(matches!(result, TestResult::Deferred(_)));
        tests.outcomes.push(TestOutcome {
            name: "boot",
            owner: "security",
            scope: TestScope::InScope,
            result,
        });
        tests
    }

    #[test]
    fn boot_configures_kaslr_and_cr4_before_qualification() {
        // The hosted runner cannot execute privileged CR4 reads. Pin the BSP
        // call order as well as testing the report transitions below.
        let boot = include_str!("../src/main.rs")
            .split_once("fn kernel_main(")
            .unwrap()
            .1;
        let position = |call: &str| boot.find(call).expect(call);
        let tests = position("report.run_post_configuration_tests()");
        assert!(position("security::init_kaslr(") < tests);
        assert!(position("arch::cpu_protection::enable_protections()") < tests);
        assert!(tests < position("report.is_secure()"));
        assert!(position("report.spectre_v2_protected()") < position("compliance::lock_profile()"));
    }

    #[test]
    fn secure_requires_one_clean_post_configuration_pass() {
        let mut report = hardened_report();
        assert!(!report.is_secure());
        report.test_report = Some(outcome(TestResult::Pass));
        assert!(!report.is_secure(), "early results cannot qualify the boot");
        report.run_pending_tests_with(|ctx| {
            assert_eq!(ctx.phys_offset, SecurityConfig::strict().phys_offset);
            outcome(TestResult::Pass)
        });
        assert!(report.is_secure());
        report.run_pending_tests_with(|_| panic!("ran twice"));

        let mut deferred = hardened_report();
        deferred.run_pending_tests_with(|_| outcome(TestResult::Deferred("unsupported")));
        assert!(!deferred.is_secure());
        let mut failed = hardened_report();
        failed.total_violations = 2;
        failed.run_pending_tests_with(|_| outcome(TestResult::Fail("CR4")));
        failed.run_pending_tests_with(|_| panic!("retried failed boot tests"));
        assert_eq!(failed.total_violations, 3);
        assert!(!failed.is_secure());
    }

    #[test]
    fn secure_requires_active_hardware_when_retpoline_cannot_protect() {
        let mut report = hardened_report();
        report.run_pending_tests_with(|_| outcome(TestResult::Pass));
        report.spectre_status.as_mut().unwrap().retpoline_safe = false;
        assert!(!report.is_secure());

        let mut status = MitigationStatus::empty();
        status.ibrs_enabled = true; // Legacy IBRS alone does not qualify.
        report.spectre_status = Some(status);
        assert!(!report.is_secure());
        status.enhanced_ibrs = true;
        report.spectre_status = Some(status);
        assert!(report.is_secure());

        status = MitigationStatus::empty();
        status.auto_ibrs_supported = true;
        report.spectre_status = Some(status);
        assert!(!report.is_secure());
        status.auto_ibrs_enabled = true;
        report.spectre_status = Some(status);
        assert!(report.is_secure());
        report.spectre_status = None;
        assert!(!report.spectre_v2_protected());
        assert!(!report.is_secure());
    }

    #[test]
    fn disabled_boot_tests_remain_disabled() {
        for config in [SecurityConfig::default(), SecurityConfig::permissive()] {
            let mut report = SecurityReport::new(&config);
            report.run_pending_tests_with(|_| panic!("unexpected boot self-test"));
            assert!(report.test_report.is_none());
        }
    }
}
