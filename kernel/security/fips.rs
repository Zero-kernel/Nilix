//! FIPS Mode State for the Security Crate
//!
//! Re-exports the single canonical FIPS state and non-FIPS admission gate
//! hosted in `kernel_crypto::fips` so every subsystem (`security`, `crypto`,
//! `audit`, `livepatch`, `lsm`, and `compliance`) observes transitions
//! atomically through one gate-aware API without exposing raw atomic handles.

#[cfg(all(feature = "test_hooks", target_os = "none"))]
compile_error!("security: feature `test_hooks` must never be enabled on bare metal");

pub use kernel_crypto::fips::{fips_state, set_fips_state, FipsState};

#[allow(unused_imports)]
pub(crate) use kernel_crypto::fips::{begin_non_fips_operation, NonFipsOperationGuard};

#[cfg(any(test, feature = "test_hooks"))]
pub use kernel_crypto::fips::{
    acquire_non_fips_guard_for_test, assert_non_fips_guard_drain_timeout_returns_failed,
    reset_fips_state_for_test, set_gate_spin_limit_for_test, TestNonFipsGuard,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_fips_state_returns_failed_when_non_fips_guard_does_not_drain() {
        assert_non_fips_guard_drain_timeout_returns_failed();
    }
}
