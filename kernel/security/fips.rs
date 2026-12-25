//! FIPS Mode State for the Security Crate
//!
//! Stores the canonical FIPS mode flag so that cryptographic primitives in the
//! `security` crate (e.g., `rng::fill_random`) can enforce FIPS policy without
//! introducing a circular dependency on the `compliance` crate.
//!
//! The `compliance` crate sets the state via `set_fips_state()` after running
//! self-tests.  Consumers in both `security` and `compliance` read the state via
//! `fips_state()`.

use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

#[cfg(all(feature = "test_hooks", target_os = "none"))]
compile_error!("security: feature `test_hooks` must never be enabled on bare metal");

/// FIPS mode states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FipsState {
    /// FIPS mode not enabled.
    Disabled = 0,
    /// FIPS mode enabled (sticky until reboot).
    Enabled = 1,
    /// FIPS mode enable failed (e.g., self-test failure) or state corrupted.
    Failed = 2,
}

const DEFAULT_MAX_GATE_SPINS: u64 = 10_000_000;
const GATE_CLOSED: usize = 1usize << (usize::BITS - 1);
const GATE_ACTIVE_MASK: usize = GATE_CLOSED - 1;

enum FipsModeCell {
    Global(&'static AtomicU8),
    #[cfg(test)]
    Local(AtomicU8),
}

impl FipsModeCell {
    #[inline]
    fn atomic(&self) -> &AtomicU8 {
        match self {
            Self::Global(a) => a,
            #[cfg(test)]
            Self::Local(a) => a,
        }
    }
}

/// Encapsulates the FIPS state + non-FIPS admission gate pair so unit tests
/// can exercise bounded drain timeouts on an isolated instance without racing
/// with concurrent tests using the global state, while `GLOBAL_FIPS` binds
/// directly to `kernel_crypto::fips::state_atomic()` so all subsystems observe
/// FIPS transitions atomically with zero mirror window.
struct FipsGateState {
    mode: FipsModeCell,
    gate: AtomicUsize,
}

impl FipsGateState {
    const fn new_global() -> Self {
        Self {
            mode: FipsModeCell::Global(kernel_crypto::fips::state_atomic()),
            gate: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    const fn new() -> Self {
        Self {
            mode: FipsModeCell::Local(AtomicU8::new(FipsState::Disabled as u8)),
            gate: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn state(&self) -> FipsState {
        match self.mode.atomic().load(Ordering::Acquire) {
            0 => FipsState::Disabled,
            1 => FipsState::Enabled,
            2 => FipsState::Failed,
            _ => FipsState::Failed,
        }
    }

    fn begin_non_fips_operation(&'static self) -> Result<NonFipsOperationGuard, FipsState> {
        const MAX_TRANSITION_SPINS: u64 = 10_000_000;

        let state = self.state();
        if state != FipsState::Disabled {
            return Err(state);
        }

        let mut gate = self.gate.load(Ordering::Acquire);
        loop {
            if gate & GATE_CLOSED != 0 {
                // A FIPS transition closed the gate and is draining active callers
                // before publishing Enabled/Failed. Wait briefly so callers observe
                // the final target state (e.g., Enabled -> hardware entropy fallback)
                // instead of a transient Disabled -> FipsBlocked error.
                let mut spins = 0u64;
                loop {
                    let current = self.state();
                    if current != FipsState::Disabled {
                        return Err(current);
                    }
                    spins = spins.saturating_add(1);
                    if spins >= MAX_TRANSITION_SPINS {
                        return Err(FipsState::Failed);
                    }
                    core::hint::spin_loop();
                }
            }
            if gate & GATE_ACTIVE_MASK == GATE_ACTIVE_MASK {
                return Err(FipsState::Failed);
            }
            match self.gate.compare_exchange_weak(
                gate,
                gate + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => gate = observed,
            }
        }

        Ok(NonFipsOperationGuard {
            gate: &self.gate as *const AtomicUsize,
        })
    }

    #[cfg(test)]
    fn begin_non_fips_operation_local(&self) -> Result<LocalNonFipsGuard<'_>, FipsState> {
        let state = self.state();
        if state != FipsState::Disabled {
            return Err(state);
        }
        let mut gate = self.gate.load(Ordering::Acquire);
        loop {
            if gate & GATE_CLOSED != 0 || gate & GATE_ACTIVE_MASK == GATE_ACTIVE_MASK {
                return Err(FipsState::Failed);
            }
            match self.gate.compare_exchange_weak(
                gate,
                gate + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => gate = observed,
            }
        }
        Ok(LocalNonFipsGuard { gate: &self.gate })
    }

    fn set_state(&self, state: FipsState, max_gate_spins: u64) -> FipsState {
        let desired = state as u8;
        // Refuse Disabled → Disabled (no-op that could mask a bug).
        if desired == FipsState::Disabled as u8 {
            return self.state();
        }
        with_fips_irqs_disabled(|| {
            // Closing admission and incrementing the active count use the same atomic.
            // Therefore either an operation is counted before closure (and waited for),
            // or it observes the closed bit and cannot start.
            let mut gate = self.gate.load(Ordering::Acquire);
            loop {
                let current = self.state();
                if current != FipsState::Disabled {
                    return current;
                }
                if gate & GATE_CLOSED != 0 {
                    let mut spins = 0u64;
                    while self.state() == FipsState::Disabled {
                        spins = spins.saturating_add(1);
                        if spins >= max_gate_spins {
                            // Fail closed without panicking the kernel if another
                            // transition stalls indefinitely.
                            let _ = self.mode.atomic().compare_exchange(
                                FipsState::Disabled as u8,
                                FipsState::Failed as u8,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            );
                            return self.state();
                        }
                        core::hint::spin_loop();
                    }
                    return self.state();
                }
                match self.gate.compare_exchange_weak(
                    gate,
                    gate | GATE_CLOSED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => gate = observed,
                }
            }

            let mut spins = 0u64;
            let mut target = desired;
            while self.gate.load(Ordering::Acquire) & GATE_ACTIVE_MASK != 0 {
                spins = spins.saturating_add(1);
                if spins >= max_gate_spins {
                    // Active non-FIPS callers failed to drain within the bound:
                    // fail closed to FipsState::Failed instead of halting the kernel.
                    target = FipsState::Failed as u8;
                    break;
                }
                core::hint::spin_loop();
            }

            // The gate remains closed permanently because FIPS state is sticky.
            let _ = self.mode.atomic().compare_exchange(
                FipsState::Disabled as u8,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            self.state()
        })
    }
}

/// Global FIPS mode flag and non-FIPS admission gate (sticky once enabled).
/// Backed directly by `kernel_crypto::fips::state_atomic()` for atomic publication.
static GLOBAL_FIPS: FipsGateState = FipsGateState::new_global();

#[cfg(any(test, feature = "test_hooks"))]
static TEST_MAX_GATE_SPINS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(DEFAULT_MAX_GATE_SPINS);

/// Get the current FIPS state.
///
/// Fail-closed on corruption — unknown/corrupted atomic values
/// return `Failed` instead of `Disabled`.
#[inline]
pub fn fips_state() -> FipsState {
    GLOBAL_FIPS.state()
}

pub(crate) struct NonFipsOperationGuard {
    gate: *const AtomicUsize,
}

impl Drop for NonFipsOperationGuard {
    fn drop(&mut self) {
        // SAFETY: `gate` always points to `&'static GLOBAL_FIPS.gate`.
        let previous = unsafe { (*self.gate).fetch_sub(1, Ordering::Release) };
        debug_assert!(
            previous & GATE_ACTIVE_MASK != 0,
            "non-FIPS operation counter underflow"
        );
    }
}

#[cfg(test)]
struct LocalNonFipsGuard<'a> {
    gate: &'a AtomicUsize,
}

#[cfg(test)]
impl Drop for LocalNonFipsGuard<'_> {
    fn drop(&mut self) {
        let previous = self.gate.fetch_sub(1, Ordering::Release);
        debug_assert!(
            previous & GATE_ACTIVE_MASK != 0,
            "local non-FIPS operation counter underflow"
        );
    }
}

/// Enter a non-approved primitive only while FIPS is stably Disabled.
pub(crate) fn begin_non_fips_operation() -> Result<NonFipsOperationGuard, FipsState> {
    GLOBAL_FIPS.begin_non_fips_operation()
}

/// Execute `f` with local interrupts masked on bare metal so an IRQ handler on
/// the transitioning CPU cannot preempt `set_fips_state` between setting
/// `GATE_CLOSED` and publishing `FIPS_MODE`.
#[inline]
fn with_fips_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

/// Set the global FIPS state and return the state actually in force afterward.
///
/// Called by the `compliance` subsystem after running self-tests.
///
/// Enforces monotonic transitions: once Enabled or Failed, the state cannot
/// be reverted to Disabled (prevents accidental/malicious downgrade).
/// If active non-FIPS operations fail to drain within the bounded spin limit,
/// this function fails closed by publishing `FipsState::Failed` and returns
/// `FipsState::Failed` so the caller does not report or audit a false success.
#[inline]
pub fn set_fips_state(state: FipsState) -> FipsState {
    #[cfg(any(test, feature = "test_hooks"))]
    let max_spins = TEST_MAX_GATE_SPINS.load(Ordering::Acquire);
    #[cfg(not(any(test, feature = "test_hooks")))]
    let max_spins = DEFAULT_MAX_GATE_SPINS;

    GLOBAL_FIPS.set_state(state, max_spins)
}

/// Hosted test-only RAII guard holding an active non-FIPS operation slot.
#[cfg(any(test, feature = "test_hooks"))]
pub struct TestNonFipsGuard {
    _inner: NonFipsOperationGuard,
}

/// Hosted test-only helper to acquire a `NonFipsOperationGuard` on the global
/// FIPS gate so `compliance` tests can deterministically trigger drain timeout.
#[cfg(any(test, feature = "test_hooks"))]
pub fn acquire_non_fips_guard_for_test() -> Result<TestNonFipsGuard, FipsState> {
    begin_non_fips_operation().map(|inner| TestNonFipsGuard { _inner: inner })
}

/// Hosted test-only helper to configure the bounded drain spin limit.
#[cfg(any(test, feature = "test_hooks"))]
pub fn set_gate_spin_limit_for_test(limit: u64) {
    TEST_MAX_GATE_SPINS.store(limit.max(1), Ordering::Release);
}

/// Hosted test-only helper to reset the global FIPS state and spin limit back
/// to `Disabled` / default between serialized tests.
#[cfg(any(test, feature = "test_hooks"))]
pub fn reset_fips_state_for_test() {
    GLOBAL_FIPS
        .mode
        .atomic()
        .store(FipsState::Disabled as u8, Ordering::Release);
    GLOBAL_FIPS.gate.store(0, Ordering::Release);
    TEST_MAX_GATE_SPINS.store(DEFAULT_MAX_GATE_SPINS, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn assert_non_fips_guard_drain_timeout_returns_failed() {
    let local = FipsGateState::new();
    let guard = local
        .begin_non_fips_operation_local()
        .expect("fresh FipsGateState must admit non-FIPS operation");
    let resulting = local.set_state(FipsState::Enabled, 64);
    assert_eq!(
        resulting,
        FipsState::Failed,
        "holding NonFipsOperationGuard past spin limit must return FipsState::Failed"
    );
    assert_eq!(local.state(), FipsState::Failed);
    // Subsequent attempts remain stuck in Failed.
    assert_eq!(local.set_state(FipsState::Enabled, 64), FipsState::Failed);
    drop(guard);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_fips_state_returns_failed_when_non_fips_guard_does_not_drain() {
        assert_non_fips_guard_drain_timeout_returns_failed();
    }
}
