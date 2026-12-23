//! Shared deadline for synchronous block I/O. A device which is still
//! awaiting a host flush can outlive millions of PAUSE iterations.
//! Prefer the kernel's monotonic clock, retaining bounded polling before
//! clock registration and a backstop for a stalled clock.

pub(crate) const REQUEST_WAIT_MAX_SPINS: u32 = 50_000_000;

/// Wall-clock timeout for a synchronous block request (30 seconds),
/// matching Linux's default `virtio_blk` request timeout.
pub(crate) const REQUEST_WAIT_TIMEOUT_NS: u64 = 30_000_000_000;

/// Poll iterations between monotonic clock reads so hot I/O paths do not pay a
/// clock read on every spin iteration (must be a power of two).
pub(crate) const REQUEST_WAIT_CLOCK_CHECK_STRIDE: u64 = 4096;

/// Hard upper bound on consecutive spins without time progress if the clock were to
/// stall completely, preventing an unbounded wait.
pub(crate) const REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS: u64 = 10_000_000_000;

/// Hardware-backed monotonic nanosecond clock callback registered by the kernel
/// prior to `block::init()`.
pub type MonotonicNsClock = fn() -> u64;

static MONOTONIC_NS_CLOCK: spin::Once<MonotonicNsClock> = spin::Once::new();

/// Register the kernel's monotonic nanosecond clocksource (HPET / calibrated
/// invariant TSC) so synchronous block waits enforce a real wall-clock
/// timeout independent of host CPU speed.
pub fn register_monotonic_ns_clock(clock: MonotonicNsClock) {
    MONOTONIC_NS_CLOCK.call_once(|| clock);
}

/// Monotonic no-progress budget for one synchronous request wait.
#[derive(Clone, Copy)]
pub(crate) struct RequestWait {
    timeout_ns: u64,
    fallback_spins: u32,
    spins_spent: u64,
    clock: Option<MonotonicNsClock>,
    start_ns: u64,
    last_ns: u64,
    progress_at: u64,
    expired: bool,
}

impl RequestWait {
    pub(crate) fn start() -> Self {
        Self::with_deadline(REQUEST_WAIT_TIMEOUT_NS, REQUEST_WAIT_MAX_SPINS)
    }

    pub(crate) fn with_deadline(timeout_ns: u64, fallback_spins: u32) -> Self {
        Self::new(
            MONOTONIC_NS_CLOCK.get().copied(),
            timeout_ns,
            fallback_spins,
        )
    }

    #[cfg(test)]
    pub(crate) fn start_with_clock(clock: MonotonicNsClock) -> Self {
        Self::new(Some(clock), REQUEST_WAIT_TIMEOUT_NS, REQUEST_WAIT_MAX_SPINS)
    }

    pub(crate) fn new(
        clock: Option<MonotonicNsClock>,
        timeout_ns: u64,
        fallback_spins: u32,
    ) -> Self {
        let start_ns = clock.map_or(0, |now| now());
        Self {
            spins_spent: 0,
            clock,
            start_ns,
            last_ns: start_ns,
            progress_at: 0,
            expired: false,
            timeout_ns,
            fallback_spins,
        }
    }

    /// Account one poll iteration; `false` once the budget is spent.
    #[inline]
    pub(crate) fn spend(&mut self) -> bool {
        if self.expired {
            return false;
        }
        self.spins_spent = self.spins_spent.saturating_add(1);
        if let Some(clock) = self.clock {
            let check_clock = (self.spins_spent & (REQUEST_WAIT_CLOCK_CHECK_STRIDE - 1)) == 0
                || (self.progress_at == 0 && self.spins_spent >= self.fallback_spins as u64);
            if check_clock {
                let now = clock();
                if now > self.last_ns {
                    self.progress_at = self.spins_spent;
                    self.last_ns = now;
                }
                if now.saturating_sub(self.start_ns) >= self.timeout_ns {
                    self.expired = true;
                    return false;
                }
            }
            // If the registered clock has never advanced (e.g., early boot before
            // STI without HPET), fall back to the bounded spin budget instead of
            // burning the full stalled-clock backstop.
            let no_progress_limit = if self.progress_at == 0 {
                self.fallback_spins as u64
            } else {
                REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS
            };
            if self.spins_spent - self.progress_at >= no_progress_limit {
                self.expired = true;
                return false;
            }
            true
        } else {
            if self.spins_spent >= self.fallback_spins as u64 {
                self.expired = true;
                return false;
            }
            true
        }
    }

    #[inline]
    pub(crate) fn expired(&self) -> bool {
        self.expired
    }

    /// Poll iterations spent so far, for the expiration diagnostic.
    #[inline]
    pub(crate) fn spins_spent(&self) -> u32 {
        self.spins_spent.min(u32::MAX as u64) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn a_clock_tick_renews_only_the_stalled_clock_backstop() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        NOW.store(0, Ordering::Relaxed);
        let mut wait = RequestWait::start_with_clock(|| NOW.load(Ordering::Relaxed));
        let edge =
            REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS.next_multiple_of(REQUEST_WAIT_CLOCK_CHECK_STRIDE);
        wait.spins_spent = edge - 1;
        wait.progress_at = edge - REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS;
        NOW.store(1, Ordering::Relaxed);
        assert!(wait.spend());
        assert_eq!(wait.start_ns, 0);
        assert_eq!(wait.progress_at, edge);
        wait.spins_spent = edge + REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS - 1;
        assert!(!wait.spend());
        assert!(wait.expired());

        // A registered clock that never advances (pre-STI without HPET) must
        // expire at `fallback_spins` instead of waiting for 10B spins.
        fn frozen_clock() -> u64 {
            1234
        }
        let mut frozen = RequestWait::new(Some(frozen_clock), REQUEST_WAIT_TIMEOUT_NS, 7);
        let mut spins = 0u32;
        while frozen.spend() {
            spins += 1;
        }
        assert!(frozen.expired());
        assert_eq!(spins, 6);
        assert_eq!(frozen.spins_spent(), 7);
    }
}
