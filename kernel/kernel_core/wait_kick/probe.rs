//! Sender-side timing for the halted-CPU runtime test. The callbacks let
//! hosted tests control the order of observations without scheduling an AP.

/// One attempt, recorded without formatting or allocating during the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sample {
    HaltTimeout,
    NoKickAfterExit,
    WrongKickCount(u64),
    ExitTimeout,
    HandlerTimeout { latency: u64 },
    Latency(u64),
}

impl Sample {
    /// Compare doubled cycles to preserve a strict half tick for odd ticks.
    pub fn within_half_tick(self, tick: u64) -> bool {
        matches!(self, Self::Latency(cycles) if cycles.saturating_mul(2) < tick)
    }
}

/// Time the real flush through the first observed halt exit on the same BSP
/// clock. Only an exit already observed at the flush can excuse a missing
/// kick. A later tick while waiting must never turn a missing send into a retry.
#[inline]
pub fn measure(
    now: impl Fn() -> u64,
    flush: impl FnOnce(),
    exited: impl FnOnce() -> bool,
    wait_for_exit: impl FnOnce() -> Option<u64>,
    sent: impl FnOnce() -> u64,
    wait_for_handler: impl FnOnce() -> bool,
) -> Sample {
    let start = now();
    flush();
    let immediate = exited().then(now);
    let woke = immediate.or_else(wait_for_exit);
    // Inspect counters only after the exit timestamp, even on a delayed wake.
    match sent() {
        0 if immediate.is_some() => return Sample::NoKickAfterExit,
        1 => {}
        n => return Sample::WrongKickCount(n),
    }
    let Some(woke) = woke else {
        return Sample::ExitTimeout;
    };
    let latency = woke.wrapping_sub(start);
    if !wait_for_handler() {
        return Sample::HandlerTimeout { latency };
    }
    Sample::Latency(latency)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn wait_kick_probe_excludes_accounting_and_handler_wait() {
        for immediate in [true, false] {
            let clock = Cell::new(100);
            let sample = measure(
                || clock.get(),
                || clock.set(107),
                || immediate,
                || {
                    assert!(!immediate);
                    clock.set(111);
                    Some(clock.get())
                },
                || {
                    clock.set(1_000);
                    1
                },
                || {
                    assert_eq!(clock.get(), 1_000);
                    clock.set(2_000);
                    true
                },
            );
            assert_eq!(sample, Sample::Latency(if immediate { 7 } else { 11 }));
        }
    }

    #[test]
    fn wait_kick_probe_retries_only_a_proven_no_send_race() {
        let attempt = |count, exited, woke, handled| {
            measure(|| 40, || {}, || exited, || woke, || count, || handled)
        };
        assert_eq!(attempt(0, true, None, false), Sample::NoKickAfterExit);
        assert_eq!(
            attempt(0, false, Some(50), false),
            Sample::WrongKickCount(0)
        );
        assert_eq!(attempt(2, true, None, true), Sample::WrongKickCount(2));
        assert_eq!(attempt(1, false, None, true), Sample::ExitTimeout);
        let missed = attempt(1, false, Some(41), false);
        assert_eq!(missed, Sample::HandlerTimeout { latency: 1 });
        assert!(!missed.within_half_tick(100));
        assert!(!Sample::NoKickAfterExit.within_half_tick(100));
    }

    #[test]
    fn wait_kick_probe_requires_strictly_less_than_half_a_tick() {
        assert!(Sample::Latency(49).within_half_tick(100));
        assert!(!Sample::Latency(50).within_half_tick(100));
        assert!(!Sample::Latency(51).within_half_tick(100));
        assert!(Sample::Latency(50).within_half_tick(101));
        assert!(!Sample::Latency(0).within_half_tick(0));
        assert!(!Sample::Latency(u64::MAX).within_half_tick(u64::MAX));
    }
}
