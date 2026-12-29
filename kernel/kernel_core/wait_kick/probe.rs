//! Sender-side timing for the halted-CPU runtime test. The callbacks let
//! hosted tests control the order of observations without scheduling an AP.

/// The AP reserves `halted` before it finishes preparing to halt. Require
/// the same late idle announcement on both sides of the counter snapshot.
/// A tick can also complete between the first reservation check and the
/// first announcement, so bracket the entire observation with halt exits.
#[inline]
pub fn armed_halt<T>(
    exits: impl Fn() -> u64,
    halted: impl Fn() -> bool,
    idle_sequence: impl Fn() -> Option<u64>,
    snapshot: impl FnOnce() -> T,
) -> Option<(u64, T)> {
    let generation = exits();
    if !halted() {
        return None;
    }
    let idle = idle_sequence()?;
    let counters = snapshot();
    if !halted() || idle_sequence() != Some(idle) || exits() != generation {
        return None;
    }
    Some((generation, counters))
}

/// Use the same bounded polling loop to observe idle exits and kicked exits.
/// PAUSE may hand control back to a virtual CPU monitor. A yield while timing
/// either side of the comparison can skew the result. Keep the usual spin
/// hints in the untimed readiness and handler waits.
#[inline]
pub fn observe_exit(
    exited: impl Fn() -> bool,
    ordered: impl Fn() -> u64,
    clock: impl Fn() -> u64,
    limit: u64,
) -> Option<u64> {
    let start = ordered();
    loop {
        if exited() {
            return Some(ordered());
        }
        if clock().saturating_sub(start) > limit {
            return None;
        }
    }
}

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
    fn wait_kick_probe_observes_exits_on_one_bounded_clock() {
        let now = Cell::new(100);
        let probes = Cell::new(0);
        let exit_at = Cell::new(103);
        let observe = || {
            observe_exit(
                || {
                    probes.set(probes.get() + 1);
                    now.get() >= exit_at.get()
                },
                || now.get(),
                || {
                    now.set(now.get() + 1);
                    now.get()
                },
                3,
            )
        };
        // The success timestamp is the first observed exit, even at the bound.
        assert_eq!(observe(), Some(103));
        assert_eq!(probes.get(), 4);
        // Immediate exit needs no timeout clock sample.
        assert_eq!(observe(), Some(103));
        assert_eq!(probes.get(), 5);
        // The deadline must not slide with each unsuccessful observation.
        exit_at.set(108);
        assert_eq!(observe(), None);
        assert_eq!(now.get(), 107);
        assert_eq!(probes.get(), 9);
    }

    #[test]
    fn wait_kick_probe_requires_a_stable_armed_halt() {
        let exits = Cell::new(7);
        let halted = Cell::new(true);
        let idle = Cell::new(None);
        let observe = || armed_halt(|| exits.get(), || halted.get(), || idle.get(), || (3, 5));
        // An early reservation alone cannot launch an attempt.
        assert_eq!(observe(), None);
        idle.set(Some(12));
        halted.set(false);
        assert_eq!(observe(), None);
        halted.set(true);
        assert_eq!(observe(), Some((7, (3, 5))));
        for next in [None, Some(14)] {
            idle.set(Some(12));
            assert_eq!(
                armed_halt(|| 7, || true, || idle.get(), || idle.set(next)),
                None
            );
        }

        // A tick after observing halted but before reading the idle bit can
        // leave both idle reads looking stable in the *next* halt.
        let raced = armed_halt(
            || exits.get(),
            || {
                exits.set(8);
                true
            },
            || Some(14),
            || (3, 5),
        );
        assert_eq!(raced, None);
        assert_eq!(observe(), Some((8, (3, 5))));
    }

    #[test]
    fn wait_kick_probe_rejects_all_three_slow_tcg_wakes() {
        let tick = 21_293_698;
        for latency in [11_118_482, 28_334_915, 53_994_643] {
            let sample = measure(|| 0, || {}, || false, || Some(latency), || 1, || true);
            assert_eq!(sample, Sample::Latency(latency));
            assert!(!sample.within_half_tick(tick));
        }
    }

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
