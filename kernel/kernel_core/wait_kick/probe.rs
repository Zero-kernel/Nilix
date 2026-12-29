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

/// Both timed paths poll without PAUSE, which can yield to a virtual CPU
/// monitor. A ready sample still has to meet the original deadline.
#[inline]
pub fn observe<T>(
    mut sample: impl FnMut() -> Option<T>,
    mut ordered: impl FnMut() -> u64,
    mut clock: impl FnMut() -> u64,
    start: u64,
    limit: u64,
) -> Option<(T, u64)> {
    loop {
        if let Some(value) = sample() {
            let at = ordered();
            return (at.wrapping_sub(start) <= limit).then_some((value, at));
        }
        if clock().wrapping_sub(start) > limit {
            return None;
        }
    }
}

/// Estimate the tick from single-exit intervals. Keep the observed generation
/// across polls so a halt that ends between calls cannot disappear into a new
/// baseline. Discarding a bad observation never extends the calibration budget.
#[inline]
pub fn idle_tick(
    mut exits: impl FnMut() -> u64,
    mut ordered: impl FnMut() -> u64,
    mut clock: impl FnMut() -> u64,
    limit: u64,
    intervals: usize,
) -> Option<u64> {
    let start = ordered();
    let mut generation = exits();
    let mut anchor = None;
    let mut longest = 0;
    let mut clean = 0;
    while clean < intervals {
        let (next, at) = observe(
            || {
                let current = exits();
                (current != generation).then_some(current)
            },
            &mut ordered,
            &mut clock,
            start,
            limit,
        )?;
        let previous = generation;
        generation = exits();
        if generation != next {
            // The timestamp straddled an exit. Neither endpoint is usable.
            anchor = None;
            continue;
        }
        // A stable jump can start a new pair but cannot finish one.
        if let Some(last) = anchor.replace(at) {
            if generation.wrapping_sub(previous) == 1 && at > last {
                longest = longest.max(at - last);
                clean += 1;
            }
        }
    }
    Some(longest)
}

/// One attempt, recorded without formatting or allocating during the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sample {
    HaltTimeout,
    NoKickAfterExit,
    RacedExit,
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

/// Record a handler seen before any timer while waiting for the AP to
/// publish its exit. A timer can interrupt the AP *after* the IPI but before
/// that publication. An acquire of the handled counter must precede the
/// timer read so an earlier timer cannot be mistaken for a later one.
/// Never reuse this witness across attempts, or credit a late handler.
#[inline]
pub fn exit_observation(
    ipi_first: &mut bool,
    generation: u64,
    exits: impl Fn() -> u64,
    no_timer: impl FnOnce() -> bool,
    acknowledged: impl FnOnce() -> bool,
) -> Option<bool> {
    let seen = exits();
    if seen == generation {
        if !*ipi_first && acknowledged() && no_timer() {
            *ipi_first = true;
        }
        return None;
    }
    Some(
        seen.wrapping_sub(generation) == 1
            && acknowledged()
            && (*ipi_first || no_timer())
            && exits() == seen,
    )
}

/// Time the real flush through the first observed halt exit on the same BSP
/// clock. Only an exit already observed at the flush can excuse a missing
/// kick. A later tick while waiting must never turn a missing send into a retry.
#[inline]
pub fn measure(
    now: impl Fn() -> u64,
    flush: impl FnOnce(),
    mut exit: impl FnMut() -> Option<bool>,
    clock: impl FnMut() -> u64,
    limit: u64,
    sent: impl FnOnce() -> u64,
    wait_for_handler: impl FnOnce() -> bool,
) -> Sample {
    let start = now();
    flush();
    let mut first = true;
    let woke = observe(
        || {
            let immediate = first;
            first = false;
            exit().map(|valid| (immediate, valid))
        },
        now,
        clock,
        start,
        limit,
    );
    // Inspect counters only after the exit timestamp, even on a delayed wake.
    match sent() {
        0 if matches!(woke, Some(((true, _), _))) => return Sample::NoKickAfterExit,
        1 => {}
        n => return Sample::WrongKickCount(n),
    }
    let Some(((_, valid), at)) = woke else {
        return Sample::ExitTimeout;
    };
    let latency = at.wrapping_sub(start);
    if !wait_for_handler() {
        return Sample::HandlerTimeout { latency };
    }
    if !valid {
        return Sample::RacedExit;
    }
    Sample::Latency(latency)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    // Each row contains the generation before the ordered timestamp, its
    // value afterwards and the BSP timestamp. No guest clock is involved.
    fn calibrate(initial: u64, rows: &[(u64, u64, u64)], limit: u64) -> Option<u64> {
        let mut exits = core::iter::once(initial)
            .chain(rows.iter().flat_map(|&(before, after, _)| [before, after]));
        let mut times = core::iter::once(0).chain(rows.iter().map(|row| row.2));
        idle_tick(
            || exits.next().expect("unexpected generation read"),
            || times.next().expect("unexpected timestamp"),
            || panic!("unexpected poll miss"),
            limit,
            4,
        )
    }

    #[test]
    fn wait_kick_probe_excludes_skipped_and_raced_exits() {
        // The second exit happened during polling or between two polls.
        // The former baseline counted 1 -> 3 as a 200-cycle tick.
        let mut rows = [
            (1, 1, 100),
            (3, 3, 300),
            (4, 4, 400),
            (5, 5, 500),
            (6, 6, 600),
            (7, 7, 700),
            (8, 8, 800),
        ];
        assert!(Sample::Latency(75).within_half_tick(200));
        let tick = calibrate(0, &rows[..6], 700).unwrap();
        assert_eq!(tick, 100);
        assert!(!Sample::Latency(75).within_half_tick(tick));
        // Generation 2 was seen, but 3 completed during the timestamp.
        // Only 4 -> 5 through 7 -> 8 are usable, so 799 is too early.
        rows[1] = (2, 3, 300);
        assert_eq!(calibrate(0, &rows, 799), None);
        assert_eq!(calibrate(0, &rows, 800), Some(100));
    }

    #[test]
    fn wait_kick_probe_accepts_adjacent_wrapped_generations() {
        let rows = [
            (u64::MAX, u64::MAX, 100),
            (0, 0, 201),
            (1, 1, 301),
            (2, 2, 401),
            (3, 3, 501),
        ];
        assert_eq!(calibrate(u64::MAX - 1, &rows, 501), Some(101));
        assert_eq!(calibrate(u64::MAX - 1, &rows, 500), None);
    }

    #[test]
    fn wait_kick_probe_bounds_stalls_and_continuous_jumps() {
        let mut misses = 0;
        assert_eq!(
            idle_tick(
                || 7,
                || 100,
                || {
                    misses += 1;
                    assert!(misses <= 4);
                    100 + misses
                },
                3,
                4
            ),
            None
        );
        assert_eq!(misses, 4);
        let jumps = [(2, 2, 1), (4, 4, 2), (6, 6, 3), (8, 8, 4)];
        assert_eq!(calibrate(0, &jumps, 3), None);
        let races = [(1, 2, 1), (3, 4, 2), (5, 6, 3), (7, 8, 4)];
        assert_eq!(calibrate(0, &races, 3), None);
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
    fn wait_kick_probe_distinguishes_timer_order_before_exit() {
        // IPI seen first, timer arrives while the AP is still cleaning up.
        // The completion timestamp must still be the actual halt exit.
        for (early_ack, early_timer, final_ack, expected) in [
            (true, false, true, Sample::Latency(51)),
            (true, true, true, Sample::RacedExit),
            (false, false, true, Sample::RacedExit),
            (true, false, false, Sample::RacedExit),
        ] {
            let mut ipi_first = false;
            let at = Cell::new(0);
            let result = measure(
                || at.get(),
                || at.set(3),
                || {
                    let early = at.get() == 3;
                    exit_observation(
                        &mut ipi_first,
                        7,
                        || if early { 7 } else { 8 },
                        || early && !early_timer,
                        || if early { early_ack } else { final_ack },
                    )
                },
                || {
                    at.set(51);
                    51
                },
                100,
                || 1,
                || true,
            );
            assert_eq!(result, expected);
            assert!(!result.within_half_tick(100));
        }

        let mut first = false;
        assert_eq!(
            exit_observation(&mut first, 7, || 7, || true, || true),
            None
        );
        assert!(first);
        // Even a known early IPI cannot validate a skipped exit.
        assert_eq!(
            exit_observation(&mut first, 7, || 9, || false, || true),
            Some(false)
        );
    }

    #[test]
    fn wait_kick_probe_never_credits_an_earlier_timer_exit() {
        // Armed at G. Before the flush, a timer advanced the AP to G+1.
        // A later handler and G+2 must not validate the old short timestamp.
        let generation = Cell::new(8u64);
        let time = Cell::new(0);
        let result = measure(
            || time.get(),
            || time.set(5),
            || exit_observation(&mut false, 7, || generation.get(), || false, || false),
            || unreachable!(),
            1000,
            || 1,
            || {
                generation.set(9);
                time.set(500);
                true
            },
        );
        assert_eq!(result, Sample::RacedExit);
        assert!(!result.within_half_tick(100));
        assert_eq!(generation.get(), 9);
        let classify =
            |seen, timer: bool, ack| exit_observation(&mut false, 7, || seen, || !timer, || ack);
        assert_eq!(classify(7, false, false), None);
        assert_eq!(classify(8, false, false), Some(false));
        assert_eq!(classify(8, true, true), Some(false));
        assert_eq!(classify(9, false, true), Some(false));
        assert_eq!(classify(8, false, true), Some(true));
        assert_eq!(
            exit_observation(&mut false, u64::MAX, || 0, || true, || true),
            Some(true)
        );
        generation.set(8);
        assert_eq!(
            exit_observation(
                &mut false,
                7,
                || generation.get(),
                || true,
                || {
                    generation.set(9);
                    true
                }
            ),
            Some(false)
        );
    }

    #[test]
    fn wait_kick_probe_rejects_all_three_slow_tcg_wakes() {
        let tick = 21_293_698;
        for latency in [11_118_482, 28_334_915, 53_994_643] {
            let now = Cell::new(0);
            let sample = measure(
                || now.get(),
                || now.set(latency),
                || Some(true),
                || unreachable!(),
                10_000_000_000,
                || 1,
                || true,
            );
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
                || (immediate || clock.get() == 111).then_some(true),
                || {
                    assert!(!immediate);
                    clock.set(111);
                    clock.get()
                },
                11,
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
        let attempt = |count, immediate, at, handled| {
            let clock = Cell::new(40);
            measure(
                || clock.get(),
                || clock.set(if immediate { at } else { 41 }),
                || (immediate || clock.get() == at).then_some(true),
                || {
                    clock.set(at);
                    41
                },
                10,
                || count,
                || handled,
            )
        };
        assert_eq!(attempt(0, true, 50, false), Sample::NoKickAfterExit);
        assert_eq!(attempt(0, false, 50, false), Sample::WrongKickCount(0));
        assert_eq!(attempt(2, true, 50, true), Sample::WrongKickCount(2));
        for immediate in [false, true] {
            assert_eq!(attempt(1, immediate, 50, true), Sample::Latency(10));
            assert_eq!(attempt(1, immediate, 51, true), Sample::ExitTimeout);
        }
        let stalled = measure(|| 40, || {}, || None, || 51, 10, || 1, || unreachable!());
        assert_eq!(stalled, Sample::ExitTimeout);
        let missed = attempt(1, false, 50, false);
        assert_eq!(missed, Sample::HandlerTimeout { latency: 10 });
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
