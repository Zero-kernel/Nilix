//! BSP timing and AP reschedule attribution for the halted-CPU test. Callbacks let
//! hosted tests control the order of observations without scheduling an AP.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// One BSP probe at a time. The low three bits of state describe the phase.
/// Each reservation gets a fresh epoch so a delayed IRQ cannot publish into
/// another attempt, even if the timer and halt generation are unchanged.
#[repr(align(64))]
pub struct RescheduleProbe {
    state: AtomicU64,
    target: AtomicUsize,
    generation: AtomicU64,
    timer: AtomicU64,
}

const PREPARED: u64 = 1;
const ARMED: u64 = 2;
const MATCHED: u64 = 3;
const NOT_HALTED: u64 = 4;
const WRONG_GENERATION: u64 = 5;
const TIMER_ADVANCED: u64 = 6;
const STRIDE: u64 = 8;
pub static RESCHEDULE_PROBE: RescheduleProbe = RescheduleProbe::new();

pub struct Attempt<'a> {
    probe: &'a RescheduleProbe,
    epoch: u64,
}

impl RescheduleProbe {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            target: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            timer: AtomicU64::new(0),
        }
    }

    pub fn prepare(&self, cpu: usize, generation: u64, timer: u64) -> Option<Attempt<'_>> {
        let idle = self.state.load(Ordering::Acquire);
        if idle & (STRIDE - 1) != 0 {
            return None;
        }
        let epoch = idle.checked_add(STRIDE)?;
        self.state
            .compare_exchange(idle, epoch | PREPARED, Ordering::AcqRel, Ordering::Relaxed)
            .ok()?;
        self.target.store(cpu, Ordering::Relaxed);
        self.generation.store(generation, Ordering::Relaxed);
        self.timer.store(timer, Ordering::Relaxed);
        Some(Attempt { probe: self, epoch })
    }

    /// Capture the active epoch at reschedule entry. Publish after recording
    /// the handled count. Local IRQs stay masked throughout, so neither the
    /// timer nor the interrupted halt can advance during the snapshot.
    #[inline]
    pub fn reschedule_entry(&self, cpu: usize) -> Option<impl FnOnce(bool, u64, u64) + '_> {
        let armed = self.state.load(Ordering::Acquire);
        if armed & (STRIDE - 1) != ARMED || self.target.load(Ordering::Relaxed) != cpu {
            return None;
        }
        Some(move |halted: bool, generation, timer| {
            // Encode only the first failing predicate in the existing phase bits.
            let phase = if !halted {
                NOT_HALTED
            } else if self.generation.load(Ordering::Relaxed) != generation {
                WRONG_GENERATION
            } else if self.timer.load(Ordering::Relaxed) != timer {
                TIMER_ADVANCED
            } else {
                MATCHED
            };
            // Even a mismatch consumes the first reschedule on this CPU.
            let result = (armed & !(STRIDE - 1)) | phase;
            let _ =
                self.state
                    .compare_exchange(armed, result, Ordering::Release, Ordering::Relaxed);
        })
    }
}

impl Attempt<'_> {
    /// Arm inside the BSP's timed flush. A repeated arm cannot erase a receipt.
    pub fn arm(&self) {
        let _ = self.probe.state.compare_exchange(
            self.epoch | PREPARED,
            self.epoch | ARMED,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }

    #[inline]
    pub fn receipt(&self) -> Result<(), Race> {
        match self
            .probe
            .state
            .load(Ordering::Acquire)
            .wrapping_sub(self.epoch)
        {
            MATCHED => Ok(()),
            NOT_HALTED => Err(Race::NotHalted),
            WRONG_GENERATION => Err(Race::WrongGeneration),
            TIMER_ADVANCED => Err(Race::TimerAdvanced),
            _ => Err(Race::NoReceipt),
        }
    }

    pub fn received(&self) -> bool {
        let state = self.probe.state.load(Ordering::Acquire);
        matches!(
            state.wrapping_sub(self.epoch),
            MATCHED | NOT_HALTED | WRONG_GENERATION | TIMER_ADVANCED
        )
    }
}

impl Drop for Attempt<'_> {
    fn drop(&mut self) {
        self.probe.state.store(self.epoch, Ordering::Release);
    }
}

/// The AP reserves `halted` before it finishes preparing to halt. Require
/// the same late idle announcement on both sides of the counter snapshot.
/// A tick can also complete between the first reservation check and the
/// first announcement, so bracket the entire observation with halt exits.
#[inline]
pub fn armed_halt<T>(
    exits: impl Fn() -> u64,
    halted: impl Fn() -> bool,
    idle_sequence: impl Fn() -> Option<u64>,
    snapshot: impl FnOnce(u64) -> T,
) -> Option<(u64, T)> {
    let generation = exits();
    if !halted() {
        return None;
    }
    let idle = idle_sequence()?;
    let counters = snapshot(generation);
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

/// First failed check. Keep the original short-circuit order and read
/// each source only where the gate already did, including on the AP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Race {
    Jump(u64),
    NotHalted,
    WrongGeneration,
    TimerAdvanced,
    NoReceipt,
    Counters { sent: u64, handled: u64 },
    Recheck(u64),
}

/// One attempt, recorded without formatting or allocating during the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sample {
    HaltTimeout,
    NoKickAfterExit,
    RacedExit { latency: u64, reason: Race },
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

/// Return a deferred check on the first generation change. The BSP timestamps
/// that change before reading any other counters. On the target, a matching
/// receipt can only be published while halted in the old generation, with
/// IRQs masked. It therefore precedes the target's SeqCst exit publication.
/// Recheck the observed generation after the timestamp and all accounting.
#[inline]
pub fn exit_observation(
    generation: u64,
    exits: impl Fn() -> u64,
    receipt: impl FnOnce() -> Result<(), Race>,
    deltas: impl FnOnce() -> (u64, u64),
) -> Option<impl FnOnce() -> Result<(), Race>> {
    let seen = exits();
    (seen != generation).then_some(move || {
        let jump = seen.wrapping_sub(generation);
        if jump != 1 {
            return Err(Race::Jump(jump));
        }
        receipt()?;
        let (sent, handled) = deltas();
        if sent != 1 || handled != 1 {
            return Err(Race::Counters { sent, handled });
        }
        let after = exits();
        if after != seen {
            return Err(Race::Recheck(after.wrapping_sub(seen)));
        }
        Ok(())
    })
}

/// Time the real flush through the first observed halt exit on the same BSP
/// clock. Only an exit already observed at the flush can excuse a missing
/// kick. A later tick while waiting must never turn a missing send into a retry.
#[inline]
pub fn measure<Validate: FnOnce() -> Result<(), Race>>(
    now: impl Fn() -> u64,
    flush: impl FnOnce(),
    mut exit: impl FnMut() -> Option<Validate>,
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
            exit().map(|validate| (immediate, validate))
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
    let Some(((_, validate), at)) = woke else {
        return Sample::ExitTimeout;
    };
    let latency = at.wrapping_sub(start);
    // Freeze the verdict before waiting for a possibly late handler.
    let valid = validate();
    if !wait_for_handler() {
        return Sample::HandlerTimeout { latency };
    }
    if let Err(reason) = valid {
        return Sample::RacedExit { latency, reason };
    }
    Sample::Latency(latency)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    fn raced(latency: u64, reason: Race) -> Sample {
        Sample::RacedExit { latency, reason }
    }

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
        let observe = || armed_halt(|| exits.get(), || halted.get(), || idle.get(), |_| (3, 5));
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
                armed_halt(|| 7, || true, || idle.get(), |_| idle.set(next)),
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
            |_| (3, 5),
        );
        assert_eq!(raced, None);
        assert_eq!(observe(), Some((8, (3, 5))));
    }

    #[test]
    fn wait_kick_probe_drops_a_reservation_if_the_halt_ends_during_setup() {
        let probe = RescheduleProbe::new();
        let generation = Cell::new(7);
        let observed = armed_halt(
            || generation.get(),
            || true,
            || Some(12),
            |g| {
                assert_eq!(g, 7);
                let reservation = probe.prepare(1, g, 20).unwrap();
                assert!(probe.reschedule_entry(1).is_none());
                generation.set(8);
                reservation
            },
        );
        assert!(observed.is_none());
        // The failed observation did not send a kick or strand the slot.
        let current = probe.prepare(1, 8, 21).unwrap();
        current.arm();
        probe.reschedule_entry(1).unwrap()(true, 8, 21);
        assert_eq!(current.receipt(), Ok(()));
    }

    #[test]
    fn wait_kick_probe_distinguishes_timer_order_before_exit() {
        let probe = RescheduleProbe::new();
        // The BSP first runs again *after* both interrupts. Only an IPI
        // before the tick and before cleanup may validate that exit.
        for (halted, generation, timer, ack, expected) in [
            (true, 7, 11, true, Sample::Latency(51)),
            (true, 7, 12, true, raced(51, Race::TimerAdvanced)),
            (true, 8, 11, true, raced(51, Race::WrongGeneration)),
            (false, 7, 11, true, raced(51, Race::NotHalted)),
            (
                true,
                7,
                11,
                false,
                raced(
                    51,
                    Race::Counters {
                        sent: 1,
                        handled: 0,
                    },
                ),
            ),
        ] {
            let attempt = probe.prepare(1, 7, 11).unwrap();
            let at = Cell::new(0);
            let ticks = Cell::new(timer);
            let sample = measure(
                || at.get(),
                || {
                    attempt.arm();
                    at.set(3);
                    probe.reschedule_entry(1).unwrap()(halted, generation, ticks.get());
                    ticks.set(12);
                    at.set(51);
                },
                || exit_observation(7, || 8, || attempt.receipt(), || (1, u64::from(ack))),
                || unreachable!(),
                100,
                || 1,
                || attempt.received(),
            );
            assert_eq!(ticks.get(), 12);
            assert_eq!(sample, expected);
            assert!(!sample.within_half_tick(100));
            assert_eq!(
                exit_observation(7, || 9, || attempt.receipt(), || (1, 1)).map(|check| check()),
                Some(Err(Race::Jump(2)))
            );
        }
    }

    #[test]
    fn wait_kick_probe_only_first_target_reschedule_can_latch() {
        let probe = RescheduleProbe::new();
        assert!(probe.reschedule_entry(1).is_none());
        let attempt = probe.prepare(1, 7, 11).unwrap();
        assert!(probe.prepare(2, 7, 11).is_none());
        assert!(probe.reschedule_entry(1).is_none());
        attempt.arm();
        assert!(probe.reschedule_entry(2).is_none());
        assert!(!attempt.received());
        probe.reschedule_entry(1).unwrap()(true, 7, 12);
        attempt.arm();
        assert!(probe.reschedule_entry(1).is_none());
        assert!(attempt.received());
        assert_eq!(attempt.receipt(), Err(Race::TimerAdvanced));
    }

    #[test]
    fn wait_kick_probe_delayed_handler_cannot_overwrite_a_new_attempt() {
        let probe = RescheduleProbe::new();
        let old = probe.prepare(1, 7, 11).unwrap();
        old.arm();
        let delayed = probe.reschedule_entry(1).unwrap();
        drop(old);
        let next = probe.prepare(1, 7, 11).unwrap();
        next.arm();
        delayed(true, 7, 11);
        assert!(!next.received());
        probe.reschedule_entry(1).unwrap()(true, 7, 11);
        assert_eq!(next.receipt(), Ok(()));
        drop(next);
        probe
            .state
            .store(u64::MAX - (STRIDE - 1), Ordering::Relaxed);
        assert!(probe.prepare(1, 7, 11).is_none());
    }

    #[test]
    fn wait_kick_probe_rejects_tlb_only_late_or_duplicate_acknowledgements() {
        let probe = RescheduleProbe::new();
        // A TLB handler moves the aggregate count but confers no receipt.
        // A reschedule after the first observed exit cannot backdate it.
        for (immediate, late, sent, handled, expected) in [
            (false, false, 1, 1, Sample::HandlerTimeout { latency: 5 }),
            (false, true, 1, 1, raced(5, Race::NoReceipt)),
            (
                true,
                false,
                2,
                1,
                raced(
                    5,
                    Race::Counters {
                        sent: 2,
                        handled: 1,
                    },
                ),
            ),
            (
                true,
                false,
                1,
                2,
                raced(
                    5,
                    Race::Counters {
                        sent: 1,
                        handled: 2,
                    },
                ),
            ),
            (true, false, 1, 1, Sample::Latency(5)),
        ] {
            let attempt = probe.prepare(1, u64::MAX, u64::MAX).unwrap();
            let at = Cell::new(20);
            let sample = measure(
                || at.get(),
                || {
                    attempt.arm();
                    if immediate {
                        probe.reschedule_entry(1).unwrap()(true, u64::MAX, u64::MAX);
                    }
                    at.set(25);
                },
                || exit_observation(u64::MAX, || 0, || attempt.receipt(), || (sent, handled)),
                || unreachable!(),
                100,
                || 1,
                || {
                    if late {
                        at.set(70);
                        probe.reschedule_entry(1).unwrap()(false, 0, u64::MAX);
                    }
                    attempt.received()
                },
            );
            assert_eq!(sample, expected);
        }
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
            || {
                exit_observation(
                    7,
                    || generation.get(),
                    || Err(Race::NoReceipt),
                    || unreachable!(),
                )
            },
            || unreachable!(),
            1000,
            || 1,
            || {
                generation.set(9);
                time.set(500);
                true
            },
        );
        assert_eq!(result, raced(5, Race::NoReceipt));
        assert!(!result.within_half_tick(100));
        assert_eq!(generation.get(), 9);
        let classify = |seen, timer: bool, ack| {
            exit_observation(
                7,
                || seen,
                || {
                    if timer {
                        Err(Race::TimerAdvanced)
                    } else {
                        Ok(())
                    }
                },
                || (1, u64::from(ack)),
            )
            .map(|check| check().is_ok())
        };
        assert_eq!(classify(7, false, false), None);
        assert_eq!(classify(8, false, false), Some(false));
        assert_eq!(classify(8, true, true), Some(false));
        assert_eq!(classify(9, false, true), Some(false));
        assert_eq!(classify(8, false, true), Some(true));
        assert_eq!(
            exit_observation(u64::MAX, || 0, || Ok(()), || (1, 1)).map(|check| check().is_ok()),
            Some(true)
        );
        generation.set(8);
        assert_eq!(
            exit_observation(
                7,
                || generation.get(),
                || Ok(()),
                || {
                    generation.set(9);
                    (1, 1)
                }
            )
            .map(|check| check()),
            Some(Err(Race::Recheck(1)))
        );
    }

    #[test]
    fn wait_kick_probe_times_the_first_change_and_rechecks_after_validation() {
        // A second exit during the ordered clock, sender accounting or
        // acknowledgement invalidates the whole sample. None may be hidden
        // by the first exit's short timestamp.
        for change_at in ["never", "timestamp", "sender", "ack"] {
            let probe = RescheduleProbe::new();
            let attempt = probe.prepare(1, 7, 11).unwrap();
            let time = Cell::new(100);
            let generation = Cell::new(7);
            let stamped = Cell::new(false);
            let result = measure(
                || {
                    if time.get() > 100 {
                        assert_eq!(time.get(), 105);
                        stamped.set(true);
                        if change_at == "timestamp" {
                            generation.set(9);
                        }
                    }
                    time.get()
                },
                || {
                    attempt.arm();
                    probe.reschedule_entry(1).unwrap()(true, 7, 11);
                    generation.set(8);
                    time.set(105);
                },
                || {
                    exit_observation(
                        7,
                        || generation.get(),
                        || {
                            assert!(stamped.get());
                            attempt.receipt()
                        },
                        || {
                            if change_at == "ack" {
                                generation.set(9);
                            }
                            time.set(180);
                            (1, 1)
                        },
                    )
                },
                || unreachable!(),
                100,
                || {
                    assert!(stamped.get());
                    if change_at == "sender" {
                        generation.set(9);
                    }
                    1
                },
                || attempt.received(),
            );
            let expected = if change_at == "never" {
                Sample::Latency(5)
            } else {
                raced(5, Race::Recheck(1))
            };
            assert_eq!(result, expected, "{change_at}");
        }
    }

    #[test]
    fn wait_kick_probe_rejects_a_stale_or_late_receipt_during_the_timestamp() {
        let probe = RescheduleProbe::new();
        for late in [false, true] {
            let old = probe.prepare(1, 7, 11).unwrap();
            old.arm();
            let delayed = Cell::new(Some(probe.reschedule_entry(1).unwrap()));
            drop(old);
            let attempt = probe.prepare(1, 7, 11).unwrap();
            let at = Cell::new(100);
            let sample = measure(
                || {
                    if at.get() > 100 {
                        delayed.take().unwrap()(true, 7, 11);
                        if late {
                            // A reschedule during the next halt sees G+1,
                            // even if the timer has not advanced.
                            probe.reschedule_entry(1).unwrap()(true, 8, 11);
                        }
                    }
                    at.get()
                },
                || {
                    attempt.arm();
                    at.set(105);
                },
                || exit_observation(7, || 8, || attempt.receipt(), || (1, 1)),
                || unreachable!(),
                100,
                || 1,
                || attempt.received(),
            );
            assert_eq!(
                sample,
                if late {
                    raced(5, Race::WrongGeneration)
                } else {
                    Sample::HandlerTimeout { latency: 5 }
                }
            );
            assert!(!sample.within_half_tick(100));
        }
    }

    #[test]
    fn wait_kick_probe_bounds_halt_readiness_and_never_substitutes_a_receipt_for_exit() {
        let limit = 10_000_000_000;
        let missed = observe(
            || armed_halt(|| 7, || false, || Some(11), |_| panic!("not halted")),
            || unreachable!(),
            || limit + 1,
            0,
            limit,
        );
        assert!(missed.is_none());
        let probe = RescheduleProbe::new();
        let attempt = probe.prepare(1, 7, 11).unwrap();
        let sample = measure(
            || 0,
            || {
                attempt.arm();
                probe.reschedule_entry(1).unwrap()(true, 7, 11);
            },
            || exit_observation(7, || 7, || attempt.receipt(), || (1, 1)),
            || limit + 1,
            limit,
            || 1,
            || unreachable!(),
        );
        assert_eq!(attempt.receipt(), Ok(()));
        assert_eq!(sample, Sample::ExitTimeout);
        assert!(!Sample::HaltTimeout.within_half_tick(100));
    }

    #[test]
    fn wait_kick_probe_rejects_all_three_slow_tcg_wakes() {
        let tick = 21_293_698;
        for latency in [11_118_482, 28_334_915, 53_994_643] {
            let now = Cell::new(0);
            let sample = measure(
                || now.get(),
                || now.set(latency),
                || Some(|| Ok(())),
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
                || (immediate || clock.get() == 111).then_some(|| Ok(())),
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
                || (immediate || clock.get() == at).then_some(|| Ok(())),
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
        let stalled = measure(
            || 40,
            || {},
            || None::<fn() -> Result<(), Race>>,
            || 51,
            10,
            || 1,
            || unreachable!(),
        );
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
