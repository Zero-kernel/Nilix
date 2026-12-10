// SPDX-License-Identifier: MIT
//! Linux-style NAPI (New API) budgeted RX polling state machine and scheduler.
//!
//! Replaces uncoordinated fixed-interval polling with per-device NAPI contexts
//! (`NapiStruct`, default weight = 64 frames) that:
//! - Track scheduling and disablement atomically via `NAPI_STATE_{SCHED,MISSED,DISABLE}`.
//! - Eliminate lost wakeups between poll completion and concurrent IRQ/RX
//!   notifications using the Linux `NAPI_STATE_MISSED` Dekker handshake.
//! - Enforce per-poll frame budgets (`NAPI_POLL_WEIGHT = 64`) and round-robin
//!   fairness across active devices, automatically rescheduling any device that
//!   consumes its full weight.

use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Default per-device NAPI poll weight (matches Linux `NAPI_POLL_WEIGHT = 64`).
pub const NAPI_POLL_WEIGHT: usize = 64;

/// Maximum number of devices managed by [`NapiPollScheduler`].
pub const MAX_NAPI_DEVICES: usize = crate::MAX_NET_DEVICES;

/// Device is scheduled for a NAPI poll pass.
pub const NAPI_STATE_SCHED: u32 = 1 << 0;
/// A concurrent `napi_schedule()` arrived while the device was already scheduled
/// (or completing); `napi_complete_done()` re-arms `NAPI_STATE_SCHED` instead of
/// going idle.
pub const NAPI_STATE_MISSED: u32 = 1 << 1;
/// Device NAPI polling is administratively disabled / quiesced.
pub const NAPI_STATE_DISABLE: u32 = 1 << 2;

/// Snapshot of per-device NAPI counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NapiStats {
    pub state_bits: u32,
    pub weight: usize,
    pub poll_calls: u64,
    pub frames_polled: u64,
    pub budget_exhausted: u64,
    pub reschedules: u64,
    pub gro_merged: u64,
}

/// Outcome of a single [`NapiStruct::poll_with`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NapiPollOutcome {
    /// Frames consumed during this poll pass.
    pub work_done: usize,
    /// `true` if the device remains scheduled (either budget was exhausted or
    /// a concurrent `napi_schedule` set `NAPI_STATE_MISSED` before completion).
    pub rescheduled: bool,
}

/// Per-device NAPI polling state block.
pub struct NapiStruct {
    dev_id: u32,
    weight: usize,
    state: AtomicU32,
    poll_calls: AtomicU64,
    frames_polled: AtomicU64,
    budget_exhausted: AtomicU64,
    reschedules: AtomicU64,
    gro_merged: AtomicU64,
}

impl NapiStruct {
    /// Create a new NAPI context for `dev_id` with `weight` (clamped to `>= 1`).
    pub const fn new(dev_id: u32, weight: usize) -> Self {
        let w = if weight == 0 { 1 } else { weight };
        Self {
            dev_id,
            weight: w,
            state: AtomicU32::new(0),
            poll_calls: AtomicU64::new(0),
            frames_polled: AtomicU64::new(0),
            budget_exhausted: AtomicU64::new(0),
            reschedules: AtomicU64::new(0),
            gro_merged: AtomicU64::new(0),
        }
    }

    #[inline]
    pub const fn dev_id(&self) -> u32 {
        self.dev_id
    }

    #[inline]
    pub const fn weight(&self) -> usize {
        self.weight
    }

    #[inline]
    pub fn state_bits(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_scheduled(&self) -> bool {
        (self.state.load(Ordering::Acquire) & NAPI_STATE_SCHED) != 0
    }

    #[inline]
    pub fn is_disabled(&self) -> bool {
        (self.state.load(Ordering::Acquire) & NAPI_STATE_DISABLE) != 0
    }

    /// Schedule this NAPI instance for polling (safe from IRQ or process context).
    ///
    /// - Returns `true` if this call transitioned `SCHED` from `0 -> 1` (caller
    ///   should raise softirq / wake poll worker).
    /// - If already `SCHED`, atomically sets `NAPI_STATE_MISSED` so an in-progress
    ///   [`Self::napi_complete_done`] will immediately reschedule instead of going
    ///   idle, and returns `false`.
    /// - If `NAPI_STATE_DISABLE` is set, returns `false` without scheduling.
    pub fn napi_schedule(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & NAPI_STATE_DISABLE) != 0 {
                return false;
            }
            if (cur & NAPI_STATE_SCHED) != 0 {
                if (cur & NAPI_STATE_MISSED) != 0 {
                    return false;
                }
                match self.state.compare_exchange_weak(
                    cur,
                    cur | NAPI_STATE_MISSED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return false,
                    Err(actual) => cur = actual,
                }
            } else {
                match self.state.compare_exchange_weak(
                    cur,
                    cur | NAPI_STATE_SCHED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Complete a NAPI poll pass after processing `work_done` frames against `budget`.
    ///
    /// - If `work_done >= budget`, the device stays `SCHED` (budget exhausted)
    ///   and this method returns `false` (not complete; reschedule).
    /// - Otherwise, atomically clears `NAPI_STATE_SCHED`. If `NAPI_STATE_MISSED`
    ///   was observed (and not `NAPI_STATE_DISABLE`), clears `MISSED` while
    ///   keeping `SCHED` set and returns `false` so no RX event is ever lost.
    /// - Returns `true` only when the NAPI instance cleanly exited `SCHED` state.
    pub fn napi_complete_done(&self, work_done: usize, budget: usize) -> bool {
        if work_done >= budget {
            self.budget_exhausted.fetch_add(1, Ordering::Relaxed);
            self.reschedules.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & NAPI_STATE_SCHED) == 0 {
                return true;
            }
            if (cur & NAPI_STATE_DISABLE) != 0 {
                // Disabled: clear both SCHED and MISSED cleanly.
                let next = cur & !(NAPI_STATE_SCHED | NAPI_STATE_MISSED);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            } else if (cur & NAPI_STATE_MISSED) != 0 {
                // Concurrent `napi_schedule` arrived during poll: consume MISSED
                // and keep SCHED armed so caller reschedules immediately.
                let next = cur & !NAPI_STATE_MISSED;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        self.reschedules.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    Err(actual) => cur = actual,
                }
            } else {
                let next = cur & !NAPI_STATE_SCHED;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Administratively disable this NAPI instance (blocks new schedules and
    /// clears pending `SCHED`/`MISSED` flags).
    pub fn napi_disable(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let next = (cur | NAPI_STATE_DISABLE) & !(NAPI_STATE_SCHED | NAPI_STATE_MISSED);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Re-enable a previously disabled NAPI instance.
    pub fn napi_enable(&self) {
        self.state.fetch_and(!NAPI_STATE_DISABLE, Ordering::AcqRel);
    }

    /// Record `merged` GRO-coalesced segments during a poll pass.
    #[inline]
    pub fn record_gro_merged(&self, merged: usize) {
        if merged > 0 {
            self.gro_merged.fetch_add(merged as u64, Ordering::Relaxed);
        }
    }

    /// Execute one budgeted NAPI poll pass bounded by `max_budget.min(self.weight)`.
    ///
    /// `poll_fn(budget)` receives the effective frame budget for this pass and
    /// must return the number of frames processed (`<= budget`).
    pub fn poll_with<F>(&self, max_budget: usize, mut poll_fn: F) -> NapiPollOutcome
    where
        F: FnMut(usize) -> usize,
    {
        if max_budget == 0 || self.is_disabled() {
            return NapiPollOutcome {
                work_done: 0,
                rescheduled: false,
            };
        }
        let eff_budget = max_budget.min(self.weight);
        // Atomically arm SCHED and clear any pre-existing MISSED bit right before
        // polling so only notifications arriving *during* `poll_fn` force a
        // reschedule, and bail out cleanly if NAPI was concurrently disabled.
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & NAPI_STATE_DISABLE) != 0 {
                return NapiPollOutcome {
                    work_done: 0,
                    rescheduled: false,
                };
            }
            let next = (cur | NAPI_STATE_SCHED) & !NAPI_STATE_MISSED;
            if next == cur {
                break;
            }
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        self.poll_calls.fetch_add(1, Ordering::Relaxed);
        let work_done = poll_fn(eff_budget).min(eff_budget);
        self.frames_polled
            .fetch_add(work_done as u64, Ordering::Relaxed);
        let completed = self.napi_complete_done(work_done, eff_budget);
        NapiPollOutcome {
            work_done,
            rescheduled: !completed,
        }
    }

    /// Snapshot atomic NAPI telemetry counters.
    pub fn stats(&self) -> NapiStats {
        NapiStats {
            state_bits: self.state.load(Ordering::Acquire),
            weight: self.weight,
            poll_calls: self.poll_calls.load(Ordering::Relaxed),
            frames_polled: self.frames_polled.load(Ordering::Relaxed),
            budget_exhausted: self.budget_exhausted.load(Ordering::Relaxed),
            reschedules: self.reschedules.load(Ordering::Relaxed),
            gro_merged: self.gro_merged.load(Ordering::Relaxed),
        }
    }
}

/// Aggregate result of a multi-device [`NapiPollScheduler::poll_round`] pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NapiRoundSummary {
    pub total_frames: usize,
    pub devices_polled: usize,
    pub any_rescheduled: bool,
}

/// Fixed-capacity round-robin NAPI scheduler managing per-device [`NapiStruct`]
/// instances with zero dynamic heap allocation on the RX hot path.
pub struct NapiPollScheduler {
    slots: [NapiStruct; MAX_NAPI_DEVICES],
    rr_cursor: AtomicUsize,
}

impl NapiPollScheduler {
    pub const fn new() -> Self {
        Self {
            slots: [
                NapiStruct::new(0, NAPI_POLL_WEIGHT),
                NapiStruct::new(1, NAPI_POLL_WEIGHT),
                NapiStruct::new(2, NAPI_POLL_WEIGHT),
                NapiStruct::new(3, NAPI_POLL_WEIGHT),
                NapiStruct::new(4, NAPI_POLL_WEIGHT),
                NapiStruct::new(5, NAPI_POLL_WEIGHT),
                NapiStruct::new(6, NAPI_POLL_WEIGHT),
                NapiStruct::new(7, NAPI_POLL_WEIGHT),
            ],
            rr_cursor: AtomicUsize::new(0),
        }
    }

    /// Return the [`NapiStruct`] for device slot `idx`, if in range.
    #[inline]
    pub fn slot(&self, idx: usize) -> Option<&NapiStruct> {
        self.slots.get(idx)
    }

    /// Schedule device slot `idx` for NAPI polling.
    #[inline]
    pub fn schedule(&self, idx: usize) -> bool {
        self.slots.get(idx).is_some_and(|s| s.napi_schedule())
    }

    /// Returns `true` if any slot in `0..device_count` currently has `NAPI_STATE_SCHED`.
    pub fn has_pending(&self, device_count: usize) -> bool {
        let count = device_count.min(MAX_NAPI_DEVICES);
        for slot in &self.slots[..count] {
            if slot.is_scheduled() {
                return true;
            }
        }
        false
    }

    /// Execute one fair round-robin NAPI poll round across `device_count` devices
    /// up to `total_budget` frames.
    ///
    /// When `only_scheduled` is `true`, only devices with `NAPI_STATE_SCHED` are
    /// polled; when `false`, all enabled devices in `0..device_count` are polled
    /// (supporting bring-up/polled devices without hardware RX IRQs).
    pub fn poll_round<F>(
        &self,
        device_count: usize,
        total_budget: usize,
        only_scheduled: bool,
        mut poll_dev: F,
    ) -> NapiRoundSummary
    where
        F: FnMut(usize, usize) -> usize,
    {
        let count = device_count.min(MAX_NAPI_DEVICES);
        if count == 0 || total_budget == 0 {
            return NapiRoundSummary::default();
        }
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % count;
        let mut remaining = total_budget;
        let mut total_frames = 0usize;
        let mut devices_polled = 0usize;
        let mut any_rescheduled = false;

        for step in 0..count {
            if remaining == 0 {
                any_rescheduled = true;
                break;
            }
            let idx = (start + step) % count;
            let napi = &self.slots[idx];
            if napi.is_disabled() {
                continue;
            }
            if only_scheduled && !napi.is_scheduled() {
                continue;
            }
            let devs_left = count - step;
            let quota = remaining.div_ceil(devs_left).min(napi.weight());
            let outcome = napi.poll_with(quota, |b| poll_dev(idx, b));
            total_frames += outcome.work_done;
            remaining = remaining.saturating_sub(outcome.work_done);
            devices_polled += 1;
            if outcome.rescheduled {
                any_rescheduled = true;
            }
        }

        NapiRoundSummary {
            total_frames,
            devices_polled,
            any_rescheduled,
        }
    }
}

/// Global RX ingress NAPI scheduler backing `stack::rx_ingress_poll*`.
static RX_NAPI_SCHEDULER: NapiPollScheduler = NapiPollScheduler::new();

/// Access the global RX NAPI scheduler.
#[inline]
pub fn rx_napi_scheduler() -> &'static NapiPollScheduler {
    &RX_NAPI_SCHEDULER
}

/// Schedule device slot `dev_idx` for NAPI RX polling (safe from IRQ/softirq/process).
#[inline]
pub fn napi_schedule_rx(dev_idx: usize) -> bool {
    RX_NAPI_SCHEDULER.schedule(dev_idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn napi_schedule_complete_and_missed_dekker_handshake() {
        let napi = NapiStruct::new(0, 64);
        assert!(!napi.is_scheduled());

        // First schedule transitions 0 -> SCHED.
        assert!(napi.napi_schedule());
        assert!(napi.is_scheduled());
        assert_eq!(napi.state_bits() & NAPI_STATE_MISSED, 0);

        // Second schedule while already SCHED sets MISSED and returns false.
        assert!(!napi.napi_schedule());
        assert_ne!(napi.state_bits() & NAPI_STATE_MISSED, 0);

        // Completing with work < budget sees MISSED -> stays SCHED, clears MISSED!
        assert!(!napi.napi_complete_done(10, 64));
        assert!(napi.is_scheduled());
        assert_eq!(napi.state_bits() & NAPI_STATE_MISSED, 0);
        assert_eq!(napi.stats().reschedules, 1);

        // Second completion without new schedule cleanly exits SCHED.
        assert!(napi.napi_complete_done(5, 64));
        assert!(!napi.is_scheduled());
    }

    #[test]
    fn napi_budget_exhaustion_reschedules_and_disable_blocks() {
        let napi = NapiStruct::new(1, 64);
        // Consuming full weight (64) keeps NAPI scheduled.
        let out = napi.poll_with(64, |budget| {
            assert_eq!(budget, 64);
            64
        });
        assert_eq!(out.work_done, 64);
        assert!(out.rescheduled);
        assert!(napi.is_scheduled());
        assert_eq!(napi.stats().budget_exhausted, 1);

        // Partial work (< 64) completes cleanly unless a concurrent schedule arrives.
        let out2 = napi.poll_with(64, |_| {
            let _ = napi.napi_schedule();
            12
        });
        assert_eq!(out2.work_done, 12);
        assert!(out2.rescheduled);

        let out3 = napi.poll_with(64, |_| 3);
        assert_eq!(out3.work_done, 3);
        assert!(!out3.rescheduled);
        assert!(!napi.is_scheduled());

        // Disable prevents scheduling and clears active bits.
        napi.napi_disable();
        assert!(napi.is_disabled());
        assert!(!napi.napi_schedule());
        napi.napi_enable();
        assert!(!napi.is_disabled());
        assert!(napi.napi_schedule());
    }

    #[test]
    fn napi_scheduler_round_robin_fairness_and_reschedule() {
        let sched = NapiPollScheduler::new();
        assert!(sched.schedule(0));
        assert!(sched.schedule(1));
        assert!(sched.has_pending(2));

        let mut remaining = [100usize, 100usize];
        let mut per_dev_done = [0usize, 0usize];
        let summary = sched.poll_round(2, 64, true, |dev_idx, quota| {
            let take = remaining[dev_idx].min(quota);
            remaining[dev_idx] -= take;
            per_dev_done[dev_idx] += take;
            take
        });
        assert_eq!(summary.total_frames, 64);
        assert_eq!(summary.devices_polled, 2);
        assert!(summary.any_rescheduled);
        // Fair split: each device received 32 frames out of 64.
        assert_eq!(per_dev_done, [32, 32]);
        assert!(sched.has_pending(2));
    }
}
