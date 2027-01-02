// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for `timerfd` wall-clock changes, deadline-index recovery and
//! canonical per-UID quota resolution across credential contention and
//! `unshare(CLONE_NEWUSER)` (PR #672 / #442).

extern crate std;

use super::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const WALL_BASE: u64 = 10_000 * NS_PER_SEC;
const CANCEL: u32 = TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET;

struct RestoreWallClock(u64);

impl RestoreWallClock {
    fn start() -> Self {
        mm::publish_heap_budgets();
        let saved = Self(crate::time::wall_clock_offset_ns());
        crate::time::set_wall_clock_ns(WALL_BASE).unwrap();
        saved
    }
}

impl Drop for RestoreWallClock {
    fn drop(&mut self) {
        if self.0 == 0 {
            crate::time::set_wall_clock_epoch_secs(0);
        } else {
            let target = crate::time::monotonic_ns().saturating_add(self.0);
            let _ = crate::time::set_wall_clock_ns(target);
        }
    }
}

fn indexed_deadline(tfd: &TimerFdInstance) -> Option<u64> {
    let idx = TIMERFD_DEADLINES.lock();
    let deadline = idx.by_id.get(&tfd.id).copied();
    if let Some(exp) = deadline {
        assert!(idx.by_deadline.get(&(exp, tfd.id)).is_some());
    }
    assert_eq!(next_timerfd_expiry_ns(), idx.earliest());
    deadline
}

fn read_ticks(tfd: &TimerFdInstance) -> Result<u64, SyscallError> {
    let mut ticks = 0;
    let n = tfd.read_with_commit(8, &mut |bytes| {
        ticks = u64::from_ne_bytes(bytes.try_into().unwrap());
        Ok(())
    })?;
    assert_eq!(n, 8);
    Ok(ticks)
}

#[test]
fn timerfd_wall_steps_reindex_wake_and_preserve_periodic_phase() {
    let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let once = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let periodic = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let target = WALL_BASE + 10 * NS_PER_SEC;
    once.settime(TFD_TIMER_ABSTIME, 0, target).unwrap();
    periodic
        .settime(TFD_TIMER_ABSTIME, 10 * NS_PER_SEC, target)
        .unwrap();
    let initial = indexed_deadline(&once).unwrap();

    // No lazy read or poll before inspecting the index after each clock set.
    crate::time::set_wall_clock_ns(WALL_BASE - 20 * NS_PER_SEC).unwrap();
    let later = indexed_deadline(&once).unwrap();
    assert!(later > initial);
    assert_eq!(later, target - crate::time::wall_clock_offset_ns());
    assert!(TIMERFD_DEADLINES
        .lock()
        .by_deadline
        .get(&(initial, once.id))
        .is_none());
    assert!(once.gettime().unwrap().1 > 29 * NS_PER_SEC);
    assert_eq!(read_ticks(&once), Err(SyscallError::EAGAIN));

    let epoch = once.wait_q.wake_epoch();
    crate::time::set_wall_clock_ns(WALL_BASE + 5 * NS_PER_SEC).unwrap();
    assert!(indexed_deadline(&once).unwrap() < initial);
    assert_ne!(once.wait_q.wake_epoch(), epoch);
    assert!(!once.poll_readiness().readable);
    // Global epochs share 256 hash slots. Observe the exact keys so a
    // parallel descriptor's wake cannot masquerade as a periodic timer edge.
    let watch = |id| wait_key::PollWaitGuard::try_acquire(&[WaitKey::TimerFd(id)]).unwrap();
    let once_watch = watch(once.id);
    let periodic_watch = watch(periodic.id);
    once_watch.prepare_scan();
    periodic_watch.prepare_scan();
    crate::time::set_wall_clock_ns(WALL_BASE + 35 * NS_PER_SEC).unwrap();
    assert!(once_watch.try_consume_wakeup_for_test());
    assert!(periodic_watch.try_consume_wakeup_for_test());
    assert_eq!(indexed_deadline(&once), None);
    assert_eq!(read_ticks(&once), Ok(1));
    assert_eq!(read_ticks(&once), Err(SyscallError::EAGAIN));
    periodic_watch.prepare_scan();
    crate::time::set_wall_clock_ns(WALL_BASE + 31 * NS_PER_SEC).unwrap();
    assert!(!periodic_watch.try_consume_wakeup_for_test());
    assert_eq!(read_ticks(&periodic), Ok(3));
    let next = WALL_BASE + 40 * NS_PER_SEC;
    assert_eq!(
        indexed_deadline(&periodic),
        Some(next - crate::time::wall_clock_offset_ns())
    );
    crate::time::set_wall_clock_ns(next + NS_PER_SEC).unwrap();
    assert_eq!(read_ticks(&periodic), Ok(1));
    assert!(!once.poll_readiness().readable);
    close_timerfd(once.id);
    close_timerfd(periodic.id);
}

#[test]
fn timerfd_cancel_on_set_is_readable_once_and_rearm_installs_before_error() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let tfd = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let target = WALL_BASE + 10 * NS_PER_SEC;
    tfd.settime(CANCEL, 0, target).unwrap();
    let wait_epoch = tfd.wait_q.wake_epoch();
    let key = WaitKey::TimerFd(tfd.id);
    let poll_epoch = wait_key::current_epoch(key);
    crate::time::set_wall_clock_ns(WALL_BASE - 10 * NS_PER_SEC).unwrap();
    assert_ne!(wait_key::current_epoch(key), poll_epoch);
    assert!(matches!(
        tfd.wait_q.wait_since(wait_epoch, None),
        net::WaitOutcome::Woken
    ));
    assert!(tfd.gettime().unwrap().1 > 19 * NS_PER_SEC);
    assert!(tfd.poll_readiness().readable);
    assert_eq!(
        tfd.read_with_commit(4, &mut |_| unreachable!()),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        tfd.read_with_commit(8, &mut |_| unreachable!()),
        Err(SyscallError::ECANCELED)
    );
    assert!(!tfd.poll_readiness().readable);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    // A forward jump that also crosses the deadline reports cancellation.
    crate::time::set_wall_clock_ns(target + NS_PER_SEC).unwrap();
    assert_eq!(indexed_deadline(&tfd), None);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::ECANCELED));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    let next = target + 30 * NS_PER_SEC;
    tfd.settime(CANCEL, 0, next).unwrap();
    crate::time::set_wall_clock_ns(target + 2 * NS_PER_SEC).unwrap();
    let replacement = next + NS_PER_SEC;
    assert_eq!(
        tfd.settime(CANCEL, 0, replacement),
        Err(SyscallError::ECANCELED)
    );
    assert_eq!(
        indexed_deadline(&tfd),
        Some(replacement - crate::time::wall_clock_offset_ns())
    );
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));
    crate::time::set_wall_clock_ns(target + 3 * NS_PER_SEC).unwrap();
    assert!(tfd.poll_readiness().readable);
    tfd.settime(CANCEL, 0, 0).unwrap();
    crate::time::set_wall_clock_ns(replacement + NS_PER_SEC).unwrap();
    assert_eq!(indexed_deadline(&tfd), None);
    assert_eq!(tfd.gettime(), Ok((0, 0)));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));
    close_timerfd(tfd.id);
}

#[test]
fn timerfd_cancel_on_set_stays_active_after_oneshot_expiry() {
    struct CloseTimerFd(u64);
    impl Drop for CloseTimerFd {
        fn drop(&mut self) {
            close_timerfd(self.0);
        }
    }

    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();

    // 1. Standard Linux `{0, {0, 1}}` clock-change monitor idiom: one-shot
    // expires immediately (`expiry_ns = None`), yet remains cancelable on all
    // subsequent wall-clock changes until disarmed or closed.
    let tfd = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let _close_tfd = CloseTimerFd(tfd.id);
    tfd.settime(CANCEL, 0, 1).unwrap();
    assert_eq!(indexed_deadline(&tfd), None);
    assert_eq!(read_ticks(&tfd), Ok(1));
    assert!(!tfd.poll_readiness().readable);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    let key = WaitKey::TimerFd(tfd.id);
    let poll_epoch = wait_key::current_epoch(key);
    let wait_epoch = tfd.wait_q.wake_epoch();
    crate::time::set_wall_clock_ns(WALL_BASE + 5 * NS_PER_SEC).unwrap();
    assert_ne!(wait_key::current_epoch(key), poll_epoch);
    assert_ne!(tfd.wait_q.wake_epoch(), wait_epoch);
    assert!(tfd.poll_readiness().readable);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::ECANCELED));
    assert!(!tfd.poll_readiness().readable);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    // A second wall-clock step must trigger ECANCELED again.
    let poll_epoch2 = wait_key::current_epoch(key);
    crate::time::set_wall_clock_ns(WALL_BASE - 5 * NS_PER_SEC).unwrap();
    assert_ne!(wait_key::current_epoch(key), poll_epoch2);
    assert!(tfd.poll_readiness().readable);
    assert_eq!(read_ticks(&tfd), Err(SyscallError::ECANCELED));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    // 2. An unread expired one-shot superseded by a wall-clock step must report
    // ECANCELED and discard the stale expiration count.
    tfd.settime(CANCEL, 0, 1).unwrap();
    assert!(tfd.poll_readiness().readable);
    crate::time::set_wall_clock_ns(WALL_BASE + 10 * NS_PER_SEC).unwrap();
    assert_eq!(read_ticks(&tfd), Err(SyscallError::ECANCELED));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    // 3. Rearming with CANCEL after a wall-clock step on an expired one-shot
    // installs the replacement deadline before returning ECANCELED.
    tfd.settime(CANCEL, 0, 1).unwrap();
    assert_eq!(read_ticks(&tfd), Ok(1));
    crate::time::set_wall_clock_ns(WALL_BASE + 15 * NS_PER_SEC).unwrap();
    let replacement = WALL_BASE + 75 * NS_PER_SEC;
    assert_eq!(
        tfd.settime(CANCEL, 0, replacement),
        Err(SyscallError::ECANCELED)
    );
    assert_eq!(
        indexed_deadline(&tfd),
        Some(replacement - crate::time::wall_clock_offset_ns())
    );
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

    // 4. Non-cancelable expired one-shots must remain unaffected by later steps.
    let plain = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let _close_plain = CloseTimerFd(plain.id);
    plain.settime(TFD_TIMER_ABSTIME, 0, 1).unwrap();
    assert_eq!(read_ticks(&plain), Ok(1));
    crate::time::set_wall_clock_ns(WALL_BASE + 20 * NS_PER_SEC).unwrap();
    assert!(!plain.poll_readiness().readable);
    assert_eq!(read_ticks(&plain), Err(SyscallError::EAGAIN));
}

#[test]
fn timerfd_namespace_periodic_reload_preserves_host_deadline_and_order() {
    use crate::time_namespace::{TimeNamespace, ROOT_TIME_NAMESPACE};

    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let host = 3 * NS_PER_SEC;
    let root = &*ROOT_TIME_NAMESPACE;
    let shifted = TimeNamespace::new_child(Arc::clone(root)).unwrap();
    shifted
        .parse_and_set_offsets(b"monotonic 2 0\nboottime 3 0\n", host, host)
        .unwrap();
    shifted.freeze();
    let period = TimerFdInstance::timespec_to_ns(18_446_744_073, 709_551_615).unwrap();
    assert_eq!(period, u64::MAX);
    let expected = period - NS_PER_SEC;
    let arm = |tfd: &TimerFdInstance, ns: &Arc<TimeNamespace>, interval, first| {
        tfd.settime_in_namespace(
            TFD_TIMER_ABSTIME,
            interval,
            first,
            Some((Arc::clone(ns), host)),
        )
        .unwrap()
    };

    for (clock, first) in [
        (CLOCK_MONOTONIC, NS_PER_SEC),
        (CLOCK_BOOTTIME, 2 * NS_PER_SEC),
    ] {
        let tfd = create_timerfd(clock, true).unwrap();
        let adjacent = create_timerfd(clock, true).unwrap();
        arm(&adjacent, root, 0, expected - 1);
        // Both first ticks are one second before host boot. The next tick
        // fits in host time even though it exceeds u64::MAX in the namespace.
        arm(&tfd, &shifted, period, first);
        assert_eq!(indexed_deadline(&tfd), Some(expected));
        assert_eq!(next_timerfd_expiry_ns(), expected - 1);
        close_timerfd(adjacent.id);
        assert_eq!(next_timerfd_expiry_ns(), expected);
        assert_eq!(read_ticks(&tfd), Ok(1));
        assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));

        // Rearm at the same host sample to check the exact old remaining
        // time without advancing or replacing the shared hosted clock.
        assert_eq!(
            arm(&tfd, root, period, NS_PER_SEC),
            (period, expected - host)
        );
        assert_eq!(indexed_deadline(&tfd), Some(u64::MAX));
        assert_eq!(read_ticks(&tfd), Ok(1));
        assert_eq!(
            arm(&tfd, &shifted, NS_PER_SEC, first),
            (period, u64::MAX - host)
        );
        assert_eq!(indexed_deadline(&tfd), Some(host + NS_PER_SEC));
        assert_eq!(tfd.inner.lock().expirations, 5);
        assert_eq!(arm(&tfd, &shifted, 0, 0), (NS_PER_SEC, NS_PER_SEC));
        assert_eq!(indexed_deadline(&tfd), None);
        close_timerfd(tfd.id);
    }
}

#[test]
fn timerfd_clock_steps_ignore_relative_monotonic_boottime_and_replaced_arms() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let relative = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let mono = create_timerfd(CLOCK_MONOTONIC, true).unwrap();
    let boot = create_timerfd(CLOCK_BOOTTIME, true).unwrap();
    let delay = 60 * NS_PER_SEC;
    let target = crate::time::monotonic_ns().saturating_add(delay);
    relative.settime(CANCEL, 0, WALL_BASE + delay).unwrap();
    relative.settime(TFD_TIMER_CANCEL_ON_SET, 0, delay).unwrap();
    mono.settime(CANCEL, 0, target).unwrap();
    boot.settime(CANCEL, 0, target).unwrap();
    let timers = [&relative, &mono, &boot];
    let original = timers.map(|t| (indexed_deadline(t).unwrap(), t.wait_q.wake_epoch()));
    {
        let _unrelated = mono.inner.lock();
        crate::time::set_wall_clock_ns(WALL_BASE + 300 * NS_PER_SEC).unwrap();
        crate::time::set_wall_clock_ns(WALL_BASE - 300 * NS_PER_SEC).unwrap();
    }
    for (tfd, (expected, epoch)) in timers.into_iter().zip(original) {
        assert_eq!(indexed_deadline(tfd), Some(expected));
        assert_eq!(tfd.wait_q.wake_epoch(), epoch);
        assert_eq!(read_ticks(tfd), Err(SyscallError::EAGAIN));
        close_timerfd(tfd.id);
    }
}

// The caller holds the first realtime timer's inner lock. Wait for the
// offset publication, leaving the corresponding timerfd walk outstanding.
fn step_before_walk(target: u64) -> std::thread::JoinHandle<Result<(), ()>> {
    let offset = crate::time::wall_clock_offset_ns();
    let setter = std::thread::spawn(move || crate::time::set_wall_clock_ns(target));
    let start = std::time::Instant::now();
    while crate::time::wall_clock_offset_ns() == offset {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
    setter
}

#[test]
fn timerfd_elapsed_before_backward_step_survives_deferred_drain() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let once = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let periodic = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let future = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let interval = 100_000_000;
    let target = WALL_BASE + interval;
    once.settime(TFD_TIMER_ABSTIME, 0, target).unwrap();
    periodic
        .settime(TFD_TIMER_ABSTIME, interval, target)
        .unwrap();
    future
        .settime(TFD_TIMER_ABSTIME, 0, WALL_BASE + 4 * interval)
        .unwrap();
    let epoch = wait_key::current_epoch(WaitKey::TimerFd(once.id));

    // Cross 100, 200 and 300 ms. IRQ accounting schedules a deferred drain,
    // but the wall clock moves backward before any timer is visited.
    crate::time::on_timer_tick_delta(350);
    assert!(TIMERFD_DEFERRED.load(Ordering::Acquire));
    let hold = once.inner.lock();
    let backward = step_before_walk(WALL_BASE - NS_PER_SEC);
    // Time after the step belongs to the new offset. Applying the old offset
    // here would manufacture a fourth tick and expire the future one-shot.
    crate::time::on_timer_tick_delta(100);
    drop(hold);
    backward.join().unwrap().unwrap();
    drain_deferred_timerfds();
    let ticks = [
        read_ticks(&once),
        read_ticks(&periodic),
        read_ticks(&future),
    ];
    let once_deadline = indexed_deadline(&once);
    let periodic_deadline = indexed_deadline(&periodic);
    let expected_next = WALL_BASE + 4 * interval - crate::time::wall_clock_offset_ns();
    let woke = wait_key::current_epoch(WaitKey::TimerFd(once.id)) != epoch;
    crate::time::set_wall_clock_ns(WALL_BASE + 450_000_000).unwrap();
    let later = [
        read_ticks(&once),
        read_ticks(&periodic),
        read_ticks(&future),
    ];
    for tfd in [once, periodic, future] {
        close_timerfd(tfd.id);
    }
    assert_eq!(ticks, [Ok(1), Ok(3), Err(SyscallError::EAGAIN)]);
    assert_eq!(once_deadline, None);
    assert_eq!(periodic_deadline, Some(expected_next));
    assert!(woke);
    assert_eq!(later, [Err(SyscallError::EAGAIN), Ok(1), Ok(1)]);
}

#[test]
fn timerfd_elapsed_during_overlapping_steps_survives_out_of_order_walks() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let first = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let periodic = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let lazy = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let replaced = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let canceled = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let interval = 10 * NS_PER_SEC;
    let target = WALL_BASE + interval;
    for tfd in [&first, &lazy, &replaced] {
        tfd.settime(TFD_TIMER_ABSTIME, 0, target).unwrap();
    }
    periodic
        .settime(TFD_TIMER_ABSTIME, interval, target)
        .unwrap();
    canceled.settime(CANCEL, 0, target).unwrap();

    let hold = first.inner.lock();
    let forward = step_before_walk(WALL_BASE + 35 * NS_PER_SEC);
    let backward = step_before_walk(WALL_BASE - 20 * NS_PER_SEC);
    let lazy_ready = lazy.poll_readiness().readable;
    // Neither endpoint of this last step covers the earlier high point.
    let last = step_before_walk(WALL_BASE - 10 * NS_PER_SEC);
    let cancel_before_walk = read_ticks(&canceled);
    replaced.settime(TFD_TIMER_ABSTIME, 0, target).unwrap();
    drop(hold);
    for setter in [forward, backward, last] {
        setter.join().unwrap().unwrap();
    }
    let ticks = [read_ticks(&first), read_ticks(&periodic), read_ticks(&lazy)];
    let next = indexed_deadline(&periodic);
    let replaced_ticks = read_ticks(&replaced);
    let canceled_reads = [cancel_before_walk, read_ticks(&canceled)];
    let canceled_deadline = indexed_deadline(&canceled);
    for tfd in [first, periodic, lazy, replaced, canceled] {
        close_timerfd(tfd.id);
    }
    assert_eq!(ticks, [Ok(1), Ok(3), Ok(1)]);
    assert!(lazy_ready);
    assert_eq!(
        next,
        Some(WALL_BASE + 4 * interval - crate::time::wall_clock_offset_ns())
    );
    assert_eq!(replaced_ticks, Err(SyscallError::EAGAIN));
    assert_eq!(canceled_deadline, None);
    assert_eq!(
        canceled_reads,
        [Err(SyscallError::ECANCELED), Err(SyscallError::EAGAIN)]
    );
}

#[test]
fn timerfd_oom_walk_removes_crossed_cancelable_oneshot_before_clock_walk() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let first = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let tfd = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let target = WALL_BASE + NS_PER_SEC;
    tfd.settime(CANCEL, 0, target).unwrap();
    let indexed = indexed_deadline(&tfd).unwrap();

    // The clock walk has pinned its first timer but cannot yet visit tfd.
    // A concurrent close unpublishes the first timer before locking it, so
    // a subsequent OOM scan can reach tfd without blocking on the same lock.
    let hold = first.inner.lock();
    let refs = Arc::strong_count(&first);
    let setter = step_before_walk(target + NS_PER_SEC);
    let start = std::time::Instant::now();
    while Arc::strong_count(&first) == refs {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
    let first_id = first.id;
    let closer = std::thread::spawn(move || close_timerfd(first_id));
    while get_timerfd(first_id).is_some() {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }

    // An allocation failure on another insertion requests a full scan that
    // includes the already indexed, now canceled one-shot.
    TIMERFD_DEADLINES.lock().record_unindexed_oom(indexed, true);
    drain_unindexed_timerfds_fallback(crate::time::monotonic_ns());
    let after_recovery = indexed_deadline(&tfd);
    let stale_key = TIMERFD_DEADLINES
        .lock()
        .by_deadline
        .get(&(indexed, tfd.id))
        .is_some();
    drop(hold);
    closer.join().unwrap();
    setter.join().unwrap().unwrap();
    let reads = [read_ticks(&tfd), read_ticks(&tfd)];
    close_timerfd(tfd.id);
    assert_eq!(after_recovery, None);
    assert!(!stale_key);
    assert_eq!(
        reads,
        [Err(SyscallError::ECANCELED), Err(SyscallError::EAGAIN)]
    );
}

#[test]
fn timerfd_poll_and_new_arm_can_race_the_clock_change_walk() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let first = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let old = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let new = create_timerfd(CLOCK_REALTIME, true).unwrap();
    let target = WALL_BASE + 100 * NS_PER_SEC;
    first.settime(TFD_TIMER_ABSTIME, 0, target).unwrap();
    old.settime(CANCEL, 0, target).unwrap();
    let key = WaitKey::TimerFd(old.id);
    let before = wait_key::current_epoch(key);

    // Hold the first timer so publication completes but the walk cannot yet
    // reach the other two. A lazy poll must leave the WaitKey wake pending.
    let hold = first.inner.lock();
    let setter = step_before_walk(WALL_BASE + NS_PER_SEC);
    assert!(old.poll_readiness().readable);
    new.settime(CANCEL, 0, target).unwrap();
    drop(hold);
    setter.join().unwrap().unwrap();
    assert_ne!(wait_key::current_epoch(key), before);
    assert_eq!(read_ticks(&old), Err(SyscallError::ECANCELED));
    assert_eq!(read_ticks(&new), Err(SyscallError::EAGAIN));
    assert_eq!(indexed_deadline(&old), indexed_deadline(&new));
    for tfd in [first, old, new] {
        close_timerfd(tfd.id);
    }
}

#[test]
fn timerfd_copyout_rollback_cannot_resurrect_a_replaced_or_canceled_arm() {
    let _guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();
    let _clock = RestoreWallClock::start();
    let tfd = create_timerfd(CLOCK_REALTIME, true).unwrap();
    tfd.settime(CANCEL, 10 * NS_PER_SEC, WALL_BASE - NS_PER_SEC)
        .unwrap();
    let result = tfd.read_with_commit(8, &mut |_| {
        crate::time::set_wall_clock_ns(WALL_BASE + NS_PER_SEC).unwrap();
        assert_eq!(read_ticks(&tfd), Err(SyscallError::ECANCELED));
        Err(SyscallError::EFAULT)
    });
    assert_eq!(result, Err(SyscallError::EFAULT));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));
    tfd.settime(TFD_TIMER_ABSTIME, 0, WALL_BASE).unwrap();
    let result = tfd.read_with_commit(8, &mut |_| {
        tfd.settime(0, 0, 0).unwrap();
        Err(SyscallError::EFAULT)
    });
    assert_eq!(result, Err(SyscallError::EFAULT));
    assert_eq!(read_ticks(&tfd), Err(SyscallError::EAGAIN));
    close_timerfd(tfd.id);
}

#[test]
fn timerfd_unindexed_oom_fallback_fires_due_timer_and_self_heals_index() {
    mm::publish_heap_budgets();
    let _drain_test_guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();

    let tfd = create_timerfd_for_host_uid(CLOCK_MONOTONIC, true, 44210).expect("create timerfd");
    let now = crate::time::monotonic_ns();
    let due_exp = now.saturating_add(50_000_000);
    let periodic_interval = 100_000_000u64;

    // Simulate a timerfd that was armed while `TIMERFD_DEADLINES` hit OOM:
    // its monotonic `expiry_ns` is set on `tfd.inner`, it is absent from `by_deadline`/`by_id`,
    // and `record_unindexed_oom` latched `unindexed_fallback = true` + `NEXT_TIMERFD_EXPIRY_NS`.
    {
        let mut g = tfd.inner.lock();
        g.interval_ns = periodic_interval;
        g.expiry_ns = Some(due_exp);
        let mut idx = TIMERFD_DEADLINES.lock();
        idx.record_unindexed_oom(due_exp, true);
    }

    assert!(TIMERFD_DEADLINES.lock().unindexed_fallback);
    assert!(next_timerfd_expiry_ns() <= due_exp);
    let seq_before = tfd.notify_seq.load(Ordering::Acquire);

    // Run fallback drain at `due_exp + 1`: the unindexed timer MUST fire,
    // advance its expiration count, notify waiters (`notify_seq` bumps),
    // re-insert its next periodic deadline into `TIMERFD_DEADLINES`, and clear
    // `unindexed_fallback` back to false (self-healed).
    drain_unindexed_timerfds_fallback(due_exp.saturating_add(1));

    assert!(
        tfd.notify_seq.load(Ordering::Acquire) > seq_before,
        "fallback drain must wake waiters for unindexed due timerfd"
    );
    let (expirations, next_exp) = {
        let g = tfd.inner.lock();
        (g.expirations, g.expiry_mono_ns())
    };
    assert_eq!(expirations, 1);
    let expected_next = due_exp.saturating_add(periodic_interval);
    assert_eq!(next_exp, Some(expected_next));

    {
        let idx = TIMERFD_DEADLINES.lock();
        assert!(
            !idx.unindexed_fallback,
            "fallback drain must self-heal unindexed_fallback once memory is available"
        );
        assert_eq!(
            idx.by_id.get(&tfd.id).copied(),
            Some(expected_next),
            "next periodic deadline must be re-indexed in O(log N) B-tree"
        );
    }

    close_timerfd(tfd.id);
}

#[test]
fn event_fd_host_uid_blocks_on_cred_writer_and_preserves_unshared_origin() {
    mm::publish_heap_budgets();

    let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
    let child_uns =
        crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_uns)).expect("child uns");

    let proc_arc = crate::process::Process::try_new_pcb(
        44221,
        0,
        crate::process::ProcessNameSnapshot::from_parts("eventfd-uid-quota", ""),
        120,
    )
    .expect("pcb");

    let creds_arc = {
        let mut p = proc_arc.lock();
        let mut c = crate::process::Credentials::with_ids(1000, 1000, 1000, 1000);
        c.inherit_dac_ids(&root_uns);
        let shared = Arc::new(crate::process::SharedCredentials::new(c));
        let _ = p.replace_credentials_arc(Arc::clone(&shared));
        p.user_ns = Arc::clone(&child_uns);
        shared
    };
    assert_eq!(resolve_process_host_euid(&proc_arc), 1000);

    struct ReleaseWriterOnDrop(Arc<AtomicBool>);
    impl Drop for ReleaseWriterOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let writer_locked = Arc::new(AtomicBool::new(false));
    let release_writer = Arc::new(AtomicBool::new(false));
    let _release_guard = ReleaseWriterOnDrop(Arc::clone(&release_writer));
    let creds_worker = Arc::clone(&creds_arc);
    let locked_flag = Arc::clone(&writer_locked);
    let release_flag = Arc::clone(&release_writer);

    let writer = std::thread::spawn(move || {
        creds_worker
            .mutate(|guard| {
                locked_flag.store(true, Ordering::Release);
                while !release_flag.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                guard.euid = 2000;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("credential mutation");
    });

    while !writer_locked.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    let proc_gate = proc_arc.lock();
    let reader_entered = Arc::new(AtomicBool::new(false));
    let reader_done = Arc::new(AtomicBool::new(false));
    let proc_reader = Arc::clone(&proc_arc);
    let entered_flag = Arc::clone(&reader_entered);
    let done_flag = Arc::clone(&reader_done);
    let reader = std::thread::spawn(move || {
        entered_flag.store(true, Ordering::Release);
        let uid = resolve_process_host_euid(&proc_reader);
        done_flag.store(true, Ordering::Release);
        uid
    });

    while !reader_entered.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    drop(proc_gate);
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        !reader_done.load(Ordering::Acquire),
        "resolve_process_host_euid must block behind credential writer rather than returning u32::MAX"
    );
    drop(_release_guard);

    writer.join().expect("writer");
    assert_eq!(reader.join().expect("reader"), 2000);
}
