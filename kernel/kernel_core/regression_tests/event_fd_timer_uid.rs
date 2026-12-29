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
    let epoch = wait_key::current_epoch(WaitKey::TimerFd(once.id));
    crate::time::set_wall_clock_ns(WALL_BASE + 35 * NS_PER_SEC).unwrap();
    assert_ne!(wait_key::current_epoch(WaitKey::TimerFd(once.id)), epoch);
    assert_eq!(indexed_deadline(&once), None);
    assert_eq!(read_ticks(&once), Ok(1));
    assert_eq!(read_ticks(&once), Err(SyscallError::EAGAIN));
    let key = WaitKey::TimerFd(periodic.id);
    let prior = wait_key::current_epoch(key);
    crate::time::set_wall_clock_ns(WALL_BASE + 31 * NS_PER_SEC).unwrap();
    assert_eq!(wait_key::current_epoch(key), prior);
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
    let offset = crate::time::wall_clock_offset_ns();
    let setter = std::thread::spawn(|| crate::time::set_wall_clock_ns(WALL_BASE + NS_PER_SEC));
    let start = std::time::Instant::now();
    while crate::time::wall_clock_offset_ns() == offset {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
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
