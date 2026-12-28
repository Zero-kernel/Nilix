// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for `timerfd` OOM deadline-index fallback recovery and
//! canonical per-UID quota resolution across credential contention and
//! `unshare(CLONE_NEWUSER)` (PR #672 / #442).

extern crate std;

use super::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn timerfd_unindexed_oom_fallback_fires_due_timer_and_self_heals_index() {
    mm::publish_heap_budgets();
    let _drain_test_guard = super::tests::TIMERFD_DRAIN_TEST_LOCK.lock();

    let tfd = create_timerfd_for_host_uid(CLOCK_MONOTONIC, true, 44210).expect("create timerfd");
    let now = crate::time::monotonic_ns();
    let due_exp = now.saturating_add(50_000_000);
    let periodic_interval = 100_000_000u64;

    // Simulate a timerfd that was armed while `TIMERFD_DEADLINES` hit OOM:
    // its `expiry_mono_ns` is set on `tfd.inner`, it is absent from `by_deadline`/`by_id`,
    // and `record_unindexed_oom` latched `unindexed_fallback = true` + `NEXT_TIMERFD_EXPIRY_NS`.
    {
        let mut g = tfd.inner.lock();
        g.interval_ns = periodic_interval;
        g.expiry_mono_ns = Some(due_exp);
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
        (g.expirations, g.expiry_mono_ns)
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
