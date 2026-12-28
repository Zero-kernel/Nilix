// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

use super::*;

#[test]
fn nested_overflow_inverted_ids_preserves_child_before_parent_order() {
    for deferred in [true, false] {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Create `mid` and `outer` BEFORE the 40 `inner` epolls so `mid.id` is
        // numerically smaller than every `inner.id` (inverted parent/child IDs).
        let mid = crate::epoll::create_epoll_instance().unwrap();
        let outer = crate::epoll::create_epoll_instance().unwrap();
        subscribe_epoll(WaitKey::Epoll(mid.id), outer.id, false).unwrap();

        let key = WaitKey::Pipe(0x8860_0000 + u64::from(deferred));
        let mut inners = alloc::vec::Vec::new();
        for _ in 0..40 {
            let inner = crate::epoll::create_epoll_instance().unwrap();
            assert!(inner.id > mid.id);
            subscribe_epoll(key, inner.id, false).unwrap();
            subscribe_epoll(WaitKey::Epoll(inner.id), mid.id, false).unwrap();
            inners.push(inner);
        }

        // Track wake ordering: wake a poll waiter on `outer` concurrently while
        // verifying that as soon as `outer` wakes, `mid`'s epoch has ALREADY
        // advanced (preventing lost nested EPOLLET edges).
        let mid_key = WaitKey::Epoll(mid.id);
        let mid_epoch_before = current_epoch(mid_key);
        let mid_seq_before = mid.begin_scan();
        let outer_seq_before = outer.begin_scan();

        let guard = PollWaitGuard::try_acquire(&[WaitKey::Epoll(outer.id)]).unwrap();
        guard.prepare_scan();

        TEST_NOTIFY_ORDER.with(|log| *log.borrow_mut() = Some(alloc::vec::Vec::new()));
        if deferred {
            assert!(try_notify_wait_key(key));
        } else {
            FAIL_FRONTIER_RESERVE.set(true);
            notify_wait_key(key);
            assert!(
                !FAIL_FRONTIER_RESERVE.get(),
                "did not exercise failed frontier reserve"
            );
        }
        let order = TEST_NOTIFY_ORDER
            .with(|log| log.borrow_mut().take())
            .unwrap();

        assert!(POLL_WAIT_QUEUES[guard.slot].try_consume_wakeup());
        drop(guard);

        let first_mid = order
            .iter()
            .position(|&id| id == mid.id)
            .expect("mid must be notified");
        let first_outer = order
            .iter()
            .position(|&id| id == outer.id)
            .expect("outer must be notified");
        for inner in &inners {
            let pos = order
                .iter()
                .position(|&id| id == inner.id)
                .expect("inner must be notified");
            assert!(
                pos < first_mid,
                "inner {} notified at {} after mid {} at {} (deferred={deferred})",
                inner.id,
                pos,
                mid.id,
                first_mid
            );
        }
        assert!(
            first_mid < first_outer,
            "mid {} notified at {} after outer {} at {} (deferred={deferred})",
            mid.id,
            first_mid,
            outer.id,
            first_outer
        );
        assert!(
            current_epoch(mid_key) > mid_epoch_before,
            "mid epoll epoch must advance before waking outer (deferred={deferred})"
        );
        assert!(mid.begin_scan() > mid_seq_before);
        assert!(outer.begin_scan() > outer_seq_before);

        for inner in inners {
            unsubscribe_epoll(WaitKey::Epoll(inner.id), mid.id, false);
            unsubscribe_epoll(key, inner.id, false);
            crate::epoll::close_epoll_instance(inner.id);
        }
        unsubscribe_epoll(WaitKey::Epoll(mid.id), outer.id, false);
        crate::epoll::close_epoll_instance(outer.id);
        crate::epoll::close_epoll_instance(mid.id);
    }
}

#[test]
fn nested_overflow_does_not_disturb_disconnected_epoll_graphs() {
    for deferred in [true, false] {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Disconnected 3-level graph B that must NOT receive wakes or epoch bumps.
        let key_b = WaitKey::Pipe(0x8870_0000 + u64::from(deferred));
        let inner_b = crate::epoll::create_epoll_instance().unwrap();
        let mid_b = crate::epoll::create_epoll_instance().unwrap();
        let outer_b = crate::epoll::create_epoll_instance().unwrap();
        subscribe_epoll(key_b, inner_b.id, false).unwrap();
        subscribe_epoll(WaitKey::Epoll(inner_b.id), mid_b.id, false).unwrap();
        subscribe_epoll(WaitKey::Epoll(mid_b.id), outer_b.id, false).unwrap();

        // Overflowing graph A on an unrelated key.
        let key_a = WaitKey::Pipe(0x8871_0000 + u64::from(deferred));
        let mut pairs_a = alloc::vec::Vec::new();
        for _ in 0..40 {
            let inner = crate::epoll::create_epoll_instance().unwrap();
            let outer = crate::epoll::create_epoll_instance().unwrap();
            subscribe_epoll(key_a, inner.id, false).unwrap();
            subscribe_epoll(WaitKey::Epoll(inner.id), outer.id, false).unwrap();
            let before = (inner.begin_scan(), outer.begin_scan());
            pairs_a.push((inner, outer, before));
        }

        let inner_b_seq = inner_b.begin_scan();
        let mid_b_seq = mid_b.begin_scan();
        let outer_b_seq = outer_b.begin_scan();

        TEST_NOTIFY_ORDER.with(|log| *log.borrow_mut() = Some(alloc::vec::Vec::new()));
        if deferred {
            assert!(try_notify_wait_key(key_a));
        } else {
            FAIL_FRONTIER_RESERVE.set(true);
            notify_wait_key(key_a);
            assert!(!FAIL_FRONTIER_RESERVE.get());
        }
        let order = TEST_NOTIFY_ORDER
            .with(|log| log.borrow_mut().take())
            .unwrap();

        // All reachable graph A instances woke.
        for (inner, outer, (iseq, oseq)) in &pairs_a {
            assert!(inner.begin_scan() > *iseq);
            assert!(outer.begin_scan() > *oseq);
        }

        // Disconnected graph B must be completely untouched (zero spurious EPOLLET).
        assert!(!order.contains(&inner_b.id));
        assert!(!order.contains(&mid_b.id));
        assert!(!order.contains(&outer_b.id));
        assert_eq!(inner_b.begin_scan(), inner_b_seq);
        assert_eq!(mid_b.begin_scan(), mid_b_seq);
        assert_eq!(outer_b.begin_scan(), outer_b_seq);

        for (inner, outer, _) in pairs_a {
            unsubscribe_epoll(WaitKey::Epoll(inner.id), outer.id, false);
            unsubscribe_epoll(key_a, inner.id, false);
            crate::epoll::close_epoll_instance(outer.id);
            crate::epoll::close_epoll_instance(inner.id);
        }
        unsubscribe_epoll(WaitKey::Epoll(mid_b.id), outer_b.id, false);
        unsubscribe_epoll(WaitKey::Epoll(inner_b.id), mid_b.id, false);
        unsubscribe_epoll(key_b, inner_b.id, false);
        crate::epoll::close_epoll_instance(outer_b.id);
        crate::epoll::close_epoll_instance(mid_b.id);
        crate::epoll::close_epoll_instance(inner_b.id);
    }
}

#[test]
fn concurrent_unsubscribe_during_chunked_notify_never_skips_subscriber() {
    let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let key = WaitKey::Pipe(0x8880_0000);
    // Create 20 subscribers (> SUB_CHUNK = 16) so notify spans two chunks.
    let mut epolls = alloc::vec::Vec::new();
    for _ in 0..20 {
        let ep = crate::epoll::create_epoll_instance().unwrap();
        subscribe_epoll(key, ep.id, false).unwrap();
        epolls.push(ep);
    }
    let churn_id = epolls[0].id;
    let done = core::sync::atomic::AtomicBool::new(false);
    struct StopGuard<'a>(&'a core::sync::atomic::AtomicBool);
    impl Drop for StopGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                unsubscribe_epoll(key, churn_id, false);
                let _ = subscribe_epoll(key, churn_id, false);
            }
        });

        let _stop = StopGuard(&done);
        for iter in 0..64 {
            let before: alloc::vec::Vec<u64> =
                epolls[1..].iter().map(|ep| ep.begin_scan()).collect();
            notify_wait_key(key);
            for (idx, (ep, prev)) in epolls[1..].iter().zip(before.iter()).enumerate() {
                assert!(
                    ep.begin_scan() > *prev,
                    "subscriber {} (epoll_id={}) skipped during concurrent unsubscribe at iter {}",
                    idx + 1,
                    ep.id,
                    iter
                );
            }
        }
    });

    for ep in epolls {
        unsubscribe_epoll(key, ep.id, false);
        crate::epoll::close_epoll_instance(ep.id);
    }
}
