// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for #431 audit-3.

use super::*;

const KEY: [u8; 32] = [0x31; 32];
const ACTOR: AuditSubject = AuditSubject::new(42, 4001, 4001, None);

fn with_test_ring(run: impl FnOnce(u64)) {
    let _guard = tests::PER_CPU_TEST_LOCK.lock();
    struct Restore {
        ring: Option<AuditRing>,
        authorizer: Option<SnapshotAuthorizer>,
        active: bool,
        initialized: bool,
        shard: UidShard,
        mode: u8,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            SYSCALL_AUDIT_MODE.store(self.mode, Ordering::SeqCst);
            AUDIT_ACTIVE.store(self.active, Ordering::SeqCst);
            AUDIT_INITIALIZED.store(self.initialized, Ordering::SeqCst);
            *SNAPSHOT_AUTHORIZER.lock() = self.authorizer;
            *AUDIT_RING.lock() = self.ring.take();
            *SYSCALL_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock() = self.shard;
        }
    }
    let mut ring = AuditRing::with_capacity(64).unwrap();
    ring.set_key(&KEY).unwrap();
    let _restore = Restore {
        ring: AUDIT_RING.lock().replace(ring),
        mode: SYSCALL_AUDIT_MODE.load(Ordering::SeqCst),
        authorizer: SNAPSHOT_AUTHORIZER.lock().replace(|| Ok(())),
        active: AUDIT_ACTIVE.swap(true, Ordering::SeqCst),
        initialized: AUDIT_INITIALIZED.swap(true, Ordering::SeqCst),
        shard: core::mem::replace(
            &mut *SYSCALL_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock(),
            [None; UID_WAYS],
        ),
    };
    run(stats().unwrap().suppressed_syscalls);
}

fn syscall(args: &[u64], outcome: AuditOutcome, errno: i32, now: u64) {
    emit(
        AuditKind::Syscall,
        outcome,
        ACTOR,
        AuditObject::None,
        args,
        errno,
        now,
    )
    .unwrap();
}

#[test]
fn denial_survives_repeated_probes_and_ten_thousand_admitted_syscalls() {
    with_test_ring(|baseline| {
        let victim = AuditSubject::new(17, 2002, 2002, None);
        emit_lsm_denial(
            victim,
            AuditObject::None,
            "file_open",
            AuditLsmReason::Integrity,
            -13,
            1,
        )
        .unwrap();
        emit_seccomp_violation(victim, 59, 123, AuditSeccompAction::Log, 0, 2).unwrap();
        let before = export(0, 64).unwrap();
        assert_eq!(before.events.len(), 2);
        assert_eq!(before.events[0].outcome, AuditOutcome::Denied);
        let emitted = total_emitted();
        for _ in 0..10_000 {
            emit_syscall_fast(
                62,
                &[42, 0, 0, 0, 0, 0],
                false,
                AuditOutcome::Success,
                0,
                42,
                ACTOR.uid,
                ACTOR.gid,
                3,
            )
            .unwrap();
        }
        assert_eq!(total_emitted(), emitted + 1);
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, 9_999);
        // Force real pressure even with throttling and coalescing enabled.
        for i in 1..=10_000 {
            emit_syscall_fast(
                1,
                &[9, i, 1, 0, 0, 0],
                false,
                AuditOutcome::Success,
                0,
                42,
                ACTOR.uid,
                ACTOR.gid,
                i * REFILL_MS,
            )
            .unwrap();
        }
        assert_eq!(total_emitted() - emitted, 10_001);
        let after = export(0, 64).unwrap();
        assert_eq!(after.events.len(), 58);
        assert_eq!(&after.events[..2], before.events.as_slice());
        assert_eq!(after.dropped_since_cursor, 0);
        assert_eq!(after.next_cursor, 58);
        assert!(after.events.iter().all(|event| event.dropped == 0));
        assert!(verify_chain_hmac(&after.events, &KEY));

        // A fresh denial consumes the reserve and signs only ring loss
        // without changing the ID, hash or previous link of any old record.
        syscall(&[62, 42, 0], AuditOutcome::Denied, -1, 400_000);
        let next = export(after.next_cursor, 1).unwrap();
        assert_eq!(next.batch_first_prev_hash, after.tail_hash);
        assert_eq!(next.events[0].dropped, 10_001 - 56);
        let snap = snapshot().unwrap();
        assert_eq!(snap.dropped, 10_001 - 56);
        assert_eq!(&snap.events[..58], after.events.as_slice());
        assert!(verify_chain_hmac(&snap.events, &KEY));
        assert_eq!(stats().unwrap().buffered_events, 0);
    });
}

#[test]
fn signal_zero_uses_the_same_budget_for_every_target() {
    with_test_ring(|baseline| {
        // PID 42 can name a different process in the caller's PID namespace.
        // The API supplies no PID namespace. Simulate the numeric collision
        // both with and without a separate user namespace.
        let probes = [
            (62, [42, 0, 0], 0),
            (62, [42, 0, 0], 7),
            (62, [u64::MAX, 0, 0], 7), // broadcast
            (62, [0, 0, 0], 7),        // process group
            (62, [43, 0, 0], 7),
            (200, [42, 0, 0], 7),
            (234, [42, 42, 0], 7),
            (234, [42, 43, 0], 7),
        ];
        for (nr, args, ns) in probes {
            for _ in 0..2 {
                emit_syscall_fast_in_user_ns(
                    nr,
                    &[args[0], args[1], args[2], 0, 0, 0],
                    false,
                    AuditOutcome::Success,
                    0,
                    ACTOR.pid,
                    ACTOR.uid,
                    ACTOR.gid,
                    ns,
                    1,
                )
                .unwrap();
            }
        }
        let batch = export(0, 64).unwrap();
        assert_eq!(batch.events.len(), probes.len());
        for (event, (nr, args, ns)) in batch.events.iter().zip(probes) {
            assert_eq!(event.subject.user_ns_id, ns);
            assert_eq!(event.args[..4], [nr, args[0], args[1], args[2]]);
            assert_eq!(event.arg_count, if nr == 234 { 4 } else { 3 });
            assert!(event.is_routine());
            assert_eq!(event.dropped, 0);
        }
        assert_eq!(
            stats().unwrap().suppressed_syscalls - baseline,
            probes.len() as u64
        );
        assert!(verify_chain_hmac(&batch.events, &KEY));
    });
}

#[test]
fn signal_width_matches_dispatch_and_preserves_raw_evidence() {
    const HIGH: u64 = 1u64 << 32;
    for (nr, signal_index) in [(62, 1), (200, 1), (234, 2)] {
        with_test_ring(|baseline| {
            let send = |target, signal, now| {
                let mut args = [target, target, 0, 0, 0, 0];
                args[signal_index] = signal;
                emit_syscall_fast(
                    nr,
                    &args,
                    false,
                    AuditOutcome::Success,
                    0,
                    ACTOR.pid,
                    ACTOR.uid,
                    ACTOR.gid,
                    now,
                )
                .unwrap();
            };
            syscall(&[59], AuditOutcome::Denied, -13, 1);
            let denial = export(0, 1).unwrap().events[0];
            // Vary targets so only the UID budget can stop this burst.
            for target in 1..=10_000 {
                send(target, HIGH, 2);
            }
            // Both real signals must survive exhaustion and repeat filtering.
            send(42, HIGH | 9, 2);
            send(42, HIGH | 9, 2);
            let burst = export(0, 64).unwrap();
            assert_eq!(burst.events[0], denial);
            assert_eq!(
                stats().unwrap().suppressed_syscalls - baseline,
                10_000 - UID_BURST
            );
            let (probes, signals) = burst.events[1..].split_at(UID_BURST as usize);
            assert_eq!(signals.len(), 2);
            for event in probes.iter().chain(signals) {
                assert_eq!(event.arg_count as usize, signal_index + 2);
                assert_eq!(event.args[0], nr);
            }
            assert!(probes
                .iter()
                .all(|e| e.is_routine() && e.args[signal_index + 1] == HIGH));
            assert!(signals
                .iter()
                .all(|e| !e.is_routine() && e.args[signal_index + 1] == (HIGH | 9)));

            // Refill between calls to exercise the ring's own eviction policy.
            for i in 1..=128 {
                send(i, HIGH, 2 + i * REFILL_MS);
            }
            let after = export(0, 64).unwrap();
            assert_eq!(&after.events[..burst.events.len()], burst.events.as_slice());
            assert_eq!(after.dropped_since_cursor, 0);
            assert!(stats().unwrap().dropped_events > 0);
            assert!(verify_chain_hmac(&after.events, &KEY));
        });
    }
}

#[test]
fn all_mode_preserves_security_calls_and_errors_after_uid_exhaustion() {
    with_test_ring(|baseline| {
        set_syscall_audit_mode(SyscallAuditMode::All).unwrap();
        assert!(should_audit_syscall(1, 0, 0, 0));
        for i in 0..1_000 {
            syscall(&[1, i], AuditOutcome::Success, 0, 1);
        }
        // These are routine too, including the read-only policy variants.
        for args in [
            &[62, 42, 0][..],
            &[200, 42, 0],
            &[234, 42, 42, 0],
            &[157, 16],
            &[302, 0, 0, 0],
        ] {
            syscall(args, AuditOutcome::Success, 0, 1);
        }
        let expected = 1_005 - UID_BURST;
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, expected);
        let protected = [
            (&[59][..], AuditOutcome::Success, 0),
            (&[105, 1000], AuditOutcome::Success, 0),
            (&[317, 1], AuditOutcome::Success, 0),
            (&[157, 38], AuditOutcome::Success, 0),
            (&[302, 0, 0, 1], AuditOutcome::Success, 0),
            (&[62, 42, 9], AuditOutcome::Success, 0),
            (&[200, 42, 9], AuditOutcome::Success, 0),
            (&[234, 42, 42, 9], AuditOutcome::Success, 0),
            (&[62, 42, 0], AuditOutcome::Error, -3),
            (&[200, 42, 0], AuditOutcome::Denied, -1),
            (&[234, 42, 42, 0], AuditOutcome::Error, -13),
            (&[1, 5], AuditOutcome::Error, -9),
            (&[1, 5], AuditOutcome::Denied, -13),
        ];
        for (args, outcome, errno) in protected {
            let mut params = [0; 6];
            params[..args.len() - 1].copy_from_slice(&args[1..]);
            for _ in 0..2 {
                emit_syscall_fast(
                    args[0], &params, false, outcome, errno, ACTOR.pid, ACTOR.uid, ACTOR.gid, 2,
                )
                .unwrap();
            }
        }
        // No signal argument means the emitter cannot establish a probe.
        syscall(&[62, 42], AuditOutcome::Success, 0, 2);
        let batch = export(0, 64).unwrap();
        let retained = &batch.events[UID_BURST as usize..];
        assert_eq!(retained.len(), protected.len() * 2 + 1);
        assert!(retained.iter().all(|event| !event.is_routine()));
        for (pair, (args, outcome, errno)) in retained.chunks_exact(2).zip(protected) {
            for event in pair {
                assert_eq!(&event.args[..args.len()], args);
                assert_eq!((event.outcome, event.errno), (outcome, errno));
            }
        }
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, expected);
        assert!(verify_chain_hmac(&batch.events, &KEY));
        // Advance past the routine prefix and pin the first security call.
        for i in 1..=200 {
            syscall(&[62, i, 0], AuditOutcome::Success, 0, 2 + i * REFILL_MS);
        }
        let after = export(0, 64).unwrap();
        assert_eq!(&after.events[..retained.len()], retained);
        assert_eq!(after.dropped_since_cursor, UID_BURST);
        assert!(verify_chain_hmac(&after.events, &KEY));
    });
}

#[test]
fn zero_timestamp_does_not_grant_cycle_based_refills() {
    with_test_ring(|baseline| {
        assert!(AUDIT_TIMESTAMP_CB.get().is_none());
        for i in 0..UID_BURST {
            syscall(&[1, i], AuditOutcome::Success, 0, 0);
            syscall(&[1, i], AuditOutcome::Success, 0, 0);
        }
        syscall(&[1, 100], AuditOutcome::Success, 0, 0);
        syscall(&[1, 101], AuditOutcome::Success, 0, REFILL_MS - 1);
        syscall(&[1, 102], AuditOutcome::Success, 0, REFILL_MS);
        let snap = snapshot().unwrap();
        assert_eq!(snap.events.len() as u64, UID_BURST + 1);
        assert_eq!(snap.events.last().unwrap().args[1], 102);
        assert_eq!(
            stats().unwrap().suppressed_syscalls - baseline,
            UID_BURST + 2
        );
        assert_eq!(snap.dropped, 0);
        assert!(verify_chain_hmac(&snap.events, &KEY));
    });
}

#[test]
fn producer_filtering_never_changes_staged_or_future_signed_losses() {
    with_test_ring(|baseline| {
        for i in 0..UID_BURST {
            syscall(&[1, i], AuditOutcome::Success, 0, 1);
        }
        // All records are staged. Suppress a later call before any drain.
        assert_eq!(AUDIT_RING.lock().as_ref().unwrap().len, 0);
        syscall(&[1, 99], AuditOutcome::Success, 0, 2);
        let batch = export(0, 64).unwrap();
        assert_eq!(batch.events.len() as u64, UID_BURST);
        assert!(batch.events.iter().all(|event| event.dropped == 0));
        assert!(verify_chain_hmac(&batch.events, &KEY));
        // Each actual eviction must still be counted exactly once, even when
        // coalescing occurs between acceptance and the immediate denial.
        set_backlog_limit(UID_BURST as usize, MAX_CAPACITY).unwrap();
        syscall(&[1, 77], AuditOutcome::Success, 0, 1 + REFILL_MS);
        // A second token is available, so only coalescing can reject this repeat.
        syscall(&[1, 77], AuditOutcome::Success, 0, 1 + 2 * REFILL_MS);
        syscall(&[1, 77], AuditOutcome::Denied, -13, 2 + 2 * REFILL_MS);
        let next = export(batch.next_cursor, 2).unwrap();
        assert_eq!(next.batch_first_prev_hash, batch.tail_hash);
        assert_eq!(next.events.len(), 2);
        assert_eq!(next.events[0].dropped, 1);
        assert_eq!(next.events[1].dropped, 1);
        let snap = snapshot().unwrap();
        assert_eq!(snap.dropped, 2);
        assert!(verify_chain_hmac(&snap.events, &KEY));
        let counters = stats().unwrap();
        assert_eq!(counters.dropped_events, 2);
        assert_eq!(counters.suppressed_syscalls - baseline, 2);
    });
}

#[test]
fn uid_budget_spans_processes_namespaces_and_emitters_but_exempts_denials() {
    with_test_ring(|baseline| {
        syscall(&[1, 4], AuditOutcome::Success, 0, 100);
        for _ in 0..100 {
            syscall(&[1, 4], AuditOutcome::Success, 0, 101);
        }
        assert_eq!(stats().unwrap().buffered_events, 1);
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, 100);
        for i in 1..UID_BURST {
            syscall(&[1, 4 + i], AuditOutcome::Success, 0, 101);
        }
        for uid in [ACTOR.uid, ACTOR.uid + UID_SHARDS as u32] {
            emit_syscall_fast_in_user_ns(
                39,
                &[0; 6],
                true,
                AuditOutcome::Success,
                0,
                99,
                uid,
                55,
                7,
                102,
            )
            .unwrap();
        }
        syscall(&[1, 900], AuditOutcome::Success, 0, 99);
        syscall(&[1, 901], AuditOutcome::Success, 0, 100 + REFILL_MS - 1);
        syscall(&[1, 902], AuditOutcome::Success, 0, 100 + REFILL_MS);
        for _ in 0..2 {
            syscall(&[1, 903], AuditOutcome::Denied, -1, 133);
            syscall(&[1, 904], AuditOutcome::Error, -13, 133);
        }
        let snap = snapshot().unwrap();
        assert_eq!(snap.dropped, 0);
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, 103);
        assert_eq!(snap.events.len(), UID_BURST as usize + 6);
        assert_ne!(snap.events[UID_BURST as usize].subject.uid, ACTOR.uid);
        assert_eq!(snap.events[UID_BURST as usize + 1].args[1], 902);
        assert!(verify_chain_hmac(&snap.events, &KEY));
        syscall(&[1, 902], AuditOutcome::Success, 0, 132 + REPEAT_MS - 1);
        syscall(&[1, 902], AuditOutcome::Success, 0, 132 + REPEAT_MS);
        let next = snapshot().unwrap();
        assert_eq!(next.dropped, 0);
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, 104);
        assert_eq!(next.events.len(), 1);
        assert_eq!(next.events[0].timestamp, 132 + REPEAT_MS);
        assert_eq!(next.events[0].prev_hash, snap.tail_hash);
    });
}

#[test]
fn shard_pressure_cannot_reset_an_active_uid() {
    let mut shard = [None; UID_WAYS];
    let mut event = PendingAuditEvent::from_parts(
        1,
        AuditKind::Syscall,
        AuditOutcome::Success,
        ACTOR,
        AuditObject::None,
        &[39],
        0,
    );
    for i in 0..UID_WAYS {
        event.uid = i as u32;
        assert!(admit_in_shard(&mut shard, event));
    }
    event.uid = UID_WAYS as u32;
    assert!(!admit_in_shard(&mut shard, event));
    event.uid = 0;
    assert!(!admit_in_shard(&mut shard, event));
    event.uid = UID_WAYS as u32;
    event.timestamp += REFILL_MS * UID_BURST;
    assert!(admit_in_shard(&mut shard, event));
}

#[test]
fn routine_wrap_stops_at_protected_head_across_resize_and_snapshot() {
    let routine = AuditEvent::new(
        1,
        AuditKind::Syscall,
        AuditOutcome::Success,
        ACTOR,
        AuditObject::None,
        &[62, 99, 0],
        0,
    );
    for (kind, outcome, errno) in [
        (AuditKind::Security, AuditOutcome::Success, 0),
        (AuditKind::Internal, AuditOutcome::Info, 0),
        (AuditKind::Syscall, AuditOutcome::Denied, -1),
        (AuditKind::Syscall, AuditOutcome::Error, -13),
        (AuditKind::Syscall, AuditOutcome::Error, -3),
        (AuditKind::Security, AuditOutcome::Error, -5),
    ] {
        let mut ring = AuditRing::with_capacity(16).unwrap();
        for _ in 0..20 {
            ring.push(routine);
        }
        assert_eq!(ring.len, 14);
        ring.push(AuditEvent {
            kind,
            outcome,
            errno,
            ..routine
        });
        for _ in 0..40 {
            ring.push(routine);
        }
        let plan = ring.export_plan(0, 16);
        assert_eq!(plan.dropped_since_cursor, 20);
        assert_eq!(plan.batch_first_prev_hash, ZERO_HASH);
        assert_eq!(plan.event_count, 15);
        let mut events = Vec::with_capacity(16);
        assert!(ring.copy_export_plan_into(plan, &mut events));
        assert_eq!(events[0].id, 20);
        assert!(verify_chain(&events));
        ring.resize_with(prepare_backlog_buffer(32, MAX_CAPACITY).unwrap().0.buf);
        assert_eq!(ring.routine_len, 14);
        for _ in 0..40 {
            ring.push(routine);
        }
        let mut snapshot = Vec::with_capacity(32);
        ring.drain_into(&mut snapshot).unwrap();
        assert_eq!(snapshot.len(), 29);
        assert_eq!(&snapshot[..15], events.as_slice());
        assert!(verify_chain(&snapshot));
        assert_eq!(ring.routine_len, 0);

        ring.resize_with(prepare_backlog_buffer(1, MAX_CAPACITY).unwrap().0.buf);
        ring.push(events[0]);
        let tail = ring.tail_hash();
        ring.push(routine);
        assert_eq!(ring.tail_hash(), tail);
        ring.push(events[0]);
        assert_ne!(ring.tail_hash(), tail);
        assert_eq!(ring.buf[0].unwrap().dropped, 2);
    }
}
