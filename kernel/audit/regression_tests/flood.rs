// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for #431 audit-3.

use super::*;

const KEY: [u8; 32] = [0x31; 32];
const ACTOR: AuditSubject = AuditSubject::new(42, 4001, 4001, None);

fn with_test_ring(run: impl FnOnce()) {
    let _guard = tests::PER_CPU_TEST_LOCK.lock();
    struct Restore {
        ring: Option<AuditRing>,
        authorizer: Option<SnapshotAuthorizer>,
        active: bool,
        initialized: bool,
        shard: UidShard,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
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
        authorizer: SNAPSHOT_AUTHORIZER.lock().replace(|| Ok(())),
        active: AUDIT_ACTIVE.swap(true, Ordering::SeqCst),
        initialized: AUDIT_INITIALIZED.swap(true, Ordering::SeqCst),
        shard: core::mem::replace(
            &mut *SYSCALL_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock(),
            [None; UID_WAYS],
        ),
    };
    run();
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
fn denial_survives_self_probes_and_ten_thousand_admitted_syscalls() {
    with_test_ring(|| {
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
        assert_eq!(total_emitted(), emitted);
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
        assert_eq!(total_emitted() - emitted, 10_000);
        let after = export(0, 64).unwrap();
        assert_eq!(after.events.len(), 58);
        assert_eq!(&after.events[..2], before.events.as_slice());
        assert_eq!(after.dropped_since_cursor, 0);
        assert_eq!(after.next_cursor, 58);
        assert!(verify_chain_hmac(&after.events, &KEY));

        // A fresh denial consumes the reserve and signs aggregate loss
        // without changing the ID, hash or previous link of any old record.
        syscall(&[62, 42, 0], AuditOutcome::Denied, -1, 400_000);
        let next = export(after.next_cursor, 1).unwrap();
        assert_eq!(next.batch_first_prev_hash, after.tail_hash);
        assert_eq!(next.events[0].dropped, 10_000 - 56);
        let snap = snapshot().unwrap();
        assert_eq!(snap.dropped, 10_000 - 56);
        assert_eq!(&snap.events[..58], after.events.as_slice());
        assert!(verify_chain_hmac(&snap.events, &KEY));
        assert_eq!(stats().unwrap().buffered_events, 0);
    });
}

#[test]
fn only_explicit_successful_self_probes_are_filtered() {
    with_test_ring(|| {
        for (nr, args) in [(62, [42, 0, 0]), (200, [42, 0, 0]), (234, [42, 42, 0])] {
            emit_syscall_fast(
                nr,
                &[args[0], args[1], args[2], 0, 0, 0],
                false,
                AuditOutcome::Success,
                0,
                42,
                ACTOR.uid,
                ACTOR.gid,
                1,
            )
            .unwrap();
        }
        syscall(&[234, 42, 42, 0], AuditOutcome::Success, 0, 1);
        assert!(export(0, 64).unwrap().events.is_empty());
        for args in [
            &[62, 0, 0][..],
            &[62, 43, 0],
            &[62, 42, 9],
            &[200, 43, 0],
            &[234, 42, 43, 0],
            &[234, 43, 42, 0],
            &[234, 42, 42, 9],
            &[62, 42],
        ] {
            syscall(args, AuditOutcome::Success, 0, 2);
        }
        syscall(&[62, 42, 0], AuditOutcome::Error, -3, 2);
        syscall(&[200, 42, 0], AuditOutcome::Denied, -1, 2);
        let snap = snapshot().unwrap();
        assert_eq!(snap.events.len(), 10);
        assert_eq!(snap.dropped, 0);
        assert!(verify_chain_hmac(&snap.events, &KEY));
    });
}

#[test]
fn uid_budget_spans_processes_namespaces_and_emitters_but_exempts_denials() {
    with_test_ring(|| {
        syscall(&[1, 4], AuditOutcome::Success, 0, 100);
        for _ in 0..100 {
            syscall(&[1, 4], AuditOutcome::Success, 0, 101);
        }
        assert_eq!(stats().unwrap().buffered_events, 1);
        assert_eq!(stats().unwrap().dropped_events, 100);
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
        assert_eq!(snap.dropped, 103);
        assert_eq!(snap.events.len(), UID_BURST as usize + 6);
        assert_ne!(snap.events[UID_BURST as usize].subject.uid, ACTOR.uid);
        assert_eq!(snap.events[UID_BURST as usize + 1].args[1], 902);
        assert!(verify_chain_hmac(&snap.events, &KEY));
        syscall(&[1, 902], AuditOutcome::Success, 0, 132 + REPEAT_MS - 1);
        syscall(&[1, 902], AuditOutcome::Success, 0, 132 + REPEAT_MS);
        let next = snapshot().unwrap();
        assert_eq!(next.dropped, 1);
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
        AuditOutcome::Error,
        ACTOR,
        AuditObject::None,
        &[62, 99, 0],
        -3,
    );
    for (kind, outcome, errno) in [
        (AuditKind::Security, AuditOutcome::Success, 0),
        (AuditKind::Internal, AuditOutcome::Info, 0),
        (AuditKind::Syscall, AuditOutcome::Denied, -1),
        (AuditKind::Syscall, AuditOutcome::Error, -13),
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
