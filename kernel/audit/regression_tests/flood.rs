// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for #431 audit-3.

use super::*;

const KEY: [u8; 32] = [0x31; 32];
const ACTOR: AuditSubject = AuditSubject::new(42, 4001, 4001, None);

fn drain_staging_to_disposable_ring() {
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    if let Ok(mut disposable) = AuditRing::with_capacity(64) {
        let _ = drain_all_per_cpu_locked(&mut disposable, &mut sha_scratch);
    }
}

fn with_test_ring(run: impl FnOnce(u64)) {
    let _guard = tests::PER_CPU_TEST_LOCK.lock();
    drain_staging_to_disposable_ring();
    assert_eq!(PENDING_CPU_MASK.load(Ordering::Acquire), 0);
    struct Restore {
        ring: Option<AuditRing>,
        authorizer: Option<SnapshotAuthorizer>,
        active: bool,
        initialized: bool,
        enabled: bool,
        shard: UidShard,
        seccomp_shard: UidShard,
        mode: u8,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            drain_staging_to_disposable_ring();
            SYSCALL_AUDIT_MODE.store(self.mode, Ordering::SeqCst);
            AUDIT_ACTIVE.store(self.active, Ordering::SeqCst);
            AUDIT_ENABLED.store(self.enabled, Ordering::SeqCst);
            AUDIT_INITIALIZED.store(self.initialized, Ordering::SeqCst);
            *SNAPSHOT_AUTHORIZER.lock() = self.authorizer;
            *AUDIT_RING.lock() = self.ring.take();
            *SYSCALL_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock() = self.shard;
            *SECCOMP_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock() = self.seccomp_shard;
        }
    }
    let mut ring = AuditRing::with_capacity(64).unwrap();
    ring.set_key(&KEY).unwrap();
    let _restore = Restore {
        ring: AUDIT_RING.lock().replace(ring),
        mode: SYSCALL_AUDIT_MODE.load(Ordering::SeqCst),
        authorizer: SNAPSHOT_AUTHORIZER.lock().replace(|| Ok(())),
        active: AUDIT_ACTIVE.swap(true, Ordering::SeqCst),
        enabled: AUDIT_ENABLED.swap(true, Ordering::SeqCst),
        initialized: AUDIT_INITIALIZED.swap(true, Ordering::SeqCst),
        shard: core::mem::replace(
            &mut *SYSCALL_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock(),
            [None; UID_WAYS],
        ),
        seccomp_shard: core::mem::replace(
            &mut *SECCOMP_BUCKETS[ACTOR.uid as usize % UID_SHARDS].lock(),
            [None; UID_WAYS],
        ),
    };
    run(stats().unwrap().suppressed_syscalls);
    drain_staging_to_disposable_ring();
    assert_eq!(PENDING_CPU_MASK.load(Ordering::Acquire), 0);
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
        let after_stats = stats().unwrap();
        assert_eq!(after_stats.buffered_events, 0);
        // Distinct counter semantics: total_emitted() counts every admitted
        // call, whereas AuditStats::total_events counts finalized chain IDs.
        assert_eq!(after_stats.total_events, 59);
        assert_eq!(total_emitted() - emitted, 10_002);
    });
}

#[test]
fn signal_zero_uses_the_same_budget_for_every_target() {
    with_test_ring(|baseline| {
        // PID 42 can name a different process in the caller's PID namespace.
        // The API supplies no PID namespace. Simulate the numeric collision
        // both with and without a separate user namespace across all six
        // signal-sending syscalls (kill, rt_sigqueueinfo, tkill, tgkill,
        // rt_tgsigqueueinfo, pidfd_send_signal).
        let probes = [
            (62, [42, 0, 0], 0),
            (62, [42, 0, 0], 7),
            (62, [u64::MAX, 0, 0], 7), // broadcast
            (62, [0, 0, 0], 7),        // process group
            (62, [43, 0, 0], 7),
            (129, [42, 0, 0], 7),  // rt_sigqueueinfo
            (200, [42, 0, 0], 7),  // tkill
            (234, [42, 42, 0], 7), // tgkill
            (234, [42, 43, 0], 7),
            (297, [42, 42, 0], 7), // rt_tgsigqueueinfo
            (424, [3, 0, 0], 7),   // pidfd_send_signal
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
            assert_eq!(event.arg_count, if matches!(nr, 234 | 297) { 4 } else { 3 });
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
    for (nr, signal_index) in [(62, 1), (129, 1), (200, 1), (234, 2), (297, 2), (424, 1)] {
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
        // Shrinking to UID_BURST (32) restores the 1/8 protected reserve (4 slots)
        // by evicting 4 leading routine records, leaving 28 routine records.
        // The next routine arrival evicts 1 more leading routine record (total 5),
        // the repeat is coalesced without touching ring losses, and the immediate
        // denial lands in the reserved headroom with zero additional eviction.
        set_backlog_limit(UID_BURST as usize, MAX_CAPACITY).unwrap();
        syscall(&[1, 77], AuditOutcome::Success, 0, 1 + REFILL_MS);
        // A second token is available, so only coalescing can reject this repeat.
        syscall(&[1, 77], AuditOutcome::Success, 0, 1 + 2 * REFILL_MS);
        syscall(&[1, 77], AuditOutcome::Denied, -13, 2 + 2 * REFILL_MS);
        let next = export(batch.next_cursor, 2).unwrap();
        assert_eq!(next.batch_first_prev_hash, batch.tail_hash);
        assert_eq!(next.events.len(), 2);
        assert_eq!(next.events[0].dropped, 5);
        assert_eq!(next.events[1].dropped, 0);
        let snap = snapshot().unwrap();
        assert_eq!(snap.dropped, 5);
        assert!(verify_chain_hmac(&snap.events, &KEY));
        let counters = stats().unwrap();
        assert_eq!(counters.dropped_events, 5);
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
    let make_event = |uid: u32, arg1: u64, ts: u64| {
        PendingAuditEvent::from_parts(
            ts,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(ACTOR.pid, uid, ACTOR.gid, None),
            AuditObject::None,
            &[39, arg1],
            0,
        )
    };
    // Fill every way with distinct active UIDs, then drain UID 0's burst completely
    // using distinct arguments so repeat coalescing never masks token accounting.
    for i in 0..UID_WAYS {
        assert!(admit_in_shard(&mut shard, make_event(i as u32, 0, 1)));
    }
    for seq in 1..UID_BURST {
        assert!(admit_in_shard(&mut shard, make_event(0, seq, 1)));
    }
    let before = shard[0].expect("uid 0 bucket");
    assert_eq!(before.last.uid, 0);
    assert_eq!(before.tokens, 0);
    assert_eq!(before.refill_ms, 1);

    // Saturated shard must shed a colliding new UID without evicting or
    // resetting UID 0's exhausted bucket.
    assert!(!admit_in_shard(
        &mut shard,
        make_event(UID_WAYS as u32, 0, 1)
    ));
    let after = shard[0].expect("uid 0 bucket retained");
    assert_eq!(after.last.uid, 0);
    assert_eq!(after.tokens, 0);
    assert_eq!(after.refill_ms, 1);

    // Distinct argument still fails solely due to token exhaustion (not repeat coalescing).
    assert!(!admit_in_shard(&mut shard, make_event(0, 999, 1)));
    // After one refill interval, a repeat is still coalesced while a distinct arg succeeds.
    assert!(!admit_in_shard(
        &mut shard,
        make_event(0, UID_BURST - 1, 1 + REFILL_MS)
    ));
    assert!(admit_in_shard(
        &mut shard,
        make_event(0, 1000, 1 + REFILL_MS)
    ));

    // Once entries are fully idle/replenished, a new UID can reuse a slot.
    assert!(admit_in_shard(
        &mut shard,
        make_event(UID_WAYS as u32, 0, 1 + REFILL_MS * (UID_BURST + 1))
    ));

    // Empty slots must always be preferred over evicting an expired idle UID.
    let mut pref_shard = [None; UID_WAYS];
    pref_shard[0] = Some(SyscallBucket {
        tokens: UID_BURST - 1,
        refill_ms: 1,
        last: make_event(10, 0, 1),
    });
    assert!(admit_in_shard(
        &mut pref_shard,
        make_event(20, 0, 1 + REFILL_MS * UID_BURST)
    ));
    assert_eq!(pref_shard[0].unwrap().last.uid, 10);
    assert_eq!(pref_shard[1].unwrap().last.uid, 20);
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

#[test]
fn resize_shrink_restores_routine_reserve_and_preserves_protected_head() {
    let routine = AuditEvent::new(
        1,
        AuditKind::Syscall,
        AuditOutcome::Success,
        ACTOR,
        AuditObject::None,
        &[62, 99, 0],
        0,
    );
    let protected = AuditEvent::new(
        2,
        AuditKind::Security,
        AuditOutcome::Denied,
        ACTOR,
        AuditObject::None,
        &[AuditSecurityClass::Lsm as u64],
        -13,
    );

    // 1. All-routine shrink from 64 (32 routine) to 32 (max_routine = 28) trims
    //    4 leading routine records so 4 reserve slots are immediately free.
    let mut ring = AuditRing::with_capacity(64).unwrap();
    ring.set_key(&KEY).unwrap();
    for _ in 0..32 {
        ring.push(routine);
    }
    assert_eq!(ring.len, 32);
    assert_eq!(ring.routine_len, 32);
    ring.resize_with(prepare_backlog_buffer(32, MAX_CAPACITY).unwrap().0.buf);
    assert_eq!(ring.len, 28);
    assert_eq!(ring.routine_len, 28);
    assert_eq!(ring.dropped_total, 4);
    assert_eq!(ring.buf[0].unwrap().id, 4);
    ring.push(protected);
    assert_eq!(ring.len, 29);
    assert_eq!(ring.routine_len, 28);
    assert_eq!(ring.buf[28].unwrap().dropped, 4);

    // 2. Mixed shrink whose retained suffix starts with a protected record
    //    must never evict that protected head solely to reduce routine_len;
    //    incoming routine arrivals drop until the protected head advances, and
    //    once routine records return to the head, reserve_slot heals routine_len.
    let mut mixed = AuditRing::with_capacity(32).unwrap();
    mixed.set_key(&KEY).unwrap();
    mixed.push(protected); // id 0
    for _ in 0..15 {
        mixed.push(routine); // id 1..=15
    }
    assert_eq!(mixed.len, 16);
    assert_eq!(mixed.routine_len, 15);
    mixed.resize_with(prepare_backlog_buffer(16, MAX_CAPACITY).unwrap().0.buf);
    // Protected head at index 0 pins the 15 following routine records (max_routine = 14).
    assert_eq!(mixed.len, 16);
    assert_eq!(mixed.routine_len, 15);
    assert_eq!(mixed.buf[0].unwrap().id, 0);
    assert_eq!(mixed.dropped_total, 0);
    // Routine arrival sees protected head and is dropped without mutating the ring.
    let tail_before = mixed.tail_hash();
    mixed.push(routine);
    assert_eq!(mixed.tail_hash(), tail_before);
    assert_eq!(mixed.len, 16);
    assert_eq!(mixed.buf[0].unwrap().id, 0);
    assert_eq!(mixed.dropped_total, 1);
    // Protected arrival advances FIFO (evicting id 0), leaving routine head with routine_len=15.
    mixed.push(protected);
    assert_eq!(mixed.len, 16);
    assert_eq!(mixed.routine_len, 15);
    assert_eq!(mixed.buf[mixed.head].unwrap().id, 1);
    // Next routine arrival evicts 2 leading routine records (ids 1 & 2) so routine_len
    // heals back to max_routine (14) while preserving chain continuity.
    mixed.push(routine);
    assert_eq!(mixed.routine_len, 14);
    assert_eq!(mixed.len, 15);
    assert_eq!(mixed.buf[mixed.head].unwrap().id, 3);
    let mut drained = Vec::with_capacity(16);
    mixed.drain_into(&mut drained).unwrap();
    assert_eq!(drained.len(), 15);
    assert!(verify_chain_hmac(&drained, &KEY));
}

#[test]
fn uninitialized_backlog_install_fails_closed_and_storage_bounds_match() {
    let _guard = tests::PER_CPU_TEST_LOCK.lock();
    let prev = AUDIT_RING.lock().take();
    struct RestoreRing(Option<AuditRing>);
    impl Drop for RestoreRing {
        fn drop(&mut self) {
            *AUDIT_RING.lock() = self.0.take();
        }
    }
    let _restore = RestoreRing(prev);

    assert_eq!(
        set_backlog_limit(64, MAX_CAPACITY),
        Err(AuditError::Uninitialized)
    );
    assert_eq!(ring_storage_bytes(0), 0);
    assert_eq!(ring_storage_bytes(DEFAULT_CAPACITY), 64 * 1024);
    assert_eq!(ring_allocator_charge_bytes(0), 0);
    assert_eq!(ring_allocator_charge_bytes(1), 256);
    assert_eq!(ring_allocator_charge_bytes(8), 2016);
    assert_eq!(ring_allocator_charge_bytes(9), 2016);
    assert_eq!(ring_allocator_charge_bytes(10), 4032);
    assert_eq!(ring_allocator_charge_bytes(16), 4032);
    assert_eq!(ring_allocator_charge_bytes(18), 4032);
    assert_eq!(ring_allocator_charge_bytes(19), 8192);
    assert_eq!(ring_allocator_charge_bytes(160), 36_864);
    assert_eq!(ring_allocator_charge_bytes(224), 49_152);
    assert_eq!(ring_allocator_charge_bytes(288), 65_536);
    assert_eq!(max_capacity_for_bytes(0), 0);
    assert_eq!(max_capacity_for_bytes(4095), 0);
    assert_eq!(
        max_capacity_for_bytes(4096),
        4096 / core::mem::size_of::<Option<AuditEvent>>()
    );
    assert!(ring_storage_bytes(max_capacity_for_bytes(4096)) <= 4096);
    assert!(max_capacity_for_bytes(64 * 1024) >= DEFAULT_CAPACITY);
    assert!(ring_storage_bytes(max_capacity_for_bytes(64 * 1024)) <= 64 * 1024);
    assert_eq!(max_capacity_for_bytes(1728 * 1024), MAX_CAPACITY);
    assert_eq!(max_capacity_for_bytes(usize::MAX), MAX_CAPACITY);
}

#[test]
fn drain_into_checked_distinguishes_resize_contention_from_corruption() {
    let mut ring = AuditRing::with_capacity(8).unwrap();
    ring.set_key(&KEY).unwrap();
    let ev = AuditEvent::new(
        10,
        AuditKind::Security,
        AuditOutcome::Denied,
        ACTOR,
        AuditObject::None,
        &[AuditSecurityClass::Lsm as u64],
        -13,
    );
    for _ in 0..4 {
        ring.push(ev);
    }
    ring.record_loss(3);

    // Insufficient caller capacity (simulating concurrent ring growth) reports
    // Contended without draining records or resetting dropped_since_snapshot.
    let mut too_small = Vec::with_capacity(2);
    assert_eq!(
        ring.drain_into_checked(&mut too_small),
        Err(AuditError::Contended)
    );
    assert!(too_small.is_empty());
    assert_eq!(ring.len, 4);
    assert_eq!(ring.dropped_since_snapshot, 3);

    // Non-empty destination reports CorruptState without mutating ring state.
    let mut non_empty = Vec::with_capacity(8);
    non_empty.push(ev);
    assert_eq!(
        ring.drain_into_checked(&mut non_empty),
        Err(AuditError::CorruptState)
    );
    assert_eq!(ring.len, 4);
    assert_eq!(ring.dropped_since_snapshot, 3);

    // Structural hole in the dense range reports CorruptState without draining.
    let saved = ring.buf[2].take();
    let mut full_cap = Vec::with_capacity(8);
    assert_eq!(
        ring.drain_into_checked(&mut full_cap),
        Err(AuditError::CorruptState)
    );
    assert!(full_cap.is_empty());
    assert_eq!(ring.len, 4);
    assert_eq!(ring.dropped_since_snapshot, 3);

    // Restoring the slot allows a clean drain returning all 4 events and 3 losses.
    ring.buf[2] = saved;
    let meta = ring.drain_into_checked(&mut full_cap).unwrap();
    assert_eq!(full_cap.len(), 4);
    assert_eq!(meta.dropped, 3);
    assert_eq!(ring.len, 0);
    assert_eq!(ring.dropped_since_snapshot, 0);
    assert!(verify_chain_hmac(&full_cap, &KEY));
}

#[test]
fn audit_syscall_macro_prepends_syscall_number_for_classification() {
    with_test_ring(|baseline| {
        // kill(42, 0) via macro must populate args[0] = 62, args[1] = 42, args[2] = 0
        // and be classified as a routine zero-signal probe.
        audit_syscall!(AuditOutcome::Success, ACTOR, 62u64, &[42, 0], 0, 50);
        audit_syscall!(AuditOutcome::Success, ACTOR, 62u64, &[42, 0], 0, 51);
        let batch = export(0, 16).unwrap();
        assert_eq!(batch.events.len(), 1);
        assert_eq!(batch.events[0].args[..3], [62, 42, 0]);
        assert_eq!(batch.events[0].arg_count, 3);
        assert!(batch.events[0].is_routine());
        assert_eq!(stats().unwrap().suppressed_syscalls - baseline, 1);
        assert!(verify_chain_hmac(&batch.events, &KEY));
    });
}

#[test]
fn seccomp_non_fatal_is_staged_and_rate_limited_per_uid_while_kill_commits_directly() {
    with_test_ring(|_| {
        let base_suppressed = stats().unwrap().suppressed_seccomp;
        let victim = AuditSubject::new(99, ACTOR.uid + 1, ACTOR.uid + 1, None);
        let prev_victim_shard = core::mem::replace(
            &mut *SECCOMP_BUCKETS[victim.uid as usize % UID_SHARDS].lock(),
            [None; UID_WAYS],
        );

        // 1. 10,000 identical ERRNO seccomp alerts from ACTOR at t=100 must coalesce/throttle
        //    to 1 staged record, keeping the global ring untouched until drain/export.
        for _ in 0..10_000 {
            emit_seccomp_violation(ACTOR, 39, 77, AuditSeccompAction::Errno, 1, 100).unwrap();
        }
        assert_ne!(
            PENDING_CPU_MASK.load(Ordering::Acquire),
            0,
            "non-fatal seccomp event must stage per-CPU instead of hitting AUDIT_RING directly"
        );
        assert_eq!(stats().unwrap().suppressed_seccomp - base_suppressed, 9_999);

        // 2. Distinct syscalls from the same UID at the same timestamp are still capped by
        //    the UID token bucket (UID_BURST = 32, 1 already spent -> 31 more admitted).
        for nr in 100u64..200 {
            emit_seccomp_violation(ACTOR, nr, 77, AuditSeccompAction::Log, 0, 100).unwrap();
        }
        assert_eq!(
            stats().unwrap().suppressed_seccomp - base_suppressed,
            9_999 + (100 - (UID_BURST - 1))
        );

        // 3. Another UID's non-fatal seccomp event is not starved by ACTOR's flood.
        emit_seccomp_violation(victim, 39, 88, AuditSeccompAction::Errno, 1, 100).unwrap();

        // 4. Fatal Kill verdicts bypass both rate-limiting and per-CPU staging.
        let sup_before_kills = stats().unwrap().suppressed_seccomp;
        for _ in 0..5 {
            emit_seccomp_violation(ACTOR, 59, 99, AuditSeccompAction::Kill, 9, 100).unwrap();
        }
        assert_eq!(
            PENDING_CPU_MASK.load(Ordering::Acquire),
            0,
            "Kill commits directly and drains pending staged events"
        );
        assert_eq!(stats().unwrap().suppressed_seccomp, sup_before_kills);

        let batch = export(0, 64).unwrap();
        assert_eq!(
            batch.events.len(),
            (UID_BURST as usize) + 1 + 5,
            "expected UID_BURST (ACTOR) + 1 (victim) + 5 (Kill) records"
        );
        assert!(verify_chain_hmac(&batch.events, &KEY));

        *SECCOMP_BUCKETS[victim.uid as usize % UID_SHARDS].lock() = prev_victim_shard;
    });
}
