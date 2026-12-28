// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zero-kernel Contributors

//! Isolated dispatch-boundary audit regression tests (#431 audit-3).
//!
//! Runs in a dedicated hosted integration binary so this test owns the global
//! `audit` ring and per-UID admission buckets with zero interference from
//! concurrent `kernel_core` unit tests.
#![cfg(feature = "host_harness")]

use audit::AuditOutcome;
use kernel_core::syscall::{host_test_audit_syscall_exit, SyscallError};

#[test]
fn audit_dispatch_boundary_signal_zero_probes_and_real_signals() {
    const TEST_UID: u32 = 431_735;
    const HIGH: u64 = 1u64 << 32;

    assert_eq!(audit::init(audit::DEFAULT_CAPACITY), Ok(()));
    audit::register_snapshot_authorizer(|| Ok(()));
    let cap = audit::set_backlog_limit(audit::DEFAULT_CAPACITY, audit::DEFAULT_CAPACITY)
        .expect("set default backlog limit");
    assert_eq!(cap, audit::DEFAULT_CAPACITY);
    let initial_snap = audit::snapshot().expect("drain clean initial ring");
    assert!(initial_snap.events.is_empty());

    let before = audit::export(0, 1000).expect("export before");
    let base_suppressed = audit::stats().expect("stats before").suppressed_syscalls;

    // 1. Repeat coalescing across all six signal-sending syscalls' zero-signal
    //    probes (including high-bit i32-zero aliases) at the dispatch boundary.
    let zero_probes: [(u64, [u64; 6], usize); 6] = [
        (62, [42, 0, 0xDEAD, 0, 0, 0], 1),           // kill
        (129, [42, HIGH, 0x1000, 0xBEEF, 0, 0], 1),  // rt_sigqueueinfo
        (200, [42, HIGH, 0xCAFE, 0, 0, 0], 1),       // tkill
        (234, [42, 42, 0, 0xFACE, 0, 0], 2),         // tgkill
        (297, [42, 42, HIGH, 0x1000, 0x9999, 0], 2), // rt_tgsigqueueinfo
        (424, [3, HIGH, 0, 0, 0x7777, 0], 1),        // pidfd_send_signal
    ];
    for (nr, args, _sig_idx) in zero_probes {
        assert!(audit::should_audit_syscall(nr, args[0], args[2], 0));
        for _ in 0..200 {
            host_test_audit_syscall_exit(nr, &args, 42, Some((TEST_UID, TEST_UID, 0)), &Ok(0));
        }
    }

    // 2. Exhaust the remainder of TEST_UID's 32-token burst using distinct
    //    targets so repeat coalescing cannot satisfy the throttle alone.
    for target in 100u64..200u64 {
        host_test_audit_syscall_exit(
            62,
            &[target, HIGH, 0, 0, 0, 0],
            42,
            Some((TEST_UID, TEST_UID, 0)),
            &Ok(0),
        );
    }

    // 3. Real signals and denials on the exact same exhausted UID bypass
    //    both token exhaustion and repeat coalescing at the dispatch boundary.
    for (nr, args, sig_idx) in zero_probes {
        let mut real_args = args;
        real_args[sig_idx] = HIGH | 9;
        host_test_audit_syscall_exit(nr, &real_args, 42, Some((TEST_UID, TEST_UID, 0)), &Ok(0));
        host_test_audit_syscall_exit(
            nr,
            &args,
            42,
            Some((TEST_UID, TEST_UID, 0)),
            &Err(SyscallError::EPERM),
        );
    }

    let after = audit::export(before.next_cursor, 1000).expect("export after");
    let after_suppressed = audit::stats().expect("stats after").suppressed_syscalls;
    // 6 * 199 coalesced repeats + (100 - 26) token-exhausted distinct probes = 1,268.
    assert_eq!(after_suppressed - base_suppressed, 6 * 199 + 74);
    assert_eq!(after.dropped_since_cursor, 0);

    let ours: Vec<_> = after
        .events
        .iter()
        .filter(|e| e.subject.uid == TEST_UID)
        .collect();
    // 32 admitted routine probes (6 initial + 26 distinct targets) + 6 real signals + 6 EPERM denials = 44.
    assert_eq!(ours.len(), 44);
    for (nr, _, sig_idx) in zero_probes {
        assert!(
            ours.iter().any(|e| {
                e.args[0] == nr
                    && e.outcome == AuditOutcome::Success
                    && e.args[sig_idx + 1] == (HIGH | 9)
            }),
            "real signal for syscall {nr} must bypass exhaustion"
        );
        assert!(
            ours.iter().any(|e| {
                e.args[0] == nr
                    && e.outcome == AuditOutcome::Denied
                    && e.errno == SyscallError::EPERM.as_i64() as i32
            }),
            "EPERM denial for syscall {nr} must bypass exhaustion"
        );
    }
}
