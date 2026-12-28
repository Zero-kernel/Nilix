// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests ensuring LSM denial audit subjects preserve explicit
//! host-mapped identity under PCB lock contention and fail closed to
//! `AuditSubject::UNKNOWN_ID` (never host root `0`) when unannotated and contended.

use super::*;

fn contended_resolver(_pid: ProcessId) -> Option<(u32, u32, u64)> {
    None
}

#[test]
fn lsm_audit_subject_prefers_explicit_host_ids_and_fails_closed_when_contended() {
    let prev = CTX_GET_AUDIT_SUBJECT.swap(
        contended_resolver as u64,
        core::sync::atomic::Ordering::AcqRel,
    );
    struct Restore(u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            CTX_GET_AUDIT_SUBJECT.store(self.0, core::sync::atomic::Ordering::Release);
        }
    }
    let _restore = Restore(prev);

    // 1. Explicit host-mapped audit IDs survive a contended resolver (e.g. `eventfd2`
    //    holding `proc.lock()` when `hook_task_cap_modify` denies allocation).
    let explicit = ProcessCtx::new(42, 42, 0, 0, 0, 0).with_audit_ids(1000, 1000, 99);
    let subj = audit_subject_from_process_ctx(&explicit);
    assert_eq!(subj.pid, 42);
    assert_eq!(subj.uid, 1000);
    assert_eq!(subj.gid, 1000);
    assert_eq!(subj.user_ns_id, 99);

    // 2. Unannotated ProcessCtx with local uid/gid 0 under a contended resolver
    //    MUST fail closed to UNKNOWN_ID rather than impersonating host root 0.
    let unannotated = ProcessCtx::new(43, 43, 0, 0, 0, 0);
    let subj_contended = audit_subject_from_process_ctx(&unannotated);
    assert_eq!(subj_contended.pid, 43);
    assert_eq!(subj_contended.uid, AuditSubject::UNKNOWN_ID);
    assert_eq!(subj_contended.gid, AuditSubject::UNKNOWN_ID);
    assert_ne!(subj_contended.uid, 0);
    assert_ne!(subj_contended.gid, 0);
}
