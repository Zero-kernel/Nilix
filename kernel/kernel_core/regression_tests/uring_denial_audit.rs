// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for `io_uring` permission-denial auditing, lock-order-safe
//! submitter credential capture, submission-time subject preservation, SQPOLL
//! credential refresh, and per-opcode syscall argument mapping (PR #625 / #431).

extern crate std;

use super::uring_wave4_tests::{make_test_io_uring_state, IO_URING_TEST_LOCK};
use super::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn uring_from_process_waits_for_cred_writer_instead_of_fabricating_65534() {
    let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _test_guard = IO_URING_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let proc_arc = crate::process::Process::try_new_pcb(
        4301,
        0,
        crate::process::ProcessNameSnapshot::from_parts("uring-cred-contend", ""),
        120,
    )
    .expect("pcb");
    let creds_arc = {
        let mut p = proc_arc.lock();
        p.tgid = 4301;
        let shared = Arc::new(crate::process::SharedCredentials::new(
            crate::process::Credentials::with_ids(1000, 1000, 1000, 1000),
        ));
        let _ = p.replace_credentials_arc(Arc::clone(&shared));
        shared
    };

    // Hold a credential write lock on a helper thread so `try_credentials_read()`
    // would fail under contention. `IoUringOwnerCtx::from_process` MUST block on
    // `begin_authorization()` and capture the true updated UID/GID (2000:2000),
    // never silently substituting 65534:65534.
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
                guard.egid = 2000;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("credential mutation");
    });

    while !writer_locked.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    // Hold `proc_arc.lock()` briefly while spawning the reader so the reader
    // reaches `from_process`'s initial PCB lock before we start the contention
    // dwell window, then verify `from_process` blocks behind the writer instead
    // of falling back to 65534:65534.
    let proc_gate = proc_arc.lock();
    let reader_entered = Arc::new(AtomicBool::new(false));
    let reader_done = Arc::new(AtomicBool::new(false));
    let proc_reader = Arc::clone(&proc_arc);
    let entered_flag = Arc::clone(&reader_entered);
    let done_flag = Arc::clone(&reader_done);
    let reader = std::thread::spawn(move || {
        entered_flag.store(true, Ordering::Release);
        let owner = IoUringOwnerCtx::from_process(4301, &proc_reader);
        done_flag.store(true, Ordering::Release);
        owner
    });

    while !reader_entered.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    drop(proc_gate);
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        !reader_done.load(Ordering::Acquire),
        "from_process must block behind the active credential writer instead of falling back"
    );
    drop(_release_guard);

    writer.join().expect("writer");
    let owner = reader.join().expect("reader");
    assert_eq!(owner.audit_tgid, 4301);
    assert_eq!(
        owner.audit_euid, 2000,
        "from_process must never fall back to fabricated 65534 on contention"
    );
    assert_eq!(
        owner.audit_egid, 2000,
        "from_process must never fall back to fabricated 65534 on contention"
    );
}

#[test]
fn uring_audit_preserves_submission_time_creds_and_refreshes_sqpoll_batch() {
    let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _test_guard = IO_URING_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let prev_mode = audit::syscall_audit_mode();
    let _ = audit::set_syscall_audit_mode(audit::SyscallAuditMode::SecurityRelevant);
    TEST_IO_URING_AUDIT_EVENTS.lock().clear();

    let proc_arc = crate::process::Process::try_new_pcb(
        4302,
        0,
        crate::process::ProcessNameSnapshot::from_parts("uring-cred-shift", ""),
        120,
    )
    .expect("pcb");
    {
        let mut p = proc_arc.lock();
        p.tgid = 4302;
        let _ = p.replace_credentials_arc(Arc::new(crate::process::SharedCredentials::new(
            crate::process::Credentials::with_ids(1500, 1500, 1500, 1500),
        )));
    }
    let submitted_owner = IoUringOwnerCtx::from_process(4302, &proc_arc);
    assert_eq!(submitted_owner.audit_euid, 1500);
    assert_eq!(submitted_owner.audit_egid, 1500);

    // Mutate process credentials AFTER submission snapshot (e.g. setuid(0)).
    {
        let mut p = proc_arc.lock();
        let _ = p.replace_credentials_arc(Arc::new(crate::process::SharedCredentials::new(
            crate::process::Credentials::with_ids(0, 0, 0, 0),
        )));
    }

    // 1. Completing an already-submitted operation MUST attribute the audit
    //    record to the submission-time snapshot (1500:1500), NOT 0:0.
    assert_eq!(
        resolve_io_uring_audit_subject(Some(&submitted_owner)),
        (4302, 1500, 1500, audit::AuditSubject::ROOT_USER_NS_ID)
    );

    // 2. Starting a new SQPOLL submission batch refreshes the subject to the
    //    process's current credentials (0:0) and persists it on the ring so a
    //    subsequent owner exit/exec does not revert to setup-time (1500:1500).
    let mut ring = make_test_io_uring_state(98_401, 8, 16);
    let _ = IO_URING_RINGS.lock().remove(&98_401);
    Arc::get_mut(&mut ring).expect("unique test ring").owner = Some(submitted_owner.clone());
    let refreshed_sqpoll = ring.refresh_sqpoll_owner().expect("sqpoll owner");
    assert_eq!(refreshed_sqpoll.audit_tgid, 4302);
    assert_eq!(refreshed_sqpoll.audit_euid, 0);
    assert_eq!(refreshed_sqpoll.audit_egid, 0);

    // Drop the owning process PCB (simulating exit); subsequent SQPOLL refresh
    // must retain the persisted 0:0 subject instead of reverting to 1500:1500.
    drop(proc_arc);
    let post_exit_sqpoll = ring.refresh_sqpoll_owner().expect("post-exit sqpoll owner");
    assert_eq!(post_exit_sqpoll.audit_tgid, 4302);
    assert_eq!(post_exit_sqpoll.audit_euid, 0);
    assert_eq!(post_exit_sqpoll.audit_egid, 0);

    let _ = audit::set_syscall_audit_mode(prev_mode);
}

#[test]
fn uring_openat_and_sqe_audit_args_match_linux_x86_64_registers() {
    let _test_guard = IO_URING_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let prev_mode = audit::syscall_audit_mode();
    let _ = audit::set_syscall_audit_mode(audit::SyscallAuditMode::SecurityRelevant);
    TEST_IO_URING_AUDIT_EVENTS.lock().clear();

    // OPENAT: dirfd=fd, pathname=addr, flags=op_flags (arg2!), mode=len (arg3!).
    let openat_sqe = IoUringSqe {
        opcode: IORING_OP_OPENAT,
        fd: AT_FDCWD,
        addr: 0x7000_4444,
        len: 0o600,
        op_flags: 0x241, // O_WRONLY | O_CREAT | O_TRUNC
        user_data: 0xb001,
        ..IoUringSqe::default()
    };
    let args = sqe_audit_args(&openat_sqe);
    assert_eq!(args[0], AT_FDCWD as i64 as u64);
    assert_eq!(args[1], 0x7000_4444);
    assert_eq!(
        args[2], 0x241,
        "OPENAT arg2 must carry open flags (sqe.op_flags), not mode"
    );
    assert_eq!(
        args[3], 0o600,
        "OPENAT arg3 must carry creation mode (sqe.len)"
    );

    // Verify FTRUNCATE maps `sqe.off` into arg1, and ACCEPT maps `sqe.op_flags` into arg3.
    let ftrunc_sqe = IoUringSqe {
        opcode: IORING_OP_FTRUNCATE,
        fd: 7,
        off: 4096,
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&ftrunc_sqe), [7, 4096, 0, 0, 0, 0]);

    let accept_sqe = IoUringSqe {
        opcode: IORING_OP_ACCEPT,
        fd: 9,
        addr: 0x1000,
        off: 0x2000,
        op_flags: 0x80800, // SOCK_NONBLOCK | SOCK_CLOEXEC
        ..IoUringSqe::default()
    };
    assert_eq!(
        sqe_audit_args(&accept_sqe),
        [9, 0x1000, 0x2000, 0x80800, 0, 0]
    );

    let sendmsg_sqe = IoUringSqe {
        opcode: IORING_OP_SENDMSG,
        fd: 11,
        addr: 0x3000,
        len: 99,          // unused by sendmsg; flags live in op_flags
        op_flags: 0x4000, // MSG_NOSIGNAL
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&sendmsg_sqe), [11, 0x3000, 0x4000, 0, 0, 0]);

    let statx_sqe = IoUringSqe {
        opcode: IORING_OP_STATX,
        fd: AT_FDCWD,
        addr: 0x4000,
        len: 0x07ff,      // STATX_BASIC_STATS (mask -> arg3)
        off: 0x5000,      // statxbuf -> arg4
        op_flags: 0x1000, // AT_EMPTY_PATH (flags -> arg2)
        ..IoUringSqe::default()
    };
    assert_eq!(
        sqe_audit_args(&statx_sqe),
        [AT_FDCWD as i64 as u64, 0x4000, 0x1000, 0x07ff, 0x5000, 0]
    );

    let shutdown_sqe = IoUringSqe {
        opcode: IORING_OP_SHUTDOWN,
        fd: 12,
        addr: 0xdead,
        len: 2, // SHUT_RDWR -> arg1
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&shutdown_sqe), [12, 2, 0, 0, 0, 0]);

    let madvise_sqe = IoUringSqe {
        opcode: IORING_OP_MADVISE,
        addr: 0x6000,
        len: 4096,
        op_flags: 4, // MADV_DONTNEED
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&madvise_sqe), [0x6000, 4096, 4, 0, 0, 0]);

    let sfr_sqe = IoUringSqe {
        opcode: IORING_OP_SYNC_FILE_RANGE,
        fd: 13,
        off: 8192,
        len: 4096,
        op_flags: 3, // SYNC_FILE_RANGE_WAIT_BEFORE | WRITE
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&sfr_sqe), [13, 8192, 4096, 3, 0, 0]);

    let splice_sqe = IoUringSqe {
        opcode: IORING_OP_SPLICE,
        fd: 21,           // fd_out
        splice_fd_in: 20, // fd_in
        addr: 1024,       // off_in
        off: 2048,        // off_out
        len: 512,
        op_flags: 1, // SPLICE_F_MOVE
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&splice_sqe), [20, 1024, 21, 2048, 512, 1]);

    let tee_sqe = IoUringSqe {
        opcode: IORING_OP_TEE,
        fd: 23,           // fd_out
        splice_fd_in: 22, // fd_in
        len: 256,
        op_flags: 2, // SPLICE_F_NONBLOCK
        ..IoUringSqe::default()
    };
    assert_eq!(sqe_audit_args(&tee_sqe), [22, 23, 256, 2, 0, 0]);

    let poll_add_sqe = IoUringSqe {
        opcode: IORING_OP_POLL_ADD,
        fd: 25,
        op_flags: 0x0001, // POLLIN
        len: 0x0002,      // distinct poll_add flags
        ..IoUringSqe::default()
    };
    assert_eq!(io_uring_opcode_to_syscall_nr(IORING_OP_POLL_ADD), Some(426));
    assert_eq!(sqe_audit_args(&poll_add_sqe), [25, 0x0001, 0x0002, 0, 0, 0]);

    // IOSQE_FIXED_FILE / SPLICE_F_FD_IN_FIXED requests encode registered-file
    // indices under AUDIT_FIXED_FILE_TAG (disjoint from all sign-extended i32
    // process FDs) while preserving the exact slot index and leaving args[5] clean.
    let fixed_read_sqe = IoUringSqe {
        opcode: IORING_OP_READ,
        flags: IOSQE_FIXED_FILE,
        fd: 2, // fixed file slot 2, NOT stderr!
        addr: 0x8000,
        len: 64,
        off: 0,
        ..IoUringSqe::default()
    };
    assert_eq!(
        sqe_audit_args(&fixed_read_sqe),
        [AUDIT_FIXED_FILE_TAG | 2, 0x8000, 64, 0, 0, 0]
    );
    let fixed_splice_sqe = IoUringSqe {
        opcode: IORING_OP_SPLICE,
        flags: IOSQE_FIXED_FILE,
        fd: 4,
        splice_fd_in: 3,
        len: 128,
        op_flags: 1u32 << 31, // SPLICE_F_FD_IN_FIXED
        ..IoUringSqe::default()
    };
    assert_eq!(
        sqe_audit_args(&fixed_splice_sqe),
        [
            AUDIT_FIXED_FILE_TAG | 3,
            0,
            AUDIT_FIXED_FILE_TAG | 4,
            0,
            128,
            1u64 << 31
        ]
    );

    // End-to-end: emit denied OPENAT and assert recorded event carries `op_flags` in args[2].
    let ring = make_test_io_uring_state(98_402, 8, 16);
    assert!(publish_sqe_cqe(
        &ring,
        &openat_sqe,
        SyscallError::EACCES as i32,
        0,
        false,
        None,
    ));
    let (raw_events, raw_len) = TEST_IO_URING_AUDIT_EVENTS.lock().take();
    assert_eq!(raw_len, 1);
    let ev = raw_events[0].expect("recorded OPENAT denial");
    assert_eq!(ev.syscall_nr, 257);
    assert_eq!(ev.outcome, audit::AuditOutcome::Denied);
    assert_eq!(ev.args[2], 0x241);
    assert_eq!(ev.args[3], 0o600);

    let _ = audit::set_syscall_audit_mode(prev_mode);
}
