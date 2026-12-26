// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for per-UID epoll instance quota accounting across
//! credential write contention and `unshare(CLONE_NEWUSER)` (PR #673 / #442).

extern crate std;

use super::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn epoll_host_uid_blocks_on_cred_writer_and_preserves_unshared_origin() {
    mm::publish_heap_budgets();

    let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
    let child_uns =
        crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_uns)).expect("child uns");

    let proc_arc = crate::process::Process::try_new_pcb(
        44201,
        0,
        crate::process::ProcessNameSnapshot::from_parts("epoll-uid-quota", ""),
        120,
    )
    .expect("pcb");

    // 1. Unshared userns without uid_map must preserve inherited host UID 1000
    //    instead of diverting into the unmapped `u32::MAX` bucket.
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

    // 2. Under active credential write contention, `resolve_process_host_euid`
    //    must wait for the writer and observe the updated UID (2000), never
    //    falling back to `u32::MAX` via `try_read()`.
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
    let resolved = reader.join().expect("reader");
    assert_eq!(resolved, 2000);
}
