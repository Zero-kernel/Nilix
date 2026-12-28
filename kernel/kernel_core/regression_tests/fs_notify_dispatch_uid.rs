// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for zero-allocation chunked `fs_notify` dispatch/teardown
//! beyond `DISPATCH_CHUNK` and canonical host-UID quota resolution across
//! credential contention and `unshare(CLONE_NEWUSER)` (PR #674 / #444).

extern crate std;

use super::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use std::vec::Vec;

#[test]
fn fs_notify_zero_alloc_dispatch_and_teardown_exceeding_inline_chunk() {
    mm::publish_heap_budgets();

    let uid = 51_444u32;
    let fs_id = 0x444_001u64;
    let mount_id = 444u64;
    let target_ino = 1001u64;
    let parent_ino = 1000u64;
    let total = DISPATCH_CHUNK + 4; // 20 > 16 to exercise multi-chunk pagination + dedup

    let mut in_ids = Vec::with_capacity(total);
    let mut fan_ids = Vec::with_capacity(total);

    for idx in 0..total {
        let in_id = create_inotify_for_host_uid(IN_NONBLOCK, uid).expect("create inotify");
        let inst = get_inotify(in_id).expect("get inotify");
        // Watch both target_ino and (for even indices) parent_ino to exercise
        // 2-way sorted range merge deduplication across chunk boundaries.
        let _ = inst
            .add_watch(fs_id, target_ino, IN_MODIFY | IN_DELETE_SELF)
            .expect("add target watch");
        if idx % 2 == 0 {
            let _ = inst
                .add_watch(fs_id, parent_ino, IN_MODIFY)
                .expect("add parent watch");
        }
        in_ids.push(in_id);

        let fan_id = create_fanotify_for_host_uid(
            FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
            0,
            false,
            uid,
        )
        .expect("create fanotify");
        let fan = get_fanotify(fan_id).expect("get fanotify");
        // Mark inode + (for multiples of 3) mount + (for multiples of 5) fs
        // to exercise 3-way sorted range merge deduplication across chunks.
        fan.apply_mark(FAN_MARK_ADD, FAN_MODIFY, fs_id, mount_id, target_ino)
            .expect("add fan inode mark");
        if idx % 3 == 0 {
            fan.apply_mark(
                FAN_MARK_ADD | FAN_MARK_MOUNT,
                FAN_MODIFY,
                fs_id,
                mount_id,
                target_ino,
            )
            .expect("add fan mount mark");
        }
        if idx % 5 == 0 {
            fan.apply_mark(
                FAN_MARK_ADD | FAN_MARK_FILESYSTEM,
                FAN_MODIFY,
                fs_id,
                mount_id,
                target_ino,
            )
            .expect("add fan fs mark");
        }
        fan_ids.push(fan_id);
    }

    // Dispatch one VFS event matching both target_ino and parent_ino.
    emit_vfs_event_with_object(
        fs_id,
        mount_id,
        target_ino,
        Some(parent_ino),
        IN_MODIFY,
        0,
        Some("file.txt"),
        None,
    );

    // Every inotify instance must receive the expected event count (2 for even
    // indices watching both target+parent, 1 for odd indices watching target only).
    for (idx, &in_id) in in_ids.iter().enumerate() {
        let inst = get_inotify(in_id).expect("get inotify");
        let mut count = 0usize;
        let _ = inst
            .read_with_commit(512, |buf| {
                let mut off = 0usize;
                while off + INOTIFY_EVENT_HDR_SIZE <= buf.len() {
                    let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                    let name_len =
                        u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                    assert_eq!(mask, IN_MODIFY);
                    count += 1;
                    off += INOTIFY_EVENT_HDR_SIZE + name_len;
                }
                Ok(())
            })
            .expect("read inotify");
        let expected = if idx % 2 == 0 { 2 } else { 1 };
        assert_eq!(
            count, expected,
            "inotify instance {idx} dropped or duplicated events across chunk boundary"
        );
    }

    // Every fanotify instance must receive EXACTLY ONE deduplicated event
    // even when matching inode + mount + filesystem marks simultaneously.
    for (idx, &fan_id) in fan_ids.iter().enumerate() {
        let fan = get_fanotify(fan_id).expect("get fanotify");
        let mut count = 0usize;
        let _ = fan
            .read_with_commit(512, |buf| {
                let mut off = 0usize;
                while off + FANOTIFY_FID_RECORD_SIZE <= buf.len() {
                    let mask = u64::from_ne_bytes(buf[off + 8..off + 16].try_into().unwrap());
                    assert_eq!(mask, FAN_MODIFY);
                    count += 1;
                    off += FANOTIFY_FID_RECORD_SIZE;
                }
                Ok(())
            })
            .expect("read fanotify");
        assert_eq!(
            count, 1,
            "fanotify instance {idx} dropped or duplicated event across 3-way chunk merge"
        );
    }

    // Inode destruction must retire ALL 20 inotify target watches and ALL 20
    // fanotify inode marks across chunk boundaries without leaking any entry.
    notify_inode_destroyed(fs_id, target_ino);

    {
        let idx = FS_NOTIFY_INDEX.read();
        assert_eq!(
            idx.max_inotify_id(fs_id, target_ino, None),
            None,
            "all inotify watches on destroyed inode must be retired"
        );
        assert_eq!(
            idx.max_fanotify_id(fs_id, 0, target_ino, false),
            None,
            "all fanotify inode marks on destroyed inode must be retired"
        );
    }

    for &in_id in &in_ids {
        close_inotify(in_id);
    }
    for &fan_id in &fan_ids {
        close_fanotify(fan_id);
    }
    assert_eq!(inotify_uid_watch_count(uid), 0);
    assert_eq!(fanotify_uid_mark_count(uid), 0);

    // Exercise multi-batch (>32) zero-allocation FAN_MARK_FLUSH with a
    // non-matching mount mark present and verify scope isolation + clean uncharge.
    let flush_id = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
        0,
        false,
        uid,
    )
    .expect("create flush fanotify");
    let flush_fan = get_fanotify(flush_id).expect("get flush fanotify");
    flush_fan
        .apply_mark(
            FAN_MARK_ADD | FAN_MARK_MOUNT,
            FAN_MODIFY,
            fs_id,
            mount_id,
            0,
        )
        .expect("add mount mark");
    for ino in 2000u64..2040u64 {
        flush_fan
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, fs_id, 0, ino)
            .expect("add flush mark");
    }
    assert_eq!(fanotify_uid_mark_count(uid), 41);
    flush_fan
        .apply_mark(FAN_MARK_FLUSH, 0, 0, 0, 0)
        .expect("flush inode marks");
    assert_eq!(fanotify_uid_mark_count(uid), 1);
    assert_eq!(flush_fan.inner.lock().marks.len(), 1);
    flush_fan
        .apply_mark(FAN_MARK_FLUSH | FAN_MARK_MOUNT, 0, 0, 0, 0)
        .expect("flush mount marks");
    assert_eq!(fanotify_uid_mark_count(uid), 0);
    assert!(flush_fan.inner.lock().marks.is_empty());
    drop(flush_fan);
    close_fanotify(flush_id);
}

#[test]
fn fs_notify_host_uid_blocks_on_cred_writer_and_preserves_unshared_origin() {
    mm::publish_heap_budgets();

    let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
    let child_uns =
        crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_uns)).expect("child uns");

    let proc_arc = crate::process::Process::try_new_pcb(
        44421,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fsnotify-uid-quota", ""),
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

#[test]
fn fanotify_real_pcb_reader_ns_exit_survival_and_pcb_contention() {
    use crate::pid_namespace::{
        assign_pid_chain, detach_pid_chain, PidNamespace, ROOT_PID_NAMESPACE,
    };

    mm::publish_heap_budgets();

    let child_ns = PidNamespace::new_child(Arc::clone(&ROOT_PID_NAMESPACE)).expect("child pid ns");
    let sibling_ns =
        PidNamespace::new_child(Arc::clone(&ROOT_PID_NAMESPACE)).expect("sibling pid ns");

    let leader_global = 44_501usize;
    let worker_global = 44_502usize;
    let root_reader_global = 44_503usize;
    let sibling_reader_global = 44_504usize;

    let leader_chain =
        assign_pid_chain(Arc::clone(&child_ns), leader_global).expect("leader chain");
    let worker_chain =
        assign_pid_chain(Arc::clone(&child_ns), worker_global).expect("worker chain");
    let root_reader_chain =
        assign_pid_chain(Arc::clone(&ROOT_PID_NAMESPACE), root_reader_global).expect("root chain");
    let sibling_reader_chain =
        assign_pid_chain(Arc::clone(&sibling_ns), sibling_reader_global).expect("sibling chain");

    let leader_local = child_ns.lookup_ns_pid(leader_global).expect("leader local") as i32;
    let worker_local = child_ns.lookup_ns_pid(worker_global).expect("worker local") as i32;

    let leader_proc = crate::process::Process::try_new_pcb(
        leader_global,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fan-leader", ""),
        120,
    )
    .expect("leader pcb");
    let worker_proc = crate::process::Process::try_new_pcb(
        worker_global,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fan-worker", ""),
        120,
    )
    .expect("worker pcb");
    let root_reader_proc = crate::process::Process::try_new_pcb(
        root_reader_global,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fan-root-reader", ""),
        120,
    )
    .expect("root reader pcb");
    let sibling_reader_proc = crate::process::Process::try_new_pcb(
        sibling_reader_global,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fan-sib-reader", ""),
        120,
    )
    .expect("sibling reader pcb");

    let shared_group = {
        let mut p = leader_proc.lock();
        p.pid_ns_chain = leader_chain;
        Arc::clone(&p.thread_group)
    };
    {
        let mut p = worker_proc.lock();
        p.tgid = leader_global;
        p.thread_group = Arc::clone(&shared_group);
        p.pid_ns_chain = worker_chain;
    }
    root_reader_proc.lock().pid_ns_chain = root_reader_chain;
    sibling_reader_proc.lock().pid_ns_chain = sibling_reader_chain;

    // 1. Capture live worker emitter via production FanotifyEmitter::from_process.
    let worker_emitter =
        FanotifyEmitter::from_process(&worker_proc, worker_global).expect("worker emitter");

    // 2. Enqueue events into privileged TGID and TID groups, plus unprivileged group.
    let uid = 51_445u32;
    let tgid_id = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
        0,
        false,
        uid,
    )
    .expect("tgid group");
    let tid_id = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_TID | FAN_NONBLOCK,
        0,
        false,
        uid,
    )
    .expect("tid group");
    let unpriv_id = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
        0,
        true,
        uid,
    )
    .expect("unpriv group");

    let tgid_group = get_fanotify(tgid_id).expect("tgid inst");
    let tid_group = get_fanotify(tid_id).expect("tid inst");
    let unpriv_group = get_fanotify(unpriv_id).expect("unpriv inst");
    for g in [&tgid_group, &tid_group, &unpriv_group] {
        g.apply_mark(FAN_MARK_ADD, FAN_MODIFY, 88_445, 0, 77)
            .expect("mark");
    }

    assert!(tgid_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(tgid_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(tgid_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(tid_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(tid_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(unpriv_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));
    assert!(unpriv_group.handle_fs_event(88_445, 0, 77, FAN_MODIFY, Some(worker_emitter), None));

    // 3. Detach worker's PID chain BEFORE reading (simulating worker exit before read).
    let detached_worker_chain = core::mem::replace(
        &mut worker_proc.lock().pid_ns_chain,
        AdmittedVec::new(HeapClass::CoreProcess),
    );
    detach_pid_chain(&detached_worker_chain, worker_global);
    assert_eq!(child_ns.lookup_ns_pid(worker_global), None);

    let read_one_pid = |group: &FanotifyInstance, reader: &ProcessArc| -> i32 {
        let mut pid = None;
        group
            .read_with_commit_for_process(
                FANOTIFY_FID_RECORD_SIZE,
                true,
                Some(Arc::clone(reader)),
                |buf| {
                    pid = Some(i32::from_ne_bytes(buf[20..24].try_into().unwrap()));
                    Ok(())
                },
            )
            .expect("read event");
        pid.unwrap()
    };

    // TGID group read by same-ns leader, ancestor root reader, and sibling-ns reader.
    assert_eq!(read_one_pid(&tgid_group, &leader_proc), leader_local);
    assert_eq!(
        read_one_pid(&tgid_group, &root_reader_proc),
        leader_global as i32
    );
    assert_eq!(read_one_pid(&tgid_group, &sibling_reader_proc), 0);

    // TID group survives worker exit/detach and translates into reader's PID namespace.
    assert_eq!(read_one_pid(&tid_group, &leader_proc), worker_local);
    assert_eq!(
        read_one_pid(&tid_group, &root_reader_proc),
        worker_global as i32
    );

    // Unprivileged group reports own thread-group TGID to leader, 0 to unrelated root reader.
    assert_eq!(read_one_pid(&unpriv_group, &leader_proc), leader_local);
    assert_eq!(read_one_pid(&unpriv_group, &root_reader_proc), 0);

    // 4. Contention test: brief remote PCB hold resolves cleanly without dropping PID;
    // same-thread held PCB returns None cleanly without deadlocking.
    {
        let _self_hold = leader_proc.lock();
        assert!(FanotifyEmitter::from_process(&leader_proc, leader_global).is_none());
    }
    let locked = Arc::new(AtomicBool::new(false));
    let locked_bg = Arc::clone(&locked);
    let proc_bg = Arc::clone(&leader_proc);
    let holder = std::thread::spawn(move || {
        let _guard = proc_bg.lock();
        locked_bg.store(true, Ordering::Release);
        for _ in 0..64 {
            core::hint::spin_loop();
        }
    });
    while !locked.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    let captured = FanotifyEmitter::from_process(&leader_proc, leader_global);
    holder.join().expect("holder");
    assert!(
        captured.is_some(),
        "brief remote PCB contention must resolve instead of silently losing PID"
    );

    // Cleanup all PID namespace chains and fanotify instances.
    for (p, global) in [
        (&leader_proc, leader_global),
        (&root_reader_proc, root_reader_global),
        (&sibling_reader_proc, sibling_reader_global),
    ] {
        let chain = core::mem::replace(
            &mut p.lock().pid_ns_chain,
            AdmittedVec::new(HeapClass::CoreProcess),
        );
        detach_pid_chain(&chain, global);
    }
    close_fanotify(tgid_id);
    close_fanotify(tid_id);
    close_fanotify(unpriv_id);
}

#[test]
fn fanotify_fd_reservation_survives_unshare_files_and_exit_teardown() {
    mm::publish_heap_budgets();

    let proc_a = crate::process::Process::try_new_pcb(
        44_510,
        0,
        crate::process::ProcessNameSnapshot::from_parts("fan-res-a", ""),
        120,
    )
    .expect("proc_a");

    // Simulate CLONE_FILES sharing so `unshare_files_excluding` actually splits the table.
    let shared_files = {
        let p = proc_a.lock();
        p.files.lock().add_owner();
        Arc::clone(&p.files)
    };

    // 1. Reserve an FD slot, then unshare proc_a's files table before installing.
    let res_install = FdPublicationReservation::try_new(Arc::clone(&proc_a), true)
        .expect("reserve fd before unshare");
    let res_cancel = FdPublicationReservation::try_new(Arc::clone(&proc_a), false)
        .expect("reserve second fd before unshare");
    assert!(
        proc_a.lock().has_unmovable_fd_reservations(),
        "in-flight reservation must block cgroup migration"
    );
    let pinned_table = Arc::clone(res_install.files());
    let reserved_fd = res_install.fd();

    let unshared = proc_a
        .lock()
        .unshare_files_excluding(None)
        .expect("unshare files");
    assert!(unshared.is_some(), "shared files table must be replaced");
    assert!(
        !Arc::ptr_eq(&proc_a.lock().files, &shared_files),
        "proc_a must now point to the new unshared FilesTable"
    );
    assert!(
        !proc_a.lock().has_unmovable_fd_reservations(),
        "new unshared table with zero reservations allows cgroup migration"
    );

    // Same-table batch helper refuses to split a single read batch across the
    // newly unshared FilesTable.
    assert!(matches!(
        FdPublicationReservation::try_new_same_table(Arc::clone(&proc_a), &pinned_table, false),
        Err(SyscallError::EAGAIN)
    ));

    // Installing into the pinned original FilesTable succeeds without panicking,
    // and dropping the second reservation cancels cleanly on the original table.
    let fan_id = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
        0,
        true,
        51_446,
    )
    .expect("fanotify for fd");
    let desc = FileDescriptor::try_prepare(HeapClass::CoreProcess)
        .expect("prep desc")
        .finalize(crate::syscall::FanotifyFile::new_detached(fan_id));
    assert_eq!(res_install.install(desc).ok(), Some(reserved_fd));
    drop(res_cancel);
    assert_eq!(shared_files.lock().fd_reservations_charged_count, 0);

    // Clean up installed FD from `shared_files` outside the table lock.
    let cap_table = cap::CapTable::new();
    let removed = shared_files.lock().remove_fd(reserved_fd, &cap_table);
    drop(removed);

    // 2. Concurrent exit teardown (`owners == 0`) before install: `install` returns
    // `Err(desc)` cleanly without panicking and without double-uncharging.
    let res_after_exit = FdPublicationReservation::try_new(Arc::clone(&proc_a), false)
        .expect("reserve fd before exit");
    let proc_a_files = Arc::clone(&proc_a.lock().files);
    {
        let mut st = proc_a_files.lock();
        // Simulate last-owner exit teardown clearing all reservations.
        st.fd_reservations.fill(0);
        st.fd_cloexec_reservations.fill(0);
        st.fd_reservations_charged_count = 0;
        let _ = st.release_owner_for_test();
    }
    let fan_id2 = create_fanotify_for_host_uid(
        FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
        0,
        true,
        51_446,
    )
    .expect("fanotify2");
    let desc2 = FileDescriptor::try_prepare(HeapClass::CoreProcess)
        .expect("prep desc2")
        .finalize(crate::syscall::FanotifyFile::new_detached(fan_id2));
    let err_desc = res_after_exit
        .install(desc2)
        .expect_err("torn-down table must reject late install cleanly");
    drop(err_desc);

    // 3. New reservation *after* exit teardown (`owners == 0`) must be rejected
    // before acquiring any reservation slot or cgroup charge.
    assert!(matches!(
        FdPublicationReservation::try_new(Arc::clone(&proc_a), false),
        Err(SyscallError::EMFILE)
    ));
    assert_eq!(proc_a_files.lock().fd_reservations_charged_count, 0);
}
