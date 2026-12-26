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
    assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid), 0);
    assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid), 0);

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
    assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid), 41);
    flush_fan
        .apply_mark(FAN_MARK_FLUSH, 0, 0, 0, 0)
        .expect("flush inode marks");
    assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid), 1);
    assert_eq!(flush_fan.inner.lock().marks.len(), 1);
    flush_fan
        .apply_mark(FAN_MARK_FLUSH | FAN_MARK_MOUNT, 0, 0, 0, 0)
        .expect("flush mount marks");
    assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid), 0);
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
