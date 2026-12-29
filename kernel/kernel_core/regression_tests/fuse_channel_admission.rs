// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for FUSE channel Device-class admission, allocation-free
//! dequeue & EFAULT rollback under Device heap exhaustion, late replies to
//! non-node requests canceled during reply allocation, and explicit OOM error
//! reporting on legacy FORGET ring overflow (`kc-fs-syscalls-6` in #444).

use super::*;

fn exhaust_device_heap() -> mm::HeapReservation {
    let snap = mm::heap_class_snapshot(HeapClass::Device);
    let free = snap
        .capacity_bytes
        .saturating_sub(snap.committed_bytes)
        .saturating_sub(snap.reserved_bytes);
    try_reserve_heap(HeapClass::Device, free).expect("exhaust remaining Device heap")
}

#[test]
fn dequeue_and_efault_rollback_succeed_under_exhausted_device_heap() {
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    // 1. Even `FUSE_INIT` must survive EFAULT copyout rollback and subsequent
    //    read when Device heap is 100% exhausted right after `bind_mount`.
    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");

    let pressure = exhaust_device_heap();
    let mut init_buf = [0u8; 256];
    assert_eq!(
        ep.read_with_commit(&mut init_buf, true, &mut |_| Err(SyscallError::EFAULT)),
        Err(SyscallError::EFAULT)
    );
    let init_len = ep
        .read(&mut init_buf, true)
        .expect("FUSE_INIT read must succeed under exhausted Device heap");
    assert_eq!(init_len, FUSE_IN_HEADER_LEN + 64);
    assert_eq!(
        u32::from_le_bytes(init_buf[4..8].try_into().unwrap()),
        FUSE_INIT
    );
    let init_unique = u64::from_le_bytes(init_buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    assert_eq!(ep.write(&init_reply), Ok(init_reply.len()));
    drop(pressure);

    // 2. Admit multiple foreground requests and an async request, then exhaust
    //    100% of remaining Device heap; dequeuing and EFAULT rollback must all
    //    succeed with zero allocation (no ENOMEM deadlock).
    let req1 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_WRITE,
        42,
        0,
        0,
        0,
        &[0xAA; 1024],
        None,
        false,
        false,
    )
    .unwrap();
    let req2 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_WRITE,
        43,
        0,
        0,
        0,
        &[0xBB; 1024],
        None,
        false,
        false,
    )
    .unwrap();
    {
        let mut st = ch.inner.lock();
        st.queue_foreground(&req1).unwrap();
        st.queue_foreground(&req2).unwrap();
    }
    ch.enqueue_async(FUSE_DESTROY, FUSE_ROOT_ID, 0, 0, 0, &[0xCC; 64]);

    let pressure = exhaust_device_heap();
    let mut buf = [0u8; 2048];

    // EFAULT rollback on first foreground request under 100% Device OOM.
    assert_eq!(
        ep.read_with_commit(&mut buf, true, &mut |_| Err(SyscallError::EFAULT)),
        Err(SyscallError::EFAULT)
    );
    // Subsequent reads drain all three queued requests without ENOMEM.
    let n1 = ep.read(&mut buf, true).expect("read req1 under OOM");
    assert_eq!(n1, FUSE_IN_HEADER_LEN + 1024);
    assert_eq!(
        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        req1.unique
    );

    let n2 = ep.read(&mut buf, true).expect("read req2 under OOM");
    assert_eq!(n2, FUSE_IN_HEADER_LEN + 1024);
    assert_eq!(
        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        req2.unique
    );

    // EFAULT rollback on async request when pending_reqs is otherwise empty.
    assert_eq!(
        ep.read_with_commit(&mut buf, true, &mut |_| Err(SyscallError::EFAULT)),
        Err(SyscallError::EFAULT)
    );
    let n3 = ep.read(&mut buf, true).expect("read async req under OOM");
    assert_eq!(n3, FUSE_IN_HEADER_LEN + 64);
    assert_eq!(
        u32::from_le_bytes(buf[4..8].try_into().unwrap()),
        FUSE_DESTROY
    );

    drop(pressure);
    ch.abort();
}

#[test]
fn cancel_non_node_request_during_reply_allocation_accepts_late_reply() {
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");
    let mut buf = [0u8; 256];
    ep.read(&mut buf, true).unwrap();
    let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    ep.write(&init_reply).unwrap();

    // Non-node foreground request (`nodeid == 0`, no open_id/cancel_release):
    // canceling it while in-flight moves its unique ID from `in_flight` to `async_in_flight`.
    let req = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_STATFS,
        0,
        0,
        0,
        0,
        &[],
        None,
        false,
        false,
    )
    .unwrap();
    ch.inner.lock().queue_foreground(&req).unwrap();
    ep.read(&mut buf, true).unwrap();
    let unique = req.unique;

    let mut reply = [0u8; FUSE_OUT_HEADER_LEN + 80];
    let reply_len = reply.len() as u32;
    reply[0..4].copy_from_slice(&reply_len.to_le_bytes());
    reply[8..16].copy_from_slice(&unique.to_le_bytes());

    let baseline = mm::heap_class_snapshot(HeapClass::Device);
    let mut canceled_hook = || {
        ch.cancel_request(unique);
    };
    assert_eq!(
        ch.write_reply_with_hook(&reply, Some(&mut canceled_hook)),
        Ok(reply.len()),
        "late reply to request moved into async_in_flight during unlocked alloc must succeed"
    );
    // Async tracking slot must be cleared and the temporary reply buffer charge released.
    assert!(ch.inner.lock().async_in_flight.is_empty());
    assert!(ch.inner.lock().in_flight.is_empty());
    drop(req);
    assert!(mm::heap_class_snapshot(HeapClass::Device).committed_bytes <= baseline.committed_bytes);
}

#[test]
fn forget_overflow_reports_enomem_under_device_exhaustion_while_coalescing_succeeds() {
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");

    for i in 0..MAX_PENDING_FORGETS {
        ch.queue_forget(1000 + i as u64, 1)
            .expect("fill legacy forget ring");
    }

    let pressure = exhaust_device_heap();
    // Coalescing onto an already-queued node requires zero allocation and succeeds.
    assert_eq!(ch.queue_forget(1000, 5), Ok(()));
    // Distinct overflow node must explicitly report ENOMEM instead of silently dropping nlookup.
    assert_eq!(ch.queue_forget(42, 3), Err(SyscallError::ENOMEM));
    drop(pressure);

    // Once Device heap pressure lifts, overflow node allocation succeeds cleanly.
    assert_eq!(ch.queue_forget(42, 3), Ok(()));
    ch.abort();
}

#[test]
fn cancel_under_device_oom_preserves_pending_async_slots_and_late_reply() {
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");
    let mut buf = [0u8; 256];
    ep.read(&mut buf, true).unwrap();
    let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    ep.write(&init_reply).unwrap();

    // Queue a non-node foreground request and read it into `in_flight`.
    let fg = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_STATFS,
        0,
        0,
        0,
        0,
        &[],
        None,
        false,
        false,
    )
    .unwrap();
    ch.inner.lock().queue_foreground(&fg).unwrap();
    ep.read(&mut buf, true).unwrap();

    // Queue 8 async requests (filling a power-of-two capacity bucket in `async_in_flight`).
    for _ in 0..8 {
        ch.enqueue_async(FUSE_DESTROY, FUSE_ROOT_ID, 0, 0, 0, &[]);
    }

    // Exhaust Device heap, then cancel the non-node foreground request.
    // It must NOT steal a slot reserved for the 8 pending async requests AND
    // must still accept a late reply without returning ENOENT.
    let pressure = exhaust_device_heap();
    ch.cancel_request(fg.unique);
    for _ in 0..8 {
        assert_eq!(ep.read(&mut buf, true), Ok(FUSE_IN_HEADER_LEN));
    }
    let mut late = [0u8; FUSE_OUT_HEADER_LEN];
    let late_len = late.len() as u32;
    late[0..4].copy_from_slice(&late_len.to_le_bytes());
    late[8..16].copy_from_slice(&fg.unique.to_le_bytes());
    assert_eq!(ep.write(&late), Ok(late.len()));
    drop(pressure);
    ch.abort();
}

#[test]
fn early_async_reply_during_efault_copyout_does_not_requeue_or_panic() {
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");
    let mut buf = [0u8; 256];
    ep.read(&mut buf, true).unwrap();
    let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    ep.write(&init_reply).unwrap();

    ch.enqueue_async(FUSE_DESTROY, FUSE_ROOT_ID, 0, 0, 0, &[]);
    let pressure = exhaust_device_heap();
    let res = ep.read_with_commit(&mut buf, true, &mut |wire| {
        let u = u64::from_le_bytes(wire[8..16].try_into().unwrap());
        let mut reply = [0u8; FUSE_OUT_HEADER_LEN];
        let reply_len = reply.len() as u32;
        reply[0..4].copy_from_slice(&reply_len.to_le_bytes());
        reply[8..16].copy_from_slice(&u.to_le_bytes());
        assert_eq!(ch.write_reply(&reply), Ok(reply.len()));
        Err(SyscallError::EFAULT)
    });
    assert_eq!(res, Err(SyscallError::EFAULT));
    // Request was already consumed by the early reply, so pending_reqs stays empty.
    assert_eq!(ep.read(&mut buf, true), Err(SyscallError::EAGAIN));
    drop(pressure);
    ch.abort();
}

#[test]
fn late_callback_delivers_success_error_and_drops_on_pre_dispatch_cancel_and_abort() {
    use core::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");
    let mut buf = [0u8; 256];
    ep.read(&mut buf, true).unwrap();
    let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    ep.write(&init_reply).unwrap();

    // 1. Late success reply after in-flight cancel invokes cb(0) outside lock.
    let cb1_calls = Arc::new(AtomicUsize::new(0));
    let cb1_err = Arc::new(AtomicI32::new(999));
    let c1 = Arc::clone(&cb1_calls);
    let e1 = Arc::clone(&cb1_err);
    let ch_probe = Arc::clone(&ch);
    let req1 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"a\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req1.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |err, _| {
            // Verify `ch.inner` is NOT held when callback runs.
            assert!(ch_probe.inner.try_lock().is_some());
            // lint-fetch-add: allow
            c1.fetch_add(1, Ordering::AcqRel);
            e1.store(err, Ordering::Release);
        },
    )));
    ch.inner.lock().queue_foreground(&req1).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    ch.cancel_request(req1.unique);
    let mut ok_reply = [0u8; FUSE_OUT_HEADER_LEN];
    let ok_len = ok_reply.len() as u32;
    ok_reply[0..4].copy_from_slice(&ok_len.to_le_bytes());
    ok_reply[8..16].copy_from_slice(&req1.unique.to_le_bytes());
    assert_eq!(ep.write(&ok_reply), Ok(ok_reply.len()));
    assert_eq!(cb1_calls.load(Ordering::Acquire), 1);
    assert_eq!(cb1_err.load(Ordering::Acquire), 0);

    // 2. Late error reply after in-flight cancel invokes cb(-5) outside lock.
    let cb2_calls = Arc::new(AtomicUsize::new(0));
    let cb2_err = Arc::new(AtomicI32::new(999));
    let c2 = Arc::clone(&cb2_calls);
    let e2 = Arc::clone(&cb2_err);
    let ch_probe2 = Arc::clone(&ch);
    let req2 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"b\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req2.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |err, _| {
            assert!(ch_probe2.inner.try_lock().is_some());
            // lint-fetch-add: allow
            c2.fetch_add(1, Ordering::AcqRel);
            e2.store(err, Ordering::Release);
        },
    )));
    ch.inner.lock().queue_foreground(&req2).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    ch.cancel_request(req2.unique);
    let mut err_reply = [0u8; FUSE_OUT_HEADER_LEN];
    let err_len = err_reply.len() as u32;
    err_reply[0..4].copy_from_slice(&err_len.to_le_bytes());
    err_reply[4..8].copy_from_slice(&(-5i32).to_le_bytes());
    err_reply[8..16].copy_from_slice(&req2.unique.to_le_bytes());
    assert_eq!(ep.write(&err_reply), Ok(err_reply.len()));
    assert_eq!(cb2_calls.load(Ordering::Acquire), 1);
    assert_eq!(cb2_err.load(Ordering::Acquire), -5);

    // 3. Pre-dispatch cancel drops callback OUTSIDE `ch.inner.lock()` without invoking it.
    struct DropGuard {
        ch: Arc<FuseChannel>,
        dropped_unlocked: Arc<AtomicUsize>,
    }
    impl Drop for DropGuard {
        fn drop(&mut self) {
            if self.ch.inner.try_lock().is_some() {
                // lint-fetch-add: allow
                self.dropped_unlocked.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    let cb3_calls = Arc::new(AtomicUsize::new(0));
    let cb3_dropped = Arc::new(AtomicUsize::new(0));
    let c3 = Arc::clone(&cb3_calls);
    let dg3 = DropGuard {
        ch: Arc::clone(&ch),
        dropped_unlocked: Arc::clone(&cb3_dropped),
    };
    let req3 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"c\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req3.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |_, _| {
            let _keep = dg3;
            // lint-fetch-add: allow
            c3.fetch_add(1, Ordering::AcqRel);
        },
    )));
    ch.inner.lock().queue_foreground(&req3).unwrap();
    ch.cancel_request(req3.unique);
    assert_eq!(cb3_calls.load(Ordering::Acquire), 0);
    assert_eq!(cb3_dropped.load(Ordering::Acquire), 1);

    // 4. Channel abort drops in-flight callback outside lock without invoking it.
    let cb4_calls = Arc::new(AtomicUsize::new(0));
    let cb4_dropped = Arc::new(AtomicUsize::new(0));
    let c4 = Arc::clone(&cb4_calls);
    let dg4 = DropGuard {
        ch: Arc::clone(&ch),
        dropped_unlocked: Arc::clone(&cb4_dropped),
    };
    let req4 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"d\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req4.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |_, _| {
            let _keep = dg4;
            // lint-fetch-add: allow
            c4.fetch_add(1, Ordering::AcqRel);
        },
    )));
    ch.inner.lock().queue_foreground(&req4).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    ch.cancel_request(req4.unique);
    ch.abort();
    assert_eq!(cb4_calls.load(Ordering::Acquire), 0);
    assert_eq!(cb4_dropped.load(Ordering::Acquire), 1);
}

#[test]
fn cancel_and_reap_race_delivers_ok_err_and_composable_entry_forget_unlocked() {
    use core::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};

    let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let ep = FuseDevEndpoint::open_new().expect("open fuse dev");
    let ch = ep.channel().clone();
    ch.bind_mount().expect("bind mount");
    let mut buf = [0u8; 256];
    ep.read(&mut buf, true).unwrap();
    let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
    let init_reply_len = init_reply.len() as u32;
    init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
    init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
    init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
    init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
    ep.write(&init_reply).unwrap();

    // 1. Daemon writes Ok reply BEFORE caller invokes `cancel_and_reap_request`.
    let calls1 = Arc::new(AtomicUsize::new(0));
    let err1 = Arc::new(AtomicI32::new(999));
    let c1 = Arc::clone(&calls1);
    let e1 = Arc::clone(&err1);
    let ch1 = Arc::clone(&ch);
    let req1 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"race_ok\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req1.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |err, _| {
            assert!(ch1.inner.try_lock().is_some());
            // lint-fetch-add: allow
            c1.fetch_add(1, Ordering::AcqRel);
            e1.store(err, Ordering::Release);
        },
    )));
    ch.inner.lock().queue_foreground(&req1).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    let mut ok_reply = [0u8; FUSE_OUT_HEADER_LEN];
    let ok_len = ok_reply.len() as u32;
    ok_reply[0..4].copy_from_slice(&ok_len.to_le_bytes());
    ok_reply[8..16].copy_from_slice(&req1.unique.to_le_bytes());
    assert_eq!(ep.write(&ok_reply), Ok(ok_reply.len()));
    // Reply won before cancellation: callback not yet invoked.
    assert_eq!(calls1.load(Ordering::Acquire), 0);
    ch.cancel_and_reap_request(&req1);
    assert_eq!(calls1.load(Ordering::Acquire), 1);
    assert_eq!(err1.load(Ordering::Acquire), 0);

    // 2. Daemon writes Err(-5) reply BEFORE caller invokes `cancel_and_reap_request`.
    let calls2 = Arc::new(AtomicUsize::new(0));
    let err2 = Arc::new(AtomicI32::new(999));
    let c2 = Arc::clone(&calls2);
    let e2 = Arc::clone(&err2);
    let ch2 = Arc::clone(&ch);
    let req2 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_UNLINK,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"race_err\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req2.cancel_release.lock() = Some(CancelCleanup::LateCallback(alloc::boxed::Box::new(
        move |err, _| {
            assert!(ch2.inner.try_lock().is_some());
            // lint-fetch-add: allow
            c2.fetch_add(1, Ordering::AcqRel);
            e2.store(err, Ordering::Release);
        },
    )));
    ch.inner.lock().queue_foreground(&req2).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    let mut err_reply = [0u8; FUSE_OUT_HEADER_LEN];
    let err_len = err_reply.len() as u32;
    err_reply[0..4].copy_from_slice(&err_len.to_le_bytes());
    err_reply[4..8].copy_from_slice(&(-5i32).to_le_bytes());
    err_reply[8..16].copy_from_slice(&req2.unique.to_le_bytes());
    assert_eq!(ep.write(&err_reply), Ok(err_reply.len()));
    assert_eq!(calls2.load(Ordering::Acquire), 0);
    ch.cancel_and_reap_request(&req2);
    assert_eq!(calls2.load(Ordering::Acquire), 1);
    assert_eq!(err2.load(Ordering::Acquire), -5);

    // 3. Composable EntryForget + late_cb runs compensating FORGET(42, 1) AND
    //    delivers `(0, Some(42))` outside `ch.inner.lock()`.
    let calls3 = Arc::new(AtomicUsize::new(0));
    let err3 = Arc::new(AtomicI32::new(999));
    let ino3 = Arc::new(AtomicU64::new(0));
    let c3 = Arc::clone(&calls3);
    let e3 = Arc::clone(&err3);
    let i3 = Arc::clone(&ino3);
    let ch3 = Arc::clone(&ch);
    let mut forget_res = ch.reserve_forget_slot().expect("reserve forget slot");
    forget_res.active = false;
    let req3 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_MKDIR,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"dir\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req3.cancel_release.lock() = Some(CancelCleanup::EntryForget {
        allow_root: false,
        late_cb: Some(alloc::boxed::Box::new(move |err, created_ino| {
            let guard = ch3
                .inner
                .try_lock()
                .expect("ch.inner must be unlocked in late_cb");
            assert!(
                guard.forgets.is_empty()
                    && guard.ready_owned_forgets.is_empty()
                    && guard.blocked_owned_forgets.is_empty(),
                "compensating FUSE_FORGET must be deferred strictly AFTER late_cb returns"
            );
            drop(guard);
            // lint-fetch-add: allow
            c3.fetch_add(1, Ordering::AcqRel);
            e3.store(err, Ordering::Release);
            i3.store(created_ino.unwrap_or(0), Ordering::Release);
        })),
    });
    ch.inner.lock().queue_foreground(&req3).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    // Full 128-byte fuse_entry_out payload.
    let mut entry_reply = [0u8; FUSE_OUT_HEADER_LEN + 128];
    let entry_len = entry_reply.len() as u32;
    entry_reply[0..4].copy_from_slice(&entry_len.to_le_bytes());
    entry_reply[8..16].copy_from_slice(&req3.unique.to_le_bytes());
    entry_reply[16..24].copy_from_slice(&42u64.to_le_bytes());
    assert_eq!(ep.write(&entry_reply), Ok(entry_reply.len()));
    ch.cancel_and_reap_request(&req3);
    assert_eq!(calls3.load(Ordering::Acquire), 1);
    assert_eq!(err3.load(Ordering::Acquire), 0);
    assert_eq!(ino3.load(Ordering::Acquire), 42);
    assert_eq!(ch.inner.lock().reserved_forgets, 0);
    // Verify the compensating FUSE_FORGET(42, nlookup=1) was queued.
    let n = ep.read(&mut buf, true).unwrap();
    assert!(n >= 48);
    let op = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let nodeid = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let nlookup = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    assert_eq!(op, FUSE_FORGET);
    assert_eq!(nodeid, 42);
    assert_eq!(nlookup, 1);

    // 3b. Malformed FUSE_ROOT_ID (1) reply to a canceled create (`allow_root: false`)
    //     must pass `None` to `late_cb` (never `Some(FUSE_ROOT_ID)`) and must not
    //     emit a compensating FUSE_FORGET for root.
    let calls3b = Arc::new(AtomicUsize::new(0));
    let ino3b = Arc::new(AtomicU64::new(999));
    let c3b = Arc::clone(&calls3b);
    let i3b = Arc::clone(&ino3b);
    let mut forget_res3b = ch.reserve_forget_slot().expect("reserve forget slot 3b");
    forget_res3b.active = false;
    let req3b = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_MKDIR,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"badroot\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req3b.cancel_release.lock() = Some(CancelCleanup::EntryForget {
        allow_root: false,
        late_cb: Some(alloc::boxed::Box::new(move |err, created_ino| {
            assert_eq!(err, 0);
            // lint-fetch-add: allow
            c3b.fetch_add(1, Ordering::AcqRel);
            i3b.store(created_ino.unwrap_or(0), Ordering::Release);
        })),
    });
    ch.inner.lock().queue_foreground(&req3b).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    ch.cancel_request(req3b.unique);
    let mut root_reply = [0u8; FUSE_OUT_HEADER_LEN + 128];
    let root_len = root_reply.len() as u32;
    root_reply[0..4].copy_from_slice(&root_len.to_le_bytes());
    root_reply[8..16].copy_from_slice(&req3b.unique.to_le_bytes());
    root_reply[16..24].copy_from_slice(&FUSE_ROOT_ID.to_le_bytes());
    assert_eq!(ep.write(&root_reply), Ok(root_reply.len()));
    assert_eq!(calls3b.load(Ordering::Acquire), 1);
    assert_eq!(ino3b.load(Ordering::Acquire), 0);
    assert_eq!(ep.read(&mut buf, true), Err(SyscallError::EAGAIN));

    // 4. Composable FUSE_CREATE CancelCleanup::Release + forget_node + late_cb
    //    queues FUSE_RELEASE before FUSE_FORGET (behind release barrier) AND
    //    delivers `(0, Some(77))` outside `ch.inner.lock()`.
    let calls4 = Arc::new(AtomicUsize::new(0));
    let err4 = Arc::new(AtomicI32::new(999));
    let ino4 = Arc::new(AtomicU64::new(0));
    let c4 = Arc::clone(&calls4);
    let e4 = Arc::clone(&err4);
    let i4 = Arc::clone(&ino4);
    let ch4 = Arc::clone(&ch);
    let rel_res = ch.reserve_release_slot().expect("reserve release slot");
    let fnode = ch.reserve_forget_node().expect("reserve forget node");
    let req4 = FusePendingRequest::try_new(
        ch.alloc_unique().unwrap(),
        FUSE_CREATE,
        FUSE_ROOT_ID,
        0,
        0,
        1,
        b"created\0",
        None,
        true,
        false,
    )
    .unwrap();
    *req4.cancel_release.lock() = Some(CancelCleanup::Release {
        release_opcode: FUSE_RELEASE,
        nodeid: None,
        fh_offset: 128,
        flags: 0,
        uid: 0,
        gid: 0,
        pid: 1,
        reservation: rel_res,
        forget_node: Some(fnode),
        late_cb: Some(alloc::boxed::Box::new(move |err, created_ino| {
            assert!(ch4.inner.try_lock().is_some());
            // lint-fetch-add: allow
            c4.fetch_add(1, Ordering::AcqRel);
            e4.store(err, Ordering::Release);
            i4.store(created_ino.unwrap_or(0), Ordering::Release);
        })),
    });
    ch.inner.lock().queue_foreground(&req4).unwrap();
    assert!(ep.read(&mut buf, true).is_ok());
    ch.cancel_request(req4.unique);
    // Daemon writes FUSE_CREATE reply (128-byte entry_out + 16-byte open_out).
    let mut create_reply = [0u8; FUSE_OUT_HEADER_LEN + 128 + 16];
    let create_len = create_reply.len() as u32;
    create_reply[0..4].copy_from_slice(&create_len.to_le_bytes());
    create_reply[8..16].copy_from_slice(&req4.unique.to_le_bytes());
    create_reply[16..24].copy_from_slice(&77u64.to_le_bytes());
    create_reply[FUSE_OUT_HEADER_LEN + 128..FUSE_OUT_HEADER_LEN + 136]
        .copy_from_slice(&0xBEEFu64.to_le_bytes());
    assert_eq!(ep.write(&create_reply), Ok(create_reply.len()));
    assert_eq!(calls4.load(Ordering::Acquire), 1);
    assert_eq!(err4.load(Ordering::Acquire), 0);
    assert_eq!(ino4.load(Ordering::Acquire), 77);
    // First daemon reads FUSE_RELEASE(77, fh=0xBEEF); FUSE_FORGET stays gated until RELEASE reply.
    let n_rel = ep.read(&mut buf, true).unwrap();
    assert!(n_rel >= 48);
    assert_eq!(
        u32::from_le_bytes(buf[4..8].try_into().unwrap()),
        FUSE_RELEASE
    );
    assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 77);
    assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 0xBEEF);
    let rel_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    // FORGET must not overtake in-flight RELEASE.
    assert_eq!(ep.read(&mut buf, true), Err(SyscallError::EAGAIN));
    let mut rel_reply = [0u8; FUSE_OUT_HEADER_LEN];
    let rel_len = rel_reply.len() as u32;
    rel_reply[0..4].copy_from_slice(&rel_len.to_le_bytes());
    rel_reply[8..16].copy_from_slice(&rel_unique.to_le_bytes());
    assert_eq!(ep.write(&rel_reply), Ok(rel_reply.len()));
    // Now FUSE_FORGET(77, 1) becomes readable!
    let n_fgt = ep.read(&mut buf, true).unwrap();
    assert!(n_fgt >= 48);
    assert_eq!(
        u32::from_le_bytes(buf[4..8].try_into().unwrap()),
        FUSE_FORGET
    );
    assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 77);
    assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 1);
}
