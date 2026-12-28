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
