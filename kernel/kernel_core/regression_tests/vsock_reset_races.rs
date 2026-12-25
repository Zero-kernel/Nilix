//! Regression tests for AF_VSOCK transport reset / RST epoch / active-flow
//! generation / deferred peer-RST handling.

use super::*;
use alloc::sync::Arc;
use spin::Mutex;

static VSOCK_RESET_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn pending_rst_reservation_drops_stale_epoch_and_reset_clears_entries() {
    let _test_guard = VSOCK_RESET_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let charge = mm::try_reserve_heap(mm::HeapClass::SocketObject, 64)
        .expect("reserve charge")
        .commit()
        .expect("commit charge");

    let stale_res = {
        let mut q = VSOCK_PENDING_RSTS.lock();
        q.try_reserve_slot(&charge).expect("reserve rst slot")
    };

    let rst = VirtioVsockHdr {
        src_cid: 3,
        dst_cid: 2,
        src_port: 44_001,
        dst_port: 55_001,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RST,
        flags: 0,
        buf_alloc: 0,
        fwd_cnt: 0,
    };

    // Advance the transport reset epoch before committing the pre-reset reservation.
    notify_host_transport_reset(None);
    stale_res.commit(rst);

    // The stale reservation must NOT reinsert `rst` into the post-reset queue.
    let has_stale = VSOCK_PENDING_RSTS
        .lock()
        .has_tuple_conflict(44_001, 2, 55_001);
    assert!(
        !has_stale,
        "stale pre-reset PendingRstReservation must not repopulate queue after reset"
    );
}

#[test]
fn peer_rst_during_connect_tx_sets_skip_rst_and_blocks_delayed_response() {
    let _test_guard = VSOCK_RESET_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let ns = cap::NamespaceId::new(9100);
    let cur_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
    let local_cid = virtio_vsock::local_cid();

    let mut conn = VsockConnection::new(local_cid, 44_010, 2, 55_010);
    conn.state = VsockConnState::Connecting;

    let mut st = VsockSocketState::new();
    st.local_cid = local_cid as u32;
    st.local_port = 44_010;
    st.peer_cid = 2;
    st.peer_port = 55_010;
    st.bound = true;
    st.remote_transport = true;
    st.connect_tx_in_flight = true;
    st.conn = Some(conn);

    let ep = VsockEndpoint::try_new(ns, st).expect("create ep");
    ep.transport_gen.store(cur_gen, Ordering::Release);
    {
        let mut conns = VSOCK_HOST_CONNS.lock();
        conns
            .try_reserve_for(1, &ep.object_charge)
            .expect("reserve host conn");
        assert!(conns
            .push_reserved((44_010, 2, 55_010, Arc::downgrade(&ep)))
            .is_ok());
    }

    // Deliver peer RST while connect_tx_in_flight is true.
    let peer_rst = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: 55_010,
        dst_port: 44_010,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RST,
        flags: 0,
        buf_alloc: 0,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet(&peer_rst, &[]);

    {
        let guard = ep.state.lock();
        assert!(guard.connect_tx_deferred_teardown);
        assert!(
            guard.connect_tx_skip_rst,
            "peer RST during in-flight handshake must suppress reciprocal RST"
        );
    }

    // A delayed RESPONSE arriving while deferred teardown is set must be ignored
    // and must not transition the connection back to Connected.
    let late_resp = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: 55_010,
        dst_port: 44_010,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RESPONSE,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet(&late_resp, &[]);

    {
        let guard = ep.state.lock();
        assert_eq!(
            guard.conn.as_ref().map(|c| c.state),
            Some(VsockConnState::Closed),
            "delayed RESPONSE must not revive an endpoint undergoing deferred teardown"
        );
    }

    release_pinned_host_conn(&ep);
}
