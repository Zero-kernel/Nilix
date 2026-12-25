//! Regression tests for AF_VSOCK transport reset / RST epoch / active-flow
//! generation / deferred peer-RST handling.

use super::*;
use alloc::sync::Arc;
use spin::Mutex;

pub(super) static VSOCK_RESET_TEST_LOCK: Mutex<()> = Mutex::new(());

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
    st.connect_req_sent = true;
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

#[test]
fn malformed_response_preserves_deadline_and_local_bind_matches_wire_cid() {
    let _test_guard = VSOCK_RESET_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let ns = cap::NamespaceId::new(9101);
    let cur_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
    let local_cid = virtio_vsock::local_cid();

    let mut conn = VsockConnection::new(local_cid, 44_020, 2, 55_020);
    conn.state = VsockConnState::Connecting;

    let mut st = VsockSocketState::new();
    // Simulate a socket bound to VMADDR_CID_LOCAL (1) that connected to host (2).
    st.local_cid = VMADDR_CID_LOCAL as u32;
    st.local_port = 44_020;
    st.peer_cid = 2;
    st.peer_port = 55_020;
    st.bound = true;
    st.remote_transport = true;
    st.connect_deadline_ns = Some(u64::MAX);
    st.conn = Some(conn);

    let ep = VsockEndpoint::try_new(ns, st).expect("create ep");
    ep.transport_gen.store(cur_gen, Ordering::Release);
    // lint-fetch-add: allow (test counter balance)
    VSOCK_CONNECTING_COUNT.fetch_add(1, Ordering::AcqRel);
    {
        let mut conns = VSOCK_HOST_CONNS.lock();
        conns
            .try_reserve_for(1, &ep.object_charge)
            .expect("reserve host conn");
        assert!(conns
            .push_reserved((44_020, 2, 55_020, Arc::downgrade(&ep)))
            .is_ok());
    }

    // Both a truncated RESPONSE (`len: 4`, empty payload) AND a non-empty
    // payload RESPONSE (`len: 4`, 4-byte payload) must be rejected without
    // clearing connect_deadline_ns or stranding the socket in Connecting.
    let bad_resp = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: 55_020,
        dst_port: 44_020,
        len: 4,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RESPONSE,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet(&bad_resp, &[]);
    deliver_host_vsock_packet(&bad_resp, b"junk");
    {
        let guard = ep.state.lock();
        assert_eq!(
            guard.conn.as_ref().map(|c| c.state),
            Some(VsockConnState::Connecting)
        );
        assert!(
            guard.connect_deadline_ns.is_some(),
            "malformed RESPONSE must keep connect_deadline_ns intact"
        );
    }

    // A valid RESPONSE targeting `conn.local_cid` (guest CID) must succeed even
    // though `st.local_cid` was VMADDR_CID_LOCAL.
    let good_resp = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: 55_020,
        dst_port: 44_020,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RESPONSE,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet(&good_resp, &[]);
    {
        let guard = ep.state.lock();
        assert_eq!(
            guard.conn.as_ref().map(|c| c.state),
            Some(VsockConnState::Connected)
        );
        assert!(guard.connect_deadline_ns.is_none());
    }

    // Once detached (`remote_transport = false`), a late RW packet for the old
    // endpoint must be ignored without transmitting or queuing an unreserved RST
    // against the tuple, even when a live host transport is registered.
    struct CountingHostTransport {
        rst_attempts: AtomicUsize,
    }
    impl virtio_vsock::VsockHostTransport for CountingHostTransport {
        fn send_packet(&self, hdr: &VirtioVsockHdr, _: &[u8]) -> Result<(), ()> {
            if hdr.op == VIRTIO_VSOCK_OP_RST {
                // lint-fetch-add: allow (test counter)
                self.rst_attempts.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }
        fn try_send_packet(&self, hdr: &VirtioVsockHdr, _: &[u8]) -> Result<bool, ()> {
            if hdr.op == VIRTIO_VSOCK_OP_RST {
                // lint-fetch-add: allow (test counter)
                self.rst_attempts.fetch_add(1, Ordering::AcqRel);
            }
            // Return Ok(false) so any attempted RST would also queue into VSOCK_PENDING_RSTS.
            Ok(false)
        }
    }
    struct RestoreHostTransport(Option<Arc<dyn virtio_vsock::VsockHostTransport>>);
    impl Drop for RestoreHostTransport {
        fn drop(&mut self) {
            let _ = virtio_vsock::swap_host_transport(self.0.take());
        }
    }
    let mock_tx = Arc::new(CountingHostTransport {
        rst_attempts: AtomicUsize::new(0),
    });
    let _restore_tx = RestoreHostTransport(virtio_vsock::swap_host_transport(Some(Arc::clone(
        &mock_tx,
    )
        as Arc<dyn virtio_vsock::VsockHostTransport>)));

    {
        let mut guard = ep.state.lock();
        guard.remote_transport = false;
        if let Some(c) = guard.conn.as_mut() {
            c.state = VsockConnState::Closed;
        }
    }
    let stale_rw = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: 55_020,
        dst_port: 44_020,
        len: 4,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RW,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet(&stale_rw, b"abcd");
    assert_eq!(
        mock_tx.rst_attempts.load(Ordering::Acquire),
        0,
        "detached endpoint must not attempt to transmit an RST on late RW"
    );
    assert!(
        !VSOCK_PENDING_RSTS
            .lock()
            .has_tuple_conflict(44_020, 2, 55_020),
        "detached endpoint must not queue an unreserved RST on late RW"
    );

    drop(_restore_tx);
    release_pinned_host_conn(&ep);
}

#[test]
fn inbound_accept_rejects_same_batch_stale_rw_and_deduplicates_queued_rst() {
    let _test_guard = VSOCK_RESET_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let ns = cap::NamespaceId::new(9102);
    let local_cid = virtio_vsock::local_cid();
    let listen_port = 44_030;
    let peer_port = 55_030;

    struct WatermarkTransport {
        watermark: u64,
        rst_sent: AtomicUsize,
    }
    impl virtio_vsock::VsockHostTransport for WatermarkTransport {
        fn send_packet(&self, hdr: &VirtioVsockHdr, _: &[u8]) -> Result<(), ()> {
            if hdr.op == VIRTIO_VSOCK_OP_RST {
                // lint-fetch-add: allow (test counter)
                self.rst_sent.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }
        fn try_send_packet(&self, hdr: &VirtioVsockHdr, _: &[u8]) -> Result<bool, ()> {
            if hdr.op == VIRTIO_VSOCK_OP_RST {
                // lint-fetch-add: allow (test counter)
                self.rst_sent.fetch_add(1, Ordering::AcqRel);
            }
            Ok(true)
        }
        fn try_send_packet_with_rx_epoch(
            &self,
            hdr: &VirtioVsockHdr,
            payload: &[u8],
        ) -> Result<Option<u64>, ()> {
            let sent = self.try_send_packet(hdr, payload)?;
            Ok(sent.then_some(self.watermark))
        }
    }
    struct RestoreHostTransport(Option<Arc<dyn virtio_vsock::VsockHostTransport>>);
    impl Drop for RestoreHostTransport {
        fn drop(&mut self) {
            let _ = virtio_vsock::swap_host_transport(self.0.take());
        }
    }
    let mock_tx = Arc::new(WatermarkTransport {
        watermark: 20,
        rst_sent: AtomicUsize::new(0),
    });
    let _restore_tx = RestoreHostTransport(virtio_vsock::swap_host_transport(Some(Arc::clone(
        &mock_tx,
    )
        as Arc<dyn virtio_vsock::VsockHostTransport>)));

    let mut lst_state = VsockSocketState::new();
    lst_state.local_cid = VMADDR_CID_ANY;
    lst_state.bind_scope_cid = VMADDR_CID_ANY;
    lst_state.local_port = listen_port;
    lst_state.bound = true;
    lst_state.listening = true;
    lst_state.backlog = 4;
    let listener = VsockEndpoint::try_new(ns, lst_state).expect("create listener");
    {
        let mut st = listener.state.lock();
        st.accept_queue
            .try_reserve_for(4, &listener.object_charge)
            .expect("reserve backlog");
    }
    {
        let mut listeners = VSOCK_LISTENERS.lock();
        listeners
            .try_reserve_for(1, &listener.object_charge)
            .expect("reserve listener registry");
        assert!(listeners
            .push_reserved((ns, VMADDR_CID_ANY, listen_port, Arc::downgrade(&listener),))
            .is_ok());
    }

    let req = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: peer_port,
        dst_port: listen_port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_REQUEST,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet_at_epoch(&req, &[], 10);

    // Same-batch stale RW (epoch 11 < RESPONSE watermark 20) must be dropped.
    let stale_rw = VirtioVsockHdr {
        src_cid: 2,
        dst_cid: local_cid,
        src_port: peer_port,
        dst_port: listen_port,
        len: 4,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RW,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    deliver_host_vsock_packet_at_epoch(&stale_rw, b"OLD!", 11);

    let accepted = listener
        .state
        .lock()
        .accept_queue
        .remove_retaining_capacity(0)
        .expect("accepted endpoint queued");
    assert_eq!(
        accepted
            .state
            .lock()
            .conn
            .as_ref()
            .map(|c| c.rx_available()),
        Some(0),
        "stale pre-RESPONSE RW in the same RX batch must not pollute accepted stream"
    );

    // Post-RESPONSE RW (epoch 20 >= watermark 20) must be delivered cleanly.
    deliver_host_vsock_packet_at_epoch(&stale_rw, b"NEW!", 20);
    assert_eq!(
        accepted
            .state
            .lock()
            .conn
            .as_ref()
            .map(|c| c.rx_available()),
        Some(4),
        "post-RESPONSE RW must be delivered into accepted stream"
    );

    // Simulate a racing unsent rejection RST already queued in `VSOCK_PENDING_RSTS`
    // before final close calls `send_host_rst_reserved_hdr`; direct TX must absorb
    // the queued duplicate so `VSOCK_PENDING_RSTS` is left clean.
    let close_rst = VirtioVsockHdr {
        src_cid: local_cid,
        dst_cid: 2,
        src_port: listen_port,
        dst_port: peer_port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RST,
        flags: 0,
        buf_alloc: 0,
        fwd_cnt: 0,
    };
    {
        let mut pending = VSOCK_PENDING_RSTS.lock();
        pending.enqueue_unreserved_locked(close_rst);
        assert!(pending.has_queued_unsent_rst(listen_port, 2, peer_port));
    }
    let rst_res = accepted.state.lock().pending_rst_reservation.take();
    send_host_rst_reserved_hdr(&close_rst, rst_res);
    assert_eq!(mock_tx.rst_sent.load(Ordering::Acquire), 1);
    assert!(
        !VSOCK_PENDING_RSTS
            .lock()
            .has_queued_unsent_rst(listen_port, 2, peer_port),
        "successful reserved close RST must remove any pre-queued duplicate from VSOCK_PENDING_RSTS"
    );

    // While a previous RST is actively `draining`, `has_queued_unsent_rst` must
    // be false (even though `has_tuple_conflict` is true) AND enqueuing a new
    // rejection RST under TX backpressure must append an unsent copy behind the
    // draining head so finishing the drain leaves the new rejection intact.
    {
        let mut pending = VSOCK_PENDING_RSTS.lock();
        pending.enqueue_unreserved_locked(close_rst);
        pending.draining = Some(close_rst);
        assert!(pending.has_tuple_conflict(listen_port, 2, peer_port));
        assert!(!pending.has_queued_unsent_rst(listen_port, 2, peer_port));
        pending.enqueue_unreserved_locked(close_rst);
        assert!(
            pending.has_queued_unsent_rst(listen_port, 2, peer_port),
            "re-enqueuing RST while identical head is draining must keep an unsent copy"
        );
        // Simulate drain completion removing index 0: the newly queued copy must survive.
        let _ = pending.entries.remove_retaining_capacity(0);
        pending.draining = None;
        assert!(pending.has_queued_unsent_rst(listen_port, 2, peer_port));
        let _ = pending.remove_queued_unsent_rst(&close_rst);
        pending.release_if_idle();
    }

    release_pinned_host_conn(&accepted);
    VSOCK_LISTENERS
        .lock()
        .retain(|(_, _, _, w)| w.upgrade().is_some_and(|e| !Arc::ptr_eq(&e, &listener)));
    drop(_restore_tx);
}
