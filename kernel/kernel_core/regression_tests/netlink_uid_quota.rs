// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for per-UID Netlink socket quotas and inherited host-UID
//! preservation across `unshare(CLONE_NEWUSER)` (PR #671 / #449).

use super::*;

fn make_test_netlink_sock(
    id: u64,
    net_ns: Arc<NetNamespace>,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    quota_host_uid: u32,
) -> Arc<NetlinkSocketState> {
    let charge_bytes = arc_charge_bytes::<NetlinkSocketState>().expect("charge bytes");
    let charge = try_reserve_heap(HeapClass::SocketObject, charge_bytes)
        .expect("reserve")
        .commit()
        .expect("commit");
    Arc::try_new(NetlinkSocketState {
        id,
        net_ns,
        user_ns,
        opener_caps: NetlinkCallerCaps::all(false),
        opener_audit_read: false,
        quota_host_uid,
        sock_type: 3,
        protocol: NETLINK_ROUTE,
        port_id: AtomicU32::new(0),
        groups: AtomicU32::new(0),
        bound: AtomicBool::new(false),
        bind_lock: Mutex::new(()),
        file_status_flags: Arc::try_new(AtomicU32::new(0)).expect("status flags"),
        passcred: AtomicBool::new(false),
        has_bpf_filter: AtomicBool::new(false),
        bpf_filter: Mutex::new(None),
        refcount: AtomicU32::new(1),
        rx_queue: Mutex::new(NetlinkRxQueue::new()),
        _heap_charge: charge,
    })
    .expect("alloc test netlink sock")
}

#[test]
fn netlink_quota_preserves_inherited_host_uid_across_unmapped_userns() {
    mm::publish_heap_budgets();

    let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
    let child_uns =
        crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_uns)).expect("child uns");

    // Simulate a host UID 1000 task that called `unshare(CLONE_NEWUSER)` before
    // writing `uid_map`: `child_uns.map_uid_from_ns(1000)` is `None`, whereas
    // `creds.host_effective_ids(&child_uns).0` preserves `Some(1000)` via
    // `dac_origins`, preventing a quota bypass into the `u32::MAX` bucket.
    let mut creds = crate::process::Credentials::with_ids(1000, 1000, 1000, 1000);
    creds.inherit_dac_ids(&root_uns);
    assert_eq!(child_uns.map_uid_from_ns(creds.euid), None);
    let (host_uid, _) = creds.host_effective_ids(&child_uns);
    assert_eq!(
        host_uid,
        Some(1000),
        "unshare(CLONE_NEWUSER) must retain inherited host UID 1000 for netlink quota"
    );

    // Exhausting UID 1000 on an isolated table blocks further sockets for UID 1000
    // while leaving another UID and host root (UID 0) unaffected, and unregistering
    // restores the slot cleanly.
    let ns = Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE);
    let sock_1000 = make_test_netlink_sock(
        90_000,
        Arc::clone(&ns),
        Arc::clone(&child_uns),
        host_uid.unwrap_or(u32::MAX),
    );
    let sock_1001 = make_test_netlink_sock(99_991, Arc::clone(&ns), Arc::clone(&root_uns), 1001);
    let sock_root = make_test_netlink_sock(99_992, Arc::clone(&ns), Arc::clone(&root_uns), 0);

    let mut table = NetlinkSocketTable::new();
    for i in 0..MAX_NETLINK_SOCKETS_PER_UID {
        table
            .try_register(90_000 + i as u64, Arc::clone(&sock_1000))
            .expect("within per-UID netlink cap");
    }

    assert_eq!(
        table.try_register(99_999, Arc::clone(&sock_1000)),
        Err(SyscallError::ENFILE)
    );
    assert_eq!(
        table.uid_counts.get(&1000).copied(),
        Some(MAX_NETLINK_SOCKETS_PER_UID)
    );
    assert!(table.uid_counts.get(&u32::MAX).is_none());

    // Another unprivileged UID and host root remain unaffected.
    table
        .try_register(99_991, sock_1001)
        .expect("other unpriv UID unaffected");
    table
        .try_register(99_992, sock_root)
        .expect("root UID unaffected");

    // Closing one socket frees a slot for UID 1000.
    assert!(table.unregister(90_000).is_some());
    assert_eq!(
        table.uid_counts.get(&1000).copied(),
        Some(MAX_NETLINK_SOCKETS_PER_UID - 1)
    );
    table
        .try_register(99_999, sock_1000)
        .expect("slot reclaimed after unregister");
}
