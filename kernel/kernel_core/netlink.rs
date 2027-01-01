//! AF_NETLINK (`NETLINK_ROUTE`) Kernel-Userspace Network Control Plane
//!
//! Implements Linux-compatible `AF_NETLINK` (`NETLINK_ROUTE`) sockets for
//! managing virtual Ethernet (`veth`) links, IPv4 interface addresses, and
//! per-namespace IPv4 routing tables:
//!
//! - `RTM_GETLINK` (`NLM_F_DUMP` and single lookup by `ifi_index` / `IFLA_IFNAME`)
//! - `RTM_NEWLINK` (`NLM_F_CREATE` for `veth` pairs with `IFLA_LINKINFO` /
//!   `IFLA_INFO_KIND="veth"` / `IFLA_INFO_DATA` / `VETH_INFO_PEER`, flag/MTU
//!   updates, and moving links across namespaces via `IFLA_NET_NS_FD` or
//!   `IFLA_NET_NS_PID`)
//! - `RTM_DELLINK` (deletes a `veth` endpoint and its peer, purging stale routes)
//! - `RTM_GETADDR` / `RTM_NEWADDR` / `RTM_DELADDR` (IPv4 addresses + connected
//!   subnet route synchronization)
//! - `RTM_GETROUTE` / `RTM_NEWROUTE` / `RTM_DELROUTE` (per-namespace IPv4 routes)
//!
//! # Locking & Accounting
//! - Socket objects and RX message queues are heap-admitted via `mm::AdmittedMap`
//!   and `mm::AdmittedDeque` under `HeapClass::SocketObject` / `HeapClass::SocketPayload`.
//! - `NETLINK_TABLE` is a leaf `RwLock`; never held while acquiring `PROCESS_TABLE`,
//!   `VETH_REGISTRY`, or `NetNamespace` locks.
//! - All mutating `RTM_NEW*` / `RTM_DEL*` commands enforce `CAP_NET_ADMIN`
//!   (host root or `CapRights::ADMIN`).

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal, UNMAPPED_HOST_UID,
};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::net_namespace::{lookup_net_ns, NetNamespace};
use crate::process::{current_pid, get_process};
use crate::syscall::SyscallError;
use cap::NamespaceId;

// ============================================================================
// Linux x86_64 Netlink ABI Constants
// ============================================================================

/// Netlink address family and protocol constants.
pub const AF_NETLINK: u32 = 16;
pub const NETLINK_ROUTE: u32 = 0;
pub const NETLINK_SOCK_DIAG: u32 = 4;
pub const NETLINK_AUDIT: u32 = 9;
pub const NETLINK_NETFILTER: u32 = 12;
pub const NETLINK_KOBJECT_UEVENT: u32 = 15;
pub const NETLINK_GENERIC: u32 = 16;
pub const SOL_NETLINK: i32 = 270;

/// `NETLINK_SOCK_DIAG` (`<linux/sock_diag.h>`, `<linux/inet_diag.h>`, `<linux/unix_diag.h>`).
pub const TCPDIAG_GETSOCK: u16 = 18;
pub const SOCK_DIAG_BY_FAMILY: u16 = 20;
const INET_DIAG_REQ_V1_LEN: usize = 60;
const INET_DIAG_REQ_V2_LEN: usize = 56;
const INET_DIAG_MSG_LEN: usize = 72;
const UNIX_DIAG_REQ_LEN: usize = 24;
const UNIX_DIAG_MSG_LEN: usize = 16;
/// Linux `struct netlink_diag_req` (`<linux/netlink_diag.h>`) is 20 bytes
/// (`sdiag_family(1) + sdiag_protocol(1) + pad(2) + ndiag_ino(4) + ndiag_show(4) + cookie(8)`).
const NETLINK_DIAG_REQ_LEN: usize = 20;
const INET_DIAG_INFO: u16 = 2;
const UDIAG_SHOW_NAME: u32 = 0x0000_0001;
const UDIAG_SHOW_PEER: u32 = 0x0000_0004;
const UDIAG_SHOW_RQLEN: u32 = 0x0000_0010;
const UDIAG_SHOW_UID: u32 = 0x0000_0040;
const UNIX_DIAG_NAME: u16 = 0;
const UNIX_DIAG_PEER: u16 = 2;
const UNIX_DIAG_RQLEN: u16 = 4;
const UNIX_DIAG_SHUTDOWN: u16 = 6;
const UNIX_DIAG_UID: u16 = 7;
/// Overflow UID returned when a canonical host UID has no mapping in the observer's user namespace.
const OVERFLOW_UID: u32 = 65534;

/// `SOL_NETLINK` socket options (`<linux/netlink.h>`).
pub const NETLINK_ADD_MEMBERSHIP: i32 = 1;
pub const NETLINK_DROP_MEMBERSHIP: i32 = 2;

/// `NETLINK_ROUTE` multicast group numbers (1-based; bitmask = `1 << (grp - 1)`).
pub const RTNLGRP_LINK: u32 = 1;
pub const RTNLGRP_IPV4_IFADDR: u32 = 5;
pub const RTNLGRP_IPV4_ROUTE: u32 = 7;

/// `NETLINK_KOBJECT_UEVENT` multicast group bitmask (`KOBJECT_UEVENT_KERNEL = 1`).
pub const UEVENT_MCAST_GROUP_BIT: u32 = 1 << 0;

/// `NETLINK_GENERIC` (`<linux/genetlink.h>`) constants.
pub const GENL_ID_CTRL: u16 = 0x10;
pub const GENL_HDRLEN: usize = 4;
pub const CTRL_CMD_NEWFAMILY: u8 = 1;
pub const CTRL_CMD_GETFAMILY: u8 = 3;
pub const CTRL_ATTR_FAMILY_ID: u16 = 1;
pub const CTRL_ATTR_FAMILY_NAME: u16 = 2;
pub const CTRL_ATTR_VERSION: u16 = 3;
pub const CTRL_ATTR_HDRSIZE: u16 = 4;
pub const CTRL_ATTR_MAXATTR: u16 = 5;
pub const CTRL_ATTR_MCAST_GROUPS: u16 = 7;
pub const CTRL_ATTR_MCAST_GRP_NAME: u16 = 1;
pub const CTRL_ATTR_MCAST_GRP_ID: u16 = 2;

/// `NETLINK_AUDIT` (`<linux/audit.h>`) constants.
pub const AUDIT_GET: u16 = 1000;
pub const AUDIT_SET: u16 = 1001;
pub const AUDIT_USER: u16 = 1005;
pub const AUDIT_LIST_RULES: u16 = 1013;
pub const AUDIT_FIRST_USER_MSG: u16 = 1100;
pub const AUDIT_LAST_USER_MSG: u16 = 1199;
pub const AUDIT_FIRST_USER_MSG2: u16 = 2100;
pub const AUDIT_LAST_USER_MSG2: u16 = 2999;
pub const AUDIT_STATUS_ENABLED: u32 = 0x0001;
pub const AUDIT_STATUS_FAILURE: u32 = 0x0002;
pub const AUDIT_STATUS_PID: u32 = 0x0004;
pub const AUDIT_STATUS_RATE_LIMIT: u32 = 0x0008;
pub const AUDIT_STATUS_BACKLOG_LIMIT: u32 = 0x0010;
pub const AUDIT_STATUS_LEN: usize = 44;

/// `NETLINK_NETFILTER` (`<linux/netfilter/nfnetlink.h>`, `<linux/netfilter/nf_tables.h>`) constants.
pub const NFNL_SUBSYS_NONE: u8 = 0;
pub const NFNL_SUBSYS_NFTABLES: u8 = 10;
pub const NFNL_MSG_BATCH_BEGIN: u16 = 0x10;
pub const NFNL_MSG_BATCH_END: u16 = 0x11;
pub const NFGENMSG_LEN: usize = 4;

pub const NFT_MSG_NEWTABLE: u8 = 0;
pub const NFT_MSG_GETTABLE: u8 = 1;
pub const NFT_MSG_DELTABLE: u8 = 2;
pub const NFT_MSG_NEWCHAIN: u8 = 3;
pub const NFT_MSG_GETCHAIN: u8 = 4;
pub const NFT_MSG_DELCHAIN: u8 = 5;
pub const NFT_MSG_NEWRULE: u8 = 6;
pub const NFT_MSG_GETRULE: u8 = 7;
pub const NFT_MSG_DELRULE: u8 = 8;
pub const NFT_MSG_GETGEN: u8 = 18;
pub const NFT_MSG_NEWGEN: u8 = 19;

pub const NFTA_TABLE_NAME: u16 = 1;
pub const NFTA_TABLE_FLAGS: u16 = 2;
pub const NFTA_TABLE_USE: u16 = 3;
pub const NFTA_TABLE_HANDLE: u16 = 4;

pub const NFTA_CHAIN_TABLE: u16 = 1;
pub const NFTA_CHAIN_HANDLE: u16 = 2;
pub const NFTA_CHAIN_NAME: u16 = 3;
pub const NFTA_CHAIN_HOOK: u16 = 4;
pub const NFTA_HOOK_HOOKNUM: u16 = 1;
pub const NFTA_HOOK_PRIORITY: u16 = 2;
pub const NFTA_CHAIN_POLICY: u16 = 5;
pub const NFTA_CHAIN_USE: u16 = 6;
pub const NFTA_CHAIN_TYPE: u16 = 7;

pub const NFTA_RULE_TABLE: u16 = 1;
pub const NFTA_RULE_CHAIN: u16 = 2;
pub const NFTA_RULE_HANDLE: u16 = 3;
pub const NFTA_RULE_EXPRESSIONS: u16 = 4;
pub const NFTA_RULE_USERDATA: u16 = 7;

pub const NFTA_GEN_ID: u16 = 1;
pub const NFTA_GEN_PROC_PID: u16 = 2;

/// Returns `true` iff `protocol` is a supported `AF_NETLINK` protocol family.
#[inline]
pub const fn is_supported_netlink_protocol(protocol: u32) -> bool {
    matches!(
        protocol,
        NETLINK_ROUTE
            | NETLINK_SOCK_DIAG
            | NETLINK_AUDIT
            | NETLINK_NETFILTER
            | NETLINK_KOBJECT_UEVENT
            | NETLINK_GENERIC
    )
}

/// Standard Netlink message types (`<linux/netlink.h>`).
pub const NLMSG_NOOP: u16 = 1;
pub const NLMSG_ERROR: u16 = 2;
pub const NLMSG_DONE: u16 = 3;

/// Standard Netlink message flags (`<linux/netlink.h>`).
pub const NLM_F_REQUEST: u16 = 0x0001;
pub const NLM_F_MULTI: u16 = 0x0002;
pub const NLM_F_ACK: u16 = 0x0004;
pub const NLM_F_ROOT: u16 = 0x0100;
pub const NLM_F_MATCH: u16 = 0x0200;
pub const NLM_F_DUMP: u16 = NLM_F_ROOT | NLM_F_MATCH;
pub const NLM_F_REPLACE: u16 = 0x0100;
pub const NLM_F_EXCL: u16 = 0x0200;
pub const NLM_F_CREATE: u16 = 0x0400;

/// `NETLINK_ROUTE` message types (`<linux/rtnetlink.h>`).
pub const RTM_NEWLINK: u16 = 16;
pub const RTM_DELLINK: u16 = 17;
pub const RTM_GETLINK: u16 = 18;
pub const RTM_SETLINK: u16 = 19;
pub const RTM_NEWADDR: u16 = 20;
pub const RTM_DELADDR: u16 = 21;
pub const RTM_GETADDR: u16 = 22;
pub const RTM_NEWROUTE: u16 = 24;
pub const RTM_DELROUTE: u16 = 25;
pub const RTM_GETROUTE: u16 = 26;

/// Link attribute types (`IFLA_*`).
pub const IFLA_ADDRESS: u16 = 1;
pub const IFLA_BROADCAST: u16 = 2;
pub const IFLA_IFNAME: u16 = 3;
pub const IFLA_MTU: u16 = 4;
pub const IFLA_LINK: u16 = 5;
pub const IFLA_MASTER: u16 = 10;
pub const IFLA_TXQLEN: u16 = 13;
pub const IFLA_LINKINFO: u16 = 18;
pub const IFLA_NET_NS_PID: u16 = 19;
pub const IFLA_NET_NS_FD: u16 = 28;

/// Nested link-info attribute types (`IFLA_INFO_*`).
pub const IFLA_INFO_KIND: u16 = 1;
pub const IFLA_INFO_DATA: u16 = 2;

/// Nested `veth` info attribute (`VETH_INFO_PEER`).
pub const VETH_INFO_PEER: u16 = 1;

/// Nested `vlan` info attribute (`IFLA_VLAN_ID`).
pub const IFLA_VLAN_ID: u16 = 1;

/// Interface address attribute types (`IFA_*`).
pub const IFA_ADDRESS: u16 = 1;
pub const IFA_LOCAL: u16 = 2;
pub const IFA_LABEL: u16 = 3;
pub const IFA_BROADCAST: u16 = 4;

/// Routing attribute types (`RTA_*`).
pub const RTA_DST: u16 = 1;
pub const RTA_SRC: u16 = 2;
pub const RTA_OIF: u16 = 4;
pub const RTA_GATEWAY: u16 = 5;
pub const RTA_PRIORITY: u16 = 6;
pub const RTA_PREFSRC: u16 = 7;

/// Attribute flag bitmasks.
pub const NLA_F_NESTED: u16 = 0x8000;
pub const NLA_TYPE_MASK: u16 = 0x3fff;

/// ARP hardware types (`<linux/if_arp.h>`).
pub const ARPHRD_ETHER: u16 = 1;
pub const ARPHRD_LOOPBACK: u16 = 772;
pub const ARPHRD_NONE: u16 = 0xFFFE;

/// Routing table / protocol / scope / type constants (`<linux/rtnetlink.h>`).
pub const RT_TABLE_MAIN: u8 = 254;
pub const RTPROT_KERNEL: u8 = 2;
pub const RTPROT_BOOT: u8 = 3;
pub const RTPROT_STATIC: u8 = 4;
pub const RT_SCOPE_UNIVERSE: u8 = 0;
pub const RT_SCOPE_LINK: u8 = 253;
pub const RT_SCOPE_HOST: u8 = 254;
pub const RTN_UNICAST: u8 = 1;
pub const RTN_LOCAL: u8 = 2;

/// `AF_UNSPEC` / `AF_INET` numeric values for rtnetlink headers.
const RT_AF_UNSPEC: u8 = 0;
const RT_AF_INET: u8 = 2;

/// Maximum live Netlink sockets globally.
const MAX_NETLINK_SOCKETS: usize = 2048;
/// Maximum live Netlink sockets per unprivileged host UID (1/4 of global cap, #449).
pub const MAX_NETLINK_SOCKETS_PER_UID: usize = MAX_NETLINK_SOCKETS / 4;
/// Global Netlink socket slots reserved for host root (UID 0).
pub const NETLINK_ROOT_RESERVE_SOCKETS: usize = 128;
/// Maximum queued response datagrams per Netlink socket.
const MAX_NETLINK_RX_MSGS: usize = 64;
/// Maximum total queued bytes per Netlink socket (128 KiB).
const MAX_NETLINK_RX_BYTES: usize = 128 * 1024;
/// Maximum single Netlink request payload accepted from userspace (16 KiB).
pub const MAX_NETLINK_REQ_BYTES: usize = 16 * 1024;

/// Size of `nlmsghdr` (16 bytes).
pub const NLMSG_HDRLEN: usize = 16;
/// Size of `ifinfomsg` (16 bytes).
pub const IFINFOMSG_LEN: usize = 16;
/// Size of `ifaddrmsg` (8 bytes).
pub const IFADDRMSG_LEN: usize = 8;
/// Size of `rtmsg` (12 bytes).
pub const RTMSG_LEN: usize = 12;
/// Size of `nlattr` header (4 bytes).
pub const NLA_HDRLEN: usize = 4;

#[inline]
pub const fn nlmsg_align(len: usize) -> usize {
    (len + 3) & !3
}

#[inline]
pub const fn nla_align(len: usize) -> usize {
    (len + 3) & !3
}

// ============================================================================
// Netlink Socket State & Registry
// ============================================================================

struct NetlinkRxMsg {
    data: AdmittedVec<u8>,
    src_groups: u32,
    _arc_charge: HeapCharge,
}

impl NetlinkRxMsg {
    fn try_new_arc(data: AdmittedVec<u8>, src_groups: u32) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketPayload, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            data,
            src_groups,
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }
}

struct NetlinkRxQueue {
    msgs: AdmittedDeque<Arc<NetlinkRxMsg>>,
    total_bytes: usize,
    /// Number of popped non-peek messages currently in usercopy (`recv_with_commit`).
    /// Counted against `MAX_NETLINK_RX_MSGS` and reserved in `msgs` capacity so
    /// restoring a message after a faulting usercopy is strictly infallible (`#449`).
    in_flight_pops: usize,
    /// Payload bytes belonging to `in_flight_pops` so restored messages never exceed
    /// `MAX_NETLINK_RX_BYTES`.
    in_flight_bytes: usize,
}

impl NetlinkRxQueue {
    const fn new() -> Self {
        Self {
            msgs: AdmittedDeque::new(HeapClass::SocketPayload),
            total_bytes: 0,
            in_flight_pops: 0,
            in_flight_bytes: 0,
        }
    }

    fn push_arc(&mut self, msg: Arc<NetlinkRxMsg>) -> Result<(), SyscallError> {
        let len = msg.data.len();
        let effective_msgs = self.msgs.len().saturating_add(self.in_flight_pops);
        let effective_bytes = self.total_bytes.saturating_add(self.in_flight_bytes);
        if effective_msgs >= MAX_NETLINK_RX_MSGS
            || effective_bytes.saturating_add(len) > MAX_NETLINK_RX_BYTES
        {
            return Err(SyscallError::ENOBUFS);
        }
        // Preserve capacity for all `in_flight_pops` plus the new slot so
        // `restore_popped` can always `push_front_reserved` with zero allocation.
        let reserve_need = self.in_flight_pops.saturating_add(1);
        self.msgs
            .try_reserve(reserve_need)
            .map_err(|_| SyscallError::ENOMEM)?;
        self.msgs
            .push_back_reserved(msg)
            .map_err(|_| SyscallError::ENOMEM)?;
        self.total_bytes = self.total_bytes.saturating_add(len);
        Ok(())
    }

    /// Transactionally enqueue a multi-chunk response batch: either every chunk
    /// fits within `(MAX_NETLINK_RX_MSGS, MAX_NETLINK_RX_BYTES)` and is pushed
    /// atomically, or `ENOBUFS`/`ENOMEM` is returned with zero partial chunks.
    fn push_batch_arcs(
        &mut self,
        msgs: AdmittedVec<Arc<NetlinkRxMsg>>,
    ) -> Result<(), SyscallError> {
        let count = msgs.len();
        if count == 0 {
            return Ok(());
        }
        let mut total_add = 0usize;
        for msg in msgs.as_slice() {
            total_add = total_add
                .checked_add(msg.data.len())
                .ok_or(SyscallError::ENOBUFS)?;
        }
        let effective_msgs = self.msgs.len().saturating_add(self.in_flight_pops);
        let effective_bytes = self.total_bytes.saturating_add(self.in_flight_bytes);
        if effective_msgs.saturating_add(count) > MAX_NETLINK_RX_MSGS
            || effective_bytes.saturating_add(total_add) > MAX_NETLINK_RX_BYTES
        {
            return Err(SyscallError::ENOBUFS);
        }
        self.msgs
            .try_reserve(count.saturating_add(self.in_flight_pops))
            .map_err(|_| SyscallError::ENOMEM)?;
        for msg in msgs {
            let len = msg.data.len();
            self.msgs
                .push_back_reserved(msg)
                .map_err(|_| SyscallError::ENOMEM)?;
            self.total_bytes = self.total_bytes.saturating_add(len);
        }
        Ok(())
    }

    /// Clone a shared `Arc` reference to the front message for `MSG_PEEK` without
    /// removing it from `rx_queue`, so concurrent readers and `poll`/`epoll` never
    /// observe a falsely empty queue (`#449` kc-socket-syscalls-14).
    fn peek_arc(&self) -> Option<Arc<NetlinkRxMsg>> {
        self.msgs.front().map(Arc::clone)
    }

    /// Pop the front message while retaining its deque slot capacity and tracking
    /// it in `in_flight_pops` until either `commit_popped` or `restore_popped`.
    fn pop_for_recv(&mut self) -> Option<Arc<NetlinkRxMsg>> {
        let msg = self.msgs.pop_front_retaining_capacity()?;
        let len = msg.data.len();
        self.total_bytes = self.total_bytes.saturating_sub(len);
        self.in_flight_pops = self.in_flight_pops.saturating_add(1);
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(len);
        Some(msg)
    }

    fn commit_popped(&mut self, len: usize) {
        self.in_flight_pops = self.in_flight_pops.saturating_sub(1);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(len);
    }

    fn restore_popped(&mut self, msg: Arc<NetlinkRxMsg>) {
        let len = msg.data.len();
        self.in_flight_pops = self.in_flight_pops.saturating_sub(1);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(len);
        match self.msgs.push_front_reserved(msg) {
            Ok(()) => {
                self.total_bytes = self.total_bytes.saturating_add(len);
            }
            Err(msg) => {
                debug_assert!(
                    false,
                    "NetlinkRxQueue::restore_popped: reserved capacity invariant broken"
                );
                if self.msgs.try_push_front(msg).is_ok() {
                    self.total_bytes = self.total_bytes.saturating_add(len);
                }
            }
        }
    }

    fn peek_len(&self) -> Option<usize> {
        self.msgs.front().map(|m| m.data.len())
    }

    fn is_empty(&self) -> bool {
        self.msgs.is_empty()
    }
}

/// Kernel state for a single `AF_NETLINK` socket.
pub struct NetlinkSocketState {
    pub id: u64,
    pub net_ns: Arc<NetNamespace>,
    /// Owning user namespace captured at `socket(AF_NETLINK, ...)` creation
    /// (matches Linux `sk_user_ns(nlsk)` for UID translation in `SOCK_DIAG`).
    pub user_ns: Arc<crate::user_namespace::UserNamespace>,
    /// Capability snapshot captured from the opening process at
    /// `socket(AF_NETLINK, ...)` creation (CVE-2014-0181 / Linux
    /// `netlink_ns_capable`): privileged requests require both the opener and
    /// the current writer to hold the required capability.
    pub opener_caps: NetlinkCallerCaps,
    /// Whether the socket opener held root-userns `CAP_AUDIT_READ` at creation
    /// time (required alongside the current caller for `NETLINK_AUDIT`
    /// multicast group subscriptions).
    pub opener_audit_read: bool,
    /// Host UID charged in `NETLINK_TABLE.uid_counts` (`u32::MAX` for unmapped userns UIDs).
    quota_host_uid: u32,
    pub sock_type: u32,
    pub protocol: u32,
    pub port_id: AtomicU32,
    pub groups: AtomicU32,
    pub bound: AtomicBool,
    bind_lock: Mutex<()>,
    pub file_status_flags: Arc<AtomicU32>,
    passcred: AtomicBool,
    has_bpf_filter: AtomicBool,
    bpf_filter: Mutex<Option<Arc<dyn net::SocketBpfFilter>>>,
    refcount: AtomicU32,
    rx_queue: Mutex<NetlinkRxQueue>,
    _heap_charge: HeapCharge,
}

impl NetlinkSocketState {
    #[inline]
    pub fn net_ns_id(&self) -> NamespaceId {
        self.net_ns.id()
    }

    /// Build an LSM `NetCtx` for MAC mediation on `AF_NETLINK` operations.
    /// Encodes `AF_NETLINK` as `proto = 16` so policies can distinguish netlink
    /// control sockets from AF_UNIX (1), TCP (6), and UDP (17).
    #[inline]
    pub fn lsm_ctx(&self, cap_id: Option<cap::CapId>) -> lsm::NetCtx {
        lsm::NetCtx {
            socket_id: self.id,
            proto: 16,
            local: self.port_id.load(Ordering::Acquire) as u64,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: cap_id,
        }
    }

    #[inline]
    pub fn file_status_flags(&self) -> u32 {
        self.file_status_flags.load(Ordering::Acquire)
    }

    #[inline]
    pub fn file_status_flags_arc(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.file_status_flags)
    }

    #[inline]
    pub fn set_file_status_flags(&self, flags: u32) {
        self.file_status_flags.store(flags, Ordering::Release);
    }

    #[inline]
    pub fn passcred(&self) -> bool {
        self.passcred.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_passcred(&self, enabled: bool) {
        self.passcred.store(enabled, Ordering::Release);
    }

    #[inline]
    pub fn set_bpf_filter(&self, filter: Arc<dyn net::SocketBpfFilter>) {
        // Drop any displaced filter strictly outside `self.bpf_filter.lock()` because
        // `KernelJitExecRegion::drop` acquires kernel PT lock + cross-CPU TLB shootdown.
        let old = {
            let mut guard = self.bpf_filter.lock();
            let prev = guard.replace(filter);
            self.has_bpf_filter.store(true, Ordering::Release);
            prev
        };
        drop(old);
    }

    #[inline]
    pub fn detach_bpf_filter(&self) -> bool {
        let old = {
            let mut guard = self.bpf_filter.lock();
            let prev = guard.take();
            self.has_bpf_filter.store(false, Ordering::Release);
            prev
        };
        let had = old.is_some();
        drop(old);
        had
    }

    #[inline]
    pub fn eval_bpf_filter(&self, pkt: &[u8]) -> Option<usize> {
        if !self.has_bpf_filter.load(Ordering::Acquire) {
            return None;
        }
        let filter = self.bpf_filter.lock().clone()?;
        Some(filter.filter_packet(pkt, &net::BpfPktMeta::default()))
    }

    /// Increment FD reference count using checked arithmetic (prevents wraparound
    /// and forbids `0 -> 1` resurrection after final close).
    pub fn increment_refcount(&self) -> bool {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur > 0).then(|| cur.checked_add(1)).flatten()
            })
            .is_ok()
    }

    /// Decrement FD reference count, returning the new count (`0` triggers close).
    pub fn decrement_refcount(&self) -> u32 {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(1))
            })
            .map(|prev| prev.saturating_sub(1))
            .unwrap_or(0)
    }

    #[inline]
    pub fn is_nonblocking(&self) -> bool {
        const O_NONBLOCK: u32 = 0o4000;
        (self.file_status_flags.load(Ordering::Acquire) & O_NONBLOCK) != 0
    }

    /// Return current poll readiness (`(readable, writable)`).
    pub fn poll_readiness(&self) -> (bool, bool) {
        let readable = !self.rx_queue.lock().is_empty();
        (readable, true)
    }

    /// Transactionally receive (or peek) the front queued response message,
    /// distinguishing an empty queue (`Ok(None)`) from a callback error (`Err`).
    ///
    /// - When `peek == true`, clones an `Arc` handle to the front message under
    ///   `rx_queue` without removing it so concurrent readers never observe a
    ///   falsely empty queue (`#449` kc-socket-syscalls-14).
    /// - When `peek == false`, pops with retained/reserved capacity and drops
    ///   `rx_queue` before invoking `on_msg` (usercopy). If `on_msg` returns an
    ///   error (`EFAULT`/`EINVAL`), infallibly restores the message to the front
    ///   of `rx_queue` and calls `notify_wait_key(WaitKey::NetlinkSocket(id))`
    ///   so concurrent sleeping readers are never stranded.
    pub fn try_recv_with_commit<T, F>(
        &self,
        peek: bool,
        on_msg: F,
    ) -> Result<Option<T>, SyscallError>
    where
        F: FnOnce(&[u8], u32) -> Result<T, SyscallError>,
    {
        if peek {
            let Some(msg) = self.rx_queue.lock().peek_arc() else {
                return Ok(None);
            };
            return on_msg(msg.data.as_slice(), msg.src_groups).map(Some);
        }

        let Some(msg) = self.rx_queue.lock().pop_for_recv() else {
            return Ok(None);
        };
        struct InFlightRecvGuard<'a> {
            sock: &'a NetlinkSocketState,
            msg: Option<Arc<NetlinkRxMsg>>,
        }
        impl Drop for InFlightRecvGuard<'_> {
            fn drop(&mut self) {
                if let Some(msg) = self.msg.take() {
                    self.sock.rx_queue.lock().restore_popped(msg);
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::NetlinkSocket(
                        self.sock.id,
                    ));
                }
            }
        }
        let mut guard = InFlightRecvGuard {
            sock: self,
            msg: Some(msg),
        };
        let res = {
            let m = guard.msg.as_ref().expect("in-flight netlink msg present");
            on_msg(m.data.as_slice(), m.src_groups)
        };
        match res {
            Ok(val) => {
                if let Some(consumed) = guard.msg.take() {
                    let len = consumed.data.len();
                    self.rx_queue.lock().commit_popped(len);
                    drop(consumed);
                }
                Ok(Some(val))
            }
            Err(err) => Err(err),
        }
    }

    /// Transactionally receive (or peek) the front queued response message,
    /// mapping an empty queue to `Err(SyscallError::EAGAIN)`.
    pub fn recv_with_commit<T, F>(&self, peek: bool, on_msg: F) -> Result<T, SyscallError>
    where
        F: FnOnce(&[u8], u32) -> Result<T, SyscallError>,
    {
        self.try_recv_with_commit(peek, on_msg)?
            .ok_or(SyscallError::EAGAIN)
    }

    pub fn peek_message_len(&self) -> Option<usize> {
        self.rx_queue.lock().peek_len()
    }

    /// Subscribe to a 1-based Netlink multicast group (`NETLINK_ADD_MEMBERSHIP`).
    pub fn add_membership(&self, group_num: i32) -> Result<(), SyscallError> {
        if !(1..=32).contains(&group_num) {
            return Err(SyscallError::EINVAL);
        }
        let bit = 1u32 << ((group_num - 1) as u32);
        self.groups.fetch_or(bit, Ordering::AcqRel);
        Ok(())
    }

    /// Unsubscribe from a 1-based Netlink multicast group (`NETLINK_DROP_MEMBERSHIP`).
    pub fn drop_membership(&self, group_num: i32) -> Result<(), SyscallError> {
        if !(1..=32).contains(&group_num) {
            return Err(SyscallError::EINVAL);
        }
        let bit = 1u32 << ((group_num - 1) as u32);
        self.groups.fetch_and(!bit, Ordering::AcqRel);
        Ok(())
    }

    /// Enqueue a response message and wake any `poll`/`epoll` waiters.
    fn enqueue_response(&self, msg: AdmittedVec<u8>) -> Result<(), SyscallError> {
        self.enqueue_with_group(msg, 0)
    }

    /// Atomically enqueue a multi-part dump batch and wake waiters (all-or-nothing).
    fn enqueue_response_batch(
        &self,
        mut chunks: AdmittedVec<AdmittedVec<u8>>,
    ) -> Result<(), SyscallError> {
        if self.has_bpf_filter.load(Ordering::Acquire) {
            let mut filtered = AdmittedVec::new(HeapClass::SocketPayload);
            filtered
                .try_reserve(chunks.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            for mut chunk in chunks.into_iter() {
                if let Some(keep) = self.eval_bpf_filter(chunk.as_slice()) {
                    if keep == 0 {
                        continue;
                    }
                    if keep < chunk.len() {
                        chunk = AdmittedVec::try_copy_from_slice(
                            HeapClass::SocketPayload,
                            &chunk.as_slice()[..keep],
                        )
                        .map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
                filtered.try_push(chunk).map_err(|_| SyscallError::ENOMEM)?;
            }
            chunks = filtered;
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let mut wrapped = AdmittedVec::new(HeapClass::SocketPayload);
        wrapped
            .try_reserve(chunks.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        for chunk in chunks.into_iter() {
            let arc_msg = NetlinkRxMsg::try_new_arc(chunk, 0)?;
            wrapped
                .try_push(arc_msg)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        self.rx_queue.lock().push_batch_arcs(wrapped)?;
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::NetlinkSocket(self.id));
        Ok(())
    }

    /// Enqueue a message with optional multicast group bitmask and wake waiters.
    fn enqueue_with_group(
        &self,
        mut msg: AdmittedVec<u8>,
        src_groups: u32,
    ) -> Result<(), SyscallError> {
        if let Some(keep) = self.eval_bpf_filter(msg.as_slice()) {
            if keep == 0 {
                return Ok(());
            }
            if keep < msg.len() {
                msg = AdmittedVec::try_copy_from_slice(
                    HeapClass::SocketPayload,
                    &msg.as_slice()[..keep],
                )
                .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        let arc_msg = NetlinkRxMsg::try_new_arc(msg, src_groups)?;
        self.rx_queue.lock().push_arc(arc_msg)?;
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::NetlinkSocket(self.id));
        Ok(())
    }

    /// Ensure the socket has a non-zero port ID (auto-assigns `fallback_pid` if unbound).
    pub fn ensure_port_id(&self, fallback_pid: u32) -> u32 {
        let cur = self.port_id.load(Ordering::Acquire);
        if cur != 0 {
            return cur;
        }
        let assigned = if fallback_pid != 0 {
            fallback_pid
        } else {
            (self.id as u32).max(1)
        };
        let _ = self
            .port_id
            .compare_exchange(0, assigned, Ordering::AcqRel, Ordering::Acquire);
        self.port_id.load(Ordering::Acquire)
    }

    /// Bind this Netlink socket to `(nl_pid, nl_groups)`.
    pub fn bind(&self, req_pid: u32, groups: u32, fallback_pid: u32) -> Result<(), SyscallError> {
        let _bind_guard = self.bind_lock.lock();
        if self.bound.load(Ordering::Acquire) {
            let cur_pid = self.port_id.load(Ordering::Acquire);
            if req_pid != 0 && req_pid != cur_pid {
                return Err(SyscallError::EINVAL);
            }
            self.groups.store(groups, Ordering::Release);
            return Ok(());
        }
        let pid = if req_pid == 0 {
            if fallback_pid != 0 {
                fallback_pid
            } else {
                (self.id as u32).max(1)
            }
        } else {
            req_pid
        };
        self.port_id.store(pid, Ordering::Release);
        self.groups.store(groups, Ordering::Release);
        self.bound.store(true, Ordering::Release);
        Ok(())
    }
}

/// Shared S7 ledger for `AF_NETLINK` socket quotas (effective host UID,
/// `NETLINK_ROOT_RESERVE_SOCKETS` reserved exclusively for initial-`user_ns` host root).
static NETLINK_SOCKET_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::NetlinkSocket, HeapClass::SocketObject);

const NETLINK_SOCKET_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    MAX_NETLINK_SOCKETS as u64,
    NETLINK_ROOT_RESERVE_SOCKETS as u64,
    MAX_NETLINK_SOCKETS_PER_UID as u64,
);

#[inline]
fn map_netlink_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENFILE,
    }
}

struct RegisteredNetlink<'a> {
    sock: Arc<NetlinkSocketState>,
    _quota: LedgerGuard<'a>,
}

struct NetlinkSocketTable<'a> {
    sockets: AdmittedMap<u64, RegisteredNetlink<'a>>,
    ledger: &'a ResourceLedger,
}

impl<'a> NetlinkSocketTable<'a> {
    const fn new(ledger: &'a ResourceLedger) -> Self {
        Self {
            sockets: AdmittedMap::new(HeapClass::SocketObject),
            ledger,
        }
    }

    #[cfg(test)]
    fn uid_count(&self, host_uid: u32) -> usize {
        self.ledger.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
    }

    #[cfg(test)]
    fn check_socket_quota(
        total_live: usize,
        uid_live: usize,
        host_uid: u32,
    ) -> Result<(), SyscallError> {
        let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
        ResourceLedger::check_policy_only(
            total_live as u64,
            uid_live as u64,
            principal,
            1,
            NETLINK_SOCKET_POLICY,
        )
        .map_err(map_netlink_ledger_err)
    }

    fn try_register(&mut self, id: u64, sock: Arc<NetlinkSocketState>) -> Result<(), SyscallError> {
        let host_uid = sock.quota_host_uid;
        let in_initial_user_ns = host_uid != UNMAPPED_HOST_UID && sock.user_ns.is_root();
        let principal = ResourcePrincipal::effective_host_uid(host_uid, in_initial_user_ns);
        self.ledger
            .check_reserve(principal, 1, NETLINK_SOCKET_POLICY)
            .map_err(map_netlink_ledger_err)?;
        let prepared = self
            .sockets
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let quota = self
            .ledger
            .try_reserve(principal, 1, NETLINK_SOCKET_POLICY)
            .map_err(map_netlink_ledger_err)?;
        if let Some(p) = prepared {
            let _ = self.sockets.install_prepared_deferred(p);
        }
        self.sockets
            .insert_unique_reserved(
                id,
                RegisteredNetlink {
                    sock,
                    _quota: quota,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)
    }

    fn unregister(&mut self, id: u64) -> Option<Arc<NetlinkSocketState>> {
        self.sockets.remove(&id).map(|entry| entry.sock)
    }
}

static NEXT_NETLINK_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_AUTO_VETH_SEQ: AtomicU64 = AtomicU64::new(0);
static NETLINK_TABLE: RwLock<NetlinkSocketTable<'static>> =
    RwLock::new(NetlinkSocketTable::new(&NETLINK_SOCKET_LEDGER));

fn alloc_netlink_id() -> Result<u64, SyscallError> {
    NEXT_NETLINK_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

fn alloc_auto_veth_seq() -> Result<u64, SyscallError> {
    NEXT_AUTO_VETH_SEQ
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

static NEXT_UEVENT_SEQNUM: AtomicU64 = AtomicU64::new(1);

fn alloc_uevent_seqnum() -> u64 {
    NEXT_UEVENT_SEQNUM
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .unwrap_or(u64::MAX)
}

/// Broadcast a Netlink notification to every socket matching `(protocol, net_ns_id)`
/// that has subscribed to `group_bit`. Best-effort per subscriber: full queues drop
/// only for that subscriber without disturbing the triggering control-plane call.
///
/// Preserves `NETLINK_TABLE`'s leaf-lock invariant by collecting matching socket
/// `Arc`s into fixed-capacity stack batches under `NETLINK_TABLE.read()` and
/// performing heap copies, `rx_queue` pushes, and `wait_key` wakeups strictly
/// after dropping the read guard.
pub fn broadcast_netlink_group(protocol: u32, net_ns_id: u64, group_bit: u32, payload: &[u8]) {
    if group_bit == 0 || payload.is_empty() {
        return;
    }
    const BATCH_CAP: usize = 32;
    let mut after_id: u64 = 0;
    loop {
        let mut batch: [Option<Arc<NetlinkSocketState>>; BATCH_CAP] = [const { None }; BATCH_CAP];
        let mut count = 0usize;
        let mut max_seen_id = after_id;
        {
            let table = NETLINK_TABLE.read();
            for (&id, entry) in table.sockets.iter() {
                let sock = &entry.sock;
                if id <= after_id {
                    continue;
                }
                if sock.protocol != protocol || sock.net_ns.id().0 != net_ns_id {
                    continue;
                }
                if (sock.groups.load(Ordering::Acquire) & group_bit) == 0 {
                    continue;
                }
                batch[count] = Some(Arc::clone(sock));
                count += 1;
                if id > max_seen_id {
                    max_seen_id = id;
                }
                if count == BATCH_CAP {
                    break;
                }
            }
        }
        for slot in batch.iter_mut().take(count) {
            if let Some(sock) = slot.take() {
                if let Ok(copy) =
                    AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, payload)
                {
                    let _ = sock.enqueue_with_group(copy, group_bit);
                }
            }
        }
        if count < BATCH_CAP {
            break;
        }
        after_id = max_seen_id;
    }
}

/// Emit a Linux `NETLINK_KOBJECT_UEVENT` notification for a network device event
/// (`ACTION=add` or `ACTION=remove`) scoped to `net_ns_id`.
pub fn emit_netdev_uevent(net_ns_id: u64, action: &str, ifname: &str, ifindex: u32) {
    let seq = alloc_uevent_seqnum();
    let mut msg = AdmittedString::new(HeapClass::SocketPayload);
    if msg.try_reserve(256).is_err() {
        return;
    }
    if write!(
        &mut msg,
        "{action}@/devices/virtual/net/{ifname}\0ACTION={action}\0DEVPATH=/devices/virtual/net/{ifname}\0SUBSYSTEM=net\0INTERFACE={ifname}\0IFINDEX={ifindex}\0SEQNUM={seq}\0"
    )
    .is_err()
    {
        return;
    }
    broadcast_netlink_group(
        NETLINK_KOBJECT_UEVENT,
        net_ns_id,
        UEVENT_MCAST_GROUP_BIT,
        msg.as_str().as_bytes(),
    );
}

/// Broadcast a pre-formatted NUL-separated `kobject_uevent` payload from `drivers::bus`
/// to root-namespace `NETLINK_KOBJECT_UEVENT` subscribers.
pub fn broadcast_raw_uevent(payload: &[u8]) {
    broadcast_netlink_group(NETLINK_KOBJECT_UEVENT, 0, UEVENT_MCAST_GROUP_BIT, payload);
}

/// Broadcast an `RTNLGRP_LINK` (`RTM_NEWLINK` / `RTM_DELLINK`) notification for a VLAN.
pub fn broadcast_vlan_link_event(ns_id: u64, msg_type: u16, snap: &net::vlan::VlanSnapshot) {
    let mut b = NlMsgBuilder::new();
    if append_vlan_ifinfomsg(&mut b, msg_type, 0, 0, 0, snap).is_ok() {
        let msg = b.into_vec();
        broadcast_netlink_group(
            NETLINK_ROUTE,
            ns_id,
            1u32 << (RTNLGRP_LINK - 1),
            msg.as_slice(),
        );
    }
}

/// Broadcast `RTM_DELLINK` (`RTNLGRP_LINK`) and `ACTION=remove` uevents for every
/// cascade-deleted VLAN ifindex in `drained`.
pub(crate) fn broadcast_drained_vlans(ns_id: u64, drained: &net::vlan::DrainedVlans) {
    for &vidx in drained.as_slice() {
        broadcast_rtnl_link(
            ns_id,
            RTM_DELLINK,
            vidx,
            0,
            "",
            net::DEFAULT_ETH_MTU,
            crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
            [0u8; 6],
            Some("vlan"),
        );
        emit_netdev_uevent(ns_id, "remove", "", vidx);
    }
}

/// Global `NETLINK_AUDIT` subsystem status state.
///
/// Dynamic ring counters (`backlog_limit`, `backlog`, `lost`) are queried
/// directly from `audit::netlink_status()` so `AUDIT_GET` always reflects the
/// live audit ring rather than stale shadow copies.
struct AuditNetlinkState {
    /// `1` = enabled, `2` = immutable locked until reboot.
    enabled: u32,
    user_events_logged: u64,
}

static AUDIT_NETLINK_STATE: Mutex<AuditNetlinkState> = Mutex::new(AuditNetlinkState {
    enabled: 1,
    user_events_logged: 0,
});

/// Create and register a new `AF_NETLINK` socket bound to `net_ns` in the root user namespace.
pub fn create_netlink_socket(
    net_ns: Arc<NetNamespace>,
    sock_type: u32,
    protocol: u32,
    status_flags: u32,
) -> Result<Arc<NetlinkSocketState>, SyscallError> {
    create_netlink_socket_in_user_ns(
        net_ns,
        Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE),
        sock_type,
        protocol,
        status_flags,
        NetlinkCallerCaps::all(true),
        true,
    )
}

/// Create and register a new `AF_NETLINK` socket bound to `net_ns` and `user_ns`
/// with the opener's captured capability snapshot (charged to host root UID 0).
pub fn create_netlink_socket_in_user_ns(
    net_ns: Arc<NetNamespace>,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    sock_type: u32,
    protocol: u32,
    status_flags: u32,
    opener_caps: NetlinkCallerCaps,
    opener_audit_read: bool,
) -> Result<Arc<NetlinkSocketState>, SyscallError> {
    create_netlink_socket_for_host_uid(
        net_ns,
        user_ns,
        sock_type,
        protocol,
        status_flags,
        opener_caps,
        opener_audit_read,
        Some(0),
    )
}

/// Create and register a new `AF_NETLINK` socket charged against the opener's
/// host-mapped UID (`None` maps to non-root bucket `u32::MAX`) (#449).
#[allow(clippy::too_many_arguments)]
pub fn create_netlink_socket_for_host_uid(
    net_ns: Arc<NetNamespace>,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    sock_type: u32,
    protocol: u32,
    status_flags: u32,
    opener_caps: NetlinkCallerCaps,
    opener_audit_read: bool,
    opener_host_uid: Option<u32>,
) -> Result<Arc<NetlinkSocketState>, SyscallError> {
    if !is_supported_netlink_protocol(protocol) {
        return Err(SyscallError::EPROTONOSUPPORT);
    }
    let id = alloc_netlink_id()?;
    let charge_bytes =
        arc_charge_bytes::<NetlinkSocketState>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::SocketObject, charge_bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;

    let status_arc =
        Arc::try_new(AtomicU32::new(status_flags)).map_err(|_| SyscallError::ENOMEM)?;
    let sock = Arc::try_new(NetlinkSocketState {
        id,
        net_ns,
        user_ns,
        opener_caps,
        opener_audit_read,
        quota_host_uid: opener_host_uid.unwrap_or(u32::MAX),
        sock_type,
        protocol,
        port_id: AtomicU32::new(0),
        groups: AtomicU32::new(0),
        bound: AtomicBool::new(false),
        bind_lock: Mutex::new(()),
        file_status_flags: status_arc,
        passcred: AtomicBool::new(false),
        has_bpf_filter: AtomicBool::new(false),
        bpf_filter: Mutex::new(None),
        refcount: AtomicU32::new(1),
        rx_queue: Mutex::new(NetlinkRxQueue::new()),
        _heap_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    NETLINK_TABLE.write().try_register(id, Arc::clone(&sock))?;
    Ok(sock)
}

/// Look up a live `NetlinkSocketState` by ID.
pub fn get_netlink_socket(id: u64) -> Option<Arc<NetlinkSocketState>> {
    NETLINK_TABLE
        .read()
        .sockets
        .get(&id)
        .map(|entry| Arc::clone(&entry.sock))
}

/// Remove a Netlink socket from the global registry on final `close()`.
pub fn close_netlink_socket(id: u64) {
    let removed = NETLINK_TABLE.write().unregister(id);
    drop(removed);
    crate::epoll::detach_watches_for_wait_key(crate::wait_key::WaitKey::NetlinkSocket(id));
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::NetlinkSocket(id));
}

// ============================================================================
// Wire Serialization & Parsing Helpers
// ============================================================================

/// Parsed Netlink message header.
#[derive(Debug, Clone, Copy)]
struct ParsedNlHdr {
    nlmsg_len: u32,
    nlmsg_type: u16,
    nlmsg_flags: u16,
    nlmsg_seq: u32,
    nlmsg_pid: u32,
}

fn parse_nl_hdr(buf: &[u8]) -> Option<ParsedNlHdr> {
    if buf.len() < NLMSG_HDRLEN {
        return None;
    }
    Some(ParsedNlHdr {
        nlmsg_len: u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]),
        nlmsg_type: u16::from_ne_bytes([buf[4], buf[5]]),
        nlmsg_flags: u16::from_ne_bytes([buf[6], buf[7]]),
        nlmsg_seq: u32::from_ne_bytes([buf[8], buf[9], buf[10], buf[11]]),
        nlmsg_pid: u32::from_ne_bytes([buf[12], buf[13], buf[14], buf[15]]),
    })
}

/// Growable builder for one or more aligned Netlink wire messages.
struct NlMsgBuilder {
    buf: AdmittedVec<u8>,
}

impl NlMsgBuilder {
    fn new() -> Self {
        Self {
            buf: AdmittedVec::new(HeapClass::SocketPayload),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), SyscallError> {
        self.buf
            .try_reserve(bytes.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        for &b in bytes {
            self.buf.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(())
    }

    fn push_zeros(&mut self, count: usize) -> Result<(), SyscallError> {
        self.buf
            .try_reserve(count)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..count {
            self.buf.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(())
    }

    /// Begin a new Netlink message, returning its starting byte offset.
    fn begin_msg(
        &mut self,
        msg_type: u16,
        flags: u16,
        seq: u32,
        pid: u32,
    ) -> Result<usize, SyscallError> {
        let start = self.buf.len();
        self.push_bytes(&0u32.to_ne_bytes())?;
        self.push_bytes(&msg_type.to_ne_bytes())?;
        self.push_bytes(&flags.to_ne_bytes())?;
        self.push_bytes(&seq.to_ne_bytes())?;
        self.push_bytes(&pid.to_ne_bytes())?;
        Ok(start)
    }

    /// Patch `nlmsg_len` and pad the message to 4-byte alignment.
    fn finish_msg(&mut self, start: usize) -> Result<(), SyscallError> {
        let raw_len = self.buf.len() - start;
        let aligned = nlmsg_align(raw_len);
        self.push_zeros(aligned - raw_len)?;
        let len_bytes = (raw_len as u32).to_ne_bytes();
        self.buf.as_mut_slice()[start..start + 4].copy_from_slice(&len_bytes);
        Ok(())
    }

    /// Append a flat `nlattr` `(nla_type, payload)` with 4-byte padding.
    fn put_attr(&mut self, attr_type: u16, payload: &[u8]) -> Result<(), SyscallError> {
        let total = NLA_HDRLEN
            .checked_add(payload.len())
            .ok_or(SyscallError::EINVAL)?;
        if total > u16::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
        let aligned = nla_align(total);
        self.push_bytes(&(total as u16).to_ne_bytes())?;
        self.push_bytes(&attr_type.to_ne_bytes())?;
        self.push_bytes(payload)?;
        self.push_zeros(aligned - total)?;
        Ok(())
    }

    fn put_attr_u32(&mut self, attr_type: u16, val: u32) -> Result<(), SyscallError> {
        self.put_attr(attr_type, &val.to_ne_bytes())
    }

    fn put_attr_strz(&mut self, attr_type: u16, s: &str) -> Result<(), SyscallError> {
        let total = NLA_HDRLEN
            .checked_add(s.len())
            .and_then(|v| v.checked_add(1))
            .ok_or(SyscallError::EINVAL)?;
        if total > u16::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
        let aligned = nla_align(total);
        self.push_bytes(&(total as u16).to_ne_bytes())?;
        self.push_bytes(&attr_type.to_ne_bytes())?;
        self.push_bytes(s.as_bytes())?;
        self.push_bytes(&[0u8])?;
        self.push_zeros(aligned - total)?;
        Ok(())
    }

    /// Begin a nested `nlattr` container, returning its starting byte offset.
    fn begin_nested(&mut self, attr_type: u16) -> Result<usize, SyscallError> {
        let start = self.buf.len();
        self.push_bytes(&0u16.to_ne_bytes())?;
        self.push_bytes(&(attr_type | NLA_F_NESTED).to_ne_bytes())?;
        Ok(start)
    }

    /// Patch `nla_len` for a nested `nlattr` container.
    fn finish_nested(&mut self, start: usize) -> Result<(), SyscallError> {
        let len = self.buf.len() - start;
        if len > u16::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
        let aligned = nla_align(len);
        self.push_zeros(aligned - len)?;
        self.buf.as_mut_slice()[start..start + 2].copy_from_slice(&(len as u16).to_ne_bytes());
        Ok(())
    }

    fn into_vec(self) -> AdmittedVec<u8> {
        self.buf
    }
}

/// Strict iterator over 4-byte-aligned `nlattr` entries in `slice`.
///
/// Surfaces `Err(SyscallError::EINVAL)` on malformed attribute lengths instead
/// of silently truncating the attribute stream.
struct NlaIter<'a> {
    rest: &'a [u8],
}

impl<'a> NlaIter<'a> {
    fn new(slice: &'a [u8]) -> Self {
        Self { rest: slice }
    }
}

impl<'a> Iterator for NlaIter<'a> {
    type Item = Result<(u16, &'a [u8]), SyscallError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        if self.rest.len() < NLA_HDRLEN {
            self.rest = &[];
            return Some(Err(SyscallError::EINVAL));
        }
        let nla_len = u16::from_ne_bytes([self.rest[0], self.rest[1]]) as usize;
        let nla_type = u16::from_ne_bytes([self.rest[2], self.rest[3]]) & NLA_TYPE_MASK;
        if nla_len < NLA_HDRLEN || nla_len > self.rest.len() {
            self.rest = &[];
            return Some(Err(SyscallError::EINVAL));
        }
        let payload = &self.rest[NLA_HDRLEN..nla_len];
        let step = nla_align(nla_len).min(self.rest.len());
        self.rest = &self.rest[step..];
        Some(Ok((nla_type, payload)))
    }
}

fn parse_nla_str(payload: &[u8]) -> Result<&str, SyscallError> {
    let end = payload
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(payload.len());
    core::str::from_utf8(&payload[..end]).map_err(|_| SyscallError::EINVAL)
}

fn parse_nla_u32(payload: &[u8]) -> Result<u32, SyscallError> {
    if payload.len() != 4 {
        return Err(SyscallError::EINVAL);
    }
    Ok(u32::from_ne_bytes([
        payload[0], payload[1], payload[2], payload[3],
    ]))
}

fn parse_nla_i32(payload: &[u8]) -> Result<i32, SyscallError> {
    if payload.len() != 4 {
        return Err(SyscallError::EINVAL);
    }
    Ok(i32::from_ne_bytes([
        payload[0], payload[1], payload[2], payload[3],
    ]))
}

fn parse_nla_ipv4(payload: &[u8]) -> Result<net::Ipv4Addr, SyscallError> {
    if payload.len() != 4 {
        return Err(SyscallError::EINVAL);
    }
    Ok(net::Ipv4Addr([
        payload[0], payload[1], payload[2], payload[3],
    ]))
}

fn map_veth_err(err: net::veth::VethError) -> SyscallError {
    match err {
        net::veth::VethError::InvalidName
        | net::veth::VethError::InvalidAddress
        | net::veth::VethError::InvalidPrefix
        | net::veth::VethError::InvalidMtu => SyscallError::EINVAL,
        net::veth::VethError::NameExists | net::veth::VethError::AddrExists => SyscallError::EEXIST,
        net::veth::VethError::NotFound => SyscallError::ENODEV,
        net::veth::VethError::Busy => SyscallError::EBUSY,
        net::veth::VethError::TableFull | net::veth::VethError::NoMemory => SyscallError::ENOMEM,
    }
}

fn map_route_err(err: net::RouteError) -> SyscallError {
    match err {
        net::RouteError::InvalidPrefix
        | net::RouteError::InvalidAddress
        | net::RouteError::InvalidGateway => SyscallError::EINVAL,
        net::RouteError::Exists => SyscallError::EEXIST,
        net::RouteError::NotFound => SyscallError::ESRCH,
        net::RouteError::TableFull => SyscallError::ENOMEM,
    }
}

// ============================================================================
// Response Builders
// ============================================================================

fn build_nlmsg_error(
    req: &ParsedNlHdr,
    err_code: i32,
    port_id: u32,
) -> Result<AdmittedVec<u8>, SyscallError> {
    let mut b = NlMsgBuilder::new();
    let start = b.begin_msg(NLMSG_ERROR, 0, req.nlmsg_seq, port_id)?;
    b.push_bytes(&err_code.to_ne_bytes())?;
    b.push_bytes(&req.nlmsg_len.to_ne_bytes())?;
    b.push_bytes(&req.nlmsg_type.to_ne_bytes())?;
    b.push_bytes(&req.nlmsg_flags.to_ne_bytes())?;
    b.push_bytes(&req.nlmsg_seq.to_ne_bytes())?;
    b.push_bytes(&req.nlmsg_pid.to_ne_bytes())?;
    b.finish_msg(start)?;
    Ok(b.into_vec())
}

fn map_bridge_err(err: net::bridge::BridgeError) -> SyscallError {
    match err {
        net::bridge::BridgeError::InvalidName
        | net::bridge::BridgeError::InvalidAddress
        | net::bridge::BridgeError::InvalidPrefix
        | net::bridge::BridgeError::InvalidMtu
        | net::bridge::BridgeError::InvalidPort => SyscallError::EINVAL,
        net::bridge::BridgeError::NameExists | net::bridge::BridgeError::AddrExists => {
            SyscallError::EEXIST
        }
        net::bridge::BridgeError::AlreadyEnslaved => SyscallError::EBUSY,
        net::bridge::BridgeError::NotFound => SyscallError::ENODEV,
        net::bridge::BridgeError::TableFull | net::bridge::BridgeError::NoMemory => {
            SyscallError::ENOMEM
        }
    }
}

fn map_tuntap_err(err: net::tuntap::TunTapError) -> SyscallError {
    match err {
        net::tuntap::TunTapError::InvalidName
        | net::tuntap::TunTapError::InvalidFlags
        | net::tuntap::TunTapError::InvalidAddress
        | net::tuntap::TunTapError::InvalidPrefix
        | net::tuntap::TunTapError::InvalidMtu
        | net::tuntap::TunTapError::InvalidPacket => SyscallError::EINVAL,
        net::tuntap::TunTapError::NameExists | net::tuntap::TunTapError::AddrExists => {
            SyscallError::EEXIST
        }
        net::tuntap::TunTapError::Busy => SyscallError::EBUSY,
        net::tuntap::TunTapError::NotFound => SyscallError::ENODEV,
        net::tuntap::TunTapError::WouldBlock => SyscallError::EAGAIN,
        net::tuntap::TunTapError::LinkDown => SyscallError::ENETDOWN,
        net::tuntap::TunTapError::TableFull | net::tuntap::TunTapError::NoMemory => {
            SyscallError::ENOMEM
        }
    }
}

fn map_vlan_err(err: net::vlan::VlanError) -> SyscallError {
    match err {
        net::vlan::VlanError::InvalidArg | net::vlan::VlanError::InvalidVlanId => {
            SyscallError::EINVAL
        }
        net::vlan::VlanError::AlreadyExists => SyscallError::EEXIST,
        net::vlan::VlanError::NotFound => SyscallError::ENODEV,
        net::vlan::VlanError::NoMemory => SyscallError::ENOMEM,
    }
}

fn lookup_virtual_ifindex_by_name(ns_id: u64, name: &str) -> Result<u32, SyscallError> {
    if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, name) {
        return Ok(v.ifindex);
    }
    if let Ok(b) = net::bridge::lookup_bridge_by_name(ns_id, name) {
        return Ok(b.ifindex);
    }
    if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
        return Ok(t.ifindex);
    }
    if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
        return Ok(v.ifindex);
    }
    Err(SyscallError::ENODEV)
}

#[allow(clippy::too_many_arguments)]
fn append_ifinfomsg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    ifi_type: u16,
    ifi_index: i32,
    ifi_flags: u32,
    name: &str,
    mtu: u32,
    txqlen: u32,
    mac: [u8; 6],
    broadcast: [u8; 6],
    veth_peer_ifindex: Option<u32>,
    link_kind: Option<&str>,
    master_ifindex: Option<u32>,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(RTM_NEWLINK, flags, seq, port_id)?;
    // struct ifinfomsg (16 bytes)
    b.push_bytes(&[RT_AF_UNSPEC, 0])?;
    b.push_bytes(&ifi_type.to_ne_bytes())?;
    b.push_bytes(&ifi_index.to_ne_bytes())?;
    b.push_bytes(&ifi_flags.to_ne_bytes())?;
    b.push_bytes(&0u32.to_ne_bytes())?; // ifi_change
    b.put_attr_strz(IFLA_IFNAME, name)?;
    b.put_attr_u32(IFLA_TXQLEN, txqlen)?;
    b.put_attr_u32(IFLA_MTU, mtu)?;
    b.put_attr(IFLA_ADDRESS, &mac)?;
    b.put_attr(IFLA_BROADCAST, &broadcast)?;
    if let Some(peer_idx) = veth_peer_ifindex {
        b.put_attr_u32(IFLA_LINK, peer_idx)?;
    }
    if let Some(master_idx) = master_ifindex {
        b.put_attr_u32(IFLA_MASTER, master_idx)?;
    }
    if let Some(kind) = link_kind {
        let li_start = b.begin_nested(IFLA_LINKINFO)?;
        b.put_attr_strz(IFLA_INFO_KIND, kind)?;
        b.finish_nested(li_start)?;
    }
    b.finish_msg(start)
}

#[allow(clippy::too_many_arguments)]
fn append_vlan_ifinfomsg(
    b: &mut NlMsgBuilder,
    msg_type: u16,
    flags: u16,
    seq: u32,
    port_id: u32,
    snap: &net::vlan::VlanSnapshot,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(msg_type, flags, seq, port_id)?;
    b.push_bytes(&[RT_AF_UNSPEC, 0])?;
    b.push_bytes(&ARPHRD_ETHER.to_ne_bytes())?;
    b.push_bytes(&(snap.ifindex as i32).to_ne_bytes())?;
    b.push_bytes(&(snap.flags as u32).to_ne_bytes())?;
    b.push_bytes(&0u32.to_ne_bytes())?;
    b.put_attr_strz(IFLA_IFNAME, snap.name_str())?;
    b.put_attr_u32(IFLA_TXQLEN, crate::net_namespace::DEFAULT_TX_QUEUE_LEN)?;
    b.put_attr_u32(IFLA_MTU, snap.mtu)?;
    b.put_attr(IFLA_ADDRESS, &snap.mac.0)?;
    b.put_attr(IFLA_BROADCAST, &[0xff; 6])?;
    b.put_attr_u32(IFLA_LINK, snap.parent_ifindex)?;
    let li_start = b.begin_nested(IFLA_LINKINFO)?;
    b.put_attr_strz(IFLA_INFO_KIND, "vlan")?;
    let data_start = b.begin_nested(IFLA_INFO_DATA)?;
    b.put_attr(IFLA_VLAN_ID, &snap.vlan_id.to_ne_bytes())?;
    b.finish_nested(data_start)?;
    b.finish_nested(li_start)?;
    b.finish_msg(start)
}

#[allow(clippy::too_many_arguments)]
fn broadcast_rtnl_link(
    net_ns_id: u64,
    msg_type: u16,
    ifindex: u32,
    flags: u32,
    name: &str,
    mtu: u32,
    txqlen: u32,
    mac: [u8; 6],
    link_kind: Option<&str>,
) {
    let mut b = NlMsgBuilder::new();
    let Ok(start) = b.begin_msg(msg_type, 0, 0, 0) else {
        return;
    };
    let ok = b.push_bytes(&[RT_AF_UNSPEC, 0]).is_ok()
        && b.push_bytes(&ARPHRD_ETHER.to_ne_bytes()).is_ok()
        && b.push_bytes(&(ifindex as i32).to_ne_bytes()).is_ok()
        && b.push_bytes(&flags.to_ne_bytes()).is_ok()
        && b.push_bytes(&0u32.to_ne_bytes()).is_ok()
        && b.put_attr_strz(IFLA_IFNAME, name).is_ok()
        && b.put_attr_u32(IFLA_TXQLEN, txqlen).is_ok()
        && b.put_attr_u32(IFLA_MTU, mtu).is_ok()
        && b.put_attr(IFLA_ADDRESS, &mac).is_ok()
        && b.put_attr(IFLA_BROADCAST, &[0xff; 6]).is_ok()
        && match link_kind {
            Some(kind) => b
                .begin_nested(IFLA_LINKINFO)
                .and_then(|li| {
                    b.put_attr_strz(IFLA_INFO_KIND, kind)?;
                    b.finish_nested(li)
                })
                .is_ok(),
            None => true,
        }
        && b.finish_msg(start).is_ok();
    if ok {
        let msg = b.into_vec();
        broadcast_netlink_group(
            NETLINK_ROUTE,
            net_ns_id,
            1u32 << (RTNLGRP_LINK - 1),
            msg.as_slice(),
        );
    }
}

fn broadcast_rtnl_addr(
    net_ns_id: u64,
    msg_type: u16,
    ifindex: u32,
    addr: net::Ipv4Addr,
    prefix_len: u8,
) {
    let mut b = NlMsgBuilder::new();
    let Ok(start) = b.begin_msg(msg_type, 0, 0, 0) else {
        return;
    };
    let ok = b
        .push_bytes(&[RT_AF_INET, prefix_len, 0x80, RT_SCOPE_UNIVERSE])
        .is_ok()
        && b.push_bytes(&ifindex.to_ne_bytes()).is_ok()
        && b.put_attr(IFA_ADDRESS, &addr.0).is_ok()
        && b.put_attr(IFA_LOCAL, &addr.0).is_ok()
        && b.finish_msg(start).is_ok();
    if ok {
        let msg = b.into_vec();
        broadcast_netlink_group(
            NETLINK_ROUTE,
            net_ns_id,
            1u32 << (RTNLGRP_IPV4_IFADDR - 1),
            msg.as_slice(),
        );
    }
}

fn broadcast_rtnl_route(net_ns_id: u64, msg_type: u16, entry: &net::Ipv4RouteEntry) {
    let mut b = NlMsgBuilder::new();
    let Ok(start) = b.begin_msg(msg_type, 0, 0, 0) else {
        return;
    };
    let scope = if entry.gateway.is_some() {
        RT_SCOPE_UNIVERSE
    } else {
        RT_SCOPE_LINK
    };
    let ok = b
        .push_bytes(&[
            RT_AF_INET,
            entry.prefix_len,
            0,
            0,
            RT_TABLE_MAIN,
            RTPROT_STATIC,
            scope,
            RTN_UNICAST,
        ])
        .is_ok()
        && b.push_bytes(&0u32.to_ne_bytes()).is_ok()
        && (entry.prefix_len == 0 || b.put_attr(RTA_DST, &entry.dst.0).is_ok())
        && match entry.gateway {
            Some(gw) => b.put_attr(RTA_GATEWAY, &gw.0).is_ok(),
            None => true,
        }
        && b.put_attr_u32(RTA_OIF, entry.ifindex).is_ok()
        && b.finish_msg(start).is_ok();
    if ok {
        let msg = b.into_vec();
        broadcast_netlink_group(
            NETLINK_ROUTE,
            net_ns_id,
            1u32 << (RTNLGRP_IPV4_ROUTE - 1),
            msg.as_slice(),
        );
    }
}

fn append_ifaddrmsg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    ifindex: u32,
    addr: net::Ipv4Addr,
    prefix_len: u8,
    scope: u8,
    label: &str,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(RTM_NEWADDR, flags, seq, port_id)?;
    // struct ifaddrmsg (8 bytes)
    b.push_bytes(&[
        RT_AF_INET, prefix_len, 0x80, /* IFA_F_PERMANENT */
        scope,
    ])?;
    b.push_bytes(&ifindex.to_ne_bytes())?;
    b.put_attr(IFA_ADDRESS, &addr.0)?;
    b.put_attr(IFA_LOCAL, &addr.0)?;
    if prefix_len < 32 {
        let mask = u32::from_be_bytes(net::netmask_from_prefix_len(prefix_len).0);
        let bcast = (u32::from_be_bytes(addr.0) | !mask).to_be_bytes();
        b.put_attr(IFA_BROADCAST, &bcast)?;
    }
    b.put_attr_strz(IFA_LABEL, label)?;
    b.finish_msg(start)
}

fn append_rtmsg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    route: &net::Ipv4RouteEntry,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(RTM_NEWROUTE, flags, seq, port_id)?;
    let scope = if route.ifindex == net::IFINDEX_LO {
        RT_SCOPE_HOST
    } else if route.gateway.is_some() {
        RT_SCOPE_UNIVERSE
    } else {
        RT_SCOPE_LINK
    };
    let rtm_type = if route.ifindex == net::IFINDEX_LO {
        RTN_LOCAL
    } else {
        RTN_UNICAST
    };
    // struct rtmsg (12 bytes)
    b.push_bytes(&[
        RT_AF_INET,
        route.prefix_len,
        0, // rtm_src_len
        0, // rtm_tos
        RT_TABLE_MAIN,
        if route.gateway.is_some() {
            RTPROT_STATIC
        } else {
            RTPROT_KERNEL
        },
        scope,
        rtm_type,
    ])?;
    b.push_bytes(&0u32.to_ne_bytes())?; // rtm_flags
    if route.prefix_len > 0 || !route.dst.is_unspecified() {
        b.put_attr(RTA_DST, &route.dst.0)?;
    }
    if let Some(gw) = route.gateway {
        b.put_attr(RTA_GATEWAY, &gw.0)?;
    }
    b.put_attr_u32(RTA_OIF, route.ifindex)?;
    if route.metric != 0 {
        b.put_attr_u32(RTA_PRIORITY, route.metric)?;
    }
    b.finish_msg(start)
}

fn append_nlmsg_done(b: &mut NlMsgBuilder, seq: u32, port_id: u32) -> Result<(), SyscallError> {
    let start = b.begin_msg(NLMSG_DONE, NLM_F_MULTI, seq, port_id)?;
    b.push_bytes(&0i32.to_ne_bytes())?;
    b.finish_msg(start)
}

// ============================================================================
// Target Network Namespace Resolution for IFLA_NET_NS_FD / IFLA_NET_NS_PID
// ============================================================================

/// Return the effective `eth0` network configuration for `ns` when `ns`
/// currently owns the primary physical Ethernet link (`has_physical_eth0()`).
///
/// The root network namespace stores `eth0` addressing in `net::network_config()`
/// (leaving `NetNamespace::net_config()` as `None`), while configured child
/// namespaces carry their own `NetConfigSnapshot`.
fn effective_net_config(ns: &NetNamespace) -> Option<net::NetConfigSnapshot> {
    if !ns.has_physical_eth0() {
        return None;
    }
    if ns.is_root() {
        Some(net::network_config())
    } else {
        ns.net_config()
    }
}

/// Check LSM `hook_net_device_move` when placing or moving a link across namespaces.
fn check_lsm_device_move(
    device_idx: u32,
    from_ns_id: u64,
    to_ns_id: u64,
) -> Result<(), SyscallError> {
    if from_ns_id == to_ns_id {
        return Ok(());
    }
    let Some(pid) = current_pid() else {
        return Ok(());
    };
    let Some(proc_arc) = get_process(pid) else {
        return Ok(());
    };
    let (tgid, creds_arc) = {
        let proc = proc_arc.lock();
        (proc.tgid, proc.shared_credentials())
    };
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    let task_ctx = lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid);
    lsm::hook_net_device_move(&task_ctx, device_idx, from_ns_id, to_ns_id)
        .map_err(|_| SyscallError::EACCES)
}

/// Resolve a target `NetNamespace` from `IFLA_NET_NS_FD` (an open `/proc/<pid>/ns/net` fd)
/// or `IFLA_NET_NS_PID` (resolved strictly inside the caller's owning PID namespace).
///
/// Enforces root-userns admin privilege so cross-namespace link creation/moves
/// cannot escape PID-namespace or user-namespace boundaries.
fn resolve_target_net_ns(
    ns_fd: Option<i32>,
    ns_pid: Option<u32>,
) -> Result<Option<Arc<NetNamespace>>, SyscallError> {
    if let Some(fd) = ns_fd {
        if fd < 0 {
            return Err(SyscallError::EBADF);
        }
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let current = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let ns = {
            let proc = current.lock();
            if !proc.user_ns.is_root() {
                return Err(SyscallError::EPERM);
            }
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let net_fd = fd_obj
                .as_any()
                .downcast_ref::<crate::net_namespace::NetNamespaceFd>()
                .ok_or(SyscallError::EINVAL)?;
            net_fd.namespace()
        };
        return Ok(Some(ns));
    }
    if let Some(req_pid) = ns_pid {
        if req_pid == 0 {
            return Err(SyscallError::EINVAL);
        }
        let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let current = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let owning_pid_ns = {
            let proc = current.lock();
            if !proc.user_ns.is_root() {
                return Err(SyscallError::EPERM);
            }
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
        };
        // Resolve strictly inside the caller's PID namespace (never leak host PIDs).
        let global_pid = match owning_pid_ns {
            Some(ref pns) => crate::pid_namespace::resolve_pid_in_namespace(pns, req_pid as usize)
                .ok_or(SyscallError::ESRCH)?,
            None => req_pid as usize,
        };
        let target_proc = get_process(global_pid).ok_or(SyscallError::ESRCH)?;
        let ns = {
            let guard = target_proc.lock();
            Arc::clone(&guard.net_ns)
        };
        return Ok(Some(ns));
    }
    Ok(None)
}

/// Verify caller has `CAP_NET_ADMIN` (root-userns `CAP_NET_ADMIN` / `CAP_SYS_ADMIN` /
/// `CapRights::ADMIN`) for mutating `NETLINK_ROUTE` operations.
fn require_net_admin(is_admin: bool) -> Result<(), SyscallError> {
    if is_admin {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

// ============================================================================
// Request Dispatch (`NETLINK_ROUTE`)
// ============================================================================

/// Per-capability authorization snapshot for Netlink control-plane requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetlinkCallerCaps {
    pub net_admin: bool,
    pub audit_control: bool,
    pub audit_write: bool,
}

impl NetlinkCallerCaps {
    /// Snapshot the current process's root-userns capabilities for Netlink dispatch.
    pub fn from_current_process() -> Self {
        Self {
            net_admin: crate::net_namespace::current_has_net_admin(),
            audit_control: crate::net_namespace::current_has_audit_control(),
            audit_write: crate::net_namespace::current_has_audit_write(),
        }
    }

    /// Snapshot the socket opener's capabilities at `socket(AF_NETLINK, ...)`
    /// creation time, returning `(opener_caps, opener_audit_read)`.
    ///
    /// Matches the same user-namespace scoping as
    /// [`Self::from_current_process_for_socket`]: `NETLINK_ROUTE` checks
    /// `ns_capable(net_ns->user_ns, CAP_NET_ADMIN)` while `NETLINK_NETFILTER`
    /// and `NETLINK_AUDIT` require root-userns authority.
    pub fn from_opener(
        protocol: u32,
        net_ns: &NetNamespace,
        user_ns: &crate::user_namespace::UserNamespace,
        creds: &crate::process::Credentials,
        has_cap_admin: bool,
    ) -> (Self, bool) {
        let is_root = user_ns.is_root();
        let root_cap_admin = is_root && has_cap_admin;
        let has_effective_net_admin = root_cap_admin
            || creds.has_cap(crate::process::CAP_NET_ADMIN)
            || creds.has_cap(crate::process::CAP_SYS_ADMIN);
        let net_admin = if protocol == NETLINK_ROUTE {
            crate::net_namespace::caller_has_net_admin_in(user_ns, has_effective_net_admin, net_ns)
        } else {
            is_root && has_effective_net_admin
        };
        let caps = Self {
            net_admin,
            audit_control: is_root
                && (has_cap_admin || creds.has_cap(crate::process::CAP_AUDIT_CONTROL)),
            audit_write: is_root
                && (has_cap_admin || creds.has_cap(crate::process::CAP_AUDIT_WRITE)),
        };
        let audit_read =
            is_root && (has_cap_admin || creds.has_cap(crate::process::CAP_AUDIT_READ));
        (caps, audit_read)
    }

    /// Intersect two capability snapshots so a Netlink operation is authorized
    /// only when both the socket opener and the current sender hold the
    /// required capability.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            net_admin: self.net_admin && other.net_admin,
            audit_control: self.audit_control && other.audit_control,
            audit_write: self.audit_write && other.audit_write,
        }
    }

    /// Snapshot caller capabilities scoped to `sock`: `NETLINK_ROUTE` evaluates
    /// per-namespace `CAP_NET_ADMIN` (`ns_capable(sock.net_ns->user_ns, CAP_NET_ADMIN)`)
    /// so an authorized process in a `CLONE_NEWUSER|CLONE_NEWNET` child can
    /// configure links/addresses on its own moved NIC, while audit/netfilter
    /// retain root-userns authority. Intersected with `sock.opener_caps` so an
    /// unprivileged opener cannot escalate by passing the FD to a privileged
    /// writer (CVE-2014-0181).
    pub fn from_current_process_for_socket(sock: &NetlinkSocketState) -> Self {
        let net_admin = if sock.protocol == NETLINK_ROUTE {
            crate::net_namespace::current_has_net_admin_in(&sock.net_ns)
        } else {
            crate::net_namespace::current_has_net_admin()
        };
        Self {
            net_admin,
            audit_control: crate::net_namespace::current_has_audit_control(),
            audit_write: crate::net_namespace::current_has_audit_write(),
        }
        .intersect(sock.opener_caps)
    }

    /// Convenience constructor granting or revoking all Netlink capabilities.
    pub const fn all(allowed: bool) -> Self {
        Self {
            net_admin: allowed,
            audit_control: allowed,
            audit_write: allowed,
        }
    }
}

/// Process one or more Netlink messages sent on `sock`, enqueueing all replies
/// (dumps, `NLMSG_DONE`, and `NLMSG_ERROR` ACK/errors) into `sock`'s RX queue.
pub fn handle_netlink_send(
    sock: &NetlinkSocketState,
    data: &[u8],
    caller_pid: u32,
    is_admin: bool,
) -> Result<usize, SyscallError> {
    handle_netlink_send_with_caps(
        sock,
        data,
        caller_pid,
        NetlinkCallerCaps {
            net_admin: is_admin,
            audit_control: is_admin,
            audit_write: is_admin,
        },
    )
}

/// Process one or more Netlink messages sent on `sock` with explicit per-family capabilities.
pub fn handle_netlink_send_with_caps(
    sock: &NetlinkSocketState,
    data: &[u8],
    caller_pid: u32,
    caps: NetlinkCallerCaps,
) -> Result<usize, SyscallError> {
    // Defense-in-depth (CVE-2014-0181): every privileged Netlink request
    // requires both the socket opener and the current writer to hold the
    // required capability, even if a caller passes explicit writer caps.
    let caps = caps.intersect(sock.opener_caps);
    if data.is_empty() {
        return Err(SyscallError::EINVAL);
    }
    if data.len() > MAX_NETLINK_REQ_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    if sock.protocol == NETLINK_KOBJECT_UEVENT {
        // Kernel uevent socket is read-only from userspace (matches Linux kobject_uevent).
        return Err(SyscallError::EOPNOTSUPP);
    }
    let port_id = sock.ensure_port_id(caller_pid);
    let mut offset = 0usize;

    while offset + NLMSG_HDRLEN <= data.len() {
        let Some(hdr) = parse_nl_hdr(&data[offset..]) else {
            break;
        };
        let msg_len = hdr.nlmsg_len as usize;
        if msg_len < NLMSG_HDRLEN || offset + msg_len > data.len() {
            // SyscallError discriminants are already negative (-errno), matching Linux nlmsgerr.error.
            let err_msg = build_nlmsg_error(&hdr, SyscallError::EINVAL as i32, port_id)?;
            sock.enqueue_response(err_msg)?;
            break;
        }
        let body = &data[offset + NLMSG_HDRLEN..offset + msg_len];
        let step = nlmsg_align(msg_len);
        offset = offset.saturating_add(step);

        if hdr.nlmsg_type == NLMSG_NOOP {
            continue;
        }
        if (hdr.nlmsg_flags & NLM_F_REQUEST) == 0 {
            let err_msg = build_nlmsg_error(&hdr, SyscallError::EINVAL as i32, port_id)?;
            sock.enqueue_response(err_msg)?;
            continue;
        }

        let res = match sock.protocol {
            NETLINK_GENERIC => handle_genl_request(sock, &hdr, body, port_id),
            NETLINK_SOCK_DIAG => handle_sock_diag_request(sock, &hdr, body, port_id),
            NETLINK_AUDIT => handle_audit_request(sock, &hdr, body, port_id, caps),
            NETLINK_NETFILTER => handle_nfnetlink_request(sock, &hdr, body, port_id, caps),
            NETLINK_ROUTE => match hdr.nlmsg_type {
                RTM_GETLINK => handle_rtm_getlink(sock, &hdr, body, port_id),
                RTM_NEWLINK | RTM_SETLINK => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_newlink(sock, &hdr, body, port_id)),
                RTM_DELLINK => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_dellink(sock, &hdr, body, port_id)),
                RTM_GETADDR => handle_rtm_getaddr(sock, &hdr, body, port_id),
                RTM_NEWADDR => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_newaddr(sock, &hdr, body, port_id)),
                RTM_DELADDR => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_deladdr(sock, &hdr, body, port_id)),
                RTM_GETROUTE => handle_rtm_getroute(sock, &hdr, body, port_id),
                RTM_NEWROUTE => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_newroute(sock, &hdr, body, port_id)),
                RTM_DELROUTE => require_net_admin(caps.net_admin)
                    .and_then(|()| handle_rtm_delroute(sock, &hdr, body, port_id)),
                _ => Err(SyscallError::EOPNOTSUPP),
            },
            _ => Err(SyscallError::EOPNOTSUPP),
        };

        if let Err(err) = res {
            // SyscallError discriminants are already negative Linux -errno values.
            let err_msg = build_nlmsg_error(&hdr, err as i32, port_id)?;
            sock.enqueue_response(err_msg)?;
            if matches!(err, SyscallError::ENOBUFS | SyscallError::ENOMEM) {
                break;
            }
        }
    }

    Ok(data.len())
}

// ============================================================================
// NETLINK_NETFILTER (`nf_tables`) Control-Plane Bridge
// ============================================================================

const MAX_NFT_NAMESPACES: usize = 64;
const MAX_NFT_TABLES_PER_NS: usize = 16;
const MAX_NFT_CHAINS_PER_NS: usize = 64;
const MAX_NFT_RULES_PER_NS: usize = 256;
const MAX_NFT_NAME_LEN: usize = 64;
const MAX_NFT_EXPR_BYTES: usize = 4096;

struct NftTableEntry {
    family: u8,
    name: AdmittedString,
    flags: u32,
    handle: u64,
}

struct NftChainEntry {
    family: u8,
    table: AdmittedString,
    name: AdmittedString,
    chain_type: AdmittedString,
    hook: Option<(u32, i32)>,
    policy: u32,
    handle: u64,
}

struct NftRuleEntry {
    family: u8,
    table: AdmittedString,
    chain: AdmittedString,
    handle: u64,
    expressions: AdmittedVec<u8>,
    userdata: AdmittedVec<u8>,
}

struct NsNftState {
    gen_id: u32,
    next_handle: u64,
    tables: AdmittedVec<NftTableEntry>,
    chains: AdmittedVec<NftChainEntry>,
    rules: AdmittedVec<NftRuleEntry>,
}

impl NsNftState {
    const fn new() -> Self {
        Self {
            gen_id: 1,
            next_handle: 1,
            tables: AdmittedVec::new(HeapClass::NetnsConfig),
            chains: AdmittedVec::new(HeapClass::NetnsConfig),
            rules: AdmittedVec::new(HeapClass::NetnsConfig),
        }
    }

    fn alloc_handle(&mut self) -> u64 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        h
    }

    fn bump_gen(&mut self) {
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.gen_id = 1;
        }
    }
}

static NFT_STATE: RwLock<AdmittedMap<u64, NsNftState>> =
    RwLock::new(AdmittedMap::new(HeapClass::NetnsConfig));

fn parse_nla_strz(val: &[u8]) -> Result<&str, SyscallError> {
    let end = val.iter().position(|&b| b == 0).unwrap_or(val.len());
    if end == 0 || end > MAX_NFT_NAME_LEN {
        return Err(SyscallError::EINVAL);
    }
    core::str::from_utf8(&val[..end]).map_err(|_| SyscallError::EINVAL)
}

fn admitted_netns_string(s: &str) -> Result<AdmittedString, SyscallError> {
    let mut out = AdmittedString::new(HeapClass::NetnsConfig);
    out.try_push_str(s).map_err(|_| SyscallError::ENOMEM)?;
    Ok(out)
}

fn admitted_netns_bytes(src: &[u8]) -> Result<AdmittedVec<u8>, SyscallError> {
    let mut out = AdmittedVec::new(HeapClass::NetnsConfig);
    out.try_extend_from_slice(src)
        .map_err(|_| SyscallError::ENOMEM)?;
    Ok(out)
}

fn ensure_nft_ns<'a>(
    map: &'a mut AdmittedMap<u64, NsNftState>,
    ns_id: u64,
) -> Result<&'a mut NsNftState, SyscallError> {
    if map.get(&ns_id).is_none() {
        if map.len() >= MAX_NFT_NAMESPACES {
            return Err(SyscallError::ENOSPC);
        }
        map.try_insert(ns_id, NsNftState::new())
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    map.get_mut(&ns_id).ok_or(SyscallError::ENOMEM)
}

fn append_nft_table_msg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    t: &NftTableEntry,
    use_count: u32,
) -> Result<(), SyscallError> {
    let msg_type = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWTABLE as u16);
    let start = b.begin_msg(msg_type, flags, seq, port_id)?;
    b.push_bytes(&[t.family, 0, 0, 0])?;
    b.put_attr_strz(NFTA_TABLE_NAME, t.name.as_str())?;
    b.put_attr(NFTA_TABLE_FLAGS, &t.flags.to_be_bytes())?;
    b.put_attr(NFTA_TABLE_USE, &use_count.to_be_bytes())?;
    b.put_attr(NFTA_TABLE_HANDLE, &t.handle.to_be_bytes())?;
    b.finish_msg(start)
}

fn nft_err_to_syscall(e: net::nftables::NftError) -> SyscallError {
    match e {
        net::nftables::NftError::Invalid => SyscallError::EINVAL,
        net::nftables::NftError::Loop => SyscallError::ELOOP,
        net::nftables::NftError::NoMemory => SyscallError::ENOMEM,
        net::nftables::NftError::NoSpace => SyscallError::ENOSPC,
    }
}

#[inline]
fn validate_nft_mut_family(family: u8) -> Result<(), SyscallError> {
    if matches!(
        family,
        net::nftables::NFPROTO_INET | net::nftables::NFPROTO_IPV4 | net::nftables::NFPROTO_IPV6
    ) {
        Ok(())
    } else {
        Err(SyscallError::EOPNOTSUPP)
    }
}

enum NftSyncFilter<'a> {
    All,
    ExcludeTable(u8, &'a str),
    ExcludeChain(u8, &'a str, &'a str),
    ExcludeRuleHandle(u8, &'a str, &'a str, u64),
    ExcludeChainRules(u8, &'a str, &'a str),
}

fn sync_nft_datapath_filtered(
    ns_id: u64,
    st: &NsNftState,
    filter: NftSyncFilter<'_>,
) -> Result<(), SyscallError> {
    let mut t_specs: AdmittedVec<net::nftables::NftTableSpec<'_>> =
        AdmittedVec::new(HeapClass::NetnsConfig);
    t_specs
        .try_reserve_exact(st.tables.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for t in st.tables.as_slice() {
        if let NftSyncFilter::ExcludeTable(efam, etbl) = filter {
            if t.family == efam && t.name.as_str() == etbl {
                continue;
            }
        }
        t_specs
            .try_push(net::nftables::NftTableSpec {
                family: t.family,
                name: t.name.as_str(),
                flags: t.flags,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let mut c_specs: AdmittedVec<net::nftables::NftChainSpec<'_>> =
        AdmittedVec::new(HeapClass::NetnsConfig);
    c_specs
        .try_reserve_exact(st.chains.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for c in st.chains.as_slice() {
        let excluded = match filter {
            NftSyncFilter::ExcludeTable(efam, etbl) => c.family == efam && c.table.as_str() == etbl,
            NftSyncFilter::ExcludeChain(efam, etbl, ename) => {
                c.family == efam && c.table.as_str() == etbl && c.name.as_str() == ename
            }
            _ => false,
        };
        if excluded {
            continue;
        }
        c_specs
            .try_push(net::nftables::NftChainSpec {
                family: c.family,
                table: c.table.as_str(),
                name: c.name.as_str(),
                hook: c.hook,
                policy: c.policy,
                handle: c.handle,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let mut r_specs: AdmittedVec<net::nftables::NftRuleSpec<'_>> =
        AdmittedVec::new(HeapClass::NetnsConfig);
    r_specs
        .try_reserve_exact(st.rules.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for r in st.rules.as_slice() {
        let excluded = match filter {
            NftSyncFilter::ExcludeTable(efam, etbl) => r.family == efam && r.table.as_str() == etbl,
            NftSyncFilter::ExcludeChain(efam, etbl, ename) => {
                r.family == efam && r.table.as_str() == etbl && r.chain.as_str() == ename
            }
            NftSyncFilter::ExcludeRuleHandle(efam, etbl, ename, rh) => {
                (efam == 0 || r.family == efam)
                    && r.table.as_str() == etbl
                    && r.chain.as_str() == ename
                    && r.handle == rh
            }
            NftSyncFilter::ExcludeChainRules(efam, etbl, ename) => {
                (efam == 0 || r.family == efam)
                    && r.table.as_str() == etbl
                    && r.chain.as_str() == ename
            }
            NftSyncFilter::All => false,
        };
        if excluded {
            continue;
        }
        r_specs
            .try_push(net::nftables::NftRuleSpec {
                family: r.family,
                table: r.table.as_str(),
                chain: r.chain.as_str(),
                handle: r.handle,
                expressions: r.expressions.as_slice(),
            })
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    net::nftables::sync_namespace(
        ns_id,
        t_specs.as_slice(),
        c_specs.as_slice(),
        r_specs.as_slice(),
    )
    .map_err(nft_err_to_syscall)
}

fn sync_nft_datapath_locked(ns_id: u64, st: &NsNftState) -> Result<(), SyscallError> {
    sync_nft_datapath_filtered(ns_id, st, NftSyncFilter::All)
}

fn push_nla_admitted(out: &mut AdmittedVec<u8>, ty: u16, val: &[u8]) -> Result<(), SyscallError> {
    let total = 4usize.checked_add(val.len()).ok_or(SyscallError::EINVAL)?;
    let nla_len = u16::try_from(total).map_err(|_| SyscallError::EINVAL)?;
    let aligned = (total + 3) & !3;
    out.try_reserve(aligned).map_err(|_| SyscallError::ENOMEM)?;
    for &b in &nla_len.to_ne_bytes() {
        out.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    for &b in &ty.to_ne_bytes() {
        out.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    for &b in val {
        out.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    for _ in total..aligned {
        out.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(())
}

/// Rebuild a serialized `NFTA_RULE_EXPRESSIONS` buffer so every `"counter"`
/// element carries explicit `NFTA_EXPR_DATA` (`NFTA_COUNTER_BYTES` and
/// `NFTA_COUNTER_PACKETS`) populated from live datapath counters, even when the
/// original `NFT_MSG_NEWRULE` omitted `NFTA_EXPR_DATA` or counter sub-attributes.
fn rebuild_rule_exprs_with_live_counters(
    src: &[u8],
    counters: &[(u64, u64)],
) -> Result<AdmittedVec<u8>, SyscallError> {
    let mut out = AdmittedVec::new(HeapClass::NetnsConfig);
    out.try_reserve(src.len().saturating_add(counters.len().saturating_mul(48)))
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut pos = 0usize;
    let mut counter_idx = 0usize;
    while pos + 4 <= src.len() {
        let elem_len = u16::from_ne_bytes([src[pos], src[pos + 1]]) as usize;
        let elem_ty_raw = u16::from_ne_bytes([src[pos + 2], src[pos + 3]]);
        let elem_ty = elem_ty_raw & 0x3fff;
        if elem_len < 4 || pos + elem_len > src.len() {
            break;
        }
        let aligned = (elem_len + 3) & !3;
        let next_pos = pos.saturating_add(aligned).min(src.len());
        let mut is_counter = false;
        if elem_ty == 1 {
            let mut sub = pos + 4;
            let elem_end = pos + elem_len;
            while sub + 4 <= elem_end {
                let slen = u16::from_ne_bytes([src[sub], src[sub + 1]]) as usize;
                let sty = u16::from_ne_bytes([src[sub + 2], src[sub + 3]]) & 0x3fff;
                if slen < 4 || sub + slen > elem_end {
                    break;
                }
                if sty == 1 {
                    let val = &src[sub + 4..sub + slen];
                    let z = val.iter().position(|&b| b == 0).unwrap_or(val.len());
                    if &val[..z] == b"counter" {
                        is_counter = true;
                        break;
                    }
                }
                sub += (slen + 3) & !3;
            }
        }
        if is_counter && counter_idx < counters.len() {
            let (pkts, bytes) = counters[counter_idx];
            counter_idx += 1;
            let mut data_buf = AdmittedVec::new(HeapClass::NetnsConfig);
            push_nla_admitted(
                &mut data_buf,
                net::nftables::NFTA_COUNTER_BYTES,
                &bytes.to_be_bytes(),
            )?;
            push_nla_admitted(
                &mut data_buf,
                net::nftables::NFTA_COUNTER_PACKETS,
                &pkts.to_be_bytes(),
            )?;
            let mut inner_buf = AdmittedVec::new(HeapClass::NetnsConfig);
            push_nla_admitted(&mut inner_buf, 1, b"counter\0")?;
            push_nla_admitted(&mut inner_buf, 2 | 0x8000, data_buf.as_slice())?;
            push_nla_admitted(&mut out, 1 | 0x8000, inner_buf.as_slice())?;
        } else {
            let elem_val = &src[pos + 4..pos + elem_len];
            push_nla_admitted(&mut out, elem_ty_raw, elem_val)?;
        }
        pos = next_pos;
    }
    Ok(out)
}

fn append_nft_chain_msg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    c: &NftChainEntry,
    use_count: u32,
) -> Result<(), SyscallError> {
    let msg_type = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWCHAIN as u16);
    let start = b.begin_msg(msg_type, flags, seq, port_id)?;
    b.push_bytes(&[c.family, 0, 0, 0])?;
    b.put_attr_strz(NFTA_CHAIN_TABLE, c.table.as_str())?;
    b.put_attr_strz(NFTA_CHAIN_NAME, c.name.as_str())?;
    b.put_attr(NFTA_CHAIN_HANDLE, &c.handle.to_be_bytes())?;
    if let Some((hooknum, priority)) = c.hook {
        let mut hook_buf = [0u8; 16];
        hook_buf[0..2].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[2..4].copy_from_slice(&NFTA_HOOK_HOOKNUM.to_ne_bytes());
        hook_buf[4..8].copy_from_slice(&hooknum.to_be_bytes());
        hook_buf[8..10].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[10..12].copy_from_slice(&NFTA_HOOK_PRIORITY.to_ne_bytes());
        hook_buf[12..16].copy_from_slice(&priority.to_be_bytes());
        b.put_attr(NFTA_CHAIN_HOOK | 0x8000, &hook_buf)?;
        b.put_attr(NFTA_CHAIN_POLICY, &c.policy.to_be_bytes())?;
    }
    b.put_attr(NFTA_CHAIN_USE, &use_count.to_be_bytes())?;
    if !c.chain_type.is_empty() {
        b.put_attr_strz(NFTA_CHAIN_TYPE, c.chain_type.as_str())?;
    }
    b.finish_msg(start)
}

fn append_nft_rule_msg(
    b: &mut NlMsgBuilder,
    ns_id: u64,
    flags: u16,
    seq: u32,
    port_id: u32,
    r: &NftRuleEntry,
) -> Result<(), SyscallError> {
    let msg_type = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWRULE as u16);
    let start = b.begin_msg(msg_type, flags, seq, port_id)?;
    b.push_bytes(&[r.family, 0, 0, 0])?;
    b.put_attr_strz(NFTA_RULE_TABLE, r.table.as_str())?;
    b.put_attr_strz(NFTA_RULE_CHAIN, r.chain.as_str())?;
    b.put_attr(NFTA_RULE_HANDLE, &r.handle.to_be_bytes())?;
    if !r.expressions.is_empty() {
        let mut live_counters = [(0u64, 0u64); 64];
        let count = net::nftables::read_rule_counters(ns_id, r.handle, &mut live_counters);
        if count > 0 {
            let rebuilt = rebuild_rule_exprs_with_live_counters(
                r.expressions.as_slice(),
                &live_counters[..count],
            )?;
            b.put_attr(NFTA_RULE_EXPRESSIONS | 0x8000, rebuilt.as_slice())?;
        } else {
            b.put_attr(NFTA_RULE_EXPRESSIONS | 0x8000, r.expressions.as_slice())?;
        }
    }
    if !r.userdata.is_empty() {
        b.put_attr(NFTA_RULE_USERDATA, r.userdata.as_slice())?;
    }
    b.finish_msg(start)
}

fn handle_nfnetlink_request(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
    caps: NetlinkCallerCaps,
) -> Result<(), SyscallError> {
    let ns_id = sock.net_ns.id().0;
    let subsys = (hdr.nlmsg_type >> 8) as u8;
    let msg_id = (hdr.nlmsg_type & 0xff) as u8;

    // Linux `nfnetlink_rcv_msg` enforces `CAP_NET_ADMIN` for all netfilter
    // control-plane operations (including ruleset inspection / GET* dumps).
    require_net_admin(caps.net_admin)?;

    // NFNL batch begin/end markers (subsys 0, type 0x10 / 0x11).
    if subsys == NFNL_SUBSYS_NONE
        && matches!(hdr.nlmsg_type, NFNL_MSG_BATCH_BEGIN | NFNL_MSG_BATCH_END)
    {
        if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
            let ack = build_nlmsg_error(hdr, 0, port_id)?;
            sock.enqueue_response(ack)?;
        }
        return Ok(());
    }

    if subsys != NFNL_SUBSYS_NFTABLES {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if body.len() < NFGENMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let family = body[0];
    let attrs = &body[NFGENMSG_LEN..];
    let is_dump = (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP;

    match msg_id {
        NFT_MSG_GETGEN => {
            let gen_id = NFT_STATE.read().get(&ns_id).map(|s| s.gen_id).unwrap_or(1);
            let mut b = NlMsgBuilder::new();
            let msg_type = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWGEN as u16);
            let start = b.begin_msg(msg_type, 0, hdr.nlmsg_seq, port_id)?;
            b.push_bytes(&[0, 0, 0, 0])?;
            b.put_attr(NFTA_GEN_ID, &gen_id.to_be_bytes())?;
            b.put_attr(NFTA_GEN_PROC_PID, &port_id.to_be_bytes())?;
            b.finish_msg(start)?;
            sock.enqueue_response(b.into_vec())?;
            Ok(())
        }
        NFT_MSG_NEWTABLE => {
            require_net_admin(caps.net_admin)?;
            validate_nft_mut_family(family)?;
            let mut name_opt: Option<&str> = None;
            let mut flags: u32 = 0;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_TABLE_NAME => name_opt = Some(parse_nla_strz(val)?),
                    NFTA_TABLE_FLAGS if val.len() == 4 => {
                        flags = u32::from_be_bytes([val[0], val[1], val[2], val[3]]);
                    }
                    NFTA_TABLE_FLAGS => return Err(SyscallError::EINVAL),
                    _ => {}
                }
            }
            let name = name_opt.ok_or(SyscallError::EINVAL)?;
            let mut map = NFT_STATE.write();
            let st = ensure_nft_ns(&mut map, ns_id)?;
            if let Some(existing_idx) = st
                .tables
                .as_slice()
                .iter()
                .position(|t| t.family == family && t.name.as_str() == name)
            {
                if (hdr.nlmsg_flags & NLM_F_EXCL) != 0 {
                    return Err(SyscallError::EEXIST);
                }
                let prev_flags = st.tables.as_slice()[existing_idx].flags;
                st.tables.as_mut_slice()[existing_idx].flags = flags;
                if let Err(err) = sync_nft_datapath_locked(ns_id, st) {
                    st.tables.as_mut_slice()[existing_idx].flags = prev_flags;
                    return Err(err);
                }
                st.bump_gen();
            } else {
                if st.tables.len() >= MAX_NFT_TABLES_PER_NS {
                    return Err(SyscallError::ENOSPC);
                }
                let handle = st.alloc_handle();
                let owned_name = admitted_netns_string(name)?;
                st.tables
                    .try_push(NftTableEntry {
                        family,
                        name: owned_name,
                        flags,
                        handle,
                    })
                    .map_err(|_| SyscallError::ENOMEM)?;
                if let Err(err) = sync_nft_datapath_locked(ns_id, st) {
                    let last = st.tables.len() - 1;
                    st.tables.remove(last);
                    return Err(err);
                }
                st.bump_gen();
            }
            drop(map);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        NFT_MSG_GETTABLE => {
            let mut req_name: Option<&str> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                if ty == NFTA_TABLE_NAME {
                    req_name = Some(parse_nla_strz(val)?);
                }
            }
            let map = NFT_STATE.read();
            let mut b = NlMsgBuilder::new();
            let mut found = false;
            if let Some(st) = map.get(&ns_id) {
                for t in st.tables.as_slice() {
                    if family != 0 && t.family != family {
                        continue;
                    }
                    if let Some(rn) = req_name {
                        if t.name.as_str() != rn {
                            continue;
                        }
                    }
                    let use_cnt = st
                        .chains
                        .as_slice()
                        .iter()
                        .filter(|c| c.family == t.family && c.table.as_str() == t.name.as_str())
                        .count() as u32;
                    let flags = if is_dump { NLM_F_MULTI } else { 0 };
                    append_nft_table_msg(&mut b, flags, hdr.nlmsg_seq, port_id, t, use_cnt)?;
                    found = true;
                    if !is_dump {
                        break;
                    }
                }
            }
            drop(map);
            if is_dump {
                let start = b.begin_msg(NLMSG_DONE, NLM_F_MULTI, hdr.nlmsg_seq, port_id)?;
                b.push_bytes(&0i32.to_ne_bytes())?;
                b.finish_msg(start)?;
                sock.enqueue_response(b.into_vec())?;
            } else if found {
                sock.enqueue_response(b.into_vec())?;
            } else {
                return Err(SyscallError::ENOENT);
            }
            Ok(())
        }
        NFT_MSG_DELTABLE => {
            require_net_admin(caps.net_admin)?;
            let mut req_name: Option<&str> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                if ty == NFTA_TABLE_NAME {
                    req_name = Some(parse_nla_strz(val)?);
                }
            }
            let name = req_name.ok_or(SyscallError::EINVAL)?;
            let mut map = NFT_STATE.write();
            let st = map.get_mut(&ns_id).ok_or(SyscallError::ENOENT)?;
            let pos = st
                .tables
                .as_slice()
                .iter()
                .position(|t| (family == 0 || t.family == family) && t.name.as_str() == name)
                .ok_or(SyscallError::ENOENT)?;
            let fam = st.tables.as_slice()[pos].family;
            // Sync the post-deletion snapshot BEFORE mutating control-plane state so
            // OOM or sync failure cannot desynchronize control plane and datapath.
            sync_nft_datapath_filtered(ns_id, st, NftSyncFilter::ExcludeTable(fam, name))?;
            st.tables.remove(pos);
            let mut ci = 0;
            while ci < st.chains.len() {
                if st.chains.as_slice()[ci].family == fam
                    && st.chains.as_slice()[ci].table.as_str() == name
                {
                    st.chains.remove(ci);
                } else {
                    ci += 1;
                }
            }
            let mut ri = 0;
            while ri < st.rules.len() {
                if st.rules.as_slice()[ri].family == fam
                    && st.rules.as_slice()[ri].table.as_str() == name
                {
                    st.rules.remove(ri);
                } else {
                    ri += 1;
                }
            }
            st.bump_gen();
            drop(map);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        NFT_MSG_NEWCHAIN => {
            require_net_admin(caps.net_admin)?;
            validate_nft_mut_family(family)?;
            let mut table_opt: Option<&str> = None;
            let mut name_opt: Option<&str> = None;
            let mut type_opt: Option<&str> = None;
            let mut hook_opt: Option<(u32, i32)> = None;
            let mut policy_opt: Option<u32> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_CHAIN_TABLE => table_opt = Some(parse_nla_strz(val)?),
                    NFTA_CHAIN_NAME => name_opt = Some(parse_nla_strz(val)?),
                    NFTA_CHAIN_TYPE => type_opt = Some(parse_nla_strz(val)?),
                    NFTA_CHAIN_HOOK => {
                        let mut hnum = None;
                        let mut prio = None;
                        for sub in NlaIter::new(val) {
                            let (sty, sval) = sub?;
                            match sty {
                                NFTA_HOOK_HOOKNUM if sval.len() == 4 => {
                                    hnum = Some(u32::from_be_bytes([
                                        sval[0], sval[1], sval[2], sval[3],
                                    ]));
                                }
                                NFTA_HOOK_HOOKNUM => return Err(SyscallError::EINVAL),
                                NFTA_HOOK_PRIORITY if sval.len() == 4 => {
                                    prio = Some(i32::from_be_bytes([
                                        sval[0], sval[1], sval[2], sval[3],
                                    ]));
                                }
                                NFTA_HOOK_PRIORITY => return Err(SyscallError::EINVAL),
                                _ => {}
                            }
                        }
                        let hooknum = hnum.ok_or(SyscallError::EINVAL)?;
                        let priority = prio.ok_or(SyscallError::EINVAL)?;
                        if hooknum >= net::nftables::NF_INET_NUMHOOKS as u32 {
                            return Err(SyscallError::EINVAL);
                        }
                        hook_opt = Some((hooknum, priority));
                    }
                    NFTA_CHAIN_POLICY if val.len() == 4 => {
                        let p = u32::from_be_bytes([val[0], val[1], val[2], val[3]]);
                        if p != net::nftables::NF_DROP && p != net::nftables::NF_ACCEPT {
                            return Err(SyscallError::EINVAL);
                        }
                        policy_opt = Some(p);
                    }
                    NFTA_CHAIN_POLICY => return Err(SyscallError::EINVAL),
                    _ => {}
                }
            }
            let table = table_opt.ok_or(SyscallError::EINVAL)?;
            let name = name_opt.ok_or(SyscallError::EINVAL)?;
            let mut map = NFT_STATE.write();
            let st = map.get_mut(&ns_id).ok_or(SyscallError::ENOENT)?;
            if !st
                .tables
                .as_slice()
                .iter()
                .any(|t| t.family == family && t.name.as_str() == table)
            {
                return Err(SyscallError::ENOENT);
            }
            if let Some(existing_idx) = st.chains.as_slice().iter().position(|c| {
                c.family == family && c.table.as_str() == table && c.name.as_str() == name
            }) {
                if (hdr.nlmsg_flags & NLM_F_EXCL) != 0 {
                    return Err(SyscallError::EEXIST);
                }
                let prev_policy = st.chains.as_slice()[existing_idx].policy;
                let prev_hook = st.chains.as_slice()[existing_idx].hook;
                // Linux forbids attaching or changing a hook on an existing chain.
                if let Some(h) = hook_opt {
                    if prev_hook != Some(h) {
                        return Err(SyscallError::EOPNOTSUPP);
                    }
                }
                // Only base chains may have a default hook policy.
                if policy_opt.is_some() && prev_hook.is_none() {
                    return Err(SyscallError::EINVAL);
                }
                if let Some(p) = policy_opt {
                    st.chains.as_mut_slice()[existing_idx].policy = p;
                }
                if let Err(err) = sync_nft_datapath_locked(ns_id, st) {
                    st.chains.as_mut_slice()[existing_idx].policy = prev_policy;
                    return Err(err);
                }
                st.bump_gen();
            } else {
                if policy_opt.is_some() && hook_opt.is_none() {
                    return Err(SyscallError::EINVAL);
                }
                if st.chains.len() >= MAX_NFT_CHAINS_PER_NS {
                    return Err(SyscallError::ENOSPC);
                }
                let handle = st.alloc_handle();
                let owned_table = admitted_netns_string(table)?;
                let owned_name = admitted_netns_string(name)?;
                let owned_type = admitted_netns_string(type_opt.unwrap_or("filter"))?;
                let policy = policy_opt.unwrap_or(net::nftables::NF_ACCEPT);
                st.chains
                    .try_push(NftChainEntry {
                        family,
                        table: owned_table,
                        name: owned_name,
                        chain_type: owned_type,
                        hook: hook_opt,
                        policy,
                        handle,
                    })
                    .map_err(|_| SyscallError::ENOMEM)?;
                if let Err(err) = sync_nft_datapath_locked(ns_id, st) {
                    let last = st.chains.len() - 1;
                    st.chains.remove(last);
                    return Err(err);
                }
                st.bump_gen();
            }
            drop(map);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        NFT_MSG_GETCHAIN => {
            let mut req_table: Option<&str> = None;
            let mut req_name: Option<&str> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_CHAIN_TABLE => req_table = Some(parse_nla_strz(val)?),
                    NFTA_CHAIN_NAME => req_name = Some(parse_nla_strz(val)?),
                    _ => {}
                }
            }
            let map = NFT_STATE.read();
            let mut b = NlMsgBuilder::new();
            let mut found = false;
            if let Some(st) = map.get(&ns_id) {
                for c in st.chains.as_slice() {
                    if family != 0 && c.family != family {
                        continue;
                    }
                    if let Some(rt) = req_table {
                        if c.table.as_str() != rt {
                            continue;
                        }
                    }
                    if let Some(rn) = req_name {
                        if c.name.as_str() != rn {
                            continue;
                        }
                    }
                    let use_cnt = st
                        .rules
                        .as_slice()
                        .iter()
                        .filter(|r| {
                            r.family == c.family
                                && r.table.as_str() == c.table.as_str()
                                && r.chain.as_str() == c.name.as_str()
                        })
                        .count() as u32;
                    let flags = if is_dump { NLM_F_MULTI } else { 0 };
                    append_nft_chain_msg(&mut b, flags, hdr.nlmsg_seq, port_id, c, use_cnt)?;
                    found = true;
                    if !is_dump {
                        break;
                    }
                }
            }
            drop(map);
            if is_dump {
                let start = b.begin_msg(NLMSG_DONE, NLM_F_MULTI, hdr.nlmsg_seq, port_id)?;
                b.push_bytes(&0i32.to_ne_bytes())?;
                b.finish_msg(start)?;
                sock.enqueue_response(b.into_vec())?;
            } else if found {
                sock.enqueue_response(b.into_vec())?;
            } else {
                return Err(SyscallError::ENOENT);
            }
            Ok(())
        }
        NFT_MSG_DELCHAIN => {
            require_net_admin(caps.net_admin)?;
            let mut req_table: Option<&str> = None;
            let mut req_name: Option<&str> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_CHAIN_TABLE => req_table = Some(parse_nla_strz(val)?),
                    NFTA_CHAIN_NAME => req_name = Some(parse_nla_strz(val)?),
                    _ => {}
                }
            }
            let table = req_table.ok_or(SyscallError::EINVAL)?;
            let name = req_name.ok_or(SyscallError::EINVAL)?;
            let mut map = NFT_STATE.write();
            let st = map.get_mut(&ns_id).ok_or(SyscallError::ENOENT)?;
            let pos = st
                .chains
                .as_slice()
                .iter()
                .position(|c| {
                    (family == 0 || c.family == family)
                        && c.table.as_str() == table
                        && c.name.as_str() == name
                })
                .ok_or(SyscallError::ENOENT)?;
            let fam = st.chains.as_slice()[pos].family;
            // Verify deleting this chain does not leave dangling JUMP/GOTO references.
            if let Err(err) =
                sync_nft_datapath_filtered(ns_id, st, NftSyncFilter::ExcludeChain(fam, table, name))
            {
                return Err(match err {
                    SyscallError::EINVAL => SyscallError::EBUSY,
                    other => other,
                });
            }
            st.chains.remove(pos);
            let mut ri = 0;
            while ri < st.rules.len() {
                if st.rules.as_slice()[ri].family == fam
                    && st.rules.as_slice()[ri].table.as_str() == table
                    && st.rules.as_slice()[ri].chain.as_str() == name
                {
                    st.rules.remove(ri);
                } else {
                    ri += 1;
                }
            }
            st.bump_gen();
            drop(map);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        NFT_MSG_NEWRULE => {
            require_net_admin(caps.net_admin)?;
            validate_nft_mut_family(family)?;
            let mut table_opt: Option<&str> = None;
            let mut chain_opt: Option<&str> = None;
            let mut expr_slice: &[u8] = &[];
            let mut udata_slice: &[u8] = &[];
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_RULE_TABLE => table_opt = Some(parse_nla_strz(val)?),
                    NFTA_RULE_CHAIN => chain_opt = Some(parse_nla_strz(val)?),
                    NFTA_RULE_EXPRESSIONS => {
                        if val.len() > MAX_NFT_EXPR_BYTES {
                            return Err(SyscallError::EINVAL);
                        }
                        expr_slice = val;
                    }
                    NFTA_RULE_USERDATA => {
                        if val.len() > 256 {
                            return Err(SyscallError::EINVAL);
                        }
                        udata_slice = val;
                    }
                    _ => {}
                }
            }
            let table = table_opt.ok_or(SyscallError::EINVAL)?;
            let chain = chain_opt.ok_or(SyscallError::EINVAL)?;
            // Validate compiled nf_tables expressions BEFORE touching live state.
            net::nftables::validate_rule_expressions(expr_slice).map_err(nft_err_to_syscall)?;

            // Preflight table/chain existence, capacity, and allocations BEFORE
            // touching the live data plane so errors never leave partial mutations.
            {
                let map = NFT_STATE.read();
                let st = map.get(&ns_id).ok_or(SyscallError::ENOENT)?;
                if !st.chains.as_slice().iter().any(|c| {
                    c.family == family && c.table.as_str() == table && c.name.as_str() == chain
                }) {
                    return Err(SyscallError::ENOENT);
                }
                if st.rules.len() >= MAX_NFT_RULES_PER_NS {
                    return Err(SyscallError::ENOSPC);
                }
            }
            let owned_table = admitted_netns_string(table)?;
            let owned_chain = admitted_netns_string(chain)?;
            let owned_expr = admitted_netns_bytes(expr_slice)?;
            let owned_udata = admitted_netns_bytes(udata_slice)?;

            let mut map = NFT_STATE.write();
            let st = map.get_mut(&ns_id).ok_or(SyscallError::ENOENT)?;
            if !st.chains.as_slice().iter().any(|c| {
                c.family == family && c.table.as_str() == table && c.name.as_str() == chain
            }) {
                return Err(SyscallError::ENOENT);
            }
            if st.rules.len() >= MAX_NFT_RULES_PER_NS {
                return Err(SyscallError::ENOSPC);
            }
            let handle = st.alloc_handle();
            st.rules
                .try_push(NftRuleEntry {
                    family,
                    table: owned_table,
                    chain: owned_chain,
                    handle,
                    expressions: owned_expr,
                    userdata: owned_udata,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            let prev_snap = net::nftables::snapshot_namespace(ns_id);
            if let Err(err) = sync_nft_datapath_locked(ns_id, st) {
                let last = st.rules.len() - 1;
                st.rules.remove(last);
                return Err(err);
            }

            // Optional bridge: if rule userdata carries a `"nilix:<cmd>"` directive,
            // forward it into `net::nat` / `net::firewall` strictly AFTER the
            // nf_tables rule compilation/sync succeeded while still holding
            // `NFT_STATE` (lock order `NFT_STATE -> VIRTUAL_IFACE_ADMIN_LOCK ->
            // NAT_STATE / firewall`). On failure, roll back the inserted rule and
            // restore `prev_snap` with zero heap allocations.
            if let Ok(ud_str) = core::str::from_utf8(udata_slice) {
                if let Some(cmd) = ud_str.trim_end_matches('\0').strip_prefix("nilix:") {
                    let bridge_res = if let Some(nat_res) =
                        net::nat::try_apply_nat_control_command(ns_id, cmd)
                    {
                        nat_res.map_err(|_| SyscallError::EINVAL)
                    } else {
                        match net::firewall::try_firewall_table_for_ns(ns_id) {
                            Some(fw) => fw
                                .apply_control_command(cmd)
                                .map_err(|_| SyscallError::EINVAL),
                            None => Err(SyscallError::ENOMEM),
                        }
                    };
                    if let Err(err) = bridge_res {
                        let last = st.rules.len() - 1;
                        st.rules.remove(last);
                        net::nftables::restore_namespace_snapshot(ns_id, prev_snap);
                        return Err(err);
                    }
                }
            }
            st.bump_gen();
            drop(map);
            drop(prev_snap);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        NFT_MSG_GETRULE => {
            let mut req_table: Option<&str> = None;
            let mut req_chain: Option<&str> = None;
            let mut req_handle: Option<u64> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_RULE_TABLE => req_table = Some(parse_nla_strz(val)?),
                    NFTA_RULE_CHAIN => req_chain = Some(parse_nla_strz(val)?),
                    NFTA_RULE_HANDLE if val.len() == 8 => {
                        req_handle = Some(u64::from_be_bytes([
                            val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
                        ]));
                    }
                    NFTA_RULE_HANDLE => return Err(SyscallError::EINVAL),
                    _ => {}
                }
            }
            let map = NFT_STATE.read();
            let mut b = NlMsgBuilder::new();
            let mut found = false;
            if let Some(st) = map.get(&ns_id) {
                for r in st.rules.as_slice() {
                    if family != 0 && r.family != family {
                        continue;
                    }
                    if let Some(rt) = req_table {
                        if r.table.as_str() != rt {
                            continue;
                        }
                    }
                    if let Some(rc) = req_chain {
                        if r.chain.as_str() != rc {
                            continue;
                        }
                    }
                    if let Some(rh) = req_handle {
                        if r.handle != rh {
                            continue;
                        }
                    }
                    let flags = if is_dump { NLM_F_MULTI } else { 0 };
                    append_nft_rule_msg(&mut b, ns_id, flags, hdr.nlmsg_seq, port_id, r)?;
                    found = true;
                    if !is_dump {
                        break;
                    }
                }
            }
            drop(map);
            if is_dump {
                let start = b.begin_msg(NLMSG_DONE, NLM_F_MULTI, hdr.nlmsg_seq, port_id)?;
                b.push_bytes(&0i32.to_ne_bytes())?;
                b.finish_msg(start)?;
                sock.enqueue_response(b.into_vec())?;
            } else if found {
                sock.enqueue_response(b.into_vec())?;
            } else {
                return Err(SyscallError::ENOENT);
            }
            Ok(())
        }
        NFT_MSG_DELRULE => {
            require_net_admin(caps.net_admin)?;
            let mut req_table: Option<&str> = None;
            let mut req_chain: Option<&str> = None;
            let mut req_handle: Option<u64> = None;
            for attr in NlaIter::new(attrs) {
                let (ty, val) = attr?;
                match ty {
                    NFTA_RULE_TABLE => req_table = Some(parse_nla_strz(val)?),
                    NFTA_RULE_CHAIN => req_chain = Some(parse_nla_strz(val)?),
                    NFTA_RULE_HANDLE if val.len() == 8 => {
                        req_handle = Some(u64::from_be_bytes([
                            val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
                        ]));
                    }
                    NFTA_RULE_HANDLE => return Err(SyscallError::EINVAL),
                    _ => {}
                }
            }
            let table = req_table.ok_or(SyscallError::EINVAL)?;
            let chain = req_chain.ok_or(SyscallError::EINVAL)?;
            let mut map = NFT_STATE.write();
            let st = map.get_mut(&ns_id).ok_or(SyscallError::ENOENT)?;
            if let Some(rh) = req_handle {
                let pos = st
                    .rules
                    .as_slice()
                    .iter()
                    .position(|r| {
                        (family == 0 || r.family == family)
                            && r.table.as_str() == table
                            && r.chain.as_str() == chain
                            && r.handle == rh
                    })
                    .ok_or(SyscallError::ENOENT)?;
                sync_nft_datapath_filtered(
                    ns_id,
                    st,
                    NftSyncFilter::ExcludeRuleHandle(family, table, chain, rh),
                )?;
                st.rules.remove(pos);
            } else {
                // Flush all rules in the named chain.
                sync_nft_datapath_filtered(
                    ns_id,
                    st,
                    NftSyncFilter::ExcludeChainRules(family, table, chain),
                )?;
                let mut ri = 0;
                while ri < st.rules.len() {
                    if (family == 0 || st.rules.as_slice()[ri].family == family)
                        && st.rules.as_slice()[ri].table.as_str() == table
                        && st.rules.as_slice()[ri].chain.as_str() == chain
                    {
                        st.rules.remove(ri);
                    } else {
                        ri += 1;
                    }
                }
            }
            st.bump_gen();
            drop(map);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

/// Reclaim per-namespace `nf_tables` state when a child network namespace is destroyed.
///
/// Legacy `ip_tables` (`SOL_IP` `IPT_SO_*`) options have no kernel table store and are
/// rejected fail-closed with `ENOPROTOOPT` at `setsockopt`/`getsockopt` dispatch.
pub(crate) fn netfilter_drain_ns(ns_id: u64) {
    let _ = NFT_STATE.write().remove(&ns_id);
    net::nftables::remove_ns(ns_id);
}

// ============================================================================
// NETLINK_GENERIC (`nlctrl`) Request Dispatch
// ============================================================================

struct GenlFamilySpec {
    id: u16,
    name: &'static str,
    version: u32,
    hdrsize: u32,
    maxattr: u32,
    mcast_group_name: Option<&'static str>,
    mcast_group_id: u32,
}

const GENL_FAMILIES: [GenlFamilySpec; 2] = [
    GenlFamilySpec {
        id: GENL_ID_CTRL,
        name: "nlctrl",
        version: 2,
        hdrsize: 0,
        maxattr: 10,
        mcast_group_name: Some("notify"),
        mcast_group_id: 1,
    },
    GenlFamilySpec {
        id: 17,
        name: "TASKSTATS",
        version: 1,
        hdrsize: 0,
        maxattr: 6,
        mcast_group_name: None,
        mcast_group_id: 0,
    },
];

fn append_genl_family(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    fam: &GenlFamilySpec,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(GENL_ID_CTRL, flags, seq, port_id)?;
    // struct genlmsghdr { u8 cmd, u8 version, u16 reserved }
    b.push_bytes(&[CTRL_CMD_NEWFAMILY, 2, 0, 0])?;
    b.put_attr_strz(CTRL_ATTR_FAMILY_NAME, fam.name)?;
    b.put_attr(CTRL_ATTR_FAMILY_ID, &fam.id.to_ne_bytes())?;
    b.put_attr_u32(CTRL_ATTR_VERSION, fam.version)?;
    b.put_attr_u32(CTRL_ATTR_HDRSIZE, fam.hdrsize)?;
    b.put_attr_u32(CTRL_ATTR_MAXATTR, fam.maxattr)?;
    if let Some(grp_name) = fam.mcast_group_name {
        let groups_start = b.begin_nested(CTRL_ATTR_MCAST_GROUPS)?;
        let item_start = b.begin_nested(1)?;
        b.put_attr_strz(CTRL_ATTR_MCAST_GRP_NAME, grp_name)?;
        b.put_attr_u32(CTRL_ATTR_MCAST_GRP_ID, fam.mcast_group_id)?;
        b.finish_nested(item_start)?;
        b.finish_nested(groups_start)?;
    }
    b.finish_msg(start)
}

fn handle_genl_request(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if hdr.nlmsg_type != GENL_ID_CTRL {
        return Err(SyscallError::ENOENT);
    }
    if body.len() < GENL_HDRLEN {
        return Err(SyscallError::EINVAL);
    }
    let cmd = body[0];
    if cmd != CTRL_CMD_GETFAMILY {
        return Err(SyscallError::EOPNOTSUPP);
    }

    let is_dump = (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP;
    let mut req_id: Option<u16> = None;
    let mut req_name: Option<&str> = None;
    for attr in NlaIter::new(&body[GENL_HDRLEN..]) {
        let (ty, val) = attr?;
        match ty {
            CTRL_ATTR_FAMILY_ID => {
                if val.len() != 2 {
                    return Err(SyscallError::EINVAL);
                }
                req_id = Some(u16::from_ne_bytes([val[0], val[1]]));
            }
            CTRL_ATTR_FAMILY_NAME => {
                req_name = Some(parse_nla_str(val)?);
            }
            _ => {}
        }
    }

    let mut b = NlMsgBuilder::new();
    if is_dump {
        for fam in &GENL_FAMILIES {
            append_genl_family(&mut b, NLM_F_MULTI, hdr.nlmsg_seq, port_id, fam)?;
        }
        append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
        sock.enqueue_response(b.into_vec())?;
        return Ok(());
    }

    if req_id.is_none() && req_name.is_none() {
        return Err(SyscallError::EINVAL);
    }
    let matched = GENL_FAMILIES.iter().find(|fam| {
        if let Some(id) = req_id {
            fam.id == id
        } else if let Some(name) = req_name {
            fam.name == name
        } else {
            false
        }
    });
    let Some(fam) = matched else {
        return Err(SyscallError::ENOENT);
    };
    append_genl_family(&mut b, 0, hdr.nlmsg_seq, port_id, fam)?;
    sock.enqueue_response(b.into_vec())?;
    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

// ============================================================================
// NETLINK_AUDIT Request Dispatch
// ============================================================================

/// Prepare a replacement audit ring backlog buffer and acquire a full-budget
/// transient heap reservation strictly outside `AUDIT_NETLINK_STATE` / `AUDIT_RING`.
///
/// Reserving the full runtime audit-ring allowance (`mm::runtime_audit_ring_bytes()`)
/// ensures that even when multiple resizes overlap (one caller holding a large
/// displaced ring while another installs a new ring and releases its reservation),
/// live ring storage never exceeds `fixed_floor + sum(active reservations)`.
fn prepare_audit_backlog_replacement(
    backlog_limit: u32,
) -> Result<(audit::PreparedAuditBacklogBuffer, mm::HeapReservation), SyscallError> {
    let ring_budget_bytes = mm::runtime_audit_ring_bytes();
    let max_cap = audit::max_capacity_for_bytes(ring_budget_bytes).max(1);
    let effective_cap = if backlog_limit == 0 {
        max_cap
    } else {
        (backlog_limit as usize).clamp(1, max_cap)
    };
    let peak_res = mm::try_reserve_heap(mm::HeapClass::CoreProcess, ring_budget_bytes)
        .map_err(|_| SyscallError::ENOMEM)?;
    let (buf, _effective_cap) =
        audit::prepare_backlog_buffer(effective_cap, max_cap).map_err(|_| SyscallError::ENOMEM)?;
    Ok((buf, peak_res))
}

fn handle_audit_request(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
    caps: NetlinkCallerCaps,
) -> Result<(), SyscallError> {
    match hdr.nlmsg_type {
        AUDIT_GET => {
            if !caps.audit_control {
                return Err(SyscallError::EPERM);
            }
            // Query live audit ring counters outside `AUDIT_NETLINK_STATE` lock.
            let live_stats = audit::netlink_status().ok();
            let st_enabled = AUDIT_NETLINK_STATE.lock().enabled;
            let (enabled, backlog_limit, lost, backlog) = match live_stats {
                Some(s) => (
                    st_enabled,
                    s.capacity.min(u64::from(u32::MAX)) as u32,
                    s.dropped_events.min(u64::from(u32::MAX)) as u32,
                    s.buffered_events.min(u64::from(u32::MAX)) as u32,
                ),
                None => (0u32, 0u32, 0u32, 0u32),
            };
            let mut b = NlMsgBuilder::new();
            let start = b.begin_msg(AUDIT_GET, 0, hdr.nlmsg_seq, port_id)?;
            let mut status = [0u8; AUDIT_STATUS_LEN];
            status[0..4].copy_from_slice(&0u32.to_ne_bytes()); // mask
            status[4..8].copy_from_slice(&enabled.to_ne_bytes());
            status[8..12].copy_from_slice(&1u32.to_ne_bytes()); // AUDIT_FAIL_PRINTK
            status[12..16].copy_from_slice(&0u32.to_ne_bytes()); // pid (unimplemented)
            status[16..20].copy_from_slice(&0u32.to_ne_bytes()); // rate_limit (unimplemented)
            status[20..24].copy_from_slice(&backlog_limit.to_ne_bytes());
            status[24..28].copy_from_slice(&lost.to_ne_bytes());
            status[28..32].copy_from_slice(&backlog.to_ne_bytes());
            status[32..36].copy_from_slice(&0u32.to_ne_bytes()); // feature_bitmap
            status[36..40].copy_from_slice(&0u32.to_ne_bytes()); // backlog_wait_time
            status[40..44].copy_from_slice(&0u32.to_ne_bytes()); // backlog_wait_time_actual
            b.push_bytes(&status)?;
            b.finish_msg(start)?;
            sock.enqueue_response(b.into_vec())?;
            Ok(())
        }
        AUDIT_SET => {
            if !caps.audit_control {
                return Err(SyscallError::EPERM);
            }
            // Accept both legacy 32-byte and modern 44-byte `struct audit_status`.
            if body.len() < 32 {
                return Err(SyscallError::EINVAL);
            }
            let mask = u32::from_ne_bytes([body[0], body[1], body[2], body[3]]);
            let enabled = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
            let backlog_limit = u32::from_ne_bytes([body[20], body[21], body[22], body[23]]);

            const SUPPORTED_AUDIT_STATUS_MASK: u32 =
                AUDIT_STATUS_ENABLED | AUDIT_STATUS_BACKLOG_LIMIT;
            const LOCKED_MUTATION_MASK: u32 = AUDIT_STATUS_ENABLED
                | AUDIT_STATUS_FAILURE
                | AUDIT_STATUS_PID
                | AUDIT_STATUS_RATE_LIMIT
                | AUDIT_STATUS_BACKLOG_LIMIT;

            // Validate all requested fields and pre-allocate replacement storage
            // plus any ACK payload BEFORE mutating `AUDIT_NETLINK_STATE` or the
            // audit ring so validation/allocation failures never partially commit.
            // Final socket enqueue (`enqueue_response`) remains fallible after commit.
            if (mask & AUDIT_STATUS_ENABLED) != 0 && enabled > 2 {
                return Err(SyscallError::EINVAL);
            }
            if AUDIT_NETLINK_STATE.lock().enabled == 2 && (mask & LOCKED_MUTATION_MASK) != 0 {
                return Err(SyscallError::EPERM);
            }
            // Reject unimplemented fields (`failure`, `pid`, `rate_limit`, unknown
            // status bits, or disabling audit with `enabled == 0`) honestly with
            // `EOPNOTSUPP` instead of silently storing dead shadow values.
            if (mask & !SUPPORTED_AUDIT_STATUS_MASK) != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            if (mask & AUDIT_STATUS_ENABLED) != 0 && enabled == 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }

            // Pre-allocate audit ring backlog buffer and optional ACK payload
            // strictly OUTSIDE `AUDIT_NETLINK_STATE` lock. Acquire a transient
            // heap reservation covering the simultaneous replacement buffer peak
            // until the displaced ring buffer is dropped.
            let prepared_ack = if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                Some(build_nlmsg_error(hdr, 0, port_id)?)
            } else {
                None
            };

            let (prepared_backlog, backlog_peak_reservation) =
                if (mask & AUDIT_STATUS_BACKLOG_LIMIT) != 0 {
                    let (buf, peak_res) = prepare_audit_backlog_replacement(backlog_limit)?;
                    (Some(buf), Some(peak_res))
                } else {
                    (None, None)
                };

            let displaced_backlog = {
                let mut st = AUDIT_NETLINK_STATE.lock();
                if st.enabled == 2 && (mask & LOCKED_MUTATION_MASK) != 0 {
                    // Immutable locked mode forbids ANY audit configuration mutation until reboot.
                    drop(st);
                    drop(prepared_backlog);
                    drop(backlog_peak_reservation);
                    return Err(SyscallError::EPERM);
                }
                let displaced = if let Some(buf) = prepared_backlog {
                    match audit::install_backlog_buffer(buf) {
                        Ok(old) => Some(old),
                        Err((_err, unused)) => {
                            drop(st);
                            drop(unused);
                            drop(backlog_peak_reservation);
                            return Err(SyscallError::ECONNREFUSED);
                        }
                    }
                } else {
                    None
                };
                if (mask & AUDIT_STATUS_ENABLED) != 0 {
                    st.enabled = enabled;
                }
                displaced
            };
            drop(displaced_backlog);
            drop(backlog_peak_reservation);
            if let Some(ack) = prepared_ack {
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        AUDIT_LIST_RULES => {
            if !caps.audit_control {
                return Err(SyscallError::EPERM);
            }
            let mut b = NlMsgBuilder::new();
            append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
            sock.enqueue_response(b.into_vec())?;
            Ok(())
        }
        t if t == AUDIT_USER
            || (AUDIT_FIRST_USER_MSG..=AUDIT_LAST_USER_MSG).contains(&t)
            || (AUDIT_FIRST_USER_MSG2..=AUDIT_LAST_USER_MSG2).contains(&t) =>
        {
            if !caps.audit_write {
                return Err(SyscallError::EPERM);
            }
            if body.len() > audit::MAX_USER_AUDIT_PAYLOAD {
                return Err(SyscallError::EMSGSIZE);
            }
            let pid = crate::process::current_pid()
                .and_then(|p| crate::process::get_process(p).map(|arc| arc.lock().tgid as u32))
                .unwrap_or(port_id);
            let mut subject = crate::process::current_audit_subject();
            subject.pid = pid;
            audit::emit_user_message(t, subject, body, crate::time::get_ticks()).map_err(
                |err| match err {
                    audit::AuditError::Uninitialized => SyscallError::ECONNREFUSED,
                    audit::AuditError::Disabled => SyscallError::EPERM,
                    _ => SyscallError::EIO,
                },
            )?;
            let mut st = AUDIT_NETLINK_STATE.lock();
            st.user_events_logged = st.user_events_logged.saturating_add(1);
            drop(st);
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            Ok(())
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

// ============================================================================
// NETLINK_SOCK_DIAG (`SOCK_DIAG_BY_FAMILY` / `TCPDIAG_GETSOCK`) Dispatch
// ============================================================================

/// Target maximum per-datagram size for `NETLINK_SOCK_DIAG` multi-part dumps
/// (`<= 4096`, matching Linux `NLMSG_GOODSIZE` / `MNL_SOCKET_BUFFER_SIZE` on x86-64).
const SOCK_DIAG_CHUNK_MAX_BYTES: usize = 4096;

#[inline]
fn translate_diag_uid(sock: &NetlinkSocketState, host_uid: Option<u32>) -> u32 {
    host_uid
        .and_then(|u| sock.user_ns.map_uid_to_ns(u))
        .unwrap_or(OVERFLOW_UID)
}

fn push_diag_chunk(
    chunks: &mut AdmittedVec<AdmittedVec<u8>>,
    total_bytes: &mut usize,
    chunk: AdmittedVec<u8>,
) -> Result<(), SyscallError> {
    let len = chunk.len();
    if chunks.len() >= MAX_NETLINK_RX_MSGS || total_bytes.saturating_add(len) > MAX_NETLINK_RX_BYTES
    {
        return Err(SyscallError::ENOBUFS);
    }
    chunks.try_push(chunk).map_err(|_| SyscallError::ENOMEM)?;
    *total_bytes = total_bytes.saturating_add(len);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_inet_diag_msg(
    b: &mut NlMsgBuilder,
    msg_type: u16,
    flags: u16,
    seq: u32,
    port_id: u32,
    entry: &net::InetDiagEntry,
    translated_uid: u32,
    tcp_info: Option<&net::TcpInfoSnapshot>,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(msg_type, flags, seq, port_id)?;
    let mut raw = [0u8; INET_DIAG_MSG_LEN];
    raw[0] = entry.family;
    raw[1] = entry.state;
    // raw[2] = idiag_timer (0), raw[3] = idiag_retrans (0)
    // struct inet_diag_sockid at offsets 4..52
    raw[4..6].copy_from_slice(&entry.sport.to_be_bytes());
    raw[6..8].copy_from_slice(&entry.dport.to_be_bytes());
    raw[8..24].copy_from_slice(&entry.src_ip);
    raw[24..40].copy_from_slice(&entry.dst_ip);
    raw[40..44].copy_from_slice(&entry.iface.to_ne_bytes());
    raw[44..48].copy_from_slice(&(entry.cookie as u32).to_ne_bytes());
    raw[48..52].copy_from_slice(&((entry.cookie >> 32) as u32).to_ne_bytes());
    // idiag_expires (52..56) = 0
    raw[56..60].copy_from_slice(&entry.rqueue.to_ne_bytes());
    raw[60..64].copy_from_slice(&entry.wqueue.to_ne_bytes());
    raw[64..68].copy_from_slice(&translated_uid.to_ne_bytes());
    raw[68..72].copy_from_slice(&entry.inode.to_ne_bytes());
    b.push_bytes(&raw)?;
    if let Some(info) = tcp_info {
        let info_bytes = info.to_linux_bytes();
        b.put_attr(INET_DIAG_INFO, &info_bytes)?;
    }
    b.finish_msg(start)
}

#[allow(clippy::too_many_arguments)]
fn append_unix_diag_msg(
    b: &mut NlMsgBuilder,
    flags: u16,
    seq: u32,
    port_id: u32,
    entry: &crate::unix_socket::UnixDiagEntry,
    translated_uid: u32,
    udiag_show: u32,
) -> Result<(), SyscallError> {
    let start = b.begin_msg(SOCK_DIAG_BY_FAMILY, flags, seq, port_id)?;
    let mut raw = [0u8; UNIX_DIAG_MSG_LEN];
    raw[0] = 1; // AF_UNIX
    raw[1] = entry.sock_type;
    raw[2] = entry.linux_state;
    // raw[3] = pad
    let ino = (entry.id as u32).max(1);
    raw[4..8].copy_from_slice(&ino.to_ne_bytes());
    raw[8..12].copy_from_slice(&(entry.id as u32).to_ne_bytes());
    raw[12..16].copy_from_slice(&((entry.id >> 32) as u32).to_ne_bytes());
    b.push_bytes(&raw)?;

    if (udiag_show & UDIAG_SHOW_NAME) != 0 {
        match entry.bound {
            crate::unix_socket::UnixBoundAddr::Pathname { path, .. } => {
                // Mirror Linux `sk_diag_dump_name`: pathname includes trailing NUL when len < UNIX_PATH_MAX.
                let bytes = path.as_bytes();
                let copy_len = bytes.len().min(crate::unix_socket::UNIX_PATH_MAX);
                let mut name_buf = [0u8; crate::unix_socket::UNIX_PATH_MAX];
                name_buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
                let wire_len = if copy_len < crate::unix_socket::UNIX_PATH_MAX {
                    name_buf[copy_len] = 0;
                    copy_len + 1
                } else {
                    copy_len
                };
                b.put_attr(UNIX_DIAG_NAME, &name_buf[..wire_len])?;
            }
            crate::unix_socket::UnixBoundAddr::Abstract(name) => {
                let mut abs = [0u8; crate::unix_socket::UNIX_PATH_MAX];
                let bytes = name.as_bytes();
                abs[0] = 0;
                abs[1..1 + bytes.len()].copy_from_slice(bytes);
                b.put_attr(UNIX_DIAG_NAME, &abs[..1 + bytes.len()])?;
            }
            crate::unix_socket::UnixBoundAddr::Unbound => {}
        }
    }
    if (udiag_show & UDIAG_SHOW_PEER) != 0 {
        if let Some(peer_id) = entry.peer_id {
            b.put_attr_u32(UNIX_DIAG_PEER, (peer_id as u32).max(1))?;
        }
    }
    if (udiag_show & UDIAG_SHOW_RQLEN) != 0 {
        let mut rq = [0u8; 8];
        rq[0..4].copy_from_slice(&entry.rqueue.to_ne_bytes());
        rq[4..8].copy_from_slice(&entry.wqueue.to_ne_bytes());
        b.put_attr(UNIX_DIAG_RQLEN, &rq)?;
    }
    // Linux `sk_diag_fill` emits `UNIX_DIAG_SHUTDOWN` unconditionally.
    b.put_attr(UNIX_DIAG_SHUTDOWN, &[entry.shutdown_mask])?;
    if (udiag_show & UDIAG_SHOW_UID) != 0 {
        b.put_attr_u32(UNIX_DIAG_UID, translated_uid)?;
    }
    b.finish_msg(start)
}

#[allow(clippy::too_many_arguments)]
fn handle_inet_diag_common(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    port_id: u32,
    msg_type: u16,
    family: u8,
    protocol: u8,
    idiag_ext: u8,
    idiag_states: u32,
    req_id: &[u8],
) -> Result<(), SyscallError> {
    if protocol != 6 && protocol != 17 {
        return Err(SyscallError::ENOENT);
    }
    let is_dump =
        (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP || (hdr.nlmsg_flags & NLM_F_ROOT) != 0;
    let need_tcp_info = (idiag_ext & (1u8 << (INET_DIAG_INFO - 1))) != 0 && protocol == 6;
    // Linux `inet_diag_get_exact` ignores `idiag_states` (callers commonly pass 0).
    let query_states = if is_dump { idiag_states } else { u32::MAX };
    let ns_id = sock.net_ns.id();
    let (entries, infos) = net::socket_table()
        .snapshot_inet_diag(ns_id, family, protocol, query_states, need_tcp_info)
        .map_err(|_| SyscallError::ENOMEM)?;

    if is_dump {
        let est_msg_len = NLMSG_HDRLEN + INET_DIAG_MSG_LEN + if need_tcp_info { 108 } else { 0 };
        let mut chunks: AdmittedVec<AdmittedVec<u8>> = AdmittedVec::new(HeapClass::SocketPayload);
        let mut total_bytes = 0usize;
        let mut b = NlMsgBuilder::new();
        for (idx, entry) in entries.as_slice().iter().enumerate() {
            if !b.buf.is_empty()
                && b.buf.len().saturating_add(est_msg_len) > SOCK_DIAG_CHUNK_MAX_BYTES
            {
                push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
                b = NlMsgBuilder::new();
            }
            let t_uid = translate_diag_uid(sock, entry.owner_host_uid);
            let info_opt = need_tcp_info.then(|| &infos.as_slice()[idx]);
            append_inet_diag_msg(
                &mut b,
                msg_type,
                NLM_F_MULTI,
                hdr.nlmsg_seq,
                port_id,
                entry,
                t_uid,
                info_opt,
            )?;
        }
        // Append NLMSG_DONE (20 bytes) in a fresh chunk if needed to stay <= 4096 bytes.
        if !b.buf.is_empty()
            && b.buf.len().saturating_add(NLMSG_HDRLEN + 4) > SOCK_DIAG_CHUNK_MAX_BYTES
        {
            push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
            b = NlMsgBuilder::new();
        }
        append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
        push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
        sock.enqueue_response_batch(chunks)?;
        return Ok(());
    }

    // Exact single-socket lookup (4-tuple match from `struct inet_diag_sockid`).
    let req_sport = u16::from_be_bytes([req_id[0], req_id[1]]);
    let req_dport = u16::from_be_bytes([req_id[2], req_id[3]]);
    let req_src = &req_id[4..20];
    let req_dst = &req_id[20..36];
    let ip_cmp_len = if family == 2 { 4 } else { 16 };
    let matched = entries.as_slice().iter().enumerate().find(|(_, e)| {
        e.sport == req_sport
            && e.dport == req_dport
            && e.src_ip[..ip_cmp_len] == req_src[..ip_cmp_len]
            && e.dst_ip[..ip_cmp_len] == req_dst[..ip_cmp_len]
    });
    let Some((idx, entry)) = matched else {
        return Err(SyscallError::ENOENT);
    };
    let mut b = NlMsgBuilder::new();
    let t_uid = translate_diag_uid(sock, entry.owner_host_uid);
    let info_opt = need_tcp_info.then(|| &infos.as_slice()[idx]);
    append_inet_diag_msg(
        &mut b,
        msg_type,
        0,
        hdr.nlmsg_seq,
        port_id,
        entry,
        t_uid,
        info_opt,
    )?;
    sock.enqueue_response(b.into_vec())?;
    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_sock_diag_request(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    match hdr.nlmsg_type {
        TCPDIAG_GETSOCK => {
            // Legacy `struct inet_diag_req` (60 bytes) for IPv4/IPv6 TCP.
            if body.len() < INET_DIAG_REQ_V1_LEN {
                return Err(SyscallError::EINVAL);
            }
            let family = if body[0] == 0 { 2 } else { body[0] };
            if family != 2 && family != 10 {
                return Err(SyscallError::ENOENT);
            }
            let idiag_ext = body[3];
            let idiag_states = u32::from_ne_bytes([body[52], body[53], body[54], body[55]]);
            handle_inet_diag_common(
                sock,
                hdr,
                port_id,
                TCPDIAG_GETSOCK,
                family,
                6, // IPPROTO_TCP
                idiag_ext,
                idiag_states,
                &body[4..52],
            )
        }
        SOCK_DIAG_BY_FAMILY => {
            if body.is_empty() {
                return Err(SyscallError::EINVAL);
            }
            let family = body[0];
            match family {
                2 | 10 => {
                    // AF_INET (2) / AF_INET6 (10): `struct inet_diag_req_v2` (56 bytes).
                    if body.len() < INET_DIAG_REQ_V2_LEN {
                        return Err(SyscallError::EINVAL);
                    }
                    let protocol = body[1];
                    let idiag_ext = body[2];
                    let idiag_states = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
                    handle_inet_diag_common(
                        sock,
                        hdr,
                        port_id,
                        SOCK_DIAG_BY_FAMILY,
                        family,
                        protocol,
                        idiag_ext,
                        idiag_states,
                        &body[8..56],
                    )
                }
                1 => {
                    // AF_UNIX (1): `struct unix_diag_req` (24 bytes).
                    if body.len() < UNIX_DIAG_REQ_LEN {
                        return Err(SyscallError::EINVAL);
                    }
                    let udiag_states = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
                    let udiag_ino = u32::from_ne_bytes([body[8], body[9], body[10], body[11]]);
                    let udiag_show = u32::from_ne_bytes([body[12], body[13], body[14], body[15]]);
                    let is_dump = (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP
                        || (hdr.nlmsg_flags & NLM_F_ROOT) != 0;
                    // Linux `unix_diag_get_exact` ignores `udiag_states`.
                    let query_states = if is_dump { udiag_states } else { u32::MAX };
                    let entries =
                        crate::unix_socket::snapshot_unix_diag(sock.net_ns.id().0, query_states)?;
                    if is_dump {
                        // Max single unix_diag_msg: 16B hdr + 16B msg + 112B name + 8B peer + 12B rqlen + 8B shutdown + 8B uid = 180B.
                        const EST_UNIX_MSG_LEN: usize = 192;
                        let mut chunks: AdmittedVec<AdmittedVec<u8>> =
                            AdmittedVec::new(HeapClass::SocketPayload);
                        let mut total_bytes = 0usize;
                        let mut b = NlMsgBuilder::new();
                        for entry in entries.as_slice() {
                            if !b.buf.is_empty()
                                && b.buf.len().saturating_add(EST_UNIX_MSG_LEN)
                                    > SOCK_DIAG_CHUNK_MAX_BYTES
                            {
                                push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
                                b = NlMsgBuilder::new();
                            }
                            let t_uid = translate_diag_uid(sock, entry.creator_host_uid);
                            append_unix_diag_msg(
                                &mut b,
                                NLM_F_MULTI,
                                hdr.nlmsg_seq,
                                port_id,
                                entry,
                                t_uid,
                                udiag_show,
                            )?;
                        }
                        if !b.buf.is_empty()
                            && b.buf.len().saturating_add(NLMSG_HDRLEN + 4)
                                > SOCK_DIAG_CHUNK_MAX_BYTES
                        {
                            push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
                            b = NlMsgBuilder::new();
                        }
                        append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
                        push_diag_chunk(&mut chunks, &mut total_bytes, b.into_vec())?;
                        sock.enqueue_response_batch(chunks)?;
                        return Ok(());
                    }
                    let matched = entries
                        .as_slice()
                        .iter()
                        .find(|e| (e.id as u32).max(1) == udiag_ino);
                    let Some(entry) = matched else {
                        return Err(SyscallError::ENOENT);
                    };
                    let mut b = NlMsgBuilder::new();
                    let t_uid = translate_diag_uid(sock, entry.creator_host_uid);
                    append_unix_diag_msg(
                        &mut b,
                        0,
                        hdr.nlmsg_seq,
                        port_id,
                        entry,
                        t_uid,
                        udiag_show,
                    )?;
                    sock.enqueue_response(b.into_vec())?;
                    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                        let ack = build_nlmsg_error(hdr, 0, port_id)?;
                        sock.enqueue_response(ack)?;
                    }
                    Ok(())
                }
                16 => {
                    // AF_NETLINK (16): `struct netlink_diag_req` (20 bytes).
                    if body.len() < NETLINK_DIAG_REQ_LEN {
                        return Err(SyscallError::EINVAL);
                    }
                    let is_dump = (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP
                        || (hdr.nlmsg_flags & NLM_F_ROOT) != 0;
                    if !is_dump {
                        return Err(SyscallError::ENOENT);
                    }
                    let mut b = NlMsgBuilder::new();
                    append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
                    sock.enqueue_response(b.into_vec())?;
                    Ok(())
                }
                _ => Err(SyscallError::ENOENT),
            }
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

fn handle_rtm_getlink(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    let ns = &sock.net_ns;
    let ns_id = ns.id().0;
    let is_dump =
        (hdr.nlmsg_flags & NLM_F_DUMP) == NLM_F_DUMP || (hdr.nlmsg_flags & NLM_F_ROOT) != 0;

    let mut req_index = 0i32;
    let mut req_name: Option<&str> = None;
    if body.len() >= IFINFOMSG_LEN {
        req_index = i32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
        for attr in NlaIter::new(&body[IFINFOMSG_LEN..]) {
            let (ty, val) = attr?;
            if ty == IFLA_IFNAME {
                req_name = Some(parse_nla_str(val)?);
            }
        }
    }

    // Match Linux `rtnl_getlink`: when `req_index > 0` is given, it takes precedence over `req_name`.
    let matches_single = |idx: u32, name: &str| -> bool {
        if req_index > 0 {
            req_index == idx as i32
        } else {
            req_name == Some(name)
        }
    };

    let mut b = NlMsgBuilder::new();
    let msg_flags = if is_dump { NLM_F_MULTI } else { 0 };
    let mut matched_any = false;

    // 1. Loopback (`lo`, ifindex = 1)
    if is_dump || matches_single(net::IFINDEX_LO, "lo") {
        let lo_flags = (net::IFF_UP | net::IFF_LOOPBACK | net::IFF_RUNNING) as u32;
        append_ifinfomsg(
            &mut b,
            msg_flags,
            hdr.nlmsg_seq,
            port_id,
            ARPHRD_LOOPBACK,
            net::IFINDEX_LO as i32,
            lo_flags,
            "lo",
            ns.lo_mtu(),
            ns.lo_txqlen(),
            [0u8; 6],
            [0u8; 6],
            None,
            None,
            None,
        )?;
        matched_any = true;
    }

    // 2. Primary Ethernet (`eth0`, ifindex = 2) when owned by this namespace
    //    (visible even before an IPv4 address is configured, disappearing from
    //    the previous owner as soon as `sys_move_net_device` moves it away).
    if ns.has_physical_eth0() {
        if is_dump || matches_single(net::IFINDEX_ETH0, "eth0") {
            append_ifinfomsg(
                &mut b,
                msg_flags,
                hdr.nlmsg_seq,
                port_id,
                ARPHRD_ETHER,
                net::IFINDEX_ETH0 as i32,
                ns.eth0_flags() as u32,
                "eth0",
                ns.eth0_mtu(),
                ns.eth0_txqlen(),
                ns.physical_eth0_mac(),
                [0xff; 6],
                None,
                None,
                None,
            )?;
            matched_any = true;
        }
    }

    // 3. All `veth` interfaces owned by this namespace
    let veths = net::veth::list_veth_links(ns_id).map_err(map_veth_err)?;
    for link in veths {
        if is_dump || matches_single(link.ifindex, link.name.as_str()) {
            // Only emit IFLA_LINK when the peer lives in the same namespace.
            let same_ns_peer = (link.peer_ns_id == ns_id).then_some(link.peer_ifindex);
            let master = net::bridge::bridge_master_of(ns_id, link.ifindex);
            append_ifinfomsg(
                &mut b,
                msg_flags,
                hdr.nlmsg_seq,
                port_id,
                ARPHRD_ETHER,
                link.ifindex as i32,
                link.flags as u32,
                link.name.as_str(),
                link.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                link.mac.0,
                [0xff; 6],
                same_ns_peer,
                Some("veth"),
                master,
            )?;
            matched_any = true;
        }
    }

    // 4. All Layer-2 `bridge` interfaces owned by this namespace
    let bridges = net::bridge::list_bridges(ns_id).map_err(map_bridge_err)?;
    for br in bridges {
        if is_dump || matches_single(br.ifindex, br.name.as_str()) {
            append_ifinfomsg(
                &mut b,
                msg_flags,
                hdr.nlmsg_seq,
                port_id,
                ARPHRD_ETHER,
                br.ifindex as i32,
                br.flags as u32,
                br.name.as_str(),
                br.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                br.mac.0,
                [0xff; 6],
                None,
                Some("bridge"),
                None,
            )?;
            matched_any = true;
        }
    }

    // 5. All `tun`/`tap` interfaces owned by this namespace
    let tuntaps = net::tuntap::list_tuntap_links(ns_id).map_err(map_tuntap_err)?;
    for dev in tuntaps {
        if is_dump || matches_single(dev.ifindex, dev.name.as_str()) {
            let (hatype, kind, bcast) = match dev.mode {
                net::tuntap::TunTapMode::Tun => (ARPHRD_NONE, "tun", [0u8; 6]),
                net::tuntap::TunTapMode::Tap => (ARPHRD_ETHER, "tun", [0xff; 6]),
            };
            let master = net::bridge::bridge_master_of(ns_id, dev.ifindex);
            append_ifinfomsg(
                &mut b,
                msg_flags,
                hdr.nlmsg_seq,
                port_id,
                hatype,
                dev.ifindex as i32,
                dev.flags as u32,
                dev.name.as_str(),
                dev.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                dev.mac.0,
                bcast,
                None,
                Some(kind),
                master,
            )?;
            matched_any = true;
        }
    }

    // 6. All 802.1Q `vlan` interfaces owned by this namespace
    let vlans = net::vlan::list_vlans_in_ns(ns_id).map_err(map_vlan_err)?;
    for v in vlans.iter() {
        if is_dump || matches_single(v.ifindex, v.name_str()) {
            append_vlan_ifinfomsg(&mut b, RTM_NEWLINK, msg_flags, hdr.nlmsg_seq, port_id, v)?;
            matched_any = true;
        }
    }

    if is_dump {
        append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
        sock.enqueue_response(b.into_vec())?;
        return Ok(());
    }
    if !matched_any {
        return Err(SyscallError::ENODEV);
    }
    sock.enqueue_response(b.into_vec())?;
    Ok(())
}

fn handle_rtm_newlink(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < IFINFOMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let ifi_index = i32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
    let ifi_flags = u32::from_ne_bytes([body[8], body[9], body[10], body[11]]);
    let ifi_change = u32::from_ne_bytes([body[12], body[13], body[14], body[15]]);

    let mut ifname: Option<&str> = None;
    let mut mtu: Option<u32> = None;
    let mut txqlen: Option<u32> = None;
    let mut link_ifindex: Option<u32> = None;
    let mut master_ifindex: Option<u32> = None;
    let mut ns_fd: Option<i32> = None;
    let mut ns_pid: Option<u32> = None;
    let mut info_kind: Option<&str> = None;
    let mut info_data_raw: Option<&[u8]> = None;

    for attr in NlaIter::new(&body[IFINFOMSG_LEN..]) {
        let (ty, val) = attr?;
        match ty {
            IFLA_IFNAME => ifname = Some(parse_nla_str(val)?),
            IFLA_MTU => mtu = Some(parse_nla_u32(val)?),
            IFLA_TXQLEN => {
                let q = parse_nla_u32(val)?;
                if q > i32::MAX as u32 {
                    return Err(SyscallError::EINVAL);
                }
                txqlen = Some(q);
            }
            IFLA_LINK => link_ifindex = Some(parse_nla_u32(val)?),
            IFLA_MASTER => master_ifindex = Some(parse_nla_u32(val)?),
            IFLA_NET_NS_FD => ns_fd = Some(parse_nla_i32(val)?),
            IFLA_NET_NS_PID => ns_pid = Some(parse_nla_u32(val)?),
            IFLA_LINKINFO => {
                for sub_attr in NlaIter::new(val) {
                    let (sub_ty, sub_val) = sub_attr?;
                    match sub_ty {
                        IFLA_INFO_KIND => info_kind = Some(parse_nla_str(sub_val)?),
                        IFLA_INFO_DATA => info_data_raw = Some(sub_val),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let mut peer_raw: Option<&[u8]> = None;
    let mut vlan_id_opt: Option<u16> = None;
    if let Some(d_slice) = info_data_raw {
        for d_attr in NlaIter::new(d_slice) {
            let (d_ty, d_val) = d_attr?;
            if info_kind == Some("vlan") && d_ty == IFLA_VLAN_ID {
                if d_val.len() != 2 {
                    return Err(SyscallError::EINVAL);
                }
                vlan_id_opt = Some(u16::from_ne_bytes([d_val[0], d_val[1]]));
            } else if info_kind == Some("veth") && d_ty == VETH_INFO_PEER {
                peer_raw = Some(d_val);
            }
        }
    }

    let ns = &sock.net_ns;
    let ns_id = ns.id().0;

    if (hdr.nlmsg_flags & NLM_F_CREATE) != 0 && hdr.nlmsg_type == RTM_NEWLINK {
        if info_kind == Some("bridge") {
            if let Some(m) = mtu {
                if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&m) {
                    return Err(SyscallError::EINVAL);
                }
            }
            let target_ns = resolve_target_net_ns(ns_fd, ns_pid)?.unwrap_or_else(|| Arc::clone(ns));
            check_lsm_device_move(0, ns_id, target_ns.id().0)?;
            let br_name = ifname.ok_or(SyscallError::EINVAL)?;
            let br_idx =
                net::bridge::create_bridge(target_ns.id().0, br_name).map_err(map_bridge_err)?;
            let apply_res: Result<(), SyscallError> = (|| {
                if let Some(m) = mtu {
                    net::bridge::set_bridge_mtu(target_ns.id().0, br_idx, m)
                        .map_err(map_bridge_err)?;
                }
                if (ifi_change & (net::IFF_UP as u32)) != 0
                    || (ifi_flags & (net::IFF_UP as u32)) != 0
                {
                    net::bridge::set_bridge_flags(
                        target_ns.id().0,
                        br_idx,
                        ifi_flags as u16,
                        (ifi_change | ifi_flags) as u16,
                    )
                    .map_err(map_bridge_err)?;
                }
                Ok(())
            })();
            if let Err(err) = apply_res {
                if let Ok((cascade_vlans, _guard)) =
                    net::bridge::delete_bridge(target_ns.id().0, br_idx)
                {
                    for &vidx in cascade_vlans.as_slice() {
                        target_ns.cleanup_deleted_ifindex(vidx);
                    }
                    target_ns.cleanup_deleted_ifindex(br_idx);
                }
                return Err(err);
            }
            if let Ok(br_snap) = net::bridge::lookup_bridge_by_index(target_ns.id().0, br_idx) {
                broadcast_rtnl_link(
                    target_ns.id().0,
                    RTM_NEWLINK,
                    br_snap.ifindex,
                    br_snap.flags as u32,
                    br_snap.name.as_str(),
                    br_snap.mtu,
                    crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                    br_snap.mac.0,
                    Some("bridge"),
                );
                emit_netdev_uevent(
                    target_ns.id().0,
                    "add",
                    br_snap.name.as_str(),
                    br_snap.ifindex,
                );
            }
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            return Ok(());
        }
        if info_kind == Some("vlan") {
            if let Some(m) = mtu {
                if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&m) {
                    return Err(SyscallError::EINVAL);
                }
            }
            let parent_idx = link_ifindex.ok_or(SyscallError::EINVAL)?;
            let vid = vlan_id_opt.ok_or(SyscallError::EINVAL)?;
            let target_ns = resolve_target_net_ns(ns_fd, ns_pid)?.unwrap_or_else(|| Arc::clone(ns));
            check_lsm_device_move(0, ns_id, target_ns.id().0)?;
            let tns_id = target_ns.id().0;

            let auto_vlan = if ifname.is_none() {
                let mut s = AdmittedString::new(HeapClass::SocketPayload);
                s.try_reserve(16).map_err(|_| SyscallError::ENOMEM)?;
                write!(&mut s, "vlan{}", vid).map_err(|_| SyscallError::ENOMEM)?;
                Some(s)
            } else {
                None
            };
            let vname = ifname.unwrap_or_else(|| auto_vlan.as_ref().map_or("vlan", |s| s.as_str()));

            let vlan_idx = if parent_idx == net::IFINDEX_ETH0 {
                // Serialize `eth0` presence check + VLAN creation under
                // `eth0_config_lock` so a concurrent `move_device` moving the
                // last NIC out cannot leave a newly created orphan VLAN behind.
                target_ns.with_eth0_config_lock(|| {
                    if !target_ns.has_physical_eth0() {
                        return Err(SyscallError::ENODEV);
                    }
                    if !target_ns.is_root() && target_ns.net_config().is_none() {
                        return Err(SyscallError::ENETDOWN);
                    }
                    let parent_mac = net::EthAddr(target_ns.physical_eth0_mac());
                    let parent_mtu = target_ns.eth0_mtu();
                    net::vlan::create_vlan(tns_id, vname, parent_idx, vid, parent_mac, parent_mtu)
                        .map_err(map_vlan_err)
                })?
            } else {
                let (parent_mac, parent_mtu) = if net::veth::is_veth_ifindex(parent_idx) {
                    let v = net::veth::lookup_veth_by_index(tns_id, parent_idx)
                        .map_err(map_veth_err)?;
                    (v.mac, v.mtu)
                } else if net::tuntap::is_tuntap_ifindex(parent_idx) {
                    let t = net::tuntap::lookup_tuntap_by_index(tns_id, parent_idx)
                        .map_err(map_tuntap_err)?;
                    if t.mode != net::tuntap::TunTapMode::Tap {
                        return Err(SyscallError::EINVAL);
                    }
                    (t.mac, t.mtu)
                } else if net::bridge::is_bridge_ifindex(parent_idx) {
                    return Err(SyscallError::EINVAL);
                } else {
                    return Err(SyscallError::ENODEV);
                };
                net::vlan::create_vlan(tns_id, vname, parent_idx, vid, parent_mac, parent_mtu)
                    .map_err(map_vlan_err)?
            };
            let apply_res: Result<(), SyscallError> = (|| {
                if let Some(m) = mtu {
                    net::vlan::set_vlan_mtu(tns_id, vlan_idx, m).map_err(map_vlan_err)?;
                }
                if (ifi_change & (net::IFF_UP as u32)) != 0
                    || (ifi_flags & (net::IFF_UP as u32)) != 0
                {
                    net::vlan::set_vlan_flags(
                        tns_id,
                        vlan_idx,
                        ifi_flags as u16,
                        (ifi_change | ifi_flags) as u16,
                    )
                    .map_err(map_vlan_err)?;
                }
                Ok(())
            })();
            if let Err(err) = apply_res {
                if let Ok(_guard) = net::vlan::delete_vlan(tns_id, vlan_idx) {
                    target_ns.cleanup_deleted_ifindex(vlan_idx);
                }
                return Err(err);
            }
            if let Ok(snap) = net::vlan::lookup_vlan_by_index(tns_id, vlan_idx) {
                broadcast_vlan_link_event(tns_id, RTM_NEWLINK, &snap);
                emit_netdev_uevent(tns_id, "add", snap.name_str(), snap.ifindex);
            }
            if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
                let ack = build_nlmsg_error(hdr, 0, port_id)?;
                sock.enqueue_response(ack)?;
            }
            return Ok(());
        }
        if info_kind != Some("veth") {
            return Err(SyscallError::EOPNOTSUPP);
        }

        // Parse optional `VETH_INFO_PEER` (`ifinfomsg` + nested `IFLA_*`).
        let mut peer_name_opt: Option<&str> = None;
        let mut peer_ns_fd: Option<i32> = None;
        let mut peer_ns_pid: Option<u32> = None;
        let mut peer_flags: u32 = 0;
        let mut peer_change: u32 = 0;
        let mut peer_mtu: Option<u32> = None;

        if let Some(pbuf) = peer_raw {
            if pbuf.len() < IFINFOMSG_LEN {
                return Err(SyscallError::EINVAL);
            }
            peer_flags = u32::from_ne_bytes([pbuf[8], pbuf[9], pbuf[10], pbuf[11]]);
            peer_change = u32::from_ne_bytes([pbuf[12], pbuf[13], pbuf[14], pbuf[15]]);
            for pattr in NlaIter::new(&pbuf[IFINFOMSG_LEN..]) {
                let (pty, pval) = pattr?;
                match pty {
                    IFLA_IFNAME => peer_name_opt = Some(parse_nla_str(pval)?),
                    IFLA_MTU => peer_mtu = Some(parse_nla_u32(pval)?),
                    IFLA_NET_NS_FD => peer_ns_fd = Some(parse_nla_i32(pval)?),
                    IFLA_NET_NS_PID => peer_ns_pid = Some(parse_nla_u32(pval)?),
                    _ => {}
                }
            }
        }

        // Validate MTUs upfront before creating either endpoint.
        if let Some(m) = mtu {
            if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&m) {
                return Err(SyscallError::EINVAL);
            }
        }
        if let Some(m) = peer_mtu {
            if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&m) {
                return Err(SyscallError::EINVAL);
            }
        }

        let ns_a_arc = resolve_target_net_ns(ns_fd, ns_pid)?.unwrap_or_else(|| Arc::clone(ns));
        let ns_b_arc =
            resolve_target_net_ns(peer_ns_fd, peer_ns_pid)?.unwrap_or_else(|| Arc::clone(ns));

        // Enforce LSM mediation when placing either endpoint into another namespace.
        check_lsm_device_move(0, ns_id, ns_a_arc.id().0)?;
        check_lsm_device_move(0, ns_id, ns_b_arc.id().0)?;

        let auto_a = if ifname.is_none() {
            let seq = alloc_auto_veth_seq()?;
            let mut s = AdmittedString::new(HeapClass::SocketPayload);
            s.try_reserve(24).map_err(|_| SyscallError::ENOMEM)?;
            write!(&mut s, "veth{}", seq).map_err(|_| SyscallError::ENOMEM)?;
            Some(s)
        } else {
            None
        };
        let auto_b = if peer_name_opt.is_none() {
            let seq = alloc_auto_veth_seq()?;
            let mut s = AdmittedString::new(HeapClass::SocketPayload);
            s.try_reserve(24).map_err(|_| SyscallError::ENOMEM)?;
            write!(&mut s, "veth{}", seq).map_err(|_| SyscallError::ENOMEM)?;
            Some(s)
        } else {
            None
        };

        let name_a = ifname.unwrap_or_else(|| auto_a.as_ref().map_or("veth0", |s| s.as_str()));
        let name_b =
            peer_name_opt.unwrap_or_else(|| auto_b.as_ref().map_or("veth1", |s| s.as_str()));

        let (idx_a, idx_b) =
            net::veth::create_veth_pair(ns_a_arc.id().0, name_a, ns_b_arc.id().0, name_b)
                .map_err(map_veth_err)?;

        // Apply post-create MTU/flags atomically; roll back pair on any error.
        let apply_res: Result<(), SyscallError> = (|| {
            if let Some(m) = mtu {
                net::veth::set_veth_mtu(ns_a_arc.id().0, idx_a, m).map_err(map_veth_err)?;
            }
            if let Some(m) = peer_mtu {
                net::veth::set_veth_mtu(ns_b_arc.id().0, idx_b, m).map_err(map_veth_err)?;
            }
            if (ifi_change & (net::IFF_UP as u32)) != 0 || (ifi_flags & (net::IFF_UP as u32)) != 0 {
                net::veth::set_veth_flags(
                    ns_a_arc.id().0,
                    idx_a,
                    ifi_flags as u16,
                    (ifi_change | ifi_flags) as u16,
                )
                .map_err(map_veth_err)?;
            }
            if (peer_change & (net::IFF_UP as u32)) != 0 || (peer_flags & (net::IFF_UP as u32)) != 0
            {
                net::veth::set_veth_flags(
                    ns_b_arc.id().0,
                    idx_b,
                    peer_flags as u16,
                    (peer_change | peer_flags) as u16,
                )
                .map_err(map_veth_err)?;
            }
            Ok(())
        })();
        if let Err(err) = apply_res {
            if let Ok(deleted) = net::veth::delete_veth_link(ns_a_arc.id().0, idx_a) {
                ns_a_arc.cleanup_deleted_ifindex(deleted.local_ifindex);
                for &vidx in deleted.local_vlans.as_slice() {
                    ns_a_arc.cleanup_deleted_ifindex(vidx);
                }
                crate::net_namespace::cleanup_deleted_ifindex_by_ns_id(
                    deleted.peer_ns_id,
                    deleted.peer_ifindex,
                );
                for &vidx in deleted.peer_vlans.as_slice() {
                    crate::net_namespace::cleanup_deleted_ifindex_by_ns_id(
                        deleted.peer_ns_id,
                        vidx,
                    );
                }
            }
            return Err(err);
        }

        if let Ok(snap_a) = net::veth::lookup_veth_by_index(ns_a_arc.id().0, idx_a) {
            broadcast_rtnl_link(
                ns_a_arc.id().0,
                RTM_NEWLINK,
                snap_a.ifindex,
                snap_a.flags as u32,
                snap_a.name.as_str(),
                snap_a.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                snap_a.mac.0,
                Some("veth"),
            );
            emit_netdev_uevent(ns_a_arc.id().0, "add", snap_a.name.as_str(), snap_a.ifindex);
        }
        if let Ok(snap_b) = net::veth::lookup_veth_by_index(ns_b_arc.id().0, idx_b) {
            broadcast_rtnl_link(
                ns_b_arc.id().0,
                RTM_NEWLINK,
                snap_b.ifindex,
                snap_b.flags as u32,
                snap_b.name.as_str(),
                snap_b.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                snap_b.mac.0,
                Some("veth"),
            );
            emit_netdev_uevent(ns_b_arc.id().0, "add", snap_b.name.as_str(), snap_b.ifindex);
        }

        if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
            let ack = build_nlmsg_error(hdr, 0, port_id)?;
            sock.enqueue_response(ack)?;
        }
        return Ok(());
    }

    // Modifying an existing link (`up`/`down`, `mtu`, `master`, or `netns` move).
    let target_ifindex: u32 = if ifi_index > 0 {
        ifi_index as u32
    } else if let Some(name) = ifname {
        if name == "lo" {
            net::IFINDEX_LO
        } else if name == "eth0" {
            net::IFINDEX_ETH0
        } else {
            lookup_virtual_ifindex_by_name(ns_id, name)?
        }
    } else {
        return Err(SyscallError::EINVAL);
    };

    if net::veth::is_veth_ifindex(target_ifindex) {
        if txqlen.is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        // Validate MTU upfront before moving the device across namespaces.
        if let Some(m) = mtu {
            if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&m) {
                return Err(SyscallError::EINVAL);
            }
        }
        let mut active_ns = Arc::clone(ns);
        let mut moved_to_new_ns = false;
        // Allocation-free ownership check in `active_ns` and destination-bridge
        // preflight BEFORE committing an irreversible namespace migration.
        if !net::veth::veth_exists_in_ns(active_ns.id().0, target_ifindex) {
            return Err(SyscallError::ENODEV);
        }
        // Move to target network namespace if `IFLA_NET_NS_FD` or `IFLA_NET_NS_PID` was provided.
        if let Some(target_ns) = resolve_target_net_ns(ns_fd, ns_pid)? {
            if target_ns.id() != active_ns.id() {
                check_lsm_device_move(target_ifindex, active_ns.id().0, target_ns.id().0)?;
                let target_master = master_ifindex.filter(|&m| m != 0);
                let pre_move_snap =
                    net::veth::lookup_veth_by_index(active_ns.id().0, target_ifindex).ok();
                let (cascade_vlans, _move_guard) = net::veth::move_veth_to_ns_with_master(
                    active_ns.id().0,
                    target_ifindex,
                    target_ns.id().0,
                    target_master,
                )
                .map_err(|err| match err {
                    net::veth::VethMoveError::Veth(v) => map_veth_err(v),
                    net::veth::VethMoveError::Bridge(b) => map_bridge_err(b),
                })?;
                active_ns.cleanup_deleted_ifindex(target_ifindex);
                for &vidx in cascade_vlans.as_slice() {
                    active_ns.cleanup_deleted_ifindex(vidx);
                }
                broadcast_drained_vlans(active_ns.id().0, &cascade_vlans);
                if let Some(old_snap) = pre_move_snap {
                    broadcast_rtnl_link(
                        active_ns.id().0,
                        RTM_DELLINK,
                        old_snap.ifindex,
                        old_snap.flags as u32,
                        old_snap.name.as_str(),
                        old_snap.mtu,
                        crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                        old_snap.mac.0,
                        Some("veth"),
                    );
                    emit_netdev_uevent(
                        active_ns.id().0,
                        "remove",
                        old_snap.name.as_str(),
                        old_snap.ifindex,
                    );
                }
                active_ns = target_ns;
                moved_to_new_ns = true;
            }
        }
        // Allocation-free ownership check in `active_ns` BEFORE applying master/MTU/flag mutations.
        if !net::veth::veth_exists_in_ns(active_ns.id().0, target_ifindex) {
            return Err(SyscallError::ENODEV);
        }
        if let Some(master_idx) = master_ifindex {
            if master_idx == 0 {
                net::bridge::detach_bridge_port_in_ns(active_ns.id().0, target_ifindex);
            } else if !moved_to_new_ns {
                net::bridge::add_bridge_port(active_ns.id().0, master_idx, target_ifindex)
                    .map_err(map_bridge_err)?;
            }
        }
        if let Some(m) = mtu {
            net::veth::set_veth_mtu(active_ns.id().0, target_ifindex, m).map_err(map_veth_err)?;
        }
        if ifi_change != 0 {
            net::veth::set_veth_flags(
                active_ns.id().0,
                target_ifindex,
                ifi_flags as u16,
                ifi_change as u16,
            )
            .map_err(map_veth_err)?;
        }
        if let Ok(v_snap) = net::veth::lookup_veth_by_index(active_ns.id().0, target_ifindex) {
            broadcast_rtnl_link(
                active_ns.id().0,
                RTM_NEWLINK,
                v_snap.ifindex,
                v_snap.flags as u32,
                v_snap.name.as_str(),
                v_snap.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                v_snap.mac.0,
                Some("veth"),
            );
            if moved_to_new_ns {
                emit_netdev_uevent(
                    active_ns.id().0,
                    "add",
                    v_snap.name.as_str(),
                    v_snap.ifindex,
                );
            }
        }
    } else if net::bridge::is_bridge_ifindex(target_ifindex) {
        if ns_fd.is_some() || ns_pid.is_some() || master_ifindex.is_some() || txqlen.is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        net::bridge::lookup_bridge_by_index(ns_id, target_ifindex).map_err(map_bridge_err)?;
        if let Some(m) = mtu {
            net::bridge::set_bridge_mtu(ns_id, target_ifindex, m).map_err(map_bridge_err)?;
        }
        if ifi_change != 0 {
            net::bridge::set_bridge_flags(
                ns_id,
                target_ifindex,
                ifi_flags as u16,
                ifi_change as u16,
            )
            .map_err(map_bridge_err)?;
        }
        if let Ok(br_snap) = net::bridge::lookup_bridge_by_index(ns_id, target_ifindex) {
            broadcast_rtnl_link(
                ns_id,
                RTM_NEWLINK,
                br_snap.ifindex,
                br_snap.flags as u32,
                br_snap.name.as_str(),
                br_snap.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                br_snap.mac.0,
                Some("bridge"),
            );
        }
    } else if net::tuntap::is_tuntap_ifindex(target_ifindex) {
        if ns_fd.is_some() || ns_pid.is_some() || txqlen.is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        // Verify ownership in `ns_id` BEFORE applying master/MTU/flag mutations.
        net::tuntap::lookup_tuntap_by_index(ns_id, target_ifindex).map_err(map_tuntap_err)?;
        if let Some(master_idx) = master_ifindex {
            if master_idx == 0 {
                net::bridge::detach_bridge_port_in_ns(ns_id, target_ifindex);
            } else {
                net::bridge::add_bridge_port(ns_id, master_idx, target_ifindex)
                    .map_err(map_bridge_err)?;
            }
        }
        if let Some(m) = mtu {
            net::tuntap::set_tuntap_mtu(ns_id, target_ifindex, m).map_err(map_tuntap_err)?;
        }
        if ifi_change != 0 {
            net::tuntap::set_tuntap_flags(
                ns_id,
                target_ifindex,
                ifi_flags as u16,
                ifi_change as u16,
            )
            .map_err(map_tuntap_err)?;
        }
        if let Ok(t_snap) = net::tuntap::lookup_tuntap_by_index(ns_id, target_ifindex) {
            broadcast_rtnl_link(
                ns_id,
                RTM_NEWLINK,
                t_snap.ifindex,
                t_snap.flags as u32,
                t_snap.name.as_str(),
                t_snap.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                t_snap.mac.0,
                Some("tun"),
            );
        }
    } else if net::vlan::is_vlan_ifindex(target_ifindex) {
        if ns_fd.is_some() || ns_pid.is_some() || master_ifindex.is_some() || txqlen.is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        net::vlan::lookup_vlan_by_index(ns_id, target_ifindex).map_err(map_vlan_err)?;
        if let Some(m) = mtu {
            net::vlan::set_vlan_mtu(ns_id, target_ifindex, m).map_err(map_vlan_err)?;
        }
        if ifi_change != 0 {
            net::vlan::set_vlan_flags(ns_id, target_ifindex, ifi_flags as u16, ifi_change as u16)
                .map_err(map_vlan_err)?;
        }
        if let Ok(snap) = net::vlan::lookup_vlan_by_index(ns_id, target_ifindex) {
            broadcast_vlan_link_event(ns_id, RTM_NEWLINK, &snap);
        }
    } else if target_ifindex == net::IFINDEX_ETH0 {
        if !ns.has_physical_eth0() {
            return Err(SyscallError::ENODEV);
        }
        if ns_fd.is_some() || ns_pid.is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if let Some(m) = mtu {
            ns.set_eth0_mtu(m).map_err(|_| SyscallError::EINVAL)?;
        }
        if let Some(q) = txqlen {
            ns.set_eth0_txqlen(q);
        }
        if (ifi_change & (net::IFF_UP as u32)) != 0 {
            let mut cur = ns.eth0_flags();
            if (ifi_flags & (net::IFF_UP as u32)) != 0 {
                cur |= net::IFF_UP | net::IFF_RUNNING;
            } else {
                cur &= !(net::IFF_UP | net::IFF_RUNNING);
            }
            ns.set_eth0_flags(cur);
        }
        broadcast_rtnl_link(
            ns_id,
            RTM_NEWLINK,
            net::IFINDEX_ETH0,
            ns.eth0_flags() as u32,
            "eth0",
            ns.eth0_mtu(),
            ns.eth0_txqlen(),
            ns.physical_eth0_mac(),
            None,
        );
    } else if target_ifindex == net::IFINDEX_LO {
        if ns_fd.is_some() || ns_pid.is_some() {
            return Err(SyscallError::EINVAL);
        }
        if let Some(m) = mtu {
            ns.set_lo_mtu(m).map_err(|_| SyscallError::EINVAL)?;
        }
        if let Some(q) = txqlen {
            ns.set_lo_txqlen(q);
        }
    } else {
        return Err(SyscallError::ENODEV);
    }

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_rtm_dellink(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < IFINFOMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let ns_id = sock.net_ns.id().0;
    let ifi_index = i32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
    let mut ifname: Option<&str> = None;
    for attr in NlaIter::new(&body[IFINFOMSG_LEN..]) {
        let (ty, val) = attr?;
        if ty == IFLA_IFNAME {
            ifname = Some(parse_nla_str(val)?);
        }
    }
    let target_ifindex: u32 = if ifi_index > 0 {
        ifi_index as u32
    } else if let Some(name) = ifname {
        lookup_virtual_ifindex_by_name(ns_id, name)?
    } else {
        return Err(SyscallError::EINVAL);
    };

    if net::veth::is_veth_ifindex(target_ifindex) {
        let local_snap = net::veth::lookup_veth_by_index(ns_id, target_ifindex).ok();
        let deleted = net::veth::delete_veth_link(ns_id, target_ifindex).map_err(map_veth_err)?;
        sock.net_ns.cleanup_deleted_ifindex(deleted.local_ifindex);
        for &vidx in deleted.local_vlans.as_slice() {
            sock.net_ns.cleanup_deleted_ifindex(vidx);
        }
        if deleted.peer_ns_id == ns_id {
            sock.net_ns.cleanup_deleted_ifindex(deleted.peer_ifindex);
            for &vidx in deleted.peer_vlans.as_slice() {
                sock.net_ns.cleanup_deleted_ifindex(vidx);
            }
        } else {
            crate::net_namespace::cleanup_deleted_ifindex_by_ns_id(
                deleted.peer_ns_id,
                deleted.peer_ifindex,
            );
            for &vidx in deleted.peer_vlans.as_slice() {
                crate::net_namespace::cleanup_deleted_ifindex_by_ns_id(deleted.peer_ns_id, vidx);
            }
        }
        broadcast_drained_vlans(deleted.local_ns_id, &deleted.local_vlans);
        broadcast_drained_vlans(deleted.peer_ns_id, &deleted.peer_vlans);
        if let Some(snap) = local_snap {
            broadcast_rtnl_link(
                ns_id,
                RTM_DELLINK,
                snap.ifindex,
                snap.flags as u32,
                snap.name.as_str(),
                snap.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                snap.mac.0,
                Some("veth"),
            );
            emit_netdev_uevent(ns_id, "remove", snap.name.as_str(), snap.ifindex);
        }
        if deleted.peer_name_len > 0 {
            broadcast_rtnl_link(
                deleted.peer_ns_id,
                RTM_DELLINK,
                deleted.peer_ifindex,
                deleted.peer_flags as u32,
                deleted.peer_name_str(),
                deleted.peer_mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                deleted.peer_mac.0,
                Some("veth"),
            );
            emit_netdev_uevent(
                deleted.peer_ns_id,
                "remove",
                deleted.peer_name_str(),
                deleted.peer_ifindex,
            );
        }
    } else if net::bridge::is_bridge_ifindex(target_ifindex) {
        let br_snap = net::bridge::lookup_bridge_by_index(ns_id, target_ifindex).ok();
        let (cascade_vlans, _retire_guard) =
            net::bridge::delete_bridge(ns_id, target_ifindex).map_err(map_bridge_err)?;
        for &vidx in cascade_vlans.as_slice() {
            sock.net_ns.cleanup_deleted_ifindex(vidx);
        }
        broadcast_drained_vlans(ns_id, &cascade_vlans);
        sock.net_ns.cleanup_deleted_ifindex(target_ifindex);
        if let Some(snap) = br_snap {
            broadcast_rtnl_link(
                ns_id,
                RTM_DELLINK,
                snap.ifindex,
                snap.flags as u32,
                snap.name.as_str(),
                snap.mtu,
                crate::net_namespace::DEFAULT_TX_QUEUE_LEN,
                snap.mac.0,
                Some("bridge"),
            );
            emit_netdev_uevent(ns_id, "remove", snap.name.as_str(), snap.ifindex);
        }
    } else if net::vlan::is_vlan_ifindex(target_ifindex) {
        let snap = net::vlan::lookup_vlan_by_index(ns_id, target_ifindex).map_err(map_vlan_err)?;
        let _retire_guard = net::vlan::delete_vlan(ns_id, target_ifindex).map_err(map_vlan_err)?;
        sock.net_ns.cleanup_deleted_ifindex(target_ifindex);
        broadcast_vlan_link_event(ns_id, RTM_DELLINK, &snap);
        emit_netdev_uevent(ns_id, "remove", snap.name_str(), snap.ifindex);
    } else {
        return Err(SyscallError::EOPNOTSUPP);
    }

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_rtm_getaddr(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    let ns = &sock.net_ns;
    let ns_id = ns.id().0;
    let family = body.first().copied().unwrap_or(RT_AF_UNSPEC);
    let filter_index = if body.len() >= IFADDRMSG_LEN {
        u32::from_ne_bytes([body[4], body[5], body[6], body[7]])
    } else {
        0
    };

    let mut b = NlMsgBuilder::new();
    if family == RT_AF_UNSPEC || family == RT_AF_INET {
        if filter_index == 0 || filter_index == net::IFINDEX_LO {
            append_ifaddrmsg(
                &mut b,
                NLM_F_MULTI,
                hdr.nlmsg_seq,
                port_id,
                net::IFINDEX_LO,
                net::Ipv4Addr::LOCALHOST,
                8,
                RT_SCOPE_HOST,
                "lo",
            )?;
        }
        if filter_index == 0 || filter_index == net::IFINDEX_ETH0 {
            if let Some(cfg) = effective_net_config(ns) {
                append_ifaddrmsg(
                    &mut b,
                    NLM_F_MULTI,
                    hdr.nlmsg_seq,
                    port_id,
                    net::IFINDEX_ETH0,
                    cfg.our_ip,
                    cfg.subnet_prefix_len,
                    RT_SCOPE_UNIVERSE,
                    "eth0",
                )?;
            }
        }
        let veths = net::veth::list_veth_links(ns_id).map_err(map_veth_err)?;
        for link in veths {
            if filter_index != 0 && filter_index != link.ifindex {
                continue;
            }
            for a in &link.addrs {
                append_ifaddrmsg(
                    &mut b,
                    NLM_F_MULTI,
                    hdr.nlmsg_seq,
                    port_id,
                    link.ifindex,
                    a.addr,
                    a.prefix_len,
                    RT_SCOPE_UNIVERSE,
                    link.name.as_str(),
                )?;
            }
        }
        let bridges = net::bridge::list_bridges(ns_id).map_err(map_bridge_err)?;
        for br in bridges {
            if filter_index != 0 && filter_index != br.ifindex {
                continue;
            }
            for a in &br.addrs {
                append_ifaddrmsg(
                    &mut b,
                    NLM_F_MULTI,
                    hdr.nlmsg_seq,
                    port_id,
                    br.ifindex,
                    a.addr,
                    a.prefix_len,
                    RT_SCOPE_UNIVERSE,
                    br.name.as_str(),
                )?;
            }
        }
        let tuntaps = net::tuntap::list_tuntap_links(ns_id).map_err(map_tuntap_err)?;
        for dev in tuntaps {
            if filter_index != 0 && filter_index != dev.ifindex {
                continue;
            }
            for a in &dev.addrs {
                append_ifaddrmsg(
                    &mut b,
                    NLM_F_MULTI,
                    hdr.nlmsg_seq,
                    port_id,
                    dev.ifindex,
                    a.addr,
                    a.prefix_len,
                    RT_SCOPE_UNIVERSE,
                    dev.name.as_str(),
                )?;
            }
        }
        let vlans = net::vlan::list_vlans_in_ns(ns_id).map_err(map_vlan_err)?;
        for v in vlans.iter() {
            if filter_index != 0 && filter_index != v.ifindex {
                continue;
            }
            for a in v.addrs[..v.addr_count].iter().flatten() {
                append_ifaddrmsg(
                    &mut b,
                    NLM_F_MULTI,
                    hdr.nlmsg_seq,
                    port_id,
                    v.ifindex,
                    a.addr,
                    a.prefix_len,
                    RT_SCOPE_UNIVERSE,
                    v.name_str(),
                )?;
            }
        }
    }
    append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
    sock.enqueue_response(b.into_vec())?;
    Ok(())
}

fn handle_rtm_newaddr(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < IFADDRMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let family = body[0];
    let prefix_len = body[1];
    let ifindex = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
    if family != RT_AF_INET || prefix_len == 0 || prefix_len > 32 {
        return Err(SyscallError::EINVAL);
    }
    let mut local_ip: Option<net::Ipv4Addr> = None;
    let mut addr_ip: Option<net::Ipv4Addr> = None;
    for attr in NlaIter::new(&body[IFADDRMSG_LEN..]) {
        let (ty, val) = attr?;
        match ty {
            IFA_LOCAL => local_ip = Some(parse_nla_ipv4(val)?),
            IFA_ADDRESS => addr_ip = Some(parse_nla_ipv4(val)?),
            _ => {}
        }
    }
    let ip = local_ip.or(addr_ip).ok_or(SyscallError::EINVAL)?;
    let ns_id = sock.net_ns.id().0;

    if net::is_virtual_ifindex(ifindex) {
        if net::veth::is_veth_ifindex(ifindex) {
            net::veth::add_veth_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_veth_err)?;
        } else if net::bridge::is_bridge_ifindex(ifindex) {
            net::bridge::add_bridge_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_bridge_err)?;
        } else if net::vlan::is_vlan_ifindex(ifindex) {
            net::vlan::add_vlan_addr(ns_id, ifindex, ip, prefix_len).map_err(map_vlan_err)?;
        } else {
            net::tuntap::add_tuntap_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_tuntap_err)?;
        }
        // Automatically install the connected subnet route (matching Linux `inet_insert_ifa`).
        let connected = net::Ipv4RouteEntry {
            dst: net::mask_v4_prefix(ip, prefix_len),
            prefix_len,
            gateway: None,
            ifindex,
            metric: 0,
            flags: net::RTF_UP,
        };
        match sock.net_ns.add_v4_route(connected) {
            Ok(()) | Err(net::RouteError::Exists) => {}
            Err(e) => {
                if net::veth::is_veth_ifindex(ifindex) {
                    let _ = net::veth::del_veth_ipv4(ns_id, ifindex, ip, prefix_len);
                } else if net::bridge::is_bridge_ifindex(ifindex) {
                    let _ = net::bridge::del_bridge_ipv4(ns_id, ifindex, ip, prefix_len);
                } else if net::vlan::is_vlan_ifindex(ifindex) {
                    let _ = net::vlan::del_vlan_addr(ns_id, ifindex, ip, prefix_len);
                } else {
                    let _ = net::tuntap::del_tuntap_ipv4(ns_id, ifindex, ip, prefix_len);
                }
                return Err(
                    if net::is_virtual_ifindex(ifindex) && e == net::RouteError::NotFound {
                        SyscallError::ENODEV
                    } else {
                        map_route_err(e)
                    },
                );
            }
        }
        broadcast_rtnl_addr(ns_id, RTM_NEWADDR, ifindex, ip, prefix_len);
    } else if ifindex == net::IFINDEX_ETH0 {
        let flags = crate::net_namespace::Eth0AddrFlags {
            excl: (hdr.nlmsg_flags & NLM_F_EXCL) != 0,
            replace: (hdr.nlmsg_flags & NLM_F_REPLACE) != 0,
        };
        let changed = sock
            .net_ns
            .configure_eth0_ipv4_checked(ip, Some(prefix_len), flags)
            .map_err(|e| match e {
                crate::net_namespace::Eth0AddrError::NoDevice => SyscallError::ENODEV,
                crate::net_namespace::Eth0AddrError::Exists => SyscallError::EEXIST,
                crate::net_namespace::Eth0AddrError::NotSupported => SyscallError::EOPNOTSUPP,
                crate::net_namespace::Eth0AddrError::Route(re) => map_route_err(re),
            })?;
        if changed {
            broadcast_rtnl_addr(ns_id, RTM_NEWADDR, ifindex, ip, prefix_len);
        }
    } else {
        return Err(SyscallError::EOPNOTSUPP);
    }

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_rtm_deladdr(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < IFADDRMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let family = body[0];
    let prefix_len = body[1];
    let ifindex = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
    if family != RT_AF_INET || prefix_len == 0 || prefix_len > 32 {
        return Err(SyscallError::EINVAL);
    }
    let mut local_ip: Option<net::Ipv4Addr> = None;
    let mut addr_ip: Option<net::Ipv4Addr> = None;
    for attr in NlaIter::new(&body[IFADDRMSG_LEN..]) {
        let (ty, val) = attr?;
        match ty {
            IFA_LOCAL => local_ip = Some(parse_nla_ipv4(val)?),
            IFA_ADDRESS => addr_ip = Some(parse_nla_ipv4(val)?),
            _ => {}
        }
    }
    let ip = local_ip.or(addr_ip).ok_or(SyscallError::EINVAL)?;
    let ns_id = sock.net_ns.id().0;

    if net::is_virtual_ifindex(ifindex) {
        let subnet = net::mask_v4_prefix(ip, prefix_len);
        let still_has_subnet = if net::veth::is_veth_ifindex(ifindex) {
            net::veth::del_veth_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_veth_err)?;
            net::veth::lookup_veth_by_index(ns_id, ifindex)
                .map(|link| {
                    link.addrs.iter().any(|a| {
                        a.prefix_len == prefix_len
                            && net::mask_v4_prefix(a.addr, prefix_len) == subnet
                    })
                })
                .unwrap_or(false)
        } else if net::bridge::is_bridge_ifindex(ifindex) {
            net::bridge::del_bridge_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_bridge_err)?;
            net::bridge::lookup_bridge_by_index(ns_id, ifindex)
                .map(|br| {
                    br.addrs.iter().any(|a| {
                        a.prefix_len == prefix_len
                            && net::mask_v4_prefix(a.addr, prefix_len) == subnet
                    })
                })
                .unwrap_or(false)
        } else if net::vlan::is_vlan_ifindex(ifindex) {
            net::vlan::del_vlan_addr(ns_id, ifindex, ip, prefix_len).map_err(map_vlan_err)?;
            net::vlan::lookup_vlan_by_index(ns_id, ifindex)
                .map(|v| {
                    v.addrs[..v.addr_count].iter().flatten().any(|a| {
                        a.prefix_len == prefix_len
                            && net::mask_v4_prefix(a.addr, prefix_len) == subnet
                    })
                })
                .unwrap_or(false)
        } else {
            net::tuntap::del_tuntap_ipv4(ns_id, ifindex, ip, prefix_len).map_err(map_tuntap_err)?;
            net::tuntap::lookup_tuntap_by_index(ns_id, ifindex)
                .map(|dev| {
                    dev.addrs.iter().any(|a| {
                        a.prefix_len == prefix_len
                            && net::mask_v4_prefix(a.addr, prefix_len) == subnet
                    })
                })
                .unwrap_or(false)
        };
        if !still_has_subnet {
            let _ = sock
                .net_ns
                .del_v4_route_scoped(subnet, prefix_len, None, Some(ifindex));
        }
        broadcast_rtnl_addr(ns_id, RTM_DELADDR, ifindex, ip, prefix_len);
    } else {
        return Err(SyscallError::EOPNOTSUPP);
    }

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_rtm_getroute(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    let family = body.first().copied().unwrap_or(RT_AF_UNSPEC);
    let mut b = NlMsgBuilder::new();
    if family == RT_AF_UNSPEC || family == RT_AF_INET {
        let routes = sock.net_ns.list_v4_routes().map_err(map_route_err)?;
        for route in routes.as_slice() {
            append_rtmsg(&mut b, NLM_F_MULTI, hdr.nlmsg_seq, port_id, route)?;
        }
    }
    append_nlmsg_done(&mut b, hdr.nlmsg_seq, port_id)?;
    sock.enqueue_response(b.into_vec())?;
    Ok(())
}

fn handle_rtm_newroute(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < RTMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let family = body[0];
    let dst_len = body[1];
    if family != RT_AF_INET || dst_len > 32 {
        return Err(SyscallError::EINVAL);
    }

    let mut dst = net::Ipv4Addr::UNSPECIFIED;
    let mut gateway: Option<net::Ipv4Addr> = None;
    let mut oif: u32 = 0;
    let mut priority: u32 = 0;

    for attr in NlaIter::new(&body[RTMSG_LEN..]) {
        let (ty, val) = attr?;
        match ty {
            RTA_DST => dst = parse_nla_ipv4(val)?,
            RTA_GATEWAY => gateway = Some(parse_nla_ipv4(val)?),
            RTA_OIF => oif = parse_nla_u32(val)?,
            RTA_PRIORITY => priority = parse_nla_u32(val)?,
            _ => {}
        }
    }

    let ns = &sock.net_ns;
    let ns_id = ns.id().0;

    // Infer output interface from gateway route when `RTA_OIF` is omitted.
    if oif == 0 {
        if let Some(gw) = gateway {
            let our_ip = effective_net_config(ns).map(|c| c.our_ip);
            match ns.lookup_v4_route(gw, our_ip) {
                net::RouteLookupV4::OnLink { ifindex }
                | net::RouteLookupV4::Gateway { ifindex, .. } => oif = ifindex,
                _ => return Err(SyscallError::ENETUNREACH),
            }
        } else {
            return Err(SyscallError::EINVAL);
        }
    }

    // Validate output interface exists in this namespace (including owned `eth0`).
    if oif == net::IFINDEX_ETH0 {
        if !ns.has_physical_eth0() {
            return Err(SyscallError::ENODEV);
        }
    } else if net::veth::is_veth_ifindex(oif) {
        net::veth::lookup_veth_by_index(ns_id, oif).map_err(map_veth_err)?;
    } else if net::bridge::is_bridge_ifindex(oif) {
        net::bridge::lookup_bridge_by_index(ns_id, oif).map_err(map_bridge_err)?;
    } else if net::tuntap::is_tuntap_ifindex(oif) {
        net::tuntap::lookup_tuntap_by_index(ns_id, oif).map_err(map_tuntap_err)?;
    } else if net::vlan::is_vlan_ifindex(oif) {
        net::vlan::lookup_vlan_by_index(ns_id, oif).map_err(map_vlan_err)?;
    } else if oif != net::IFINDEX_LO {
        return Err(SyscallError::ENODEV);
    }

    let entry = net::Ipv4RouteEntry {
        dst: net::mask_v4_prefix(dst, dst_len),
        prefix_len: dst_len,
        gateway,
        ifindex: oif,
        metric: priority,
        flags: net::RTF_UP
            | if gateway.is_some() {
                net::RTF_GATEWAY
            } else {
                0
            },
    };
    ns.add_v4_route(entry).map_err(|e| {
        if (oif == net::IFINDEX_ETH0 || net::is_virtual_ifindex(oif))
            && e == net::RouteError::NotFound
        {
            SyscallError::ENODEV
        } else {
            map_route_err(e)
        }
    })?;
    broadcast_rtnl_route(ns_id, RTM_NEWROUTE, &entry);

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

fn handle_rtm_delroute(
    sock: &NetlinkSocketState,
    hdr: &ParsedNlHdr,
    body: &[u8],
    port_id: u32,
) -> Result<(), SyscallError> {
    if body.len() < RTMSG_LEN {
        return Err(SyscallError::EINVAL);
    }
    let family = body[0];
    let dst_len = body[1];
    if family != RT_AF_INET || dst_len > 32 {
        return Err(SyscallError::EINVAL);
    }

    let mut dst = net::Ipv4Addr::UNSPECIFIED;
    let mut gateway: Option<net::Ipv4Addr> = None;
    let mut oif: Option<u32> = None;
    let mut priority = 0;

    for attr in NlaIter::new(&body[RTMSG_LEN..]) {
        let (ty, val) = attr?;
        match ty {
            RTA_DST => dst = parse_nla_ipv4(val)?,
            RTA_GATEWAY => gateway = Some(parse_nla_ipv4(val)?),
            RTA_OIF => oif = Some(parse_nla_u32(val)?),
            RTA_PRIORITY => priority = parse_nla_u32(val)?,
            _ => {}
        }
    }

    // Linux IPv4 deletes treat both omitted and zero RTA_PRIORITY as a wildcard.
    let metric = (priority != 0).then_some(priority);
    sock.net_ns
        .del_v4_route_filtered(dst, dst_len, gateway, oif, metric)
        .map_err(map_route_err)?;
    let deleted_entry = net::Ipv4RouteEntry {
        dst: net::mask_v4_prefix(dst, dst_len),
        prefix_len: dst_len,
        gateway,
        ifindex: oif.unwrap_or(0),
        metric: 0,
        flags: net::RTF_UP,
    };
    broadcast_rtnl_route(sock.net_ns.id().0, RTM_DELROUTE, &deleted_entry);

    if (hdr.nlmsg_flags & NLM_F_ACK) != 0 {
        let ack = build_nlmsg_error(hdr, 0, port_id)?;
        sock.enqueue_response(ack)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) static AUDIT_RING_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net_namespace::ROOT_NET_NAMESPACE;

    #[test]
    fn netlink_rtm_delroute_matches_ipv4_priority() {
        const DST: [u8; 4] = [198, 51, 100, 0];
        const GW: [u8; 4] = [192, 0, 2, 1];
        const OIF: u32 = net::IFINDEX_LO;

        mm::publish_heap_budgets();
        let ns = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).unwrap();
        let sock = create_netlink_socket(ns.clone(), 3, NETLINK_ROUTE, 0).unwrap();
        let send = |kind, gw: [u8; 4], oif, priority: Option<u32>| {
            let mut req = NlMsgBuilder::new();
            let mut flags = NLM_F_REQUEST | NLM_F_ACK;
            if kind == RTM_NEWROUTE {
                flags |= NLM_F_CREATE;
            }
            let start = req.begin_msg(kind, flags, 1, 0).unwrap();
            let mut rtmsg = [0u8; RTMSG_LEN];
            rtmsg[0] = RT_AF_INET;
            rtmsg[1] = 24;
            rtmsg[4] = RT_TABLE_MAIN;
            rtmsg[7] = RTN_UNICAST;
            req.push_bytes(&rtmsg).unwrap();
            req.put_attr(RTA_DST, &DST).unwrap();
            req.put_attr(RTA_GATEWAY, &gw).unwrap();
            req.put_attr_u32(RTA_OIF, oif).unwrap();
            if let Some(priority) = priority {
                req.put_attr_u32(RTA_PRIORITY, priority).unwrap();
            }
            req.finish_msg(start).unwrap();
            handle_netlink_send(&sock, req.buf.as_slice(), 100, true).unwrap();
            sock.recv_with_commit(false, |reply, _| {
                assert_eq!(parse_nl_hdr(reply).unwrap().nlmsg_type, NLMSG_ERROR);
                parse_nla_i32(&reply[NLMSG_HDRLEN..NLMSG_HDRLEN + 4])
            })
            .unwrap()
        };
        let metrics = || {
            ns.list_v4_routes()
                .unwrap()
                .as_slice()
                .iter()
                .filter(|r| r.dst.0 == DST && r.prefix_len == 24)
                .map(|r| r.metric)
                .collect::<Vec<_>>()
        };

        for (first, second, wildcard) in [(80, 20, None), (20, 80, Some(0))] {
            for metric in [first, second] {
                assert_eq!(send(RTM_NEWROUTE, GW, OIF, Some(metric)), 0);
            }

            // Each filter must match the same route. Failures leave both entries intact.
            let missing = SyscallError::ESRCH as i32;
            assert_eq!(send(RTM_DELROUTE, GW, OIF, Some(42)), missing);
            assert_eq!(
                send(RTM_DELROUTE, [192, 0, 2, 2], OIF, Some(second)),
                missing
            );
            assert_eq!(send(RTM_DELROUTE, GW, 99, Some(second)), missing);
            assert_eq!(metrics(), [first, second]);

            assert_eq!(send(RTM_DELROUTE, GW, OIF, Some(second)), 0);
            assert_eq!(metrics(), [first]);

            // Restore the pair and exercise both forms of wildcard deletion.
            assert_eq!(send(RTM_NEWROUTE, GW, OIF, Some(second)), 0);
            assert_eq!(send(RTM_DELROUTE, GW, OIF, wildcard), 0);
            assert_eq!(metrics(), [second]);
            assert_eq!(send(RTM_DELROUTE, GW, OIF, Some(second)), 0);
            assert!(metrics().is_empty());
        }
        close_netlink_socket(sock.id);
    }

    #[test]
    fn netlink_route_veth_create_addr_route_and_dump() {
        mm::publish_heap_budgets();

        let ns_a = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).expect("ns_a");
        let ns_b = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).expect("ns_b");
        let sock_a = create_netlink_socket(ns_a.clone(), 3, NETLINK_ROUTE, 0).expect("nl sock_a");

        // Helper to pop a response message transactionally in tests.
        let pop_msg = |sock: &NetlinkSocketState| -> Vec<u8> {
            sock.recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("expected netlink response")
        };

        // 1. RTM_NEWLINK creating veth pair (veth0 <-> veth1) with ACK.
        let mut req = NlMsgBuilder::new();
        let s = req
            .begin_msg(RTM_NEWLINK, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 1, 0)
            .unwrap();
        req.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        req.put_attr_strz(IFLA_IFNAME, "veth0").unwrap();
        let li = req.begin_nested(IFLA_LINKINFO).unwrap();
        req.put_attr_strz(IFLA_INFO_KIND, "veth").unwrap();
        let data = req.begin_nested(IFLA_INFO_DATA).unwrap();
        let peer = req.begin_nested(VETH_INFO_PEER).unwrap();
        req.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        req.put_attr_strz(IFLA_IFNAME, "veth1").unwrap();
        req.finish_nested(peer).unwrap();
        req.finish_nested(data).unwrap();
        req.finish_nested(li).unwrap();
        req.finish_msg(s).unwrap();

        // Unprivileged caller must be rejected with -EPERM (-1) inside NLMSG_ERROR.
        handle_netlink_send(&sock_a, req.buf.as_slice(), 100, false).expect("send unpriv");
        let err_resp = pop_msg(&sock_a);
        let err_code = i32::from_ne_bytes([err_resp[16], err_resp[17], err_resp[18], err_resp[19]]);
        assert_eq!(err_code, SyscallError::EPERM as i32);
        assert!(err_code < 0);

        // Privileged caller succeeds with NLMSG_ERROR(0) ACK.
        handle_netlink_send(&sock_a, req.buf.as_slice(), 100, true).expect("send priv");
        let ack = pop_msg(&sock_a);
        let ack_code = i32::from_ne_bytes([ack[16], ack[17], ack[18], ack[19]]);
        assert_eq!(ack_code, 0);

        let v0 = net::veth::lookup_veth_by_name(ns_a.id().0, "veth0").expect("veth0");
        let v1 = net::veth::lookup_veth_by_name(ns_a.id().0, "veth1").expect("veth1");
        assert_eq!(v0.peer_ifindex, v1.ifindex);

        // 2. Move veth1 to ns_b and bring both UP.
        let _ =
            net::veth::move_veth_to_ns(ns_a.id().0, v1.ifindex, ns_b.id().0).expect("move veth1");

        // 3. RTM_NEWADDR on veth0 (10.200.0.1/24) installs connected route.
        let mut areq = NlMsgBuilder::new();
        let s = areq
            .begin_msg(RTM_NEWADDR, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 2, 0)
            .unwrap();
        areq.push_bytes(&[RT_AF_INET, 24, 0, 0]).unwrap();
        areq.push_bytes(&v0.ifindex.to_ne_bytes()).unwrap();
        areq.put_attr(IFA_LOCAL, &[10, 200, 0, 1]).unwrap();
        areq.finish_msg(s).unwrap();
        handle_netlink_send(&sock_a, areq.buf.as_slice(), 100, true).expect("newaddr");
        let ack2 = pop_msg(&sock_a);
        assert_eq!(
            i32::from_ne_bytes([ack2[16], ack2[17], ack2[18], ack2[19]]),
            0
        );

        assert_eq!(
            ns_a.lookup_v4_route(net::Ipv4Addr([10, 200, 0, 2]), None),
            net::RouteLookupV4::OnLink {
                ifindex: v0.ifindex
            }
        );

        // 4. RTM_NEWROUTE default via 10.200.0.2 infers oif = v0.ifindex.
        let mut rreq = NlMsgBuilder::new();
        let s = rreq
            .begin_msg(RTM_NEWROUTE, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 3, 0)
            .unwrap();
        rreq.push_bytes(&[
            RT_AF_INET,
            0,
            0,
            0,
            RT_TABLE_MAIN,
            RTPROT_STATIC,
            RT_SCOPE_UNIVERSE,
            RTN_UNICAST,
        ])
        .unwrap();
        rreq.push_bytes(&0u32.to_ne_bytes()).unwrap();
        rreq.put_attr(RTA_GATEWAY, &[10, 200, 0, 2]).unwrap();
        rreq.finish_msg(s).unwrap();
        handle_netlink_send(&sock_a, rreq.buf.as_slice(), 100, true).expect("newroute");
        let ack3 = pop_msg(&sock_a);
        assert_eq!(
            i32::from_ne_bytes([ack3[16], ack3[17], ack3[18], ack3[19]]),
            0
        );
        assert_eq!(
            ns_a.lookup_v4_route(net::Ipv4Addr([8, 8, 8, 8]), None),
            net::RouteLookupV4::Gateway {
                gw: net::Ipv4Addr([10, 200, 0, 2]),
                ifindex: v0.ifindex,
            }
        );

        // 5. RTM_GETLINK dump includes `lo` and `veth0` and ends with NLMSG_DONE.
        let mut greq = NlMsgBuilder::new();
        let s = greq
            .begin_msg(RTM_GETLINK, NLM_F_REQUEST | NLM_F_DUMP, 4, 0)
            .unwrap();
        greq.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        greq.finish_msg(s).unwrap();
        handle_netlink_send(&sock_a, greq.buf.as_slice(), 100, false).expect("getlink dump");
        let dump = pop_msg(&sock_a);
        let mut off = 0usize;
        let mut link_count = 0usize;
        let mut saw_done = false;
        while off + NLMSG_HDRLEN <= dump.len() {
            let h = parse_nl_hdr(&dump[off..]).unwrap();
            if h.nlmsg_type == RTM_NEWLINK {
                link_count += 1;
            } else if h.nlmsg_type == NLMSG_DONE {
                saw_done = true;
            }
            off += nlmsg_align(h.nlmsg_len as usize);
        }
        assert_eq!(link_count, 2); // lo + veth0
        assert!(saw_done);

        // 6. Cleanup: dropping ns_b drains veth1, removes peer veth0, and purges ns_a's routes.
        close_netlink_socket(sock_a.id);
        drop(sock_a);
        drop(ns_b);
        assert!(net::veth::lookup_veth_by_index(ns_a.id().0, v0.ifindex).is_err());
        assert_eq!(
            ns_a.lookup_v4_route(net::Ipv4Addr([10, 200, 0, 2]), None),
            net::RouteLookupV4::Unreachable
        );
    }

    #[test]
    fn veth_three_namespace_nat_masquerade_udp_roundtrip() {
        mm::publish_heap_budgets();
        crate::syscall::register_netns_device_hooks();

        let ns_client = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).expect("ns_client");
        let ns_router = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).expect("ns_router");
        let ns_server = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).expect("ns_server");

        // Allow UDP dport 9090 and TCP dport 9091 across all 3 namespaces (default firewall is
        // fail-closed Drop; reverse replies match ESTABLISHED automatically via conntrack/NAT).
        for ns in [&ns_client, &ns_router, &ns_server] {
            let fw = net::try_firewall_table_for_ns(ns.id().0).expect("namespace firewall");
            fw.apply_control_command("allow udp dport 9090")
                .expect("allow udp 9090");
            fw.apply_control_command("allow tcp dport 9091")
                .expect("allow tcp 9091");
        }

        // Pair 1: client (10.210.0.2/24) <-> router (10.210.0.1/24)
        let (v_c, v_r1) =
            net::veth::create_veth_pair(ns_client.id().0, "veth_c", ns_router.id().0, "veth_r1")
                .expect("pair 1");
        net::veth::set_veth_flags(ns_client.id().0, v_c, net::IFF_UP, net::IFF_UP).unwrap();
        net::veth::set_veth_flags(ns_router.id().0, v_r1, net::IFF_UP, net::IFF_UP).unwrap();
        net::veth::add_veth_ipv4(ns_client.id().0, v_c, net::Ipv4Addr([10, 210, 0, 2]), 24)
            .unwrap();
        net::veth::add_veth_ipv4(ns_router.id().0, v_r1, net::Ipv4Addr([10, 210, 0, 1]), 24)
            .unwrap();

        // Pair 2: router (10.211.0.1/24) <-> server (10.211.0.2/24)
        let (v_r2, v_s) =
            net::veth::create_veth_pair(ns_router.id().0, "veth_r2", ns_server.id().0, "veth_s")
                .expect("pair 2");
        net::veth::set_veth_flags(ns_router.id().0, v_r2, net::IFF_UP, net::IFF_UP).unwrap();
        net::veth::set_veth_flags(ns_server.id().0, v_s, net::IFF_UP, net::IFF_UP).unwrap();
        net::veth::add_veth_ipv4(ns_router.id().0, v_r2, net::Ipv4Addr([10, 211, 0, 1]), 24)
            .unwrap();
        net::veth::add_veth_ipv4(ns_server.id().0, v_s, net::Ipv4Addr([10, 211, 0, 2]), 24)
            .unwrap();

        // Install connected & default routes.
        ns_client
            .add_v4_route(net::Ipv4RouteEntry {
                dst: net::Ipv4Addr([10, 210, 0, 0]),
                prefix_len: 24,
                gateway: None,
                ifindex: v_c,
                metric: 0,
                flags: net::RTF_UP,
            })
            .unwrap();
        ns_client
            .add_v4_route(net::Ipv4RouteEntry {
                dst: net::Ipv4Addr::UNSPECIFIED,
                prefix_len: 0,
                gateway: Some(net::Ipv4Addr([10, 210, 0, 1])),
                ifindex: v_c,
                metric: 100,
                flags: net::RTF_UP | net::RTF_GATEWAY,
            })
            .unwrap();
        ns_router
            .add_v4_route(net::Ipv4RouteEntry {
                dst: net::Ipv4Addr([10, 210, 0, 0]),
                prefix_len: 24,
                gateway: None,
                ifindex: v_r1,
                metric: 0,
                flags: net::RTF_UP,
            })
            .unwrap();
        ns_router
            .add_v4_route(net::Ipv4RouteEntry {
                dst: net::Ipv4Addr([10, 211, 0, 0]),
                prefix_len: 24,
                gateway: None,
                ifindex: v_r2,
                metric: 0,
                flags: net::RTF_UP,
            })
            .unwrap();
        ns_server
            .add_v4_route(net::Ipv4RouteEntry {
                dst: net::Ipv4Addr([10, 211, 0, 0]),
                prefix_len: 24,
                gateway: None,
                ifindex: v_s,
                metric: 0,
                flags: net::RTF_UP,
            })
            .unwrap();

        // Enable IPv4 forwarding + Masquerade on router.
        net::nat::set_ip_forward(ns_router.id().0, true).unwrap();
        net::nat::nat_add_rule(
            ns_router.id().0,
            net::nat::NatRule::Masquerade {
                src_net: net::Ipv4Addr([10, 210, 0, 0]),
                prefix_len: 24,
                out_ifindex: v_r2,
            },
        )
        .unwrap();

        // Bind UDP sockets in ns_server (:9090) and ns_client (:54321).
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = net::SocketLabel {
            creator: ctx,
            secmark: 0,
        };
        let srv_sock = net::socket_table()
            .create_udp_socket(label, ns_server.id())
            .expect("srv udp");
        net::socket_table()
            .bind_udp(
                &srv_sock,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr::UNSPECIFIED,
                Some(9090),
                true,
                net::BindCharge::None,
            )
            .expect("bind srv");

        let cli_sock = net::socket_table()
            .create_udp_socket(label, ns_client.id())
            .expect("cli udp");
        net::socket_table()
            .bind_udp(
                &cli_sock,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr::UNSPECIFIED,
                Some(54321),
                true,
                net::BindCharge::None,
            )
            .expect("bind cli");

        // Send UDP datagram from ns_client -> ns_server (10.211.0.2:9090).
        let src_ip = net::select_source_ip(None, net::Ipv4Addr([10, 211, 0, 2]), ns_client.id().0);
        assert_eq!(src_ip, net::Ipv4Addr([10, 210, 0, 2]));
        let dgram = net::socket_table()
            .send_to_udp(
                &cli_sock,
                &ctx,
                cap::CapId::INVALID,
                src_ip,
                net::Ipv4Addr([10, 211, 0, 2]),
                9090,
                b"hello-via-nat",
            )
            .expect("build udp");
        net::transmit_udp_datagram_opts(
            Some(src_ip),
            net::Ipv4Addr([10, 211, 0, 2]),
            &dgram,
            ns_client.id().0,
            64,
        )
        .expect("send via veth + nat");

        // Server receives datagram with MASQUERADED source IP 10.211.0.1!
        let mut recv_buf = [0u8; 64];
        let mut peer_ip = net::Ipv4Addr::UNSPECIFIED;
        let mut peer_port = 0u16;
        let n = net::socket_table()
            .recv_from_udp_with_commit(&srv_sock, &ctx, cap::CapId::INVALID, Some(0), |pkt| {
                peer_ip = pkt.src_ip;
                peer_port = pkt.src_port;
                let len = pkt.payload().len();
                recv_buf[..len].copy_from_slice(pkt.payload());
                Ok::<usize, ()>(len)
            })
            .expect("srv recv udp");
        assert_eq!(&recv_buf[..n], b"hello-via-nat");
        assert_eq!(peer_ip, net::Ipv4Addr([10, 211, 0, 1]));

        // Server replies to peer_ip:peer_port (10.211.0.1:peer_port) -> reverse-NAT delivers to ns_client!
        let reply = net::socket_table()
            .send_to_udp(
                &srv_sock,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr([10, 211, 0, 2]),
                peer_ip,
                peer_port,
                b"pong-from-srv",
            )
            .expect("build reply");
        net::transmit_udp_datagram_opts(
            Some(net::Ipv4Addr([10, 211, 0, 2])),
            peer_ip,
            &reply,
            ns_server.id().0,
            64,
        )
        .expect("send reply");

        let mut r_ip = net::Ipv4Addr::UNSPECIFIED;
        let mut r_port = 0u16;
        let rn = net::socket_table()
            .recv_from_udp_with_commit(&cli_sock, &ctx, cap::CapId::INVALID, Some(0), |pkt| {
                r_ip = pkt.src_ip;
                r_port = pkt.src_port;
                let len = pkt.payload().len();
                recv_buf[..len].copy_from_slice(pkt.payload());
                Ok::<usize, ()>(len)
            })
            .expect("cli recv reply");
        assert_eq!(&recv_buf[..rn], b"pong-from-srv");
        assert_eq!(r_ip, net::Ipv4Addr([10, 211, 0, 2]));
        assert_eq!(r_port, 9090);

        // TCP 3-way handshake + bidirectional data across veth + NAT Masquerade.
        let tcp_srv = net::socket_table()
            .create_tcp_socket(label, ns_server.id())
            .expect("tcp srv");
        net::socket_table()
            .bind_tcp(
                &tcp_srv,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr([10, 211, 0, 2]),
                Some(9091),
                true,
                net::BindCharge::None,
            )
            .expect("bind tcp srv");
        net::socket_table()
            .listen(&tcp_srv, &ctx, cap::CapId::INVALID, 4, true)
            .expect("listen tcp srv");

        let tcp_cli = net::socket_table()
            .create_tcp_socket(label, ns_client.id())
            .expect("tcp cli");
        let tcp_src_ip =
            net::select_source_ip(None, net::Ipv4Addr([10, 211, 0, 2]), ns_client.id().0);
        let syn_res = net::socket_table()
            .connect(
                &tcp_cli,
                &ctx,
                cap::CapId::INVALID,
                tcp_src_ip,
                net::Ipv4Addr([10, 211, 0, 2]),
                9091,
                Some(0),
            )
            .expect("build syn");
        net::transmit_tcp_connect_opts(syn_res, ns_client.id().0, 64).expect("tx syn");
        assert_eq!(
            tcp_cli.tcp_state(),
            Some(net::TcpState::Established),
            "TCP client must complete 3-way handshake across veth + NAT"
        );
        let acc_sock = net::socket_table()
            .poll_accept_ready(&tcp_srv)
            .expect("poll accept")
            .expect("accepted child ready");
        assert_eq!(acc_sock.remote_ip(), Some([10, 211, 0, 1]));

        // Clean up sockets & namespaces.
        let _ = net::socket_table().close(acc_sock.id);
        let _ = net::socket_table().close(tcp_cli.id);
        let _ = net::socket_table().close(tcp_srv.id);
        let _ = net::socket_table().close(srv_sock.id);
        let _ = net::socket_table().close(cli_sock.id);
        drop(ns_client);
        drop(ns_router);
        drop(ns_server);
    }

    #[test]
    fn netlink_generic_audit_uevent_and_vlan_rtnetlink() {
        mm::publish_heap_budgets();
        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("child netns");

        // 1. NETLINK_GENERIC: query `nlctrl` via CTRL_CMD_GETFAMILY.
        let genl_sock =
            create_netlink_socket(Arc::clone(&ns), 2, NETLINK_GENERIC, 0).expect("genl sock");
        let mut req = NlMsgBuilder::new();
        let s = req.begin_msg(GENL_ID_CTRL, NLM_F_REQUEST, 10, 0).unwrap();
        req.push_bytes(&[CTRL_CMD_GETFAMILY, 2, 0, 0]).unwrap();
        req.put_attr_strz(CTRL_ATTR_FAMILY_NAME, "nlctrl").unwrap();
        req.finish_msg(s).unwrap();
        handle_netlink_send(&genl_sock, req.into_vec().as_slice(), 100, false).expect("genl send");
        let reply = genl_sock
            .recv_with_commit(false, |b, grp| Ok((b.to_vec(), grp)))
            .expect("genl reply");
        assert_eq!(reply.1, 0);
        let rhdr = parse_nl_hdr(&reply.0).expect("genl hdr");
        assert_eq!(rhdr.nlmsg_type, GENL_ID_CTRL);
        assert_eq!(reply.0[NLMSG_HDRLEN], CTRL_CMD_NEWFAMILY);

        // Unknown genetlink family returns NLMSG_ERROR(-ENOENT).
        let mut bad_req = NlMsgBuilder::new();
        let s = bad_req
            .begin_msg(GENL_ID_CTRL, NLM_F_REQUEST, 11, 0)
            .unwrap();
        bad_req.push_bytes(&[CTRL_CMD_GETFAMILY, 2, 0, 0]).unwrap();
        bad_req
            .put_attr_strz(CTRL_ATTR_FAMILY_NAME, "no_such_fam")
            .unwrap();
        bad_req.finish_msg(s).unwrap();
        handle_netlink_send(&genl_sock, bad_req.into_vec().as_slice(), 100, false)
            .expect("bad genl send");
        let err_reply = genl_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("err reply");
        let ehdr = parse_nl_hdr(&err_reply).expect("err hdr");
        assert_eq!(ehdr.nlmsg_type, NLMSG_ERROR);
        let errno = i32::from_ne_bytes([
            err_reply[NLMSG_HDRLEN],
            err_reply[NLMSG_HDRLEN + 1],
            err_reply[NLMSG_HDRLEN + 2],
            err_reply[NLMSG_HDRLEN + 3],
        ]);
        assert_eq!(errno, SyscallError::ENOENT as i32);

        // 2. NETLINK_AUDIT: unprivileged rejected with EPERM; admin AUDIT_GET / AUDIT_SET works.
        let audit_sock =
            create_netlink_socket(Arc::clone(&ns), 3, NETLINK_AUDIT, 0).expect("audit sock");
        let mut areq = NlMsgBuilder::new();
        let s = areq.begin_msg(AUDIT_GET, NLM_F_REQUEST, 20, 0).unwrap();
        areq.finish_msg(s).unwrap();
        let areq_bytes = areq.into_vec();
        handle_netlink_send(&audit_sock, areq_bytes.as_slice(), 100, false).expect("audit unpriv");
        let unpriv_rep = audit_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("unpriv err");
        assert_eq!(parse_nl_hdr(&unpriv_rep).unwrap().nlmsg_type, NLMSG_ERROR);

        handle_netlink_send(&audit_sock, areq_bytes.as_slice(), 100, true).expect("audit admin");
        let get_rep = audit_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("audit get rep");
        assert_eq!(parse_nl_hdr(&get_rep).unwrap().nlmsg_type, AUDIT_GET);
        assert!(get_rep.len() >= NLMSG_HDRLEN + AUDIT_STATUS_LEN);

        // 3. NETLINK_KOBJECT_UEVENT + RTNLGRP_LINK multicast subscription on VLAN create/delete.
        let uevent_sock = create_netlink_socket(Arc::clone(&ns), 2, NETLINK_KOBJECT_UEVENT, 0)
            .expect("uevent sock");
        uevent_sock.add_membership(1).expect("subscribe uevent");

        let mon_sock =
            create_netlink_socket(Arc::clone(&ns), 3, NETLINK_ROUTE, 0).expect("mon sock");
        mon_sock
            .add_membership(RTNLGRP_LINK as i32)
            .expect("subscribe RTNLGRP_LINK");

        let ctl_sock =
            create_netlink_socket(Arc::clone(&ns), 3, NETLINK_ROUTE, 0).expect("ctl sock");
        let (va, _vb) = net::veth::create_veth_pair(ns.id().0, "parent0", ns.id().0, "peer0")
            .expect("veth pair");

        // Create VLAN `parent0.50` via RTM_NEWLINK.
        let mut vreq = NlMsgBuilder::new();
        let s = vreq
            .begin_msg(RTM_NEWLINK, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 30, 0)
            .unwrap();
        vreq.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        vreq.put_attr_strz(IFLA_IFNAME, "parent0.50").unwrap();
        vreq.put_attr_u32(IFLA_LINK, va).unwrap();
        let li = vreq.begin_nested(IFLA_LINKINFO).unwrap();
        vreq.put_attr_strz(IFLA_INFO_KIND, "vlan").unwrap();
        let ld = vreq.begin_nested(IFLA_INFO_DATA).unwrap();
        vreq.put_attr(IFLA_VLAN_ID, &50u16.to_ne_bytes()).unwrap();
        vreq.finish_nested(ld).unwrap();
        vreq.finish_nested(li).unwrap();
        vreq.finish_msg(s).unwrap();
        handle_netlink_send(&ctl_sock, vreq.into_vec().as_slice(), 100, true).expect("vlan create");

        // Monitor socket received RTNLGRP_LINK multicast with non-zero src_groups.
        let (mcast_bytes, mcast_grp) = mon_sock
            .recv_with_commit(false, |b, g| Ok((b.to_vec(), g)))
            .expect("rtnl link mcast");
        assert_eq!(mcast_grp, 1u32 << (RTNLGRP_LINK - 1));
        assert_eq!(parse_nl_hdr(&mcast_bytes).unwrap().nlmsg_type, RTM_NEWLINK);

        // Uevent socket received `ACTION=add` + `INTERFACE=parent0.50`.
        let (uev_bytes, uev_grp) = uevent_sock
            .recv_with_commit(false, |b, g| Ok((b.to_vec(), g)))
            .expect("uevent add");
        assert_eq!(uev_grp, UEVENT_MCAST_GROUP_BIT);
        let uev_str = core::str::from_utf8(&uev_bytes).expect("utf8 uevent");
        assert!(uev_str.contains("ACTION=add"));
        assert!(uev_str.contains("INTERFACE=parent0.50"));

        close_netlink_socket(genl_sock.id);
        close_netlink_socket(audit_sock.id);
        close_netlink_socket(uevent_sock.id);
        close_netlink_socket(mon_sock.id);
        close_netlink_socket(ctl_sock.id);
        let _ = net::veth::delete_veth_link(ns.id().0, va);
    }

    #[test]
    fn netlink_netfilter_and_iptables_control_plane_roundtrip() {
        mm::publish_heap_budgets();
        let ns =
            crate::net_namespace::clone_net_namespace(crate::net_namespace::root_net_namespace())
                .expect("child netns");
        let ns_id = ns.id().0;

        // 1. NETLINK_NETFILTER socket creation + unprivileged mutation rejected with EPERM.
        let nf_sock =
            create_netlink_socket(Arc::clone(&ns), 3, NETLINK_NETFILTER, 0).expect("nf sock");
        let newtable_msg = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWTABLE as u16);
        let mut req = NlMsgBuilder::new();
        let s = req
            .begin_msg(newtable_msg, NLM_F_REQUEST | NLM_F_ACK, 1, 0)
            .unwrap();
        req.push_bytes(&[2, 0, 0, 0]).unwrap(); // AF_INET
        req.put_attr_strz(NFTA_TABLE_NAME, "nat").unwrap();
        req.finish_msg(s).unwrap();
        let newtable_bytes = req.into_vec();

        handle_netlink_send(&nf_sock, newtable_bytes.as_slice(), 200, false)
            .expect("unpriv nf send");
        let err_rep = nf_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("unpriv err reply");
        assert_eq!(parse_nl_hdr(&err_rep).unwrap().nlmsg_type, NLMSG_ERROR);
        let errno = i32::from_ne_bytes([
            err_rep[NLMSG_HDRLEN],
            err_rep[NLMSG_HDRLEN + 1],
            err_rep[NLMSG_HDRLEN + 2],
            err_rep[NLMSG_HDRLEN + 3],
        ]);
        assert_eq!(errno, SyscallError::EPERM as i32);

        // 2. Privileged batch: create table "nat", base hook chain "postrouting", rule with nilix: masquerade directive.
        let mut batch = NlMsgBuilder::new();
        let b0 = batch
            .begin_msg(NFNL_MSG_BATCH_BEGIN, NLM_F_REQUEST | NLM_F_ACK, 2, 0)
            .unwrap();
        batch.push_bytes(&[0, 0, 0, 10]).unwrap();
        batch.finish_msg(b0).unwrap();

        let b1 = batch
            .begin_msg(newtable_msg, NLM_F_REQUEST | NLM_F_ACK, 3, 0)
            .unwrap();
        batch.push_bytes(&[2, 0, 0, 0]).unwrap();
        batch.put_attr_strz(NFTA_TABLE_NAME, "nat").unwrap();
        batch.finish_msg(b1).unwrap();

        let newchain_msg = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWCHAIN as u16);
        let b2 = batch
            .begin_msg(newchain_msg, NLM_F_REQUEST | NLM_F_ACK, 4, 0)
            .unwrap();
        batch.push_bytes(&[2, 0, 0, 0]).unwrap();
        batch.put_attr_strz(NFTA_CHAIN_TABLE, "nat").unwrap();
        batch.put_attr_strz(NFTA_CHAIN_NAME, "postrouting").unwrap();
        batch.put_attr_strz(NFTA_CHAIN_TYPE, "nat").unwrap();
        let mut hook_buf = [0u8; 16];
        hook_buf[0..2].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[2..4].copy_from_slice(&NFTA_HOOK_HOOKNUM.to_ne_bytes());
        hook_buf[4..8].copy_from_slice(&net::nftables::NF_INET_POST_ROUTING.to_be_bytes());
        hook_buf[8..10].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[10..12].copy_from_slice(&NFTA_HOOK_PRIORITY.to_ne_bytes());
        hook_buf[12..16].copy_from_slice(&100i32.to_be_bytes());
        batch.put_attr(NFTA_CHAIN_HOOK | 0x8000, &hook_buf).unwrap();
        batch.finish_msg(b2).unwrap();

        let newrule_msg = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWRULE as u16);
        let b3 = batch
            .begin_msg(newrule_msg, NLM_F_REQUEST | NLM_F_ACK, 5, 0)
            .unwrap();
        batch.push_bytes(&[2, 0, 0, 0]).unwrap();
        batch.put_attr_strz(NFTA_RULE_TABLE, "nat").unwrap();
        batch.put_attr_strz(NFTA_RULE_CHAIN, "postrouting").unwrap();
        batch
            .put_attr(NFTA_RULE_USERDATA, b"nilix:masquerade 10.200.0.0/24")
            .unwrap();
        batch.finish_msg(b3).unwrap();

        let b4 = batch
            .begin_msg(NFNL_MSG_BATCH_END, NLM_F_REQUEST | NLM_F_ACK, 6, 0)
            .unwrap();
        batch.push_bytes(&[0, 0, 0, 10]).unwrap();
        batch.finish_msg(b4).unwrap();

        handle_netlink_send(&nf_sock, batch.into_vec().as_slice(), 200, true)
            .expect("admin batch send");
        for _ in 0..5 {
            let ack = nf_sock
                .recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("batch ack");
            assert_eq!(parse_nl_hdr(&ack).unwrap().nlmsg_type, NLMSG_ERROR);
            let err = i32::from_ne_bytes([
                ack[NLMSG_HDRLEN],
                ack[NLMSG_HDRLEN + 1],
                ack[NLMSG_HDRLEN + 2],
                ack[NLMSG_HDRLEN + 3],
            ]);
            assert_eq!(err, 0, "expected ACK 0");
        }
        assert_eq!(net::nat::nat_rule_count(ns_id), 1);
        assert!(net::nftables::has_active_hooks_for_ns(ns_id));

        // 3. Dump rules via NFT_MSG_GETRULE | NLM_F_DUMP (requires CAP_NET_ADMIN).
        let getrule_msg = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_GETRULE as u16);
        let mut dump_req = NlMsgBuilder::new();
        let d0 = dump_req
            .begin_msg(getrule_msg, NLM_F_REQUEST | NLM_F_DUMP, 7, 0)
            .unwrap();
        dump_req.push_bytes(&[2, 0, 0, 0]).unwrap();
        dump_req.finish_msg(d0).unwrap();
        let dump_bytes = dump_req.into_vec();
        // Unprivileged dump must fail with -EPERM (matching Linux nfnetlink_rcv_msg).
        handle_netlink_send(&nf_sock, dump_bytes.as_slice(), 200, false).expect("unpriv dump send");
        let unpriv_rep = nf_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("unpriv dump error");
        assert_eq!(parse_nl_hdr(&unpriv_rep).unwrap().nlmsg_type, NLMSG_ERROR);
        let unpriv_err = i32::from_ne_bytes([
            unpriv_rep[NLMSG_HDRLEN],
            unpriv_rep[NLMSG_HDRLEN + 1],
            unpriv_rep[NLMSG_HDRLEN + 2],
            unpriv_rep[NLMSG_HDRLEN + 3],
        ]);
        assert_eq!(unpriv_err, SyscallError::EPERM as i32);

        // Privileged dump succeeds and returns the rule.
        handle_netlink_send(&nf_sock, dump_bytes.as_slice(), 200, true).expect("admin dump rules");
        let dump_rep = nf_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("dump reply");
        assert_eq!(parse_nl_hdr(&dump_rep).unwrap().nlmsg_type, newrule_msg);

        // 4. Legacy iptables getsockopt probes on a socket in the same child netns must fail
        //    closed with ENOPROTOOPT without affecting active nf_tables or NAT rules.
        crate::syscall::probe_legacy_iptables_getsockopt_in_ns(ns_id)
            .expect("legacy iptables probes rejected with ENOPROTOOPT");
        assert_eq!(net::nat::nat_rule_count(ns_id), 1);
        assert!(net::nftables::has_active_hooks_for_ns(ns_id));

        // 5. Dropping the final child NetNamespace reference must reclaim nf_tables control-plane,
        //    datapath hooks, and NAT state via NetNamespace::drop.
        close_netlink_socket(nf_sock.id);
        drop(nf_sock);
        drop(ns);
        assert!(NFT_STATE.read().get(&ns_id).is_none());
        assert!(!net::nftables::has_active_hooks_for_ns(ns_id));
        assert_eq!(net::nat::nat_rule_count(ns_id), 0);
    }

    #[test]
    fn netlink_audit_accepts_user_msg2_range_and_enforces_cap() {
        let _ = audit::init(audit::DEFAULT_CAPACITY);
        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("ns");
        let sock = create_netlink_socket(Arc::clone(&ns), 3, NETLINK_AUDIT, 0).expect("audit sock");

        // AUDIT_CRYPTO_SESSION (2404) is in AUDIT_FIRST_USER_MSG2..=AUDIT_LAST_USER_MSG2.
        const AUDIT_CRYPTO_SESSION: u16 = 2404;
        let mut req = NlMsgBuilder::new();
        let st = req
            .begin_msg(AUDIT_CRYPTO_SESSION, NLM_F_REQUEST | NLM_F_ACK, 55, 0)
            .expect("begin");
        req.push_bytes(b"op=start cipher=chacha20-poly1305\0")
            .expect("payload");
        req.finish_msg(st).expect("finish");
        let req_bytes = req.into_vec();

        // Without CAP_AUDIT_WRITE, returns -EPERM in NLMSG_ERROR.
        handle_netlink_send_with_caps(
            &sock,
            req_bytes.as_slice(),
            100,
            NetlinkCallerCaps {
                net_admin: true,
                audit_control: true,
                audit_write: false,
            },
        )
        .expect("send unpriv");
        let rep = sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("err reply");
        assert_eq!(parse_nl_hdr(&rep).unwrap().nlmsg_type, NLMSG_ERROR);
        let err_code = i32::from_ne_bytes([rep[16], rep[17], rep[18], rep[19]]);
        assert_eq!(err_code, SyscallError::EPERM as i32);

        // With CAP_AUDIT_WRITE, returns 0 ACK in NLMSG_ERROR.
        handle_netlink_send_with_caps(
            &sock,
            req_bytes.as_slice(),
            100,
            NetlinkCallerCaps {
                net_admin: false,
                audit_control: false,
                audit_write: true,
            },
        )
        .expect("send priv");
        let rep2 = sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("ack reply");
        assert_eq!(parse_nl_hdr(&rep2).unwrap().nlmsg_type, NLMSG_ERROR);
        let ok_code = i32::from_ne_bytes([rep2[16], rep2[17], rep2[18], rep2[19]]);
        assert_eq!(ok_code, 0);

        close_netlink_socket(sock.id);
    }

    #[test]
    fn netlink_rtm_getlink_emits_and_updates_ifla_txqlen() {
        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("ns");
        let sock = create_netlink_socket(Arc::clone(&ns), 3, NETLINK_ROUTE, 0).expect("rtnl sock");

        let find_txqlen = |raw: &[u8]| -> Option<u32> {
            let hdr = parse_nl_hdr(raw)?;
            assert_eq!(hdr.nlmsg_type, RTM_NEWLINK);
            let body = &raw[NLMSG_HDRLEN..hdr.nlmsg_len as usize];
            for attr in NlaIter::new(&body[IFINFOMSG_LEN..]) {
                let (ty, val) = attr.ok()?;
                if ty == IFLA_TXQLEN {
                    return parse_nla_u32(val).ok();
                }
            }
            None
        };

        // Query `lo` single link and verify default IFLA_TXQLEN == 1000.
        let mut get_req = NlMsgBuilder::new();
        let st = get_req
            .begin_msg(RTM_GETLINK, NLM_F_REQUEST, 1, 0)
            .expect("begin");
        get_req.push_bytes(&[0u8; 4]).expect("hdr0");
        get_req
            .push_bytes(&(net::IFINDEX_LO as i32).to_ne_bytes())
            .expect("ifidx");
        get_req.push_bytes(&[0u8; 8]).expect("hdr2");
        get_req.finish_msg(st).expect("finish");
        let get_bytes = get_req.into_vec();

        handle_netlink_send(&sock, get_bytes.as_slice(), 101, false).expect("getlink");
        let rep = sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("rep");
        assert_eq!(
            find_txqlen(&rep),
            Some(crate::net_namespace::DEFAULT_TX_QUEUE_LEN)
        );

        // Update `lo` txqlen via RTM_SETLINK and verify round-trip.
        let mut set_req = NlMsgBuilder::new();
        let st2 = set_req
            .begin_msg(RTM_SETLINK, NLM_F_REQUEST | NLM_F_ACK, 2, 0)
            .expect("begin set");
        set_req.push_bytes(&[0u8; 4]).expect("hdr0");
        set_req
            .push_bytes(&(net::IFINDEX_LO as i32).to_ne_bytes())
            .expect("ifidx");
        set_req.push_bytes(&[0u8; 8]).expect("hdr2");
        set_req.put_attr_u32(IFLA_TXQLEN, 2500).expect("txqlen");
        set_req.finish_msg(st2).expect("finish set");
        handle_netlink_send(&sock, set_req.into_vec().as_slice(), 101, true).expect("setlink");
        let ack = sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("ack");
        assert_eq!(parse_nl_hdr(&ack).unwrap().nlmsg_type, NLMSG_ERROR);
        assert_eq!(i32::from_ne_bytes([ack[16], ack[17], ack[18], ack[19]]), 0);

        handle_netlink_send(&sock, get_bytes.as_slice(), 101, false).expect("getlink2");
        let rep2 = sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("rep2");
        assert_eq!(find_txqlen(&rep2), Some(2500));

        close_netlink_socket(sock.id);
    }

    #[test]
    fn netlink_sock_diag_dumps_inet_unix_and_netlink() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("ns");
        let ns_id = ns.id();
        let diag_sock =
            create_netlink_socket(Arc::clone(&ns), 3, NETLINK_SOCK_DIAG, 0).expect("diag sock");

        // Create a listening TCP socket in `ns_id`.
        let ctx = lsm::ProcessCtx::new(102, 102, 0, 0, 0, 0);
        let lbl = net::SocketLabel {
            creator: ctx,
            secmark: 0,
        };
        let tcp = net::socket_table()
            .create_tcp_socket(lbl, ns_id)
            .expect("tcp sock");
        net::socket_table()
            .bind_tcp(
                &tcp,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr::LOCALHOST,
                Some(22022),
                true,
                net::BindCharge::None,
            )
            .expect("bind tcp");
        net::socket_table()
            .listen(&tcp, &ctx, cap::CapId::INVALID, 64, true)
            .expect("listen tcp");

        // 1. Dump AF_INET TCP LISTEN sockets with INET_DIAG_INFO extension.
        let mut req = NlMsgBuilder::new();
        let st = req
            .begin_msg(SOCK_DIAG_BY_FAMILY, NLM_F_REQUEST | NLM_F_DUMP, 7, 0)
            .expect("begin inet diag");
        let mut body = [0u8; INET_DIAG_REQ_V2_LEN];
        body[0] = 2; // AF_INET
        body[1] = 6; // IPPROTO_TCP
        body[2] = 1u8 << (INET_DIAG_INFO - 1);
        let states = 1u32 << net::LINUX_TCP_LISTEN;
        body[4..8].copy_from_slice(&states.to_ne_bytes());
        req.push_bytes(&body).expect("body");
        req.finish_msg(st).expect("finish");

        handle_netlink_send(&diag_sock, req.into_vec().as_slice(), 102, false)
            .expect("send inet diag");
        let rep = diag_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("recv inet diag");
        let first_hdr = parse_nl_hdr(&rep).expect("hdr");
        assert_eq!(first_hdr.nlmsg_type, SOCK_DIAG_BY_FAMILY);
        let first_len = first_hdr.nlmsg_len as usize;
        assert!(first_len >= NLMSG_HDRLEN + INET_DIAG_MSG_LEN);
        let msg_body = &rep[NLMSG_HDRLEN..first_len];
        assert_eq!(msg_body[0], 2); // AF_INET
        assert_eq!(msg_body[1], net::LINUX_TCP_LISTEN);
        let sport = u16::from_be_bytes([msg_body[4], msg_body[5]]);
        assert_eq!(sport, 22022);
        // Verify INET_DIAG_INFO (104B) attribute was attached.
        let mut saw_tcp_info = false;
        for attr in NlaIter::new(&msg_body[INET_DIAG_MSG_LEN..]) {
            let (ty, val) = attr.expect("attr");
            if ty == INET_DIAG_INFO {
                assert_eq!(val.len(), 104);
                assert_eq!(val[0], net::LINUX_TCP_LISTEN);
                saw_tcp_info = true;
            }
        }
        assert!(saw_tcp_info, "expected INET_DIAG_INFO attribute");
        // Verify NLMSG_DONE follows in the stream.
        let done_off = nlmsg_align(first_len);
        let done_hdr = parse_nl_hdr(&rep[done_off..]).expect("done hdr");
        assert_eq!(done_hdr.nlmsg_type, NLMSG_DONE);

        // 1b. Exact single-socket INET lookup with `idiag_states == 0` succeeds (Linux ABI).
        let mut exact_req = NlMsgBuilder::new();
        let est = exact_req
            .begin_msg(SOCK_DIAG_BY_FAMILY, NLM_F_REQUEST, 70, 0)
            .expect("begin exact");
        let mut ebody = [0u8; INET_DIAG_REQ_V2_LEN];
        ebody[0] = 2; // AF_INET
        ebody[1] = 6; // IPPROTO_TCP
                      // idiag_states = 0 (must be ignored for exact lookup!)
        ebody[8..10].copy_from_slice(&22022u16.to_be_bytes());
        ebody[12..16].copy_from_slice(&net::Ipv4Addr::LOCALHOST.0);
        exact_req.push_bytes(&ebody).expect("ebody");
        exact_req.finish_msg(est).expect("finish exact");
        handle_netlink_send(&diag_sock, exact_req.into_vec().as_slice(), 102, false)
            .expect("send exact inet diag");
        let erep = diag_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("recv exact inet diag");
        let ehdr = parse_nl_hdr(&erep).expect("ehdr");
        assert_eq!(ehdr.nlmsg_type, SOCK_DIAG_BY_FAMILY);
        let emsg = &erep[NLMSG_HDRLEN..ehdr.nlmsg_len as usize];
        assert_eq!(u16::from_be_bytes([emsg[4], emsg[5]]), 22022);
        // Unmapped owner_host_uid -> OVERFLOW_UID (65534).
        assert_eq!(
            u32::from_ne_bytes([emsg[64], emsg[65], emsg[66], emsg[67]]),
            OVERFLOW_UID
        );

        // 2. AF_UNIX dump with UDIAG_SHOW_NAME | UDIAG_SHOW_RQLEN | UDIAG_SHOW_UID.
        let unix_sock = crate::unix_socket::create_unix_socket(
            crate::unix_socket::UnixSockType::Stream,
            ns_id,
            ctx,
            crate::unix_socket::UnixPeerCred {
                host_tgid: 102,
                host_uid: Some(1000),
                host_gid: Some(1000),
            },
        )
        .expect("unix sock");
        let abs = crate::unix_socket::UnixAbstractName::from_slice(b"diag_test_sock").unwrap();
        crate::unix_socket::bind_unix_abstract(&unix_sock, abs).expect("bind abs");
        crate::unix_socket::listen_unix(&unix_sock, 16).expect("unix listen");

        let mut ureq = NlMsgBuilder::new();
        let ust = ureq
            .begin_msg(SOCK_DIAG_BY_FAMILY, NLM_F_REQUEST | NLM_F_DUMP, 8, 0)
            .expect("begin unix diag");
        let mut ubody = [0u8; UNIX_DIAG_REQ_LEN];
        ubody[0] = 1; // AF_UNIX
        ubody[4..8].copy_from_slice(&(1u32 << net::LINUX_TCP_LISTEN).to_ne_bytes());
        ubody[12..16]
            .copy_from_slice(&(UDIAG_SHOW_NAME | UDIAG_SHOW_RQLEN | UDIAG_SHOW_UID).to_ne_bytes());
        ureq.push_bytes(&ubody).expect("ubody");
        ureq.finish_msg(ust).expect("finish unix");

        handle_netlink_send(&diag_sock, ureq.into_vec().as_slice(), 102, false)
            .expect("send unix diag");
        let urep = diag_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("recv unix diag");
        let uhdr = parse_nl_hdr(&urep).expect("uhdr");
        assert_eq!(uhdr.nlmsg_type, SOCK_DIAG_BY_FAMILY);
        let umsg = &urep[NLMSG_HDRLEN..uhdr.nlmsg_len as usize];
        assert_eq!(umsg[0], 1); // AF_UNIX
        assert_eq!(umsg[2], net::LINUX_TCP_LISTEN);
        let mut saw_name = false;
        let mut saw_rqlen = false;
        let mut saw_shutdown = false;
        let mut saw_uid = false;
        for attr in NlaIter::new(&umsg[UNIX_DIAG_MSG_LEN..]) {
            let (ty, val) = attr.expect("uattr");
            if ty == UNIX_DIAG_NAME {
                assert_eq!(val, b"\0diag_test_sock");
                saw_name = true;
            } else if ty == UNIX_DIAG_RQLEN {
                assert_eq!(val.len(), 8);
                assert_eq!(u32::from_ne_bytes([val[4], val[5], val[6], val[7]]), 16);
                saw_rqlen = true;
            } else if ty == UNIX_DIAG_SHUTDOWN {
                assert_eq!(val, &[0u8]);
                saw_shutdown = true;
            } else if ty == UNIX_DIAG_UID {
                assert_eq!(val.len(), 4);
                assert_eq!(u32::from_ne_bytes([val[0], val[1], val[2], val[3]]), 1000);
                saw_uid = true;
            }
        }
        assert!(saw_name && saw_rqlen && saw_shutdown && saw_uid);

        // 3. AF_NETLINK dump with standard 20-byte `struct netlink_diag_req` returns NLMSG_DONE cleanly.
        assert_eq!(NETLINK_DIAG_REQ_LEN, 20);
        let mut nlreq = NlMsgBuilder::new();
        let nlst = nlreq
            .begin_msg(SOCK_DIAG_BY_FAMILY, NLM_F_REQUEST | NLM_F_DUMP, 9, 0)
            .expect("begin nl diag");
        let mut nlbody = [0u8; NETLINK_DIAG_REQ_LEN];
        nlbody[0] = 16; // AF_NETLINK
        nlreq.push_bytes(&nlbody).expect("nlbody");
        nlreq.finish_msg(nlst).expect("finish nl");
        handle_netlink_send(&diag_sock, nlreq.into_vec().as_slice(), 102, false)
            .expect("send nl diag");
        let nlrep = diag_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("recv nl diag");
        assert_eq!(parse_nl_hdr(&nlrep).unwrap().nlmsg_type, NLMSG_DONE);

        crate::unix_socket::close_unix_socket(unix_sock.id);
        net::socket_table().close(tcp.id);
        close_netlink_socket(diag_sock.id);
    }

    #[test]
    fn nfnetlink_compiles_hook_and_evaluates_live_datapath_with_counters() {
        mm::publish_heap_budgets();
        let test_ns = crate::net_namespace::NetNamespace::new_child(
            crate::net_namespace::ROOT_NET_NAMESPACE.clone(),
        )
        .expect("child netns");
        let ns_id = test_ns.id().0;
        let nf_sock = create_netlink_socket(test_ns, 3 /* SOCK_RAW */, NETLINK_NETFILTER, 0)
            .expect("nf sock");

        // 1. Create inet table "filter", base chain "input" (LOCAL_IN, prio 0, ACCEPT),
        //    and a rule matching TCP dport == 2222 with counter + DROP.
        let mut batch = NlMsgBuilder::new();
        let newtable = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWTABLE as u16);
        let m0 = batch
            .begin_msg(newtable, NLM_F_REQUEST | NLM_F_ACK, 1, 0)
            .unwrap();
        batch
            .push_bytes(&[net::nftables::NFPROTO_INET, 0, 0, 0])
            .unwrap();
        batch.put_attr_strz(NFTA_TABLE_NAME, "filter").unwrap();
        batch.finish_msg(m0).unwrap();

        let newchain = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWCHAIN as u16);
        let m1 = batch
            .begin_msg(newchain, NLM_F_REQUEST | NLM_F_ACK, 2, 0)
            .unwrap();
        batch
            .push_bytes(&[net::nftables::NFPROTO_INET, 0, 0, 0])
            .unwrap();
        batch.put_attr_strz(NFTA_CHAIN_TABLE, "filter").unwrap();
        batch.put_attr_strz(NFTA_CHAIN_NAME, "input").unwrap();
        let mut hook_buf = [0u8; 16];
        hook_buf[0..2].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[2..4].copy_from_slice(&NFTA_HOOK_HOOKNUM.to_ne_bytes());
        hook_buf[4..8].copy_from_slice(&net::nftables::NF_INET_LOCAL_IN.to_be_bytes());
        hook_buf[8..10].copy_from_slice(&8u16.to_ne_bytes());
        hook_buf[10..12].copy_from_slice(&NFTA_HOOK_PRIORITY.to_ne_bytes());
        hook_buf[12..16].copy_from_slice(&0i32.to_be_bytes());
        batch.put_attr(NFTA_CHAIN_HOOK | 0x8000, &hook_buf).unwrap();
        batch
            .put_attr(NFTA_CHAIN_POLICY, &net::nftables::NF_ACCEPT.to_be_bytes())
            .unwrap();
        batch.finish_msg(m1).unwrap();

        // Build rule expressions: payload(L4, off=2, len=2) -> cmp(EQ, 2222) -> counter -> DROP.
        fn put_nla(out: &mut alloc::vec::Vec<u8>, ty: u16, val: &[u8]) {
            let len = (4 + val.len()) as u16;
            out.extend_from_slice(&len.to_ne_bytes());
            out.extend_from_slice(&ty.to_ne_bytes());
            out.extend_from_slice(val);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        fn wrap_expr(name: &str, data: &[u8]) -> alloc::vec::Vec<u8> {
            let mut inner = alloc::vec::Vec::new();
            let mut nz = alloc::vec::Vec::from(name.as_bytes());
            nz.push(0);
            put_nla(&mut inner, 1, &nz);
            put_nla(&mut inner, 2 | 0x8000, data);
            let mut elem = alloc::vec::Vec::new();
            put_nla(&mut elem, 1 | 0x8000, &inner);
            elem
        }
        let mut exprs = alloc::vec::Vec::new();
        let mut pl = alloc::vec::Vec::new();
        put_nla(&mut pl, 1, &net::nftables::NFT_REG_1.to_be_bytes());
        put_nla(
            &mut pl,
            2,
            &net::nftables::NFT_PAYLOAD_TRANSPORT_HEADER.to_be_bytes(),
        );
        put_nla(&mut pl, 3, &2u32.to_be_bytes());
        put_nla(&mut pl, 4, &2u32.to_be_bytes());
        exprs.extend_from_slice(&wrap_expr("payload", &pl));

        let mut cmp = alloc::vec::Vec::new();
        put_nla(&mut cmp, 1, &net::nftables::NFT_REG_1.to_be_bytes());
        put_nla(&mut cmp, 2, &net::nftables::NFT_CMP_EQ.to_be_bytes());
        let mut dv = alloc::vec::Vec::new();
        put_nla(&mut dv, 1, &2222u16.to_be_bytes());
        put_nla(&mut cmp, 3 | 0x8000, &dv);
        exprs.extend_from_slice(&wrap_expr("cmp", &cmp));

        // Standard Linux `nft` omits NFTA_EXPR_DATA for a fresh counter expression.
        let mut cnt_inner = alloc::vec::Vec::new();
        put_nla(&mut cnt_inner, 1, b"counter\0");
        put_nla(&mut exprs, 1 | 0x8000, &cnt_inner);

        let mut v = alloc::vec::Vec::new();
        put_nla(&mut v, 1, &net::nftables::NF_DROP.to_be_bytes());
        let mut vd = alloc::vec::Vec::new();
        put_nla(&mut vd, 2 | 0x8000, &v);
        let mut imm = alloc::vec::Vec::new();
        put_nla(&mut imm, 1, &net::nftables::NFT_REG_VERDICT.to_be_bytes());
        put_nla(&mut imm, 2 | 0x8000, &vd);
        exprs.extend_from_slice(&wrap_expr("immediate", &imm));

        let newrule = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWRULE as u16);
        let m2 = batch
            .begin_msg(newrule, NLM_F_REQUEST | NLM_F_ACK, 3, 0)
            .unwrap();
        batch
            .push_bytes(&[net::nftables::NFPROTO_INET, 0, 0, 0])
            .unwrap();
        batch.put_attr_strz(NFTA_RULE_TABLE, "filter").unwrap();
        batch.put_attr_strz(NFTA_RULE_CHAIN, "input").unwrap();
        batch
            .put_attr(NFTA_RULE_EXPRESSIONS | 0x8000, &exprs)
            .unwrap();
        batch.finish_msg(m2).unwrap();

        handle_netlink_send(&nf_sock, batch.into_vec().as_slice(), 300, true).expect("nft send");
        for _ in 0..3 {
            let ack = nf_sock
                .recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("ack");
            assert_eq!(parse_nl_hdr(&ack).unwrap().nlmsg_type, NLMSG_ERROR);
            let err = i32::from_ne_bytes([ack[16], ack[17], ack[18], ack[19]]);
            assert_eq!(err, 0);
        }

        // 2. Evaluate a real 40-byte IPv4+TCP packet against the live datapath.
        let mut pkt = [0u8; 40];
        pkt[0] = 0x45;
        pkt[9] = 6;
        pkt[22..24].copy_from_slice(&2222u16.to_be_bytes());
        let nft_pkt = net::nftables::NftPacket {
            family: net::nftables::NFPROTO_IPV4,
            l3_hdr: &pkt[..20],
            l4: &pkt[20..],
            ll: &[],
            l4_proto: 6,
            iif: 2,
            oif: 0,
            iifname: "eth0",
            oifname: "",
            mark: 0,
            ct_state_bits: 0,
        };
        assert_eq!(
            net::nftables::evaluate_hook(ns_id, net::nftables::NF_INET_LOCAL_IN, &nft_pkt),
            net::nftables::NftVerdict::Drop
        );

        // 3. Dump rules via NFT_MSG_GETRULE and verify live patched counter (1 pkt, 40 bytes).
        let getrule = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_GETRULE as u16);
        let mut req = NlMsgBuilder::new();
        let st = req
            .begin_msg(getrule, NLM_F_REQUEST | NLM_F_DUMP, 4, 0)
            .unwrap();
        req.push_bytes(&[net::nftables::NFPROTO_INET, 0, 0, 0])
            .unwrap();
        req.finish_msg(st).unwrap();
        handle_netlink_send(&nf_sock, req.into_vec().as_slice(), 300, true).expect("getrule");
        let dump = nf_sock
            .recv_with_commit(false, |b, _| Ok(b.to_vec()))
            .expect("rule dump");
        let hdr = parse_nl_hdr(&dump).unwrap();
        assert_eq!(hdr.nlmsg_type, newrule);
        let body = &dump[NLMSG_HDRLEN..hdr.nlmsg_len as usize];
        let mut saw_live_pkts = 0u64;
        let mut saw_live_bytes = 0u64;
        for attr in NlaIter::new(&body[NFGENMSG_LEN..]) {
            let (ty, val) = attr.unwrap();
            if ty == NFTA_RULE_EXPRESSIONS {
                for elem in NlaIter::new(val) {
                    let (_, ev) = elem.unwrap();
                    let mut is_cnt = false;
                    let mut data: &[u8] = &[];
                    for sa in NlaIter::new(ev) {
                        let (st, sv) = sa.unwrap();
                        if st == 1 && parse_nla_strz(sv).ok() == Some("counter") {
                            is_cnt = true;
                        } else if st == 2 {
                            data = sv;
                        }
                    }
                    if is_cnt {
                        for da in NlaIter::new(data) {
                            let (dt, dv) = da.unwrap();
                            if dt == net::nftables::NFTA_COUNTER_PACKETS && dv.len() == 8 {
                                saw_live_pkts = u64::from_be_bytes(dv.try_into().unwrap());
                            } else if dt == net::nftables::NFTA_COUNTER_BYTES && dv.len() == 8 {
                                saw_live_bytes = u64::from_be_bytes(dv.try_into().unwrap());
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(saw_live_pkts, 1);
        assert_eq!(saw_live_bytes, 40);

        close_netlink_socket(nf_sock.id);
        netfilter_drain_ns(ns_id);
    }

    #[test]
    fn netlink_passcred_and_bpf_filter_support() {
        struct PrefixFilter(u8);
        impl net::SocketBpfFilter for PrefixFilter {
            fn filter_packet(&self, pkt: &[u8], _meta: &net::BpfPktMeta) -> usize {
                if pkt.first().copied() == Some(self.0) {
                    pkt.len()
                } else {
                    0
                }
            }
        }

        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("netns");
        let sock = create_netlink_socket(Arc::clone(&ns), 3, NETLINK_KOBJECT_UEVENT, 0)
            .expect("create uevent sock");
        assert!(!sock.passcred());
        sock.set_passcred(true);
        assert!(sock.passcred());
        assert!(!sock.detach_bpf_filter());

        sock.bind(0, UEVENT_MCAST_GROUP_BIT, 123).expect("bind");
        sock.set_bpf_filter(Arc::new(PrefixFilter(b'a')));

        // Dropped by filter ('r' != 'a').
        broadcast_netlink_group(
            NETLINK_KOBJECT_UEVENT,
            ns.id().0,
            UEVENT_MCAST_GROUP_BIT,
            b"remove@/devices/test\0",
        );
        assert!(sock.peek_message_len().is_none());

        // Accepted by filter ('a' == 'a').
        broadcast_netlink_group(
            NETLINK_KOBJECT_UEVENT,
            ns.id().0,
            UEVENT_MCAST_GROUP_BIT,
            b"add@/devices/test\0",
        );
        let got = sock
            .recv_with_commit(false, |b, grp| Ok((b.to_vec(), grp)))
            .expect("filtered message received");
        assert_eq!(got.0, b"add@/devices/test\0");
        assert_eq!(got.1, UEVENT_MCAST_GROUP_BIT);

        assert!(sock.detach_bpf_filter());
        assert!(!sock.detach_bpf_filter());
        close_netlink_socket(sock.id);
    }

    #[test]
    fn netlink_opener_caps_enforced_across_route_netfilter_and_audit() {
        mm::publish_heap_budgets();

        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("netns");
        let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);

        let pop_nlmsg_error = |sock: &NetlinkSocketState| -> i32 {
            let rep = sock
                .recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("expected netlink error/ack response");
            assert_eq!(parse_nl_hdr(&rep).unwrap().nlmsg_type, NLMSG_ERROR);
            i32::from_ne_bytes([rep[16], rep[17], rep[18], rep[19]])
        };

        // 1. NETLINK_ROUTE: unprivileged opener + privileged writer -> -EPERM.
        let mut newlink_req = NlMsgBuilder::new();
        let s = newlink_req
            .begin_msg(RTM_NEWLINK, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 1, 0)
            .unwrap();
        newlink_req.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        newlink_req.put_attr_strz(IFLA_IFNAME, "nlcap0").unwrap();
        let li = newlink_req.begin_nested(IFLA_LINKINFO).unwrap();
        newlink_req.put_attr_strz(IFLA_INFO_KIND, "veth").unwrap();
        let data = newlink_req.begin_nested(IFLA_INFO_DATA).unwrap();
        let peer = newlink_req.begin_nested(VETH_INFO_PEER).unwrap();
        newlink_req.push_bytes(&[0u8; IFINFOMSG_LEN]).unwrap();
        newlink_req.put_attr_strz(IFLA_IFNAME, "nlcap1").unwrap();
        newlink_req.finish_nested(peer).unwrap();
        newlink_req.finish_nested(data).unwrap();
        newlink_req.finish_nested(li).unwrap();
        newlink_req.finish_msg(s).unwrap();
        let newlink_bytes = newlink_req.into_vec();

        let unpriv_rtnl = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(false),
            false,
        )
        .expect("unpriv rtnl");
        handle_netlink_send(&unpriv_rtnl, newlink_bytes.as_slice(), 100, true)
            .expect("send as root on unpriv-opened rtnl");
        assert_eq!(pop_nlmsg_error(&unpriv_rtnl), SyscallError::EPERM as i32);
        assert!(net::veth::lookup_veth_by_name(ns.id().0, "nlcap0").is_err());

        // Privileged opener + unprivileged writer -> -EPERM; privileged both -> ACK 0.
        let priv_rtnl = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(true),
            true,
        )
        .expect("priv rtnl");
        handle_netlink_send(&priv_rtnl, newlink_bytes.as_slice(), 100, false)
            .expect("send as unpriv on priv-opened rtnl");
        assert_eq!(pop_nlmsg_error(&priv_rtnl), SyscallError::EPERM as i32);
        assert!(net::veth::lookup_veth_by_name(ns.id().0, "nlcap0").is_err());

        handle_netlink_send(&priv_rtnl, newlink_bytes.as_slice(), 100, true)
            .expect("send as root on priv-opened rtnl");
        assert_eq!(pop_nlmsg_error(&priv_rtnl), 0);
        assert!(net::veth::lookup_veth_by_name(ns.id().0, "nlcap0").is_ok());

        // 2. NETLINK_NETFILTER: unprivileged opener + privileged writer -> -EPERM.
        let mut nft_req = NlMsgBuilder::new();
        let nft_type = ((NFNL_SUBSYS_NFTABLES as u16) << 8) | (NFT_MSG_NEWTABLE as u16);
        let ns_start = nft_req
            .begin_msg(nft_type, NLM_F_REQUEST | NLM_F_CREATE | NLM_F_ACK, 2, 0)
            .unwrap();
        nft_req.push_bytes(&[2u8, 0, 0, 0]).unwrap(); // AF_INET
        nft_req.put_attr_strz(NFTA_TABLE_NAME, "blocked").unwrap();
        nft_req.finish_msg(ns_start).unwrap();
        let nft_bytes = nft_req.into_vec();

        let unpriv_nf = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_NETFILTER,
            0,
            NetlinkCallerCaps::all(false),
            false,
        )
        .expect("unpriv nf");
        handle_netlink_send(&unpriv_nf, nft_bytes.as_slice(), 100, true)
            .expect("send as root on unpriv-opened nf");
        assert_eq!(pop_nlmsg_error(&unpriv_nf), SyscallError::EPERM as i32);

        let priv_nf = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_NETFILTER,
            0,
            NetlinkCallerCaps::all(true),
            true,
        )
        .expect("priv nf");
        handle_netlink_send(&priv_nf, nft_bytes.as_slice(), 100, true)
            .expect("send as root on priv-opened nf");
        assert_eq!(pop_nlmsg_error(&priv_nf), 0);

        // 3. NETLINK_AUDIT: granular opener caps (audit_write without audit_control).
        let _ = audit::init(audit::DEFAULT_CAPACITY);
        let mut audit_get = NlMsgBuilder::new();
        let ag = audit_get
            .begin_msg(AUDIT_GET, NLM_F_REQUEST | NLM_F_ACK, 3, 0)
            .unwrap();
        audit_get.finish_msg(ag).unwrap();
        let audit_get_bytes = audit_get.into_vec();

        let mut audit_user = NlMsgBuilder::new();
        let au = audit_user
            .begin_msg(1100, NLM_F_REQUEST | NLM_F_ACK, 4, 0)
            .unwrap();
        audit_user.push_bytes(b"op=test\0").unwrap();
        audit_user.finish_msg(au).unwrap();
        let audit_user_bytes = audit_user.into_vec();

        let write_only_audit = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_AUDIT,
            0,
            NetlinkCallerCaps {
                net_admin: false,
                audit_control: false,
                audit_write: true,
            },
            false,
        )
        .expect("write-only audit sock");

        // Writer has all caps, but opener lacked CAP_AUDIT_CONTROL -> AUDIT_GET denied.
        handle_netlink_send_with_caps(
            &write_only_audit,
            audit_get_bytes.as_slice(),
            100,
            NetlinkCallerCaps::all(true),
        )
        .expect("audit get send");
        assert_eq!(
            pop_nlmsg_error(&write_only_audit),
            SyscallError::EPERM as i32
        );

        // Both opener and writer hold CAP_AUDIT_WRITE -> AUDIT_USER succeeds.
        handle_netlink_send_with_caps(
            &write_only_audit,
            audit_user_bytes.as_slice(),
            100,
            NetlinkCallerCaps::all(true),
        )
        .expect("audit user send");
        assert_eq!(pop_nlmsg_error(&write_only_audit), 0);

        // Unprivileged opener -> even AUDIT_USER is denied when written by root.
        let unpriv_audit = create_netlink_socket_in_user_ns(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_AUDIT,
            0,
            NetlinkCallerCaps::all(false),
            false,
        )
        .expect("unpriv audit sock");
        handle_netlink_send_with_caps(
            &unpriv_audit,
            audit_user_bytes.as_slice(),
            100,
            NetlinkCallerCaps::all(true),
        )
        .expect("unpriv audit user send");
        assert_eq!(pop_nlmsg_error(&unpriv_audit), SyscallError::EPERM as i32);

        close_netlink_socket(unpriv_rtnl.id);
        close_netlink_socket(priv_rtnl.id);
        close_netlink_socket(unpriv_nf.id);
        close_netlink_socket(priv_nf.id);
        close_netlink_socket(write_only_audit.id);
        close_netlink_socket(unpriv_audit.id);
        netfilter_drain_ns(ns.id().0);
    }

    #[test]
    fn netlink_from_opener_respects_user_namespace_boundaries() {
        let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let root_net = Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE);
        let child_uns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_uns))
            .expect("child userns");
        let child_net =
            NetNamespace::new_child_in_user_ns(Arc::clone(&root_net), Arc::clone(&child_uns))
                .expect("child netns");

        // Unprivileged process in root userns gets no capabilities.
        let unpriv_creds = crate::process::Credentials::with_ids(1000, 1000, 1000, 1000);
        let (caps, audit_read) = NetlinkCallerCaps::from_opener(
            NETLINK_ROUTE,
            &root_net,
            &root_uns,
            &unpriv_creds,
            false,
        );
        assert_eq!(caps, NetlinkCallerCaps::all(false));
        assert!(!audit_read);

        // Root userns process with CAP_NET_ADMIN only gets net_admin.
        let mut net_admin_creds = crate::process::Credentials::with_ids(1000, 1000, 1000, 1000);
        net_admin_creds.cap_effective = 1u64 << crate::process::CAP_NET_ADMIN;
        let (caps, audit_read) = NetlinkCallerCaps::from_opener(
            NETLINK_NETFILTER,
            &root_net,
            &root_uns,
            &net_admin_creds,
            false,
        );
        assert_eq!(
            caps,
            NetlinkCallerCaps {
                net_admin: true,
                audit_control: false,
                audit_write: false,
            }
        );
        assert!(!audit_read);

        // Child userns root gets NETLINK_ROUTE net_admin only for its own child netns,
        // never for root netns, netfilter, or audit.
        let child_root_creds = crate::process::Credentials::with_ids(0, 0, 0, 0);
        let (own_route_caps, own_audit_read) = NetlinkCallerCaps::from_opener(
            NETLINK_ROUTE,
            &child_net,
            &child_uns,
            &child_root_creds,
            true,
        );
        assert_eq!(
            own_route_caps,
            NetlinkCallerCaps {
                net_admin: true,
                audit_control: false,
                audit_write: false,
            }
        );
        assert!(!own_audit_read);

        let (root_route_caps, _) = NetlinkCallerCaps::from_opener(
            NETLINK_ROUTE,
            &root_net,
            &child_uns,
            &child_root_creds,
            true,
        );
        assert_eq!(root_route_caps, NetlinkCallerCaps::all(false));

        let (child_nf_caps, child_audit_read) = NetlinkCallerCaps::from_opener(
            NETLINK_NETFILTER,
            &child_net,
            &child_uns,
            &child_root_creds,
            true,
        );
        assert_eq!(child_nf_caps, NetlinkCallerCaps::all(false));
        assert!(!child_audit_read);

        let (child_audit_caps, child_audit_read2) = NetlinkCallerCaps::from_opener(
            NETLINK_AUDIT,
            &child_net,
            &child_uns,
            &child_root_creds,
            true,
        );
        assert_eq!(child_audit_caps, NetlinkCallerCaps::all(false));
        assert!(!child_audit_read2);
    }

    #[test]
    fn netlink_audit_records_user_login_reports_live_stats_and_rejects_unimplemented_set() {
        const AUDIT_USER_LOGIN: u16 = 1112;
        let _audit_guard = super::AUDIT_RING_TEST_LOCK.lock();

        mm::publish_heap_budgets();
        let _ = audit::init(audit::DEFAULT_CAPACITY);
        audit::register_snapshot_authorizer(|| Ok(()));

        let ns = NetNamespace::new_child(Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE))
            .expect("ns");
        let sock = create_netlink_socket(Arc::clone(&ns), 3, NETLINK_AUDIT, 0).expect("audit sock");

        let pop_err = |s: &NetlinkSocketState| -> i32 {
            let rep = s
                .recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("nlmsg error");
            assert_eq!(parse_nl_hdr(&rep).unwrap().nlmsg_type, NLMSG_ERROR);
            i32::from_ne_bytes([rep[16], rep[17], rep[18], rep[19]])
        };

        let send_audit_set =
            |mask: u32, enabled: u32, failure: u32, pid: u32, rate: u32, bl: u32| {
                let mut req = NlMsgBuilder::new();
                let st = req
                    .begin_msg(AUDIT_SET, NLM_F_REQUEST | NLM_F_ACK, 70, 0)
                    .unwrap();
                let mut status = [0u8; AUDIT_STATUS_LEN];
                status[0..4].copy_from_slice(&mask.to_ne_bytes());
                status[4..8].copy_from_slice(&enabled.to_ne_bytes());
                status[8..12].copy_from_slice(&failure.to_ne_bytes());
                status[12..16].copy_from_slice(&pid.to_ne_bytes());
                status[16..20].copy_from_slice(&rate.to_ne_bytes());
                status[20..24].copy_from_slice(&bl.to_ne_bytes());
                req.push_bytes(&status).unwrap();
                req.finish_msg(st).unwrap();
                handle_netlink_send_with_caps(
                    &sock,
                    req.into_vec().as_slice(),
                    700,
                    NetlinkCallerCaps::all(true),
                )
                .expect("send AUDIT_SET");
                pop_err(&sock)
            };

        let fetch_audit_get = || -> (u32, u32, u32, u32) {
            let mut req = NlMsgBuilder::new();
            let st = req.begin_msg(AUDIT_GET, NLM_F_REQUEST, 71, 0).unwrap();
            req.finish_msg(st).unwrap();
            handle_netlink_send_with_caps(
                &sock,
                req.into_vec().as_slice(),
                700,
                NetlinkCallerCaps::all(true),
            )
            .expect("send AUDIT_GET");
            let rep = sock
                .recv_with_commit(false, |b, _| Ok(b.to_vec()))
                .expect("AUDIT_GET reply");
            assert_eq!(parse_nl_hdr(&rep).unwrap().nlmsg_type, AUDIT_GET);
            let body = &rep[NLMSG_HDRLEN..];
            assert!(body.len() >= AUDIT_STATUS_LEN);
            let enabled = u32::from_ne_bytes([body[4], body[5], body[6], body[7]]);
            let backlog_limit = u32::from_ne_bytes([body[20], body[21], body[22], body[23]]);
            let lost = u32::from_ne_bytes([body[24], body[25], body[26], body[27]]);
            let backlog = u32::from_ne_bytes([body[28], body[29], body[30], body[31]]);
            (enabled, backlog_limit, lost, backlog)
        };

        // 1. Send AUDIT_USER_LOGIN with NLM_F_ACK and assert the matching record
        //    is committed into the audit ring and can be exported.
        let payload = b"op=login acct=alice exe=/usr/sbin/sshd res=success\0";
        let before_cursor = audit::export(0, 1000).expect("export before").next_cursor;
        let mut login_req = NlMsgBuilder::new();
        let ls = login_req
            .begin_msg(AUDIT_USER_LOGIN, NLM_F_REQUEST | NLM_F_ACK, 72, 0)
            .unwrap();
        login_req.push_bytes(payload).unwrap();
        login_req.finish_msg(ls).unwrap();
        handle_netlink_send_with_caps(
            &sock,
            login_req.into_vec().as_slice(),
            700,
            NetlinkCallerCaps::all(true),
        )
        .expect("send AUDIT_USER_LOGIN");
        assert_eq!(pop_err(&sock), 0);

        let exported = audit::export(before_cursor, 100).expect("export after");
        let login_ev = exported
            .events
            .iter()
            .find(|ev| {
                ev.kind == audit::AuditKind::Security
                    && ev.outcome == audit::AuditOutcome::Info
                    && ev.args[0] == audit::AuditSecurityClass::UserMessage as u64
                    && ev.args[1] == u64::from(AUDIT_USER_LOGIN)
                    && ev.args[2] == payload.len() as u64
            })
            .expect("AUDIT_USER_LOGIN record must be present in exported audit ring");
        assert_ne!(login_ev.args[3], 0);

        // 2. Resize backlog limit to 8, overflow with 12 user messages, and assert
        //    AUDIT_GET reports live capacity, backlog == 8, and lost > 0.
        assert_eq!(send_audit_set(AUDIT_STATUS_BACKLOG_LIMIT, 0, 0, 0, 0, 8), 0);
        for i in 0..12u32 {
            let mut m = NlMsgBuilder::new();
            let s = m
                .begin_msg(AUDIT_USER_LOGIN, NLM_F_REQUEST | NLM_F_ACK, 100 + i, 0)
                .unwrap();
            m.push_bytes(b"op=login overflow=1\0").unwrap();
            m.finish_msg(s).unwrap();
            handle_netlink_send_with_caps(
                &sock,
                m.into_vec().as_slice(),
                700,
                NetlinkCallerCaps::all(true),
            )
            .expect("send overflow msg");
            assert_eq!(pop_err(&sock), 0);
        }
        let (enabled, backlog_limit, lost, backlog) = fetch_audit_get();
        assert_eq!(enabled, 1);
        assert_eq!(backlog_limit, 8);
        assert_eq!(backlog, 8);
        assert!(
            lost >= 4,
            "AUDIT_GET must report live lost events after overflow, got lost={lost}"
        );

        // 3. Reject unimplemented AUDIT_SET fields with -EOPNOTSUPP while
        //    keeping AUDIT_STATUS_ENABLED=1 functional.
        assert_eq!(
            send_audit_set(AUDIT_STATUS_FAILURE, 0, 2, 0, 0, 0),
            SyscallError::EOPNOTSUPP as i32
        );
        assert_eq!(
            send_audit_set(AUDIT_STATUS_PID, 0, 0, 1234, 0, 0),
            SyscallError::EOPNOTSUPP as i32
        );
        assert_eq!(
            send_audit_set(AUDIT_STATUS_RATE_LIMIT, 0, 0, 0, 10, 0),
            SyscallError::EOPNOTSUPP as i32
        );
        assert_eq!(
            send_audit_set(AUDIT_STATUS_ENABLED, 0, 0, 0, 0, 0),
            SyscallError::EOPNOTSUPP as i32
        );
        assert_eq!(send_audit_set(AUDIT_STATUS_ENABLED, 1, 0, 0, 0, 0), 0);

        // Restore default backlog capacity so sibling tests see the standard ring size.
        assert_eq!(
            send_audit_set(
                AUDIT_STATUS_BACKLOG_LIMIT,
                0,
                0,
                0,
                0,
                audit::DEFAULT_CAPACITY as u32,
            ),
            0
        );
        close_netlink_socket(sock.id);
    }

    #[test]
    fn overlapping_audit_backlog_replacements_stay_covered_by_heap_accounting() {
        let _audit_guard = super::AUDIT_RING_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = audit::init(audit::DEFAULT_CAPACITY);
        let budget = mm::runtime_audit_ring_bytes();

        // Start from a full-budget ring (64 KiB at 1x) via the production helper.
        let (init_buf, init_res) =
            super::prepare_audit_backlog_replacement(audit::DEFAULT_CAPACITY as u32)
                .expect("prepare initial full ring");
        let old_init = audit::install_backlog_buffer(init_buf)
            .ok()
            .expect("install initial");
        drop(old_init);
        drop(init_res);

        // Operation A shrinks to 16 slots (4,032 B slab class) via the production
        // helper while retaining the displaced 64 KiB buffer across lock release.
        let (small_buf, res_a) = super::prepare_audit_backlog_replacement(16).expect("prepare A");
        assert_eq!(res_a.bytes(), budget);
        let displaced_a = audit::install_backlog_buffer(small_buf)
            .ok()
            .expect("install A");

        // Operation B concurrently installs a full-sized ring (64 KiB) via the
        // production helper, drops its displaced 4,032 B buffer and releases
        // reservation B while A still holds its displaced 64 KiB buffer.
        let (large_buf, res_b) =
            super::prepare_audit_backlog_replacement(audit::DEFAULT_CAPACITY as u32)
                .expect("prepare B");
        assert_eq!(res_b.bytes(), budget);
        let displaced_b = audit::install_backlog_buffer(large_buf)
            .ok()
            .expect("install B");
        drop(displaced_b);
        drop(res_b);

        // Intermediate boundary: both A's displaced 64 KiB ring AND B's active 64 KiB
        // ring are live (2 * 64 KiB), strictly covered by fixed floor + res_a.
        // Assert reservation-local accounting so unrelated parallel tests releasing
        // their own reservations cannot cause spurious flakes.
        let active_bytes = audit::ring_capacity_bytes().expect("active ring bytes");
        let displaced_a_bytes = audit::ring_allocator_charge_bytes(audit::DEFAULT_CAPACITY);
        let live_total = active_bytes + displaced_a_bytes;
        let accounted_total = budget + res_a.bytes();
        assert_eq!(res_a.bytes(), budget);
        assert!(
            live_total <= accounted_total,
            "overlapping replacements exceeded accounting: live={live_total} > accounted={accounted_total}"
        );
        assert!(mm::heap_admission_snapshot().reserved_bytes >= budget);

        drop(displaced_a);
        drop(res_a);
    }

    #[test]
    fn netlink_per_uid_socket_quota_and_root_reserve() {
        mm::publish_heap_budgets();

        // 1) Boundary contract: non-root UID caps at MAX_NETLINK_SOCKETS_PER_UID
        //    and cannot dip into NETLINK_ROOT_RESERVE_SOCKETS, while root UID 0 can.
        assert_eq!(
            NetlinkSocketTable::check_socket_quota(
                MAX_NETLINK_SOCKETS_PER_UID,
                MAX_NETLINK_SOCKETS_PER_UID,
                1000
            ),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            NetlinkSocketTable::check_socket_quota(MAX_NETLINK_SOCKETS_PER_UID, 0, 1001),
            Ok(())
        );
        assert_eq!(
            NetlinkSocketTable::check_socket_quota(
                MAX_NETLINK_SOCKETS - NETLINK_ROOT_RESERVE_SOCKETS,
                0,
                1001
            ),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            NetlinkSocketTable::check_socket_quota(
                MAX_NETLINK_SOCKETS - NETLINK_ROOT_RESERVE_SOCKETS,
                0,
                0
            ),
            Ok(())
        );
        assert_eq!(
            NetlinkSocketTable::check_socket_quota(MAX_NETLINK_SOCKETS, 0, 0),
            Err(SyscallError::ENFILE)
        );

        // 2) End-to-end accounting for mapped unprivileged UID and unmapped userns UID.
        let ns = Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE);
        let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let s1 = create_netlink_socket_for_host_uid(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(false),
            false,
            Some(2200),
        )
        .expect("uid 2200 sock 1");
        let s2 = create_netlink_socket_for_host_uid(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(false),
            false,
            Some(2200),
        )
        .expect("uid 2200 sock 2");
        let s_unmapped = create_netlink_socket_for_host_uid(
            Arc::clone(&ns),
            Arc::clone(&root_uns),
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(false),
            false,
            None,
        )
        .expect("unmapped uid sock");

        assert_eq!(NETLINK_TABLE.read().uid_count(2200), 2);
        assert_eq!(NETLINK_TABLE.read().uid_count(u32::MAX), 1);

        close_netlink_socket(s1.id);
        assert_eq!(NETLINK_TABLE.read().uid_count(2200), 1);
        close_netlink_socket(s2.id);
        close_netlink_socket(s_unmapped.id);
        assert_eq!(NETLINK_TABLE.read().uid_count(2200), 0);
        assert_eq!(NETLINK_TABLE.read().uid_count(u32::MAX), 0);
    }

    #[test]
    fn audit_449_netlink_peek_non_removal_and_restore_wakeup() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ns = Arc::clone(&crate::net_namespace::ROOT_NET_NAMESPACE);
        let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let sock = create_netlink_socket_for_host_uid(
            ns,
            root_uns,
            3,
            NETLINK_ROUTE,
            0,
            NetlinkCallerCaps::all(true),
            false,
            Some(0),
        )
        .expect("create netlink socket");
        struct CloseNl(u64);
        impl Drop for CloseNl {
            fn drop(&mut self) {
                close_netlink_socket(self.0);
            }
        }
        let _close_guard = CloseNl(sock.id);

        let mk_msg = |bytes: &[u8]| {
            AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, bytes).expect("nl payload")
        };

        // 1. MSG_PEEK leaves the message in `rx_queue` (backed by Arc<NetlinkRxMsg>)
        //    so concurrent readers and poll/epoll NEVER observe a falsely empty queue.
        sock.enqueue_with_group(mk_msg(b"peek-visible-msg"), 0x4)
            .expect("enqueue initial");
        let peeked = sock
            .recv_with_commit(true, |data, grp| {
                assert_eq!(data, b"peek-visible-msg");
                assert_eq!(grp, 0x4);
                // While the first reader is inside MSG_PEEK usercopy, queue MUST
                // remain readable and non-empty to concurrent readers and poll!
                assert_eq!(sock.poll_readiness().0, true);
                assert_eq!(sock.peek_message_len(), Some(data.len()));

                // A concurrent second MSG_PEEK succeeds without seeing EAGAIN.
                let second_peek = sock
                    .recv_with_commit(true, |d2, g2| Ok((d2.to_vec(), g2)))
                    .expect("concurrent peek must not see empty queue");
                assert_eq!(second_peek.0.as_slice(), b"peek-visible-msg");
                assert_eq!(second_peek.1, 0x4);

                // Even a concurrent destructive recv succeeds and leaves our
                // Arc-backed `data` slice completely valid!
                let consumed = sock
                    .recv_with_commit(false, |d3, g3| Ok((d3.to_vec(), g3)))
                    .expect("concurrent recv during peek must succeed");
                assert_eq!(consumed.0.as_slice(), b"peek-visible-msg");
                assert_eq!(consumed.1, 0x4);
                assert_eq!(data, b"peek-visible-msg");
                Ok(data.len())
            })
            .expect("outer peek");
        assert_eq!(peeked, b"peek-visible-msg".len());
        assert_eq!(sock.peek_message_len(), None);

        // 2. Non-peek recv whose usercopy faults (`EFAULT`):
        //    - Reserved `in_flight_pops` prevents concurrent enqueuers from
        //      stealing its slot, so restore NEVER drops the message.
        //    - Restoring calls `notify_wait_key(WaitKey::NetlinkSocket(id))` so
        //      concurrent sleeping readers are never stranded.
        let wait_key = crate::wait_key::WaitKey::NetlinkSocket(sock.id);
        let guard = crate::wait_key::PollWaitGuard::try_acquire(&[wait_key])
            .expect("acquire netlink poll guard");

        sock.enqueue_with_group(mk_msg(b"msg-0-faulted"), 0x1)
            .expect("enqueue msg 0");

        let mut epoch_before_restore = 0u64;
        let fault_res: Result<(), SyscallError> = sock.recv_with_commit(false, |data, grp| {
            assert_eq!(data, b"msg-0-faulted");
            assert_eq!(grp, 0x1);

            // Fill remaining MAX_NETLINK_RX_MSGS - 1 (63) slots while msg 0 is
            // popped in-flight. The 64th push must fail with ENOBUFS so msg 0's
            // restore slot remains guaranteed!
            for i in 1..MAX_NETLINK_RX_MSGS {
                let b = [b'A', i as u8];
                sock.enqueue_with_group(mk_msg(&b), 0)
                    .expect("fill remaining slots");
            }
            assert_eq!(
                sock.enqueue_with_group(mk_msg(b"overflow"), 0),
                Err(SyscallError::ENOBUFS),
                "in-flight popped message must reserve its queue slot"
            );

            // Snapshot wait_key epoch & arm poll guard right before faulting.
            guard.prepare_scan();
            epoch_before_restore = crate::wait_key::current_epoch(wait_key);
            Err(SyscallError::EFAULT)
        });
        assert_eq!(fault_res, Err(SyscallError::EFAULT));

        // Restore must have woken WaitKey::NetlinkSocket(sock.id)!
        assert!(
            crate::wait_key::current_epoch(wait_key) > epoch_before_restore,
            "restoring a faulted netlink recv must notify WaitKey::NetlinkSocket"
        );
        assert!(
            guard.try_consume_wakeup_for_test(),
            "registered PollWaitGuard must receive wakeup after restore"
        );

        // Restored msg 0 must be at the very front, followed by all 63 messages.
        let first = sock
            .recv_with_commit(false, |d, g| Ok((d.to_vec(), g)))
            .expect("restored front msg");
        assert_eq!(first.0.as_slice(), b"msg-0-faulted");
        assert_eq!(first.1, 0x1);
        for i in 1..MAX_NETLINK_RX_MSGS {
            let next = sock
                .recv_with_commit(false, |d, _| Ok(d.to_vec()))
                .expect("subsequent msg");
            assert_eq!(next.as_slice(), &[b'A', i as u8]);
        }
        assert_eq!(sock.peek_message_len(), None);

        // 3. `try_recv_with_commit` distinguishes empty queue (`Ok(None)`) from
        //    an `on_msg` callback returning `Err(EAGAIN)` (and restores + wakes).
        assert_eq!(sock.try_recv_with_commit(false, |_, _| Ok(())), Ok(None));
        sock.enqueue_with_group(mk_msg(b"cb-eagain"), 0)
            .expect("enqueue cb-eagain");
        let ep_before = crate::wait_key::current_epoch(wait_key);
        let cb_res: Result<Option<()>, SyscallError> =
            sock.try_recv_with_commit(false, |_, _| Err(SyscallError::EAGAIN));
        assert_eq!(cb_res, Err(SyscallError::EAGAIN));
        assert!(crate::wait_key::current_epoch(wait_key) > ep_before);
        let recovered = sock
            .recv_with_commit(false, |d, _| Ok(d.to_vec()))
            .expect("recovered after cb EAGAIN");
        assert_eq!(recovered.as_slice(), b"cb-eagain");

        drop(guard);
    }
}

#[cfg(test)]
#[path = "regression_tests/netlink_uid_quota.rs"]
mod uid_quota_regression_tests;
