//! Zero-OS Network Primitives
//!
//! This crate provides core networking infrastructure for Zero-OS, including:
//! - DMA-compatible packet buffers with headroom/tailroom support
//! - Buffer pools for efficient packet allocation
//! - Network device trait abstraction (future)
//!
//! # Design
//!
//! Network buffers are designed for zero-copy DMA operations:
//! - Physical addresses are tracked for device DMA
//! - Headroom allows prepending protocol headers without copying
//! - Tailroom allows appending trailers (checksums, padding)
//!
//! # Example
//!
//! ```ignore
//! let pool = BufPool::new(64); // Preallocate 64 buffers
//! let mut buf = pool.alloc().expect("out of buffers");
//!
//! // Receive data into buffer
//! let data = buf.push_tail(1500).unwrap();
//! // ... DMA fills data ...
//!
//! // Process and prepend header
//! let hdr = buf.push_head(14).unwrap(); // Ethernet header
//! hdr.copy_from_slice(&eth_header);
//! ```

#![no_std]
#![allow(clippy::redundant_field_names)]
#![allow(clippy::unusual_byte_groupings)]
#![allow(clippy::wrong_self_convention)]
#![allow(clippy::new_without_default)]
#![allow(clippy::manual_inspect)]
#![allow(clippy::type_complexity)]
#![allow(clippy::result_unit_err)]
#![allow(clippy::unnecessary_map_or)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::manual_strip)]
#![allow(clippy::comparison_chain)]
#![allow(clippy::match_like_matches_macro)]
#![allow(clippy::needless_return)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_safety_doc)]
#![allow(dead_code)]
#![allow(clippy::bool_comparison)]
#![allow(clippy::result_large_err)]
#![allow(clippy::unreachable)]
#![allow(clippy::unnecessary_lazy_evaluations)]
#![allow(clippy::derivable_impls)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::manual_clamp)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::ptr_arg)]
#![allow(unused_assignments)]
#![allow(clippy::needless_borrow)]
#![allow(clippy::question_mark)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::manual_abs_diff)]
#![allow(clippy::len_zero)]
#![allow(clippy::misnamed_getters)]
#![allow(clippy::drop_non_drop)]
#![allow(unused_variables)]
#![allow(clippy::nonminimal_bool)]
#![allow(unreachable_patterns)]
#![allow(clippy::doc_overindented_list_items)]
// Arc::try_new for fallible socket publication.
#![feature(allocator_api)]

extern crate alloc;
extern crate security;
#[macro_use]
extern crate klog;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

mod admitted;
use spin::{Mutex, Once, RwLock};
use x86_64::{PhysAddr, VirtAddr};

pub mod arp;
pub mod bridge;
pub mod buffer;
pub mod conntrack;
pub mod device;
pub mod e1000;
pub mod ethernet;
pub mod firewall;
pub mod fragment;
pub mod gso_gro;
pub mod icmp;
pub mod igmp;
pub mod ipv4;
pub mod ipv6;
pub mod mld;
pub mod napi;
pub mod nat;
pub mod nftables;
pub mod packet_sock;
mod pci;
pub mod qdisc;
pub mod route;
pub mod socket;
pub mod stack;
pub mod tcp;
pub mod tuntap;
pub mod udp;
pub mod veth;
pub mod virtio_net;
pub mod vlan;

/// Shared per-namespace ceiling for ARP entries and firewall rules, including
/// both buffers during growth. A busy namespace can hit this before either
/// table's entry limit. The system-wide NetnsConfig cap applies independently.
pub const NETNS_CONFIG_BUDGET_BYTES: usize = 16 * 1024;

#[inline]
pub fn runtime_netns_config_budget_bytes() -> usize {
    NETNS_CONFIG_BUDGET_BYTES * arp::runtime_cache_max_entries() / arp::DEFAULT_CACHE_MAX_ENTRIES
}

/// The root firewall can be looked up before kernel-core initializes the root
/// namespace. Whichever comes first creates the same budget, retrying on OOM.
pub fn try_root_netns_config_budget() -> Option<Arc<mm::NsByteBudget>> {
    static ROOT_BUDGET: Once<Arc<mm::NsByteBudget>> = Once::new();
    ROOT_BUDGET
        .try_call_once(|| Arc::try_new(mm::NsByteBudget::new(runtime_netns_config_budget_bytes())))
        .ok()
        .cloned()
}

/// Serializes control-plane create/delete/move/enslave mutations across
/// `veth`, `bridge`, `vlan`, and `tuntap` registries so interface names are
/// globally unique within every network namespace without nesting registry
/// `RwLock`s. NEVER acquired on packet RX/TX fast paths.
pub(crate) static VIRTUAL_IFACE_ADMIN_LOCK: Mutex<()> = Mutex::new(());

/// Serializes hosted tests that allocate hundreds of KiB from the shared 1 MiB
/// `HeapClass::SocketPayload` class ceiling (large FQ qdisc tables and deep TCP
/// send/OOO queues) so default-parallel `cargo test` runs remain deterministic.
#[cfg(test)]
pub(crate) static SOCKET_PAYLOAD_HEAVY_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Hosted syscall context with a dedicated UID. Reset the thread-local owner
/// on unwind as well as on success so parallel tests remain independent.
#[cfg(test)]
pub(crate) struct TestHeapOwner(Arc<mm::heap_admission::HeapOwner>);

#[cfg(test)]
impl TestHeapOwner {
    fn enter(uid: u32) -> Self {
        let owner = Self(mm::heap_admission::HeapOwner::try_new_for_uid(uid).unwrap());
        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner.0)));
        assert_eq!(mm::heap_admission::current_host_uid(), Some(uid));
        owner.assert_bytes(0);
        owner
    }

    fn assert_bytes(&self, expected: usize) {
        assert_eq!(self.0.snapshot().used_bytes, expected);
        assert_eq!(self.0.uid_snapshot().unwrap().used_bytes, expected);
    }
}

#[cfg(test)]
impl Drop for TestHeapOwner {
    fn drop(&mut self) {
        mm::heap_admission::set_current_owner(None);
    }
}

/// Execute `f` while holding the virtual-interface control-plane admin lock.
///
/// Used by control-plane publication paths (route insertion, XDP attachment,
/// socket/packet-socket bindings, multicast joins) to validate virtual-link
/// ownership atomically against concurrent delete/move operations.
///
/// # Lock ordering
/// Never acquire `eth0_config_lock`, `MLD_STATE_CHANGE_EMIT_LOCK`, or drop
/// `Arc<NetNamespace>` / `SocketArc` / `DetachedBpfEntry` inside `f`.
/// Callers needing `eth0_config_lock` must acquire it BEFORE calling this.
pub fn with_virtual_iface_admin_lock<R>(f: impl FnOnce() -> R) -> R {
    let _admin = VIRTUAL_IFACE_ADMIN_LOCK.lock();
    f()
}

/// Returns `true` iff `ifindex` belongs to any dynamic virtual interface
/// (`veth`, `bridge`, `tuntap`, or `vlan`).
#[inline]
pub const fn is_virtual_ifindex(ifindex: u32) -> bool {
    veth::is_veth_ifindex(ifindex)
        || bridge::is_bridge_ifindex(ifindex)
        || tuntap::is_tuntap_ifindex(ifindex)
        || vlan::is_vlan_ifindex(ifindex)
}

/// Monotonic non-zero generation counter assigned to every newly created
/// virtual interface (and bumped whenever a veth endpoint moves across
/// namespaces) so deferred MLD/loopback/XDP/keepalive/DEVMAP work can verify
/// that a recycled numeric `ifindex` still refers to the original link instance.
static NEXT_VIRTUAL_LINK_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

/// Allocate a fresh non-zero monotonic virtual-link generation token.
#[inline]
pub(crate) fn alloc_virtual_link_gen() -> u64 {
    let prev = NEXT_VIRTUAL_LINK_GEN
        .fetch_update(
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
            |cur| cur.checked_add(1),
        )
        .unwrap_or(u64::MAX);
    prev.max(1)
}

/// Allocation-free lookup of the live monotonic link generation for a virtual
/// interface `ifindex` inside `ns_id`, or `None` if absent or non-virtual.
#[inline]
pub fn virtual_ifindex_generation(ns_id: u64, ifindex: u32) -> Option<u64> {
    if veth::is_veth_ifindex(ifindex) {
        veth::veth_link_gen_in_ns(ns_id, ifindex)
    } else if bridge::is_bridge_ifindex(ifindex) {
        bridge::bridge_link_gen_in_ns(ns_id, ifindex)
    } else if tuntap::is_tuntap_ifindex(ifindex) {
        tuntap::tuntap_link_gen_in_ns(ns_id, ifindex)
    } else if vlan::is_vlan_ifindex(ifindex) {
        vlan::vlan_link_gen_in_ns(ns_id, ifindex)
    } else {
        None
    }
}

/// Allocation-free link-instance generation token for `(ns_id, ifindex)`:
/// - `None` if `ifindex == 0` or a virtual interface does not currently exist in `ns_id`;
/// - `Some(gen)` (`gen > 0`) for a live virtual interface owned by `ns_id`;
/// - `Some(0)` for a non-zero physical/static interface (`lo`, `eth0`, etc.).
#[inline]
pub fn ifindex_link_generation(ns_id: u64, ifindex: u32) -> Option<u64> {
    if ifindex == 0 {
        return None;
    }
    if is_virtual_ifindex(ifindex) {
        virtual_ifindex_generation(ns_id, ifindex)
    } else {
        Some(0)
    }
}

/// Allocation-free check whether virtual interface `ifindex` currently exists
/// inside `ns_id` (regardless of administrative `IFF_UP` state).
#[inline]
pub fn virtual_ifindex_exists_in_ns(ns_id: u64, ifindex: u32) -> bool {
    virtual_ifindex_generation(ns_id, ifindex).is_some()
}

/// Virtual-link registry category for two-phase `ifindex` retirement tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetireKind {
    Veth,
    Bridge,
    Vlan,
    TunTap,
}

const MAX_RETIRING_MOVES: usize = 64;

#[derive(Clone, Copy)]
struct RetiringSlot {
    ifindex: u32,
    quota_owner: Option<u32>,
    net_ns_id: u64,
    token: u64,
}

impl RetiringSlot {
    const EMPTY: Self = Self {
        ifindex: 0,
        quota_owner: None,
        net_ns_id: 0,
        token: 0,
    };
}

/// Pure-leaf, allocation-free table of virtual `ifindex` values currently in
/// Phase 2 retirement cleanup (after registry removal, before all `net` and
/// `kernel_core` references such as sockets, routes, and XDP attachments have
/// been purged).
///
/// Capacity invariant: every `create_*` checks `live + retiring <= MAX_*` and
/// accounts retiring non-root / per-owner reservations in tenant quota checks
/// under `VIRTUAL_IFACE_ADMIN_LOCK`, so reserving a deleted-retiring slot
/// during teardown is mathematically guaranteed to succeed without heap
/// allocation and tenant teardowns cannot erode root reserves.
///
/// Lock order: strict leaf lock (never acquires any other lock).
struct RetiringIfindexTable {
    next_token: u64,
    veth: [RetiringSlot; veth::MAX_VETH_ENDPOINTS],
    veth_len: usize,
    bridge: [RetiringSlot; bridge::MAX_BRIDGES],
    bridge_len: usize,
    vlan: [RetiringSlot; vlan::MAX_VLANS_TOTAL],
    vlan_len: usize,
    tuntap: [RetiringSlot; tuntap::MAX_TUNTAP_DEVICES],
    tuntap_len: usize,
    /// `(old_ns_id, ifindex, token)` for in-flight `move_veth_to_ns` cleanups.
    moves: [(u64, u32, u64); MAX_RETIRING_MOVES],
    moves_len: usize,
}

impl RetiringIfindexTable {
    const fn new() -> Self {
        Self {
            next_token: 1,
            veth: [RetiringSlot::EMPTY; veth::MAX_VETH_ENDPOINTS],
            veth_len: 0,
            bridge: [RetiringSlot::EMPTY; bridge::MAX_BRIDGES],
            bridge_len: 0,
            vlan: [RetiringSlot::EMPTY; vlan::MAX_VLANS_TOTAL],
            vlan_len: 0,
            tuntap: [RetiringSlot::EMPTY; tuntap::MAX_TUNTAP_DEVICES],
            tuntap_len: 0,
            moves: [(0, 0, 0); MAX_RETIRING_MOVES],
            moves_len: 0,
        }
    }

    fn alloc_token(&mut self) -> u64 {
        let mut t = self.next_token;
        if t == 0 {
            t = 1;
        }
        self.next_token = t.wrapping_add(1);
        if self.next_token == 0 {
            self.next_token = 1;
        }
        t
    }

    fn active_slice(&self, kind: RetireKind) -> &[RetiringSlot] {
        match kind {
            RetireKind::Veth => &self.veth[..self.veth_len],
            RetireKind::Bridge => &self.bridge[..self.bridge_len],
            RetireKind::Vlan => &self.vlan[..self.vlan_len],
            RetireKind::TunTap => &self.tuntap[..self.tuntap_len],
        }
    }

    fn count_for_kind(&self, kind: RetireKind) -> usize {
        self.active_slice(kind).len()
    }

    fn count_for_kind_in_ns(&self, kind: RetireKind, net_ns_id: u64) -> usize {
        self.active_slice(kind)
            .iter()
            .filter(|slot| slot.net_ns_id == net_ns_id)
            .count()
    }

    fn share_counts(&self, kind: RetireKind, additions: [Option<u32>; 2]) -> (usize, [usize; 2]) {
        let mut non_root = 0usize;
        let mut owner_counts = [0usize; 2];
        for slot in self.active_slice(kind) {
            if let Some(owner) = slot.quota_owner {
                non_root += 1;
                for (i, target) in additions.iter().enumerate() {
                    if *target == Some(owner) {
                        owner_counts[i] += 1;
                    }
                }
            }
        }
        (non_root, owner_counts)
    }

    fn tuntap_ns_and_non_root_counts(&self, ns_id: u64) -> (usize, usize) {
        let mut ns_count = 0usize;
        let mut non_root = 0usize;
        for slot in &self.tuntap[..self.tuntap_len] {
            if slot.net_ns_id != 0 {
                non_root += 1;
                if slot.net_ns_id == ns_id {
                    ns_count += 1;
                }
            }
        }
        (ns_count, non_root)
    }

    fn reserve_deleted(
        &mut self,
        kind: RetireKind,
        ifindex: u32,
        net_ns_id: u64,
        quota_owner: Option<u32>,
        token: u64,
    ) {
        if ifindex == 0 || token == 0 {
            return;
        }
        let slot = RetiringSlot {
            ifindex,
            quota_owner,
            net_ns_id,
            token,
        };
        match kind {
            RetireKind::Veth => {
                if self.veth_len < self.veth.len() {
                    self.veth[self.veth_len] = slot;
                    self.veth_len += 1;
                }
            }
            RetireKind::Bridge => {
                if self.bridge_len < self.bridge.len() {
                    self.bridge[self.bridge_len] = slot;
                    self.bridge_len += 1;
                }
            }
            RetireKind::Vlan => {
                if self.vlan_len < self.vlan.len() {
                    self.vlan[self.vlan_len] = slot;
                    self.vlan_len += 1;
                }
            }
            RetireKind::TunTap => {
                if self.tuntap_len < self.tuntap.len() {
                    self.tuntap[self.tuntap_len] = slot;
                    self.tuntap_len += 1;
                }
            }
        }
    }

    fn try_reserve_move(&mut self, ns_id: u64, ifindex: u32, token: u64) -> bool {
        if ifindex == 0 || token == 0 {
            return true;
        }
        if self.moves_len >= self.moves.len() {
            return false;
        }
        self.moves[self.moves_len] = (ns_id, ifindex, token);
        self.moves_len += 1;
        true
    }

    fn is_ifindex_retiring(&self, ifindex: u32) -> bool {
        if self.moves_len > 0
            && self.moves[..self.moves_len]
                .iter()
                .any(|&(_, i, _)| i == ifindex)
        {
            return true;
        }
        if veth::is_veth_ifindex(ifindex) {
            self.veth_len > 0
                && self.veth[..self.veth_len]
                    .iter()
                    .any(|s| s.ifindex == ifindex)
        } else if bridge::is_bridge_ifindex(ifindex) {
            self.bridge_len > 0
                && self.bridge[..self.bridge_len]
                    .iter()
                    .any(|s| s.ifindex == ifindex)
        } else if vlan::is_vlan_ifindex(ifindex) {
            self.vlan_len > 0
                && self.vlan[..self.vlan_len]
                    .iter()
                    .any(|s| s.ifindex == ifindex)
        } else if tuntap::is_tuntap_ifindex(ifindex) {
            self.tuntap_len > 0
                && self.tuntap[..self.tuntap_len]
                    .iter()
                    .any(|s| s.ifindex == ifindex)
        } else {
            false
        }
    }

    fn is_move_retiring_in_ns(&self, ns_id: u64, ifindex: u32) -> bool {
        self.moves_len > 0
            && self.moves[..self.moves_len]
                .iter()
                .any(|&(n, i, _)| n == ns_id && i == ifindex)
    }

    fn release_token(&mut self, token: u64) {
        if token == 0 {
            return;
        }
        fn swap_remove_token(slice: &mut [RetiringSlot], len: &mut usize, token: u64) {
            let mut i = 0;
            while i < *len {
                if slice[i].token == token {
                    *len -= 1;
                    slice[i] = slice[*len];
                    slice[*len] = RetiringSlot::EMPTY;
                } else {
                    i += 1;
                }
            }
        }
        if self.veth_len > 0 {
            swap_remove_token(&mut self.veth, &mut self.veth_len, token);
        }
        if self.bridge_len > 0 {
            swap_remove_token(&mut self.bridge, &mut self.bridge_len, token);
        }
        if self.vlan_len > 0 {
            swap_remove_token(&mut self.vlan, &mut self.vlan_len, token);
        }
        if self.tuntap_len > 0 {
            swap_remove_token(&mut self.tuntap, &mut self.tuntap_len, token);
        }
        if self.moves_len > 0 {
            let mut i = 0;
            while i < self.moves_len {
                if self.moves[i].2 == token {
                    self.moves_len -= 1;
                    self.moves[i] = self.moves[self.moves_len];
                    self.moves[self.moves_len] = (0, 0, 0);
                } else {
                    i += 1;
                }
            }
        }
    }
}

static RETIRING_IFINDICES: Mutex<RetiringIfindexTable> = Mutex::new(RetiringIfindexTable::new());

/// RAII token keeping retired virtual `ifindex` values unavailable for reuse
/// (or return namespace migration) until all Phase 2 cleanup (`net` state,
/// `kernel_core` routes, XDP attachments) finishes and this guard is dropped.
#[must_use = "keep IfindexRetireGuard alive until route and XDP cleanup finishes"]
#[derive(Debug)]
pub struct IfindexRetireGuard {
    token: u64,
}

impl IfindexRetireGuard {
    /// Inert guard that owns no retiring reservation.
    pub const EMPTY: Self = Self { token: 0 };

    pub(crate) fn new_token() -> Self {
        let token = RETIRING_IFINDICES.lock().alloc_token();
        Self { token }
    }

    #[inline]
    pub(crate) fn token(&self) -> u64 {
        self.token
    }

    #[inline]
    pub(crate) fn reserve_deleted(
        &self,
        kind: RetireKind,
        ifindex: u32,
        net_ns_id: u64,
        quota_owner: Option<u32>,
    ) {
        if self.token != 0 && ifindex != 0 {
            RETIRING_IFINDICES.lock().reserve_deleted(
                kind,
                ifindex,
                net_ns_id,
                quota_owner,
                self.token,
            );
        }
    }

    #[inline]
    pub(crate) fn try_reserve_move(&self, ns_id: u64, ifindex: u32) -> bool {
        if self.token == 0 || ifindex == 0 {
            return true;
        }
        RETIRING_IFINDICES
            .lock()
            .try_reserve_move(ns_id, ifindex, self.token)
    }
}

impl Drop for IfindexRetireGuard {
    fn drop(&mut self) {
        if self.token != 0 {
            RETIRING_IFINDICES.lock().release_token(self.token);
            self.token = 0;
        }
    }
}

#[inline]
pub(crate) fn retiring_count_for_kind(kind: RetireKind) -> usize {
    RETIRING_IFINDICES.lock().count_for_kind(kind)
}

#[inline]
pub(crate) fn retiring_count_for_kind_in_ns(kind: RetireKind, net_ns_id: u64) -> usize {
    RETIRING_IFINDICES
        .lock()
        .count_for_kind_in_ns(kind, net_ns_id)
}

#[inline]
pub(crate) fn retiring_share_counts(
    kind: RetireKind,
    additions: [Option<u32>; 2],
) -> (usize, [usize; 2]) {
    RETIRING_IFINDICES.lock().share_counts(kind, additions)
}

#[inline]
pub(crate) fn retiring_tuntap_counts(ns_id: u64) -> (usize, usize) {
    RETIRING_IFINDICES
        .lock()
        .tuntap_ns_and_non_root_counts(ns_id)
}

#[inline]
pub(crate) fn is_ifindex_retiring(ifindex: u32) -> bool {
    RETIRING_IFINDICES.lock().is_ifindex_retiring(ifindex)
}

#[inline]
pub(crate) fn is_move_retiring_in_ns(ns_id: u64, ifindex: u32) -> bool {
    RETIRING_IFINDICES
        .lock()
        .is_move_retiring_in_ns(ns_id, ifindex)
}

/// Invalidate cached interface-index references across sockets, NAT, AF_PACKET
/// sockets, and IGMP/MLD multicast tables when a virtual link is deleted or
/// leaves `net_ns_id`.
///
/// Must be called outside `VIRTUAL_IFACE_ADMIN_LOCK` and virtual-link registry
/// locks while an [`IfindexRetireGuard`] keeps `ifindex` reserved against reuse.
pub(crate) fn purge_deleted_ifindex_refs(net_ns_id: u64, ifindex: u32) {
    if ifindex == 0 {
        return;
    }
    // Purge socket-owned multicast vectors and IPv6 interface selections FIRST
    // so a later socket leave/close cannot decrement a replacement link's
    // IGMP/MLD refcount.
    socket::socket_table().purge_ifindex(net_ns_id, ifindex);
    nat::nat_purge_ifindex(net_ns_id, ifindex);
    packet_sock::purge_ifindex(net_ns_id, ifindex);
    igmp::purge_ifindex(net_ns_id, ifindex);
    mld::purge_ifindex(net_ns_id, ifindex);
}

pub use admitted::WirePacket;

pub use arp::{
    build_arp_reply, build_arp_request, build_gratuitous_arp, parse_arp, process_arp,
    serialize_arp, ArpCache, ArpEntry, ArpEntryKind, ArpError, ArpOp, ArpPacket, ArpResult,
    ArpStats, PendingFrameCounters, ARP_RX_RATE_LIMITER, ARP_TX_RATE_LIMITER, PENDING_FRAME_SLOTS,
    PENDING_FRAME_TTL_MS,
};
pub use buffer::{
    BufPool, NetBuf, NetBufFrag, NetBufFragList, RxOffload, TxOffload, ZeroCopyToken,
    MAX_NETBUF_FRAGS,
};
pub use device::{
    DeviceCaps, LinkStatus, MacAddress, NetDevice, NetError, OperatingMode, RxError, TxError,
};
pub use e1000::{decode_e1000_status, is_supported_e1000_pci_id, E1000Device};
pub use ethernet::{
    build_ethernet_frame, parse_ethernet, parse_ethernet_vlan, try_build_ethernet_frame_from_parts,
    try_build_vlan_ethernet_frame_from_parts, EthAddr, EthError, EthHeader, VlanTag, ETHERTYPE_ARP,
    ETHERTYPE_IPV4, ETHERTYPE_IPV6, ETHERTYPE_VLAN, ETH_VLAN_TAG_LEN, VLAN_ID_MAX, VLAN_ID_MIN,
};
pub use firewall::{
    firewall_create_ns, firewall_default_rules, firewall_remove_ns, log_match,
    try_firewall_table_for_ns, CtStateMask, FirewallAction, FirewallControlError, FirewallError,
    FirewallPacket, FirewallRule, FirewallRuleBuilder, FirewallStats, FirewallStatsSnapshot,
    FirewallTable, FirewallVerdict, IpCidrMatch, PortRange, MAX_FIREWALL_RULES,
};
pub use fragment::{
    cleanup_expired_fragments, fragment_cache, process_fragment, FragmentCache, FragmentDropReason,
    FragmentKey, FragmentStats, FRAG_TIMEOUT_MS, MAX_FRAGS_PER_QUEUE, MAX_PACKET_SIZE,
};
pub use gso_gro::{
    segment_tcp_v4_gso, segment_tcp_v6_gso, segment_udp_v4_gso, segment_udp_v6_gso, GroTable,
    GRO_MAX_COALESCED_BYTES, GRO_MAX_FLOWS, UDP_GSO_MAX_SEGS,
};
pub use icmp::{
    build_dest_unreachable_limited, build_echo_reply, build_time_exceeded_limited, parse_icmp,
    IcmpError, IcmpHeader, TokenBucket, ICMP_RATE_LIMITER, ICMP_TYPE_DEST_UNREACHABLE,
    ICMP_TYPE_ECHO_REPLY, ICMP_TYPE_ECHO_REQUEST, ICMP_TYPE_TIME_EXCEEDED,
};
pub use igmp::{
    build_igmp_v2_leave, build_igmp_v2_report, build_igmp_v3_report,
    cleanup_namespace as igmp_cleanup_namespace, is_member as igmp_is_member,
    join_group as igmp_join_group, joined_groups_for_ns as igmp_joined_groups_for_ns,
    leave_group as igmp_leave_group, parse_igmp, IgmpError, IgmpMessage, MulticastError,
    DEFAULT_IP_MULTICAST_TTL, IGMPV3_CHANGE_TO_EXCLUDE, IGMPV3_CHANGE_TO_INCLUDE,
    IGMPV3_MODE_IS_EXCLUDE, IGMPV3_MODE_IS_INCLUDE, IGMP_MEMBERSHIP_QUERY, IGMP_PROTO,
    IGMP_V1_MEMBERSHIP_REPORT, IGMP_V2_LEAVE_GROUP, IGMP_V2_LEN, IGMP_V2_MEMBERSHIP_REPORT,
    IGMP_V3_MEMBERSHIP_REPORT, IP_MAX_MEMBERSHIPS,
};
pub use ipv4::{
    build_ipv4_header, compute_checksum, parse_ipv4, parse_ipv4_loopback, try_build_ipv4_header,
    Ipv4Addr, Ipv4Error, Ipv4Header, Ipv4Proto,
};
pub use ipv6::{
    build_icmpv6_echo_reply, build_ipv6_header, build_ndp_neighbor_advertisement,
    build_ndp_neighbor_solicitation, compute_ipv6_upper_checksum, parse_icmpv6, parse_ipv6,
    parse_ndp_neighbor_solicitation, Icmpv6Header, Ipv6Addr, Ipv6Error, Ipv6Header,
    DEFAULT_IPV6_HOP_LIMIT, ICMPV6_TYPE_DEST_UNREACHABLE, ICMPV6_TYPE_ECHO_REPLY,
    ICMPV6_TYPE_ECHO_REQUEST, ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT,
    ICMPV6_TYPE_NEIGHBOR_SOLICITATION, IPV6_HEADER_LEN, IPV6_NEXT_ICMPV6, IPV6_NEXT_TCP,
    IPV6_NEXT_UDP,
};
pub use mld::{
    build_ipv6_hbh_router_alert_mld, build_mld_v1_done, build_mld_v1_report, build_mld_v2_report,
    cleanup_namespace_v6 as mld_cleanup_namespace_v6, ipv6_multicast_mac,
    is_member_v6 as mld_is_member_v6, is_mld_v1_compat, join_group_v6 as mld_join_group_v6,
    joined_groups_v6_for_ns_if as mld_joined_groups_v6_for_ns_if,
    leave_group_v6 as mld_leave_group_v6, note_mld_v1_querier, parse_mld, MldError, MldMessage,
    MldMulticastError, DEFAULT_IPV6_MULTICAST_HOPS, ICMPV6_TYPE_MLD_QUERY, ICMPV6_TYPE_MLD_V1_DONE,
    ICMPV6_TYPE_MLD_V1_REPORT, ICMPV6_TYPE_MLD_V2_REPORT, IPV6_ALL_MLD_V2_ROUTERS,
    IPV6_MAX_MEMBERSHIPS, MLDV2_CHANGE_TO_EXCLUDE, MLDV2_CHANGE_TO_INCLUDE, MLDV2_MODE_IS_EXCLUDE,
    MLDV2_MODE_IS_INCLUDE,
};
pub use napi::{
    napi_schedule_rx, rx_napi_scheduler, NapiPollOutcome, NapiPollScheduler, NapiRoundSummary,
    NapiStats, NapiStruct, MAX_NAPI_DEVICES, NAPI_POLL_WEIGHT, NAPI_STATE_DISABLE,
    NAPI_STATE_MISSED, NAPI_STATE_SCHED,
};
pub use qdisc::{
    fq_drain_due_horizon_waiters_v4, fq_drain_ready_tcp_v4, fq_enqueue_tcp_v4,
    fq_flow_available_slots_v4, fq_flow_available_slots_v4_for_socket, fq_flow_hash_v4,
    fq_gc_idle_flows, fq_purge_stale_device_tx, fq_purge_tcp_connection_v4, fq_tx_backpressured,
    fq_tx_next_wakeup_ns, fq_tx_resched_pending, fq_tx_stats, register_net_tx_softirq_hook,
    FqConfig, FqDequeueItem, FqEnqueueError, FqPacingQdisc, FqPacket, FqStats, FqTxTcpSegment,
    FQ_DEFAULT_FLOW_PLIMIT, FQ_DEFAULT_HORIZON_NS, FQ_DEFAULT_INITIAL_QUANTUM, FQ_DEFAULT_PLIMIT,
    FQ_DEFAULT_QUANTUM, FQ_MAX_FLOWS,
};
pub use route::{
    mask_v4_prefix, netmask_from_prefix_len, prefix_len_from_netmask, FibRcuTable, Ipv4RouteEntry,
    Ipv6RouteEntry, RouteError, RouteLookupV4, RouteLookupV6, RouteTable, DEFAULT_ETH_MTU,
    DEFAULT_LO_MTU, IFF_BROADCAST, IFF_LOOPBACK, IFF_MULTICAST, IFF_RUNNING, IFF_UP, IFINDEX_ETH0,
    IFINDEX_LO, MAX_ETH_MTU, MAX_LO_MTU, MAX_ROUTES_V4, MAX_ROUTES_V6, MIN_ETH_MTU, MIN_LO_MTU,
    RTF_GATEWAY, RTF_HOST, RTF_UP,
};
pub use socket::{
    bpf_net_hooks, register_bpf_net_hooks, BpfNetHooks, BpfPktMeta, SocketBpfFilter,
    XdpRedirectTarget, XdpVerdict, XDP_ABORTED, XDP_DROP, XDP_PASS, XDP_REDIRECT, XDP_TX,
};
pub use socket::{
    has_pending_port_uncharges_fast, register_cgroup_port_hooks, register_netns_device_hooks,
    register_socket_wait_hooks, resolve_default_ipv6_mcast_if, socket_table,
    socket_wait_hooks_realtime_ns, BindCharge, CgroupPortHooks, ConnectAbortOutcome, InetDiagEntry,
    LoopbackUdpFastError, NetNsDeviceHooks, PendingDatagram, RecvTransactionError,
    SerializedTcpPacket, SockPollReadiness, SocketArc, SocketArcAllocator, SocketDomain,
    SocketError, SocketLabel, SocketProtocol, SocketState, SocketStats, SocketTable, SocketType,
    SocketWaitHooks, TableStats, TcpConnectResult, TcpInfoSnapshot, TcpSendOutcome,
    TcpWritableWaiter, UdpRxMeta, UdpRxMetaV6, UdpV6SendOpts, WaitOutcome, WaitQueue, WaitQueueArc,
    ZeroCopyErrQueue, ZeroCopyNotification, DEFAULT_IP_TTL, LINUX_TCP_CLOSE, LINUX_TCP_ESTABLISHED,
    LINUX_TCP_LISTEN, SOCK_BUF_DEFAULT, SOCK_BUF_MAX, SOCK_BUF_MIN, ZERO_COPY_ERRQUEUE_CAP,
};
#[cfg(not(target_os = "none"))]
pub use socket::{install_socket_wait_hooks_for_test, ScopedSocketWaitHooksForTest};
pub use stack::{
    compute_l3_flow_hash_v4, compute_l3_flow_hash_v6, compute_packet_flow_hash,
    deliver_loopback_v6_chain, deliver_loopback_v6_chain_on_if,
    deliver_loopback_v6_chain_on_if_verbatim, drain_net_rx_softirq, drain_paced_tx_queue,
    drain_parked_ready, handle_timer_tick, has_local_net_rx_backlog_pending,
    mark_rx_napi_resched_pending, net_rx_softirq_stats, network_config, next_hop,
    prepare_arp_probe, process_frame, quiesce_rx_ingress_background, rebind_root_primary_device,
    rebind_root_primary_mac, register_net_rx_softirq_cpu_hook, register_net_rx_softirq_hook,
    resolve_dst_mac, resolve_ipv4_udp_egress_src, resolve_ipv6_link_local_for_if,
    restore_root_network_config, revoke_root_arp_identity, root_add_v4_route, root_add_v6_route,
    root_del_v4_route, root_del_v4_route_scoped, root_del_v4_route_scoped_excluding_eth0,
    root_del_v6_route, root_eth0_flags, root_eth0_mtu, root_list_v4_routes,
    root_list_v4_routes_excluding_eth0, root_list_v6_routes, root_lo_mtu, root_lookup_v4_route,
    root_lookup_v4_route_excluding_eth0, root_lookup_v6_route, root_remove_routes_for_ifindex,
    rps_cpu_mask, rps_select_cpu, rps_select_cpu_with_mask, rps_set_cpu_mask, rps_xps_stats,
    rx_ingress_counters, rx_ingress_net_stats, rx_ingress_poll, rx_ingress_poll_filtered,
    rx_ingress_poll_throttled, rx_ingress_pool_stats, rx_napi_resched_pending, select_source_ip,
    set_root_eth0_flags, set_root_eth0_mtu, set_root_ipv4, set_root_ipv4_and_prefix,
    set_root_lo_mtu, set_root_prefix_len, transmit_igmp_v2, transmit_ipv6_multicast_udp,
    transmit_ipv6_multicast_udp_gso, transmit_mld_report, transmit_mld_report_gen, transmit_mld_v1,
    transmit_prepared_reply, transmit_tcp_batch_opts, transmit_tcp_batch_paced_for_socket,
    transmit_tcp_batch_paced_opts, transmit_tcp_connect, transmit_tcp_connect_opts,
    transmit_tcp_paced_opts, transmit_tcp_segment, transmit_tcp_segment_opts,
    transmit_udp_datagram, transmit_udp_datagram_gso_opts, transmit_udp_datagram_gso_tos_opts,
    transmit_udp_datagram_gso_tos_opts_if, transmit_udp_datagram_opts,
    transmit_udp_datagram_tos_opts, transmit_udp_datagram_tos_opts_if, transmit_udp_multicast_opts,
    transmit_udp_multicast_tos_opts, transmit_udp_multicast_tos_opts_if, tx_net_config,
    xps_cpu_queue, xps_select_tx_queue, xps_set_cpu_queue, DropReason, NetConfigSnapshot,
    NetRxSoftirqStats, NetStats, NextHop, PreparedReply, PreparedReplyTxError, ProcessResult,
    RpsXpsStats, RxIngressCounters, RxIngressQuiesceGuard, RxPoolStats, MAX_TX_QUEUES,
    NET_RX_BACKLOG_CAPACITY, NET_RX_SOFTIRQ_BUDGET, RX_BUF_POOL_SIZE, RX_DEVICE_OUTSTANDING_CAP,
    RX_INGRESS_POLL_BUDGET,
};
pub use tcp::{
    build_tcp_segment, build_tcp_segment_with_options, calc_wscale, compute_tcp_checksum,
    decode_window, default_congestion_algorithm, encode_window, generate_isn,
    generate_syn_cookie_isn, handle_ack, handle_retransmission_timeout, initial_cwnd,
    integer_cbrt_u64, parse_tcp_header, parse_tcp_options, seq_ge, seq_gt, seq_in_window, seq_le,
    seq_lt, serialize_tcp_option, serialize_tcp_options, set_default_congestion_algorithm,
    syn_cookie_select_mss, tcp_rack_tlp_stats, try_build_tcp_segment,
    try_build_tcp_segment_with_options, try_compute_tcp_checksum, ts_ge, ts_lt,
    update_congestion_control, update_rtt, validate_cwnd_after_idle, validate_syn_cookie,
    verify_tcp_checksum, AckUpdate, BbrMode, BbrState, CongestionAction, CubicState, SynCookieData,
    TcpCongestionAlgorithm, TcpCongestionData, TcpCongestionState, TcpConnKey, TcpControlBlock,
    TcpError, TcpHeader, TcpOptionKind, TcpOptions, TcpRackTlpStats, TcpResult, TcpSegment,
    TcpState, TcpStats, TCP_CA_NAME_MAX, TCP_DEFAULT_MSS, TCP_DEFAULT_RCV_WINDOW_BYTES,
    TCP_DEFAULT_WINDOW, TCP_ETHERNET_MSS, TCP_FIN_TIMEOUT_MS, TCP_FLAG_ACK, TCP_FLAG_FIN,
    TCP_FLAG_PSH, TCP_FLAG_RST, TCP_FLAG_SYN, TCP_FLAG_URG, TCP_HEADER_MAX_LEN, TCP_HEADER_MIN_LEN,
    TCP_INITIAL_SSTHRESH, TCP_LOOPBACK_MSS, TCP_MAX_ACCEPT_BACKLOG, TCP_MAX_CWND_BYTES,
    TCP_MAX_FIN_RETRIES, TCP_MAX_RETRIES, TCP_MAX_RTO_MS, TCP_MAX_SCALED_WINDOW, TCP_MAX_SEND_SIZE,
    TCP_MAX_SYN_BACKLOG, TCP_MAX_WINDOW_SCALE, TCP_PAWS_IDLE_MS, TCP_PROTO,
    TCP_SACK_MAX_BLOCKS_WITH_TS, TCP_SYN_COOKIE_MAX_AGE_MS, TCP_SYN_COOKIE_MSS_TABLE,
    TCP_TIMESTAMP_OPT_ALIGNED_LEN, TCP_TIME_WAIT_MS,
};
pub use udp::{
    build_udp_datagram, compute_udp_checksum, parse_udp, parse_udp_header, verify_udp_checksum,
    UdpError, UdpHeader, UdpResult, UdpStats, UDP_HEADER_LEN, UDP_PROTO,
};
pub use virtio_net::VirtioNetDevice;

// ============================================================================
// Network Constants
// ============================================================================

/// Default Maximum Transmission Unit for Ethernet payloads.
pub const DEFAULT_MTU: usize = 1500;

/// Default headroom reserved for protocol headers (Ethernet + IP + TCP/UDP).
/// 14 (Ethernet) + 20 (IP) + 20 (TCP) = 54, rounded up to 64 for alignment.
pub const DEFAULT_HEADROOM: usize = 64;

/// Default tailroom reserved for trailers (checksums, padding, VLAN tags).
pub const DEFAULT_TAILROOM: usize = 64;

/// Size of the VirtIO network header prepended by virtio-net devices.
/// This header contains checksum and segmentation offload information.
pub const VIRTIO_NET_HDR_SIZE: usize = 12;

/// Ethernet header size (6 dst + 6 src + 2 ethertype).
pub const ETH_HEADER_SIZE: usize = 14;

/// Minimum Ethernet frame size (excluding FCS).
pub const ETH_MIN_FRAME_SIZE: usize = 60;

/// Maximum Ethernet frame size (excluding FCS, including header).
pub const ETH_MAX_FRAME_SIZE: usize = 1514;

/// Maximum number of network devices supported.
pub const MAX_NET_DEVICES: usize = 8;

// ============================================================================
// Network Device Registry
// ============================================================================

/// Handle type for registered network devices.
///
/// Demoted to `pub(crate)` so a transmit-capable device
/// handle can NEVER egress the `net` crate. The only sanctioned way to reach the
/// driver `transmit` is via `stack::tx_auth::AuthorizedTxDevice`, minted by the
/// namespace-gated resolver. (No out-of-crate user existed.)
/// RX-INGRESS: the only sanctioned way to reach the driver
/// `receive` is likewise `stack::rx_auth::AuthorizedRxDevice` — raw handles stay
/// confined to those two audited in-crate resolvers.
pub(crate) type NetDeviceHandle = Arc<Mutex<Box<dyn NetDevice>>>;

/// A registered network device entry.
struct RegisteredDevice {
    name: String,
    index: usize,
    device: NetDeviceHandle,
    supports_rx_replenish: bool,
}

/// A temporary RX fixture cannot unregister a physical NIC. Its lifetime is
/// bounded by the caller's background-poll quiescence guard.
#[must_use]
pub struct RxTestDevice<'a> {
    registry: &'a NetDeviceRegistry,
    index: usize,
}

impl Drop for RxTestDevice<'_> {
    fn drop(&mut self) {
        let mut devices = self.registry.devices.write();
        let pos = devices
            .iter()
            .position(|d| d.index == self.index)
            .expect("registered RX fixture disappeared");
        let removed = devices.remove(pos);
        self.registry
            .fast_count
            .store(devices.len(), Ordering::Release);
        if removed.supports_rx_replenish {
            self.registry
                .rx_replenish_count
                .fetch_sub(1, Ordering::Release);
        }
        // Dropping the driver can return buffers to the ingress pool. Never
        // nest a device or pool lock under the registry write lock.
        drop(devices);
        drop(removed);
    }
}

/// Global network device registry.
struct NetDeviceRegistry {
    devices: RwLock<Vec<RegisteredDevice>>,
    /// Permanent devices occupy the dense prefix [0, next_index). Boot
    /// fixtures borrow spare slots without consuming permanent indices.
    next_index: AtomicUsize,
    /// Lock-free mirror of `devices.len()` (safe to query with IRQs masked).
    fast_count: AtomicUsize,
    /// Lock-free count of registered devices whose `supports_rx_replenishment()`
    /// returned `true`, used by the shared RX pool to reserve a fair per-device
    /// buffer share so 3+ VirtIO NICs never starve later devices.
    rx_replenish_count: AtomicUsize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegistryAllocationPoint {
    DeviceName,
    DeviceVector,
}

impl NetDeviceRegistry {
    fn new() -> Self {
        Self {
            devices: RwLock::new(Vec::new()),
            next_index: AtomicUsize::new(0),
            fast_count: AtomicUsize::new(0),
            rx_replenish_count: AtomicUsize::new(0),
        }
    }

    fn register_handle(&self, device: NetDeviceHandle) -> Result<usize, NetError> {
        self.register_handle_with_fault(device, false, |_| false)
    }

    fn register_rx_fixture(&self, device: NetDeviceHandle) -> Result<RxTestDevice<'_>, NetError> {
        let index = self.register_handle_with_fault(device, true, |_| false)?;
        Ok(RxTestDevice {
            registry: self,
            index,
        })
    }

    /// Single implementation of registry publication, with a private fault
    /// boundary used by deterministic rollback tests. Production always passes
    /// a closure that returns false, which is inlined away.
    fn register_handle_with_fault(
        &self,
        device: NetDeviceHandle,
        rx_fixture: bool,
        mut fail_allocation: impl FnMut(RegistryAllocationPoint) -> bool,
    ) -> Result<usize, NetError> {
        let mut name = String::new();
        let supports_rx_replenish;
        {
            let guard = device.lock();
            if rx_fixture
                && (guard.dma_domain_id() != 0 || !matches!(guard.name(), "rxtest0" | "rxpool0"))
            {
                return Err(NetError::InvalidConfig);
            }
            supports_rx_replenish = guard.supports_rx_replenishment();
            if fail_allocation(RegistryAllocationPoint::DeviceName) {
                return Err(NetError::NoMemory);
            }
            name.try_reserve_exact(guard.name().len())
                .map_err(|_| NetError::NoMemory)?;
            name.push_str(guard.name());
        }

        let mut devices = self.devices.write();

        if devices.len() >= MAX_NET_DEVICES {
            return Err(NetError::InvalidState);
        }

        if devices.iter().any(|d| d.name == name) {
            return Err(NetError::InvalidConfig);
        }

        if fail_allocation(RegistryAllocationPoint::DeviceVector) {
            return Err(NetError::NoMemory);
        }
        devices.try_reserve(1).map_err(|_| NetError::NoMemory)?;

        let next = self.next_index.load(Ordering::Relaxed);
        let index = if rx_fixture {
            // Fixtures may be dropped in either order. Never renumber an
            // existing device or let repeated suites exhaust the index space.
            (next..MAX_NET_DEVICES)
                .find(|i| devices.iter().all(|d| d.index != *i))
                .ok_or(NetError::InvalidState)?
        } else {
            // Physical discovery must finish before scoped self-tests.
            if next != devices.len() {
                return Err(NetError::InvalidState);
            }
            self.next_index.fetch_add(1, Ordering::SeqCst)
        };

        devices.push(RegisteredDevice {
            name,
            index,
            device,
            supports_rx_replenish,
        });
        self.fast_count.store(devices.len(), Ordering::Release);
        if supports_rx_replenish {
            let cur = self.rx_replenish_count.load(Ordering::Relaxed);
            self.rx_replenish_count
                .store(cur.saturating_add(1), Ordering::Release);
        }

        Ok(index)
    }

    /// Resolve a device together with its stable
    /// registry index in ONE read-lock critical section, so ownership gating
    /// checks the SAME device object the caller will transmit on (no
    /// name→handle / name→index split-lookup drift).
    fn get_by_name_with_index(&self, name: &str) -> Option<(NetDeviceHandle, usize)> {
        let devices = self.devices.read();
        devices
            .iter()
            .find(|d| d.name == name)
            .map(|d| (d.device.clone(), d.index))
    }

    /// Resolve a device by its stable registry index in ONE read-lock critical
    /// section for `tx_auth::resolve_authorized_tx_device` multi-NIC fallback.
    fn get_by_index(&self, index: usize) -> Option<(NetDeviceHandle, usize)> {
        let devices = self.devices.read();
        devices
            .iter()
            .find(|d| d.index == index)
            .map(|d| (d.device.clone(), d.index))
    }

    fn link_snapshot(&self, index: usize) -> Option<(MacAddress, DeviceStats)> {
        let handle = self.get_by_index(index)?.0;
        let device = handle.lock();
        Some((
            device.mac_address(),
            DeviceStats {
                rx_bytes: device.rx_bytes(),
                rx_packets: device.rx_packets(),
                rx_errors: device.rx_errors(),
                rx_dropped: device.rx_dropped(),
                tx_bytes: device.tx_bytes(),
                tx_packets: device.tx_packets(),
                tx_errors: device.tx_errors(),
            },
        ))
    }

    /// RX-INGRESS: snapshot every registered device handle in
    /// ONE read-lock critical section. Preserve stable indices even when a
    /// fixture leaves a hole. Release the registry lock before taking any
    /// per-device mutex. Root `network_config()` re-enters this registry
    /// for its lazy MAC autodetect.
    /// Heap-free: registration is capped at `MAX_NET_DEVICES`, so a fixed array
    /// suffices and the poll path allocates nothing.
    fn snapshot_handles(&self) -> ([Option<NetDeviceHandle>; MAX_NET_DEVICES], usize) {
        let devices = self.devices.read();
        let mut out: [Option<NetDeviceHandle>; MAX_NET_DEVICES] = [const { None }; MAX_NET_DEVICES];
        let mut count = 0;
        for entry in devices.iter().take(MAX_NET_DEVICES) {
            out[entry.index] = Some(entry.device.clone());
            count += 1;
        }
        (out, count)
    }

    fn count(&self) -> usize {
        self.devices.read().len()
    }

    fn list(&self) -> Vec<String> {
        let devices = self.devices.read();
        devices.iter().map(|d| d.name.clone()).collect()
    }

    /// Wait for any in-flight `NetDevice::transmit` call holding `device_idx`'s
    /// per-device mutex to finish and flush any pre-move completed/ready RX
    /// frames once for the newly published ownership generation, without ever
    /// exposing `NetDeviceHandle` outside the `net` crate.
    fn quiesce_device_lock(&self, device_idx: usize) {
        let handle = {
            let devices = self.devices.read();
            devices
                .iter()
                .find(|d| d.index == device_idx)
                .map(|d| d.device.clone())
        };
        if let Some(handle) = handle {
            let owner_snap = u32::try_from(device_idx)
                .ok()
                .and_then(crate::socket::netns_device_ownership);
            let mut device = handle.lock();
            if let Some((owner_ns_id, owner_gen)) = owner_snap {
                let dma_domain = device.dma_domain_id();
                let _ = crate::stack::flush_rx_boundary_under_device_lock(
                    &mut **device,
                    device_idx,
                    owner_ns_id,
                    owner_gen,
                    crate::stack::rx_ingress_pool_if_ready_for_device(device_idx, dma_domain),
                );
            }
        }
    }
}

static NET_REGISTRY: Once<NetDeviceRegistry> = Once::new();

#[inline]
fn registry() -> &'static NetDeviceRegistry {
    NET_REGISTRY.call_once(NetDeviceRegistry::new)
}

fn device_handle<D: NetDevice + 'static>(device: D) -> Result<NetDeviceHandle, NetError> {
    let boxed: Box<dyn NetDevice> = Box::try_new(device).map_err(|_| NetError::NoMemory)?;
    Arc::try_new(Mutex::new(boxed)).map_err(|_| NetError::NoMemory)
}

/// Register a network device in the global registry.
pub fn register_device<D: NetDevice + 'static>(device: D) -> Result<usize, NetError> {
    registry().register_handle(device_handle(device)?)
}

/// Register a domain-zero synthetic RX device until the returned guard
/// drops. The boot runner is the only explicit poller during this scope.
pub fn register_rx_test_device<D: NetDevice + 'static>(
    _quiesced: &RxIngressQuiesceGuard,
    device: D,
) -> Result<RxTestDevice<'_>, NetError> {
    registry().register_rx_fixture(device_handle(device)?)
}

/// Resolve (handle, stable index) for the SOLE sanctioned
/// consumer — `stack::tx_auth::resolve_authorized_tx_device`. Demoted to
/// `pub(crate)` and contract-pinned: a transmit-capable handle may egress the
/// registry ONLY into that resolver (or the tx_auth host tests). Adding any other
/// NON-TEST caller re-opens the ungated-TX bypass this closes — treat as a
/// security regression (grep gate: exactly one non-test caller). The RX side has
/// its OWN sibling seam below (`rx_device_handles`) with its own one-caller gate;
/// do NOT widen this one for ingress.
pub(crate) fn get_device_with_index(name: &str) -> Option<(NetDeviceHandle, usize)> {
    registry().get_by_name_with_index(name)
}

/// Resolve (handle, stable index) by index for the SOLE sanctioned consumer —
/// `stack::tx_auth::resolve_authorized_tx_device` (multi-NIC fallback when a
/// namespace owns a non-`eth0` physical device). Contract-pinned identically to
/// [`get_device_with_index`]: adding any other non-test caller re-opens the
/// ungated-TX bypass.
pub(crate) fn get_device_by_index_for_tx(index: usize) -> Option<(NetDeviceHandle, usize)> {
    registry().get_by_index(index)
}

/// RX-INGRESS: snapshot ALL registered device handles for the
/// SOLE sanctioned consumer — `stack::rx_auth::resolve_rx_devices`. Contract-pinned
/// exactly like `get_device_with_index` above: a device handle may egress the
/// registry ONLY into the rx_auth resolver, which wraps it in a poll-scoped
/// receive-only capability. Adding any other NON-TEST caller re-opens the
/// raw-device-handle bypass the tx_auth/rx_auth split closes — treat as a
/// security regression (grep gate: exactly one non-test caller).
pub(crate) fn rx_device_handles() -> ([Option<NetDeviceHandle>; MAX_NET_DEVICES], usize) {
    registry().snapshot_handles()
}

/// Lock-free count of registered devices that support shared RX pool replenishment.
pub(crate) fn rx_replenishing_device_count() -> usize {
    registry().rx_replenish_count.load(Ordering::Acquire)
}

/// metadata-only MAC accessor. Returns the device MAC
/// WITHOUT handing out a transmit-capable handle (transmit authority and metadata
/// reads are now distinct capabilities). The registry read-lock is released before
/// the per-device Mutex is taken (never nested).
pub(crate) fn device_mac(name: &str) -> Option<[u8; 6]> {
    let handle = registry().get_by_name_with_index(name)?.0;
    let mac = handle.lock().mac_address();
    Some(mac)
}

/// Metadata-only MAC accessor by stable registry index.
///
/// Follows the exact same lock discipline as [`device_mac`] (drops registry read
/// lock before acquiring the per-device mutex) and never exposes a transmit-capable
/// handle outside the `net` crate.
pub fn device_mac_by_index(device_idx: usize) -> Option<[u8; 6]> {
    let handle = registry().get_by_index(device_idx)?.0;
    let mac = handle.lock().mac_address();
    Some(mac)
}

/// Interface counters available to /proc/net/dev. Unsupported counters are zero.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DeviceStats {
    pub rx_bytes: u64,
    pub rx_packets: u64,
    pub rx_errors: u64,
    pub rx_dropped: u64,
    pub tx_bytes: u64,
    pub tx_packets: u64,
    pub tx_errors: u64,
}

/// Copy MAC and counters under one device lock after releasing the registry
/// lock. Callers exposing these values must verify namespace ownership.
pub fn device_link_by_index(device_idx: usize) -> Option<(MacAddress, DeviceStats)> {
    registry().link_snapshot(device_idx)
}

/// metadata-only stable-registry-index accessor. The
/// index is an EPHEMERAL IDENTIFIER for diagnostics/tests (it is what the
/// per-namespace ownership sets key on), NOT a capability: holding an index
/// grants no transmit authority — the tx_auth resolver re-derives (handle,
/// index) in one registry critical section and performs the ownership check
/// itself.
pub fn device_index(name: &str) -> Option<usize> {
    registry()
        .get_by_name_with_index(name)
        .map(|(_, index)| index)
}

/// Synchronize with any in-flight driver `transmit()` call on `device_idx`.
///
/// Called by `net_namespace::move_device` AFTER atomically publishing the new
/// `(owner_ns_id, generation)` and releasing `DEVICE_OWNERSHIP_LOCK`:
/// - Any TX that passed the sink ownership check before the move finishes while
///   holding the per-device mutex, and this barrier waits for it to exit.
/// - Any TX minted before the move that has not yet taken the per-device mutex
///   will acquire it after the generation bump and fail closed with
///   `TxError::FirewallDenied`.
///
/// Never exposes a raw `NetDeviceHandle` outside the `net` crate.
pub fn quiesce_device_tx(device_idx: usize) {
    registry().quiesce_device_lock(device_idx);
    let current_owner = crate::socket::netns_device_ownership(device_idx as u32);
    let _ = crate::qdisc::fq_purge_stale_device_tx(device_idx as u32, current_owner);
}

/// One coherent TX-side stats snapshot of a registered device (numbers only,
/// never a handle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceTxStats {
    /// Packets whose transmission COMPLETED (drivers increment this at
    /// descriptor reclaim, not at enqueue).
    pub tx_packets: u64,
    /// Driver-reported TX errors.
    pub tx_errors: u64,
    /// Free TX descriptor slots, in whole-packet units.
    pub tx_queue_space: usize,
}

/// metadata-only TX-stats accessor for diagnostics and
/// the `net_ns_tx_isolation` boot test.
///
/// Lock contract: clones the device Arc under the registry read lock, RELEASES
/// it, then takes the per-device Mutex for ONE coherent three-field snapshot
/// (registry and device locks are never nested). Callers must not hold locks
/// that rank below the per-device (Level-8) lock.
pub fn device_tx_stats(name: &str) -> Option<DeviceTxStats> {
    let handle = registry().get_by_name_with_index(name)?.0;
    let device = handle.lock();
    Some(DeviceTxStats {
        tx_packets: device.tx_packets(),
        tx_errors: device.tx_errors(),
        tx_queue_space: device.tx_queue_space(),
    })
}

/// Get the number of registered devices.
pub fn device_count() -> usize {
    registry().count()
}

/// Lock-free check whether at least one network device has been registered.
#[inline]
pub fn has_registered_devices_lockfree() -> bool {
    NET_REGISTRY
        .get()
        .is_some_and(|r| r.fast_count.load(Ordering::Acquire) > 0)
}

/// List names of all registered network devices.
pub fn list_devices() -> Vec<String> {
    registry().list()
}

// ============================================================================
// MMIO Mapping for PCI Devices
// ============================================================================

/// Base virtual address for network MMIO regions.
/// Uses a separate range from block driver to avoid conflicts.
const NET_MMIO_VIRT_BASE: u64 = 0xffff_ffff_5000_0000;
// LEAD-KSTACK-WINDOW-1: fixed windows stay above the kernel-stack region.
const _: () = assert!(NET_MMIO_VIRT_BASE >= mm::KSTACK_REGION_END);

/// Maximum size of the network MMIO virtual address region (64 MB).
const NET_MMIO_VIRT_SIZE: u64 = 64 * 1024 * 1024;

/// Serialized bump allocator. Holding this lock through device probe makes a
/// failed reservation rewindable without racing a later device allocation.
static NET_MMIO_OFFSET: Mutex<u64> = Mutex::new(0);

#[derive(Clone, Copy, Debug, Default)]
struct MmioPageWindow {
    phys: u64,
    len: usize,
}

struct PciMmioMapping {
    allocator: Option<spin::MutexGuard<'static, u64>>,
    reservation_start: u64,
    phys_anchor: u64,
    virt_anchor: u64,
    windows: [MmioPageWindow; 4],
    window_count: usize,
    virt_offset: u64,
    committed: bool,
    #[cfg(test)]
    lifecycle_log: Option<Arc<Mutex<Vec<&'static str>>>>,
}

impl PciMmioMapping {
    fn commit(mut self) {
        self.committed = true;
        drop(self.allocator.take());
        #[cfg(test)]
        self.record_lifecycle("mapping-commit");
    }

    /// Preserve VA/PTE ownership for hardware whose DMA quiescence is not
    /// proven, while releasing allocator serialization for later devices.
    fn quarantine(mut self) {
        self.committed = true;
        drop(self.allocator.take());
        #[cfg(test)]
        self.record_lifecycle("mapping-quarantine");
    }

    #[cfg(test)]
    fn record_lifecycle(&self, event: &'static str) {
        if let Some(log) = &self.lifecycle_log {
            log.lock().push(event);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnpublishedRollbackProof {
    reset_acked: bool,
    contained: bool,
}

impl UnpublishedRollbackProof {
    #[inline]
    const fn ownership_can_be_released(self) -> bool {
        self.reset_acked && self.contained
    }
}

/// Ready PCI device not yet published in the global registry. Drop is the sole
/// rollback authority: it proves reset + command-bit containment before freeing
/// DMA or unmapping MMIO, otherwise quarantines both owners.
struct ProbedPciNetDevice {
    slot: pci::PciSlot,
    device: Option<NetDeviceHandle>,
    mapping: Option<PciMmioMapping>,
    #[cfg(test)]
    containment_hook: Option<Arc<dyn Fn(&pci::PciSlot) -> bool + Send + Sync>>,
}

impl ProbedPciNetDevice {
    fn new(slot: pci::PciSlot, device: NetDeviceHandle, mapping: PciMmioMapping) -> Self {
        Self {
            slot,
            device: Some(device),
            mapping: Some(mapping),
            #[cfg(test)]
            containment_hook: None,
        }
    }

    fn handle(&self) -> NetDeviceHandle {
        Arc::clone(self.device.as_ref().expect("probed net device committed"))
    }

    fn commit(mut self) {
        if let Some(mapping) = self.mapping.take() {
            mapping.commit();
        }
        drop(
            self.device
                .take()
                .expect("probed net device committed twice"),
        );
    }

    #[cfg(test)]
    fn with_containment_hook(
        mut self,
        hook: Arc<dyn Fn(&pci::PciSlot) -> bool + Send + Sync>,
    ) -> Self {
        self.containment_hook = Some(hook);
        self
    }

    #[inline]
    fn contain_pci_command(&self) -> bool {
        #[cfg(test)]
        if let Some(hook) = &self.containment_hook {
            return hook(&self.slot);
        }
        pci::try_disable_memory_and_bus_master(&self.slot)
    }

    /// Consume every unpublished owner according to the reset/readback proof.
    /// The safe path drops the device before MMIO is unmapped. Either failed
    /// proof quarantines both owners and releases only allocator serialization.
    fn rollback_owners(&mut self) -> Option<UnpublishedRollbackProof> {
        let device = self.device.take()?;
        assert!(
            self.mapping.is_some(),
            "RF186-4: unpublished PCI device lost its MMIO rollback owner"
        );

        let reset_acked = device.lock().rollback_unpublished();
        let contained = self.contain_pci_command();
        let proof = UnpublishedRollbackProof {
            reset_acked,
            contained,
        };

        if proof.ownership_can_be_released() {
            // The final DMA owner must die before its register mapping is
            // removed. This ordering is explicit rather than relying on field
            // drop order after `Drop::drop` returns.
            drop(device);
            drop(
                self.mapping
                    .take()
                    .expect("unpublished PCI device MMIO rollback owner"),
            );
            let _ = iommu::detach_device(iommu::PciDeviceId::from_bdf(
                self.slot.bus,
                self.slot.device,
                self.slot.function,
            ));
        } else {
            // Losing either proof forbids releasing DMA-backed ownership or
            // unmapping registers. Keep both alive, but never retain the global
            // MMIO allocator mutex while a device is quarantined.
            core::mem::forget(device);
            self.mapping
                .take()
                .expect("unpublished PCI device MMIO quarantine owner")
                .quarantine();
        }

        Some(proof)
    }
}

impl Drop for ProbedPciNetDevice {
    fn drop(&mut self) {
        let Some(proof) = self.rollback_owners() else {
            return;
        };
        if proof.ownership_can_be_released() {
            return;
        }
        // The forced kernel logger performs VGA/serial I/O that
        // is valid in the kernel but faults in the hosted `cargo test`
        // process before `catch_unwind` can observe the fail-stop panic.
        // Suppress only that diagnostic in the crate's host-test build; real
        // kernel builds retain the log, and quarantine plus panic semantics
        // remain identical in every build.
        #[cfg(not(test))]
        klog_force!(
            "RF186-4: pci-net {:02x}:{:02x}.{} rollback reset_acked={} contained={}; quarantined device and MMIO ownership",
            self.slot.bus,
            self.slot.device,
            self.slot.function,
            proof.reset_acked,
            proof.contained
        );
        if !proof.contained {
            panic!("RF186-4: PCI network device refused MSE/BME containment");
        }
    }
}

/// Registry insertion is the final fallible publication step. Returning an
/// error drops the still-armed probe guard; success immediately disarms it.
fn publish_probed_pci_device(
    registry: &NetDeviceRegistry,
    probed: ProbedPciNetDevice,
) -> Result<usize, NetError> {
    publish_probed_pci_device_with_fault(registry, probed, |_| false)
}

fn publish_probed_pci_device_with_fault(
    registry: &NetDeviceRegistry,
    probed: ProbedPciNetDevice,
    fail_allocation: impl FnMut(RegistryAllocationPoint) -> bool,
) -> Result<usize, NetError> {
    let index = registry.register_handle_with_fault(probed.handle(), false, fail_allocation)?;
    probed.commit();
    Ok(index)
}

fn rollback_inactive_pci_mapping(slot: &pci::PciSlot, mapping: PciMmioMapping) {
    if pci::try_disable_memory_and_bus_master(slot) {
        let _ = iommu::detach_device(iommu::PciDeviceId::from_bdf(
            slot.bus,
            slot.device,
            slot.function,
        ));
        drop(mapping);
        return;
    }
    mapping.quarantine();
    panic!(
        "RF186-4: inactive PCI network probe refused MSE/BME containment at {:02x}:{:02x}.{}",
        slot.bus, slot.device, slot.function
    );
}

impl Drop for PciMmioMapping {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut frame_allocator = mm::FrameAllocator::new();
        for window in self.windows[..self.window_count].iter().rev() {
            let virt = self
                .virt_anchor
                .checked_add(window.phys - self.phys_anchor)
                .expect("validated virtio-net MMIO reservation overflowed");
            unsafe {
                mm::unmap_mmio(VirtAddr::new(virt), window.len, &mut frame_allocator)
                    .unwrap_or_else(|_| panic!("RF186-4: virtio-net MMIO rollback failed"));
            }
        }
        if let Some(mut offset) = self.allocator.take() {
            *offset = self.reservation_start;
            drop(offset);
        }
        #[cfg(test)]
        self.record_lifecycle("mapping-release");
    }
}

fn merged_mmio_windows(
    addrs: &virtio::VirtioPciAddrs,
) -> Result<([MmioPageWindow; 4], usize), NetError> {
    let declared = [addrs.common_cfg, addrs.notify, addrs.isr, addrs.device_cfg];
    let mut pages = [MmioPageWindow::default(); 4];
    let mut count = 0usize;
    for authority in declared {
        if !authority.is_present() {
            continue;
        }
        let (page_start, page_len) = authority.page_cover().ok_or(NetError::NotSupported)?;
        mm::checked_physical_range(page_start, page_len).ok_or(NetError::NotSupported)?;
        let page_len = usize::try_from(page_len)
            .ok()
            .filter(|value| *value != 0)
            .ok_or(NetError::NotSupported)?;
        pages[count] = MmioPageWindow {
            phys: page_start,
            len: page_len,
        };
        count += 1;
    }
    if count == 0 {
        return Err(NetError::NotSupported);
    }
    for left in 0..count {
        for right in (left + 1)..count {
            if pages[right].phys < pages[left].phys {
                pages.swap(left, right);
            }
        }
    }
    let mut merged = [MmioPageWindow::default(); 4];
    let mut merged_count = 0usize;
    for window in pages[..count].iter().copied() {
        if merged_count != 0 {
            let previous = &mut merged[merged_count - 1];
            let previous_end = previous
                .phys
                .checked_add(previous.len as u64)
                .ok_or(NetError::NotSupported)?;
            if window.phys <= previous_end {
                let window_end = window
                    .phys
                    .checked_add(window.len as u64)
                    .ok_or(NetError::NotSupported)?;
                previous.len = usize::try_from(previous_end.max(window_end) - previous.phys)
                    .map_err(|_| NetError::NotSupported)?;
                continue;
            }
        }
        merged[merged_count] = window;
        merged_count += 1;
    }
    Ok((merged, merged_count))
}

/// Map only pages intersecting validated capability windows. The virtual span
/// preserves one uniform physical-to-virtual offset, but physical holes between
/// BAR windows remain unmapped.
unsafe fn map_virtio_pci_regions(
    addrs: &virtio::VirtioPciAddrs,
) -> Result<PciMmioMapping, NetError> {
    let (windows, window_count) = merged_mmio_windows(addrs)?;
    let phys_anchor = windows[0].phys;
    let last = windows[window_count - 1];
    let span_end = last
        .phys
        .checked_add(last.len as u64)
        .ok_or(NetError::NotSupported)?;
    let span = span_end
        .checked_sub(phys_anchor)
        .ok_or(NetError::NotSupported)?;
    let allocator = NET_MMIO_OFFSET.lock();
    let reservation_start = *allocator;
    let reservation_end = reservation_start
        .checked_add(span)
        .filter(|end| *end <= NET_MMIO_VIRT_SIZE)
        .ok_or(NetError::IoError)?;
    let virt_anchor = NET_MMIO_VIRT_BASE
        .checked_add(reservation_start)
        .ok_or(NetError::IoError)?;
    NET_MMIO_VIRT_BASE
        .checked_add(reservation_end)
        .ok_or(NetError::IoError)?;
    let virt_offset = virt_anchor
        .checked_sub(phys_anchor)
        .ok_or(NetError::NotSupported)?;
    let mut transaction = PciMmioMapping {
        allocator: Some(allocator),
        reservation_start,
        phys_anchor,
        virt_anchor,
        windows,
        window_count: 0,
        virt_offset,
        committed: false,
        #[cfg(test)]
        lifecycle_log: None,
    };
    let mut frame_allocator = mm::FrameAllocator::new();
    for window in windows[..window_count].iter().copied() {
        let virt = virt_anchor
            .checked_add(window.phys - phys_anchor)
            .ok_or(NetError::IoError)?;
        let phys = PhysAddr::try_new(window.phys).map_err(|_| NetError::IoError)?;
        let last_phys = window
            .phys
            .checked_add(window.len.saturating_sub(1) as u64)
            .ok_or(NetError::IoError)?;
        PhysAddr::try_new(last_phys).map_err(|_| NetError::IoError)?;
        mm::map_mmio(VirtAddr::new(virt), phys, window.len, &mut frame_allocator).map_err(
            |error| {
                klog!(Error, "      [NET MMIO] mapping failed: {:?}", error);
                NetError::IoError
            },
        )?;
        transaction.windows[transaction.window_count] = window;
        transaction.window_count += 1;
    }
    **transaction
        .allocator
        .as_mut()
        .expect("MMIO allocator guard") = reservation_end;
    Ok(transaction)
}

/// Map a single page-aligned PCI BAR MMIO window (e.g., Intel `e1000` BAR0)
/// inside the dedicated network MMIO virtual address range with RAII rollback.
unsafe fn map_single_pci_bar(phys: u64, len: usize) -> Result<PciMmioMapping, NetError> {
    if phys == 0 || len == 0 || (phys & 0xFFF) != 0 || (len & 0xFFF) != 0 {
        return Err(NetError::InvalidConfig);
    }
    let span = len as u64;
    let allocator = NET_MMIO_OFFSET.lock();
    let reservation_start = *allocator;
    let reservation_end = reservation_start
        .checked_add(span)
        .filter(|end| *end <= NET_MMIO_VIRT_SIZE)
        .ok_or(NetError::IoError)?;
    let virt_anchor = NET_MMIO_VIRT_BASE
        .checked_add(reservation_start)
        .ok_or(NetError::IoError)?;
    NET_MMIO_VIRT_BASE
        .checked_add(reservation_end)
        .ok_or(NetError::IoError)?;
    let virt_offset = virt_anchor.wrapping_sub(phys);
    let mut windows = [MmioPageWindow::default(); 4];
    windows[0] = MmioPageWindow { phys, len };
    let mut transaction = PciMmioMapping {
        allocator: Some(allocator),
        reservation_start,
        phys_anchor: phys,
        virt_anchor,
        windows,
        window_count: 0,
        virt_offset,
        committed: false,
        #[cfg(test)]
        lifecycle_log: None,
    };
    let mut frame_allocator = mm::FrameAllocator::new();
    let phys_addr = PhysAddr::try_new(phys).map_err(|_| NetError::IoError)?;
    let last_phys = phys
        .checked_add(len.saturating_sub(1) as u64)
        .ok_or(NetError::IoError)?;
    PhysAddr::try_new(last_phys).map_err(|_| NetError::IoError)?;
    mm::map_mmio(
        VirtAddr::new(virt_anchor),
        phys_addr,
        len,
        &mut frame_allocator,
    )
    .map_err(|error| {
        klog!(Error, "      [NET MMIO] BAR mapping failed: {:?}", error);
        NetError::IoError
    })?;
    transaction.window_count = 1;
    **transaction
        .allocator
        .as_mut()
        .expect("MMIO allocator guard") = reservation_end;
    Ok(transaction)
}

// ============================================================================
// PCI MSI-X Hooks (registered by kernel main before net::init)
// ============================================================================

/// Platform hooks allowing `net::init` to arm PCI MSI-X interrupts for
/// VirtIO-Net devices without coupling the `net` crate to `block::pcie`.
#[derive(Clone, Copy)]
pub struct NetPciMsiHooks {
    /// Pre-probe any separate MSI-X table BAR BEFORE MSE/BME are enabled.
    pub preprobe: fn(bus: u8, dev: u8, func: u8),
    /// Enable PCI MSI-X vector 0 for `(bus, dev, func)` AFTER MSE is enabled,
    /// returning `true` if MSI-X entry 0 is armed and ready.
    pub enable: fn(bus: u8, dev: u8, func: u8) -> bool,
    /// Disarm/release any uncommitted MSI-X allocation on probe rollback.
    pub rollback: fn(bus: u8, dev: u8, func: u8),
    /// Commit the MSI-X allocation once device publication succeeds.
    pub commit: fn(bus: u8, dev: u8, func: u8),
}

static NET_PCI_MSI_HOOKS: spin::Once<NetPciMsiHooks> = spin::Once::new();

/// Register PCI MSI-X setup hooks for network devices (called once at boot).
pub fn register_pci_msi_hooks(hooks: NetPciMsiHooks) {
    NET_PCI_MSI_HOOKS.call_once(|| hooks);
}

// ============================================================================
// Initialization
// ============================================================================

/// Initialize the network subsystem.
///
/// This probes for network devices (currently virtio-net via PCI) and
/// registers them in the global device registry.
///
/// Returns the number of devices successfully initialized.
pub fn init(iommu_required: bool) -> usize {
    let _ = admitted::init_admitted_hash_seed();
    klog_always!("  Network subsystem initialized");
    klog_always!("      Probing for network devices...");

    let mut registered = 0;

    // Probe PCI for virtio-net devices (R171-G5-01-C: iommu_required => Secure
    // refuses bus-master for a device that cannot be IOMMU-isolated).
    let pci_devices = pci::probe_virtio_net(iommu_required);

    if pci_devices.is_empty() {
        klog_always!("      No virtio-net devices found");
    } else {
        for pci_dev in pci_devices.iter() {
            let name = alloc::format!("eth{}", registered);

            // Map the MMIO regions for this device.
            // After security hardening, identity mapping is read-only,
            // so we must create explicit writable mappings.
            let mapping = match unsafe { map_virtio_pci_regions(&pci_dev.addrs) } {
                Ok(mapping) => mapping,
                Err(e) => {
                    // Disable bus mastering on MMIO mapping failure
                    if pci::try_disable_memory_and_bus_master(&pci_dev.slot) {
                        let _ = iommu::detach_device(iommu::PciDeviceId::from_bdf(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        ));
                    }
                    klog!(Error,
                        "      ! MMIO mapping failed for {:02x}:{:02x}.{}: {:?} (bus master disabled)",
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                        e
                    );
                    continue;
                }
            };

            if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                (msi_hooks.preprobe)(pci_dev.slot.bus, pci_dev.slot.device, pci_dev.slot.function);
            }

            if !pci::enable_memory_space(&pci_dev.slot) {
                if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                    (msi_hooks.rollback)(
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                    );
                }
                rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                klog!(Error, "      ! virtio-net MSE activation failed");
                continue;
            }

            let virt_offset = mapping.virt_offset;
            let device = match unsafe {
                VirtioNetDevice::probe_pci(pci_dev.addrs, virt_offset, pci_dev.dma_domain, &name)
            } {
                Ok(device) => device,
                Err(e) => {
                    if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                        (msi_hooks.rollback)(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        );
                    }
                    rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                    klog!(Error,
                        "      ! virtio-net probe @ {:02x}:{:02x}.{} failed: {:?} (MSE/BME disabled)",
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                        e
                    );
                    continue;
                }
            };

            let boxed: Box<dyn NetDevice> = match Box::try_new(device) {
                Ok(device) => device,
                Err(_) => {
                    if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                        (msi_hooks.rollback)(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        );
                    }
                    rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                    klog!(Error, "      ! virtio-net owner allocation failed");
                    continue;
                }
            };
            let handle = match Arc::try_new(Mutex::new(boxed)) {
                Ok(handle) => handle,
                Err(_) => {
                    if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                        (msi_hooks.rollback)(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        );
                    }
                    rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                    klog!(Error, "      ! virtio-net shared owner allocation failed");
                    continue;
                }
            };
            let probed = ProbedPciNetDevice::new(pci_dev.slot, handle, mapping);

            if !pci::enable_bus_master(&pci_dev.slot) {
                if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                    (msi_hooks.rollback)(
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                    );
                }
                drop(probed);
                klog!(Error, "      ! virtio-net BME activation failed");
                continue;
            }
            let mut msi_armed = false;
            if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                if (msi_hooks.enable)(pci_dev.slot.bus, pci_dev.slot.device, pci_dev.slot.function)
                {
                    let accepted = unsafe { probed.handle().lock().configure_rx_msix_vector(0) };
                    if accepted {
                        msi_armed = true;
                    } else {
                        (msi_hooks.rollback)(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        );
                    }
                }
            }
            let activation = unsafe { probed.handle().lock().activate_unpublished() };
            if let Err(error) = activation {
                if msi_armed {
                    if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                        (msi_hooks.rollback)(
                            pci_dev.slot.bus,
                            pci_dev.slot.device,
                            pci_dev.slot.function,
                        );
                    }
                }
                drop(probed);
                klog!(Error, "      ! virtio-net DRIVER_OK failed: {:?}", error);
                continue;
            }

            let (mac, link) = {
                let device = probed.handle();
                let device = device.lock();
                (device.mac_address(), device.link_status())
            };
            match publish_probed_pci_device(registry(), probed) {
                Ok(_) => {
                    if msi_armed {
                        if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                            (msi_hooks.commit)(
                                pci_dev.slot.bus,
                                pci_dev.slot.device,
                                pci_dev.slot.function,
                            );
                        }
                    }
                    klog!(Info,
                        "      ✓ {} @ {:02x}:{:02x}.{} MAC={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} link={} rx_irq={}",
                        name,
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
                        if link.up { "up" } else { "down" },
                        if msi_armed { "msi-x" } else { "poll" }
                    );
                    registered += 1;
                }
                Err(e) => {
                    if msi_armed {
                        if let Some(msi_hooks) = NET_PCI_MSI_HOOKS.get() {
                            (msi_hooks.rollback)(
                                pci_dev.slot.bus,
                                pci_dev.slot.device,
                                pci_dev.slot.function,
                            );
                        }
                    }
                    klog!(
                        Error,
                        "      ! Failed to register {}: {:?} (device rolled back or quarantined)",
                        name,
                        e
                    );
                }
            }
        }
    }

    // Probe PCI for Intel e1000 / 82540EM Gigabit Ethernet controllers.
    let e1000_devices = pci::probe_e1000(iommu_required);
    for pci_dev in e1000_devices.iter() {
        let name = alloc::format!("eth{}", registered);
        let mapping = match unsafe { map_single_pci_bar(pci_dev.mmio_base, pci_dev.mmio_len) } {
            Ok(mapping) => mapping,
            Err(e) => {
                if pci::try_disable_memory_and_bus_master(&pci_dev.slot) {
                    let _ = iommu::detach_device(iommu::PciDeviceId::from_bdf(
                        pci_dev.slot.bus,
                        pci_dev.slot.device,
                        pci_dev.slot.function,
                    ));
                }
                klog!(
                    Error,
                    "      ! e1000 MMIO mapping failed for {:02x}:{:02x}.{}: {:?}",
                    pci_dev.slot.bus,
                    pci_dev.slot.device,
                    pci_dev.slot.function,
                    e
                );
                continue;
            }
        };
        if !pci::enable_memory_space(&pci_dev.slot) {
            rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
            klog!(Error, "      ! e1000 MSE activation failed");
            continue;
        }
        let mmio_virt = mapping.virt_anchor;
        let device = match unsafe {
            E1000Device::probe_pci(
                mmio_virt,
                pci_dev.mmio_len,
                pci_dev.device_id,
                pci_dev.dma_domain,
                &name,
            )
        } {
            Ok(device) => device,
            Err(e) => {
                rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                klog!(
                    Error,
                    "      ! e1000 probe @ {:02x}:{:02x}.{} failed: {:?}",
                    pci_dev.slot.bus,
                    pci_dev.slot.device,
                    pci_dev.slot.function,
                    e
                );
                continue;
            }
        };
        let boxed: Box<dyn NetDevice> = match Box::try_new(device) {
            Ok(device) => device,
            Err(_) => {
                rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                klog!(Error, "      ! e1000 owner allocation failed");
                continue;
            }
        };
        let handle = match Arc::try_new(Mutex::new(boxed)) {
            Ok(handle) => handle,
            Err(_) => {
                rollback_inactive_pci_mapping(&pci_dev.slot, mapping);
                klog!(Error, "      ! e1000 shared owner allocation failed");
                continue;
            }
        };
        let probed = ProbedPciNetDevice::new(pci_dev.slot, handle, mapping);
        if !pci::enable_bus_master(&pci_dev.slot) {
            drop(probed);
            klog!(Error, "      ! e1000 BME activation failed");
            continue;
        }
        if let Err(error) = unsafe { probed.handle().lock().activate_unpublished() } {
            drop(probed);
            klog!(Error, "      ! e1000 activation failed: {:?}", error);
            continue;
        }
        let (mac, link) = {
            let device = probed.handle();
            let device = device.lock();
            (device.mac_address(), device.link_status())
        };
        match publish_probed_pci_device(registry(), probed) {
            Ok(_) => {
                klog_always!(
                    "      ✓ {} (e1000 {:#06x}) @ {:02x}:{:02x}.{} MAC={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} link={}",
                    name,
                    pci_dev.device_id,
                    pci_dev.slot.bus,
                    pci_dev.slot.device,
                    pci_dev.slot.function,
                    mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
                    if link.up { "up" } else { "down" }
                );
                registered += 1;
            }
            Err(e) => {
                klog!(Error, "      ! Failed to register e1000 {}: {:?}", name, e);
            }
        }
    }

    if registered > 0 {
        klog_always!("      ✓ {} network device(s) registered", registered);
    }

    registered
}

// ============================================================================
// RX Ingress Lifecycle Contract
// ============================================================================

/// RX-WIRING CONTRACT (Phase I.3 revocation leg): any
/// production RX loop (IRQ handler, polling task, or otherwise) that will call
/// `process_frame` with non-root namespace IDs MUST:
///
/// 1. **Start ONLY after `netns_device_hooks_registered()` returns true.**
///    Call `assert_netns_hooks_for_rx()` at wiring time (e.g., after IRQ
///    registration, before the first poll). This ensures the per-ns ARP path
///    never runs before kernel_core has seeded the namespace registry.
///
/// 2. **Pin namespace liveness for the frame's entire processing lifetime**
///    OR revalidate before emitting replies. The current `ns_arp_cache` hook
///    contract proves liveness AT LOOKUP only — a namespace may be destroyed
///    while RX processing still holds its cache Arc. An orphaned cache stays
///    memory-safe and never becomes another namespace's, so ARP learning/reply
///    generation complete without unsafety. A loop that must not emit replies
///    for destroyed namespaces has two options:
///    - Hold a namespace `Arc<NetNamespace>` (upgraded from the registry's
///      Weak, proving liveness) for the frame's entire lifetime, OR
///    - Revalidate liveness immediately before calling the driver's `transmit`
///      (drop the reply if the lookup now fails).
///
/// The current RX surface (`process_frame` in runtime_tests.rs boot tests)
/// satisfies #1 trivially — hook registration precedes the test suite. It does
/// NOT satisfy #2, but that is safe because the boot-test namespaces are torn
/// down synchronously at the end of each test leg with no concurrent RX, so no
/// frame can be in-flight when a namespace drops. A FUTURE concurrent RX loop
/// (IRQ-driven or polling) wired for multi-namespace traffic must implement one
/// of the #2 strategies above.
///
/// **Why this contract exists:**
/// - Without #1, `process_frame`'s ARP arm would call `ns_arp_cache(ns_id)`
///   before the hook is registered → `None` → `NetNsUnavailable` drop for ALL
///   frames (including root-ns ARP) until userspace starts. The boot-time hook
///   registration (kernel_core::init, line ~377) closes that window.
/// - Without #2, a reply ARP packet could be emitted "from" a namespace that
///   was destroyed between learning and transmission. The packet itself is
///   memory-safe (its cache Arc is private, never another ns's), but its source
///   IP/namespace attribution would be stale. Whether that is acceptable depends
///   on the system's revocation semantics (best-effort vs strict).
///
/// This function enforces #1 at the call site; #2 is a future RX-loop
/// implementation obligation documented here for when that loop is wired.
#[inline]
pub fn assert_netns_hooks_for_rx() {
    assert!(
        crate::socket::netns_device_hooks_registered(),
        "D3-NETNS-DATAPLANE RX-WIRING CONTRACT: production RX loop started \
         before netns_device_hooks were registered — ARP per-ns cache lookups \
         would fail-closed, breaking root-ns ARP until userspace init"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use self::std::panic::{catch_unwind, AssertUnwindSafe};

    static PCI_TRANSACTION_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct FaultInjectedNetDevice {
        name: &'static str,
        reset_acked: bool,
        lifecycle_log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Drop for FaultInjectedNetDevice {
        fn drop(&mut self) {
            self.lifecycle_log.lock().push("device-drop");
        }
    }

    impl NetDevice for FaultInjectedNetDevice {
        fn rollback_unpublished(&mut self) -> bool {
            self.lifecycle_log.lock().push("reset");
            self.reset_acked
        }

        fn name(&self) -> &str {
            self.name
        }

        fn mac_address(&self) -> MacAddress {
            [0; 6]
        }

        fn set_mac_address(&mut self, _mac: MacAddress) -> Result<(), NetError> {
            Err(NetError::NotSupported)
        }

        fn capabilities(&self) -> DeviceCaps {
            DeviceCaps::minimal()
        }

        fn link_status(&self) -> LinkStatus {
            LinkStatus::DOWN
        }

        fn operating_mode(&self) -> OperatingMode {
            OperatingMode::Polling
        }

        fn set_operating_mode(&mut self, _mode: OperatingMode) -> Result<(), NetError> {
            Ok(())
        }

        fn enable_interrupts(&mut self) -> Result<(), NetError> {
            Ok(())
        }

        fn disable_interrupts(&mut self) -> Result<(), NetError> {
            Ok(())
        }

        fn transmit(&mut self, buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
            Err((TxError::IoError, buf))
        }

        fn reclaim_tx(&mut self) -> usize {
            0
        }

        fn tx_queue_space(&self) -> usize {
            0
        }

        fn receive(&mut self) -> Result<Option<NetBuf>, RxError> {
            Ok(None)
        }

        fn replenish_rx(&mut self, _pool: &BufPool, _count: usize) -> usize {
            0
        }

        fn rx_owned_rx_buffers(&self) -> usize {
            0
        }

        fn supports_rx_replenishment(&self) -> bool {
            self.name == "rxpool0"
        }

        fn poll(&mut self) -> bool {
            false
        }

        fn handle_interrupt(&mut self) {}

        fn rx_bytes(&self) -> u64 {
            100
        }

        fn rx_packets(&self) -> u64 {
            1
        }

        fn rx_errors(&self) -> u64 {
            2
        }

        fn rx_dropped(&self) -> u64 {
            3
        }

        fn tx_bytes(&self) -> u64 {
            400
        }

        fn tx_packets(&self) -> u64 {
            4
        }

        fn tx_errors(&self) -> u64 {
            5
        }
    }

    fn lifecycle_log() -> Arc<Mutex<Vec<&'static str>>> {
        Arc::new(Mutex::new(Vec::with_capacity(8)))
    }

    fn fault_device(
        name: &'static str,
        reset_acked: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> NetDeviceHandle {
        let device: Box<dyn NetDevice> = Box::new(FaultInjectedNetDevice {
            name,
            reset_acked,
            lifecycle_log: log,
        });
        Arc::new(Mutex::new(device))
    }

    fn test_mapping(
        log: Arc<Mutex<Vec<&'static str>>>,
        reservation_start: u64,
        allocated_offset: u64,
    ) -> PciMmioMapping {
        let mut allocator = NET_MMIO_OFFSET.lock();
        *allocator = allocated_offset;
        PciMmioMapping {
            allocator: Some(allocator),
            reservation_start,
            phys_anchor: 0,
            virt_anchor: 0,
            windows: [MmioPageWindow::default(); 4],
            window_count: 0,
            virt_offset: 0,
            committed: false,
            lifecycle_log: Some(log),
        }
    }

    fn test_probed_device(
        name: &'static str,
        reset_acked: bool,
        contained: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
        reservation_start: u64,
        allocated_offset: u64,
    ) -> ProbedPciNetDevice {
        // Allocate every test owner before taking the synthetic MMIO allocator
        // guard, mirroring the production rule that the guard must not be held
        // across unrelated fallible setup.
        let device = fault_device(name, reset_acked, Arc::clone(&log));
        let containment_log = Arc::clone(&log);
        let containment_hook: Arc<dyn Fn(&pci::PciSlot) -> bool + Send + Sync> =
            Arc::new(move |_slot| {
                containment_log.lock().push("contain");
                contained
            });
        let mapping = test_mapping(Arc::clone(&log), reservation_start, allocated_offset);
        ProbedPciNetDevice::new(
            pci::PciSlot {
                bus: 0,
                device: 1,
                function: 0,
            },
            device,
            mapping,
        )
        .with_containment_hook(containment_hook)
    }

    fn assert_allocator_released(expected_offset: u64) {
        let mut allocator = NET_MMIO_OFFSET
            .try_lock()
            .expect("rollback retained the network MMIO allocator mutex");
        assert_eq!(*allocator, expected_offset);
        *allocator = 0;
    }

    fn assert_events(log: &Arc<Mutex<Vec<&'static str>>>, expected: &[&'static str]) {
        let events = log.lock();
        assert_eq!(events.as_slice(), expected);
    }

    #[test]
    fn net_mmio_preflight_rejects_page_above_architectural_width() {
        let above_width = 1u64 << 52;
        let window = virtio::VirtioPciBarWindow::try_new(
            above_width,
            0x1000,
            0,
            8,
            virtio::VirtioPciWindowAccess::Device,
        )
        .expect("synthetic window is internally BAR-contained");
        let addrs = virtio::VirtioPciAddrs {
            device_cfg: window,
            ..virtio::VirtioPciAddrs::default()
        };
        assert!(matches!(
            merged_mmio_windows(&addrs),
            Err(NetError::NotSupported)
        ));
    }

    #[test]
    fn unpublished_rollback_orders_reset_containment_owner_drop_then_unmap() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();
        let log = lifecycle_log();
        let probed = test_probed_device("eth-rf186", true, true, Arc::clone(&log), 0x1000, 0x3000);

        drop(probed);

        assert_events(
            &log,
            &["reset", "contain", "device-drop", "mapping-release"],
        );
        assert_allocator_released(0x1000);
    }

    #[test]
    fn reset_timeout_quarantines_dma_and_mmio_but_releases_allocator_guard() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();
        let log = lifecycle_log();
        let mut probed =
            test_probed_device("eth-rf186", false, true, Arc::clone(&log), 0x1000, 0x3000);

        let proof = probed
            .rollback_owners()
            .expect("armed unpublished rollback transaction");

        assert_eq!(
            proof,
            UnpublishedRollbackProof {
                reset_acked: false,
                contained: true,
            }
        );
        assert!(!proof.ownership_can_be_released());
        assert_events(&log, &["reset", "contain", "mapping-quarantine"]);
        assert_allocator_released(0x3000);
        drop(probed);
    }

    #[test]
    fn command_containment_failure_quarantines_before_fail_stop_decision() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();
        let log = lifecycle_log();
        let probed = test_probed_device("eth-rf186", true, false, Arc::clone(&log), 0x1000, 0x3000);

        let fail_stop = catch_unwind(AssertUnwindSafe(|| drop(probed)));
        assert!(
            fail_stop.is_err(),
            "PCI command-containment refusal did not reach the production Drop fail-stop"
        );
        assert_events(&log, &["reset", "contain", "mapping-quarantine"]);
        assert_allocator_released(0x3000);
    }

    #[test]
    fn link_snapshot_reads_driver_counters_by_registry_index() {
        let registry = NetDeviceRegistry::new();
        let index = registry
            .register_handle(fault_device("eth-test", true, lifecycle_log()))
            .unwrap();
        let (_, stats) = registry.link_snapshot(index).unwrap();
        assert_eq!(
            stats,
            DeviceStats {
                rx_bytes: 100,
                rx_packets: 1,
                rx_errors: 2,
                rx_dropped: 3,
                tx_bytes: 400,
                tx_packets: 4,
                tx_errors: 5,
            }
        );
        assert!(registry.link_snapshot(index + 1).is_none());
    }

    #[test]
    fn scoped_rx_devices_restore_registry_and_pool_participation() {
        let registry = NetDeviceRegistry::new();
        let device = |name| fault_device(name, true, lifecycle_log());
        assert_eq!(registry.register_handle(device("eth0")), Ok(0));
        assert!(registry.register_rx_fixture(device("eth1")).is_err());

        for _ in 0..=MAX_NET_DEVICES {
            let first = registry.register_rx_fixture(device("rxtest0")).unwrap();
            let pooled = registry.register_rx_fixture(device("rxpool0")).unwrap();
            assert_eq!(registry.fast_count.load(Ordering::Acquire), 3);
            assert_eq!(registry.rx_replenish_count.load(Ordering::Acquire), 1);
            assert!(registry.register_rx_fixture(device("rxpool0")).is_err());
            assert!(registry.register_handle(device("eth1")).is_err());
            drop(first);
            let (handles, count) = registry.snapshot_handles();
            assert_eq!(count, 2);
            assert!(handles[1].is_none());
            assert!(handles[pooled.index].is_some());
            drop(handles);
            drop(pooled);
            assert_eq!(registry.fast_count.load(Ordering::Acquire), 1);
            assert_eq!(registry.rx_replenish_count.load(Ordering::Acquire), 0);
            assert!(registry.get_by_name_with_index("rxtest0").is_none());
            assert!(registry.get_by_name_with_index("rxpool0").is_none());
            assert_eq!(registry.get_by_name_with_index("eth0").unwrap().1, 0);
        }
        assert_eq!(registry.register_handle(device("eth1")), Ok(1));
    }

    #[test]
    fn registry_allocation_faults_rollback_without_consuming_index() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();

        for fault in [
            RegistryAllocationPoint::DeviceName,
            RegistryAllocationPoint::DeviceVector,
        ] {
            let registry = NetDeviceRegistry::new();
            let log = lifecycle_log();
            let probed =
                test_probed_device("eth-rf186", true, true, Arc::clone(&log), 0x1000, 0x3000);

            let result =
                publish_probed_pci_device_with_fault(&registry, probed, |point| point == fault);

            assert_eq!(result, Err(NetError::NoMemory));
            assert_eq!(registry.count(), 0);
            assert_eq!(registry.next_index.load(Ordering::SeqCst), 0);
            assert_events(
                &log,
                &["reset", "contain", "device-drop", "mapping-release"],
            );
            assert_allocator_released(0x1000);
        }
    }

    #[test]
    fn duplicate_registry_failure_rolls_back_and_preserves_registry_identity() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();
        let registry = NetDeviceRegistry::new();
        let existing_log = lifecycle_log();
        registry
            .register_handle(fault_device("eth-rf186", true, existing_log))
            .expect("seed duplicate registry entry");

        let log = lifecycle_log();
        let probed = test_probed_device("eth-rf186", true, true, Arc::clone(&log), 0x1000, 0x3000);

        let result = publish_probed_pci_device(&registry, probed);

        assert_eq!(result, Err(NetError::InvalidConfig));
        assert_eq!(registry.count(), 1);
        assert_eq!(registry.next_index.load(Ordering::SeqCst), 1);
        assert_events(
            &log,
            &["reset", "contain", "device-drop", "mapping-release"],
        );
        assert_allocator_released(0x1000);
    }

    #[test]
    fn successful_registry_publication_commits_without_rollback() {
        let _serial = PCI_TRANSACTION_TEST_LOCK.lock();
        let registry = NetDeviceRegistry::new();
        let log = lifecycle_log();
        let probed = test_probed_device("eth-rf186", true, true, Arc::clone(&log), 0x1000, 0x3000);

        let index = publish_probed_pci_device(&registry, probed).expect("publish synthetic device");

        assert_eq!(index, 0);
        assert_eq!(registry.count(), 1);
        assert_eq!(registry.next_index.load(Ordering::SeqCst), 1);
        assert_events(&log, &["mapping-commit"]);
        assert_allocator_released(0x3000);

        drop(registry);
        assert_events(&log, &["mapping-commit", "device-drop"]);
    }
}
