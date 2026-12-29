//! Network protocol stack for Zero-OS (Phase D.2)
//!
//! This module provides the main packet processing loop that integrates
//! all protocol layers (Ethernet, IPv4, ICMP).
//!
//! # Architecture
//!
//! ```text
//!                     +------------------+
//!                     |   NetDevice      |
//!                     | (virtio-net)     |
//!                     +--------+---------+
//!                              |
//!                     +--------v---------+
//!                     |   Ethernet       |
//!                     |   (parse/build)  |
//!                     +--------+---------+
//!                              |
//!              +---------------+---------------+
//!              |                               |
//!     +--------v---------+           +---------v--------+
//!     |     IPv4         |           |      ARP         |
//!     | (validate/route) |           |  (cache/reply)   |
//!     +--------+---------+           +------------------+
//!              |
//!     +--------v---------+
//!     |     ICMP         |
//!     |  (echo reply)    |
//!     +------------------+
//! ```
//!
//! # Security
//!
//! - All packet parsing uses strict validation
//! - ICMP responses are rate-limited
//! - Source routing is rejected
//! - Broadcast/multicast sources are rejected

use alloc::vec::Vec;
use core::cmp;
use core::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use spin::{Mutex, Once};

use crate::arp::{process_arp, ArpCache, ArpError, ArpResult, ArpStats};
use crate::buffer::{BufPool, NetBuf};
use crate::device::{RxError, TxError};
use crate::ethernet::{
    build_ethernet_frame_from_parts, try_build_ethernet_frame_from_parts, EthAddr, EthHeader,
    ETHERTYPE_ARP, ETHERTYPE_IPV4, ETHERTYPE_IPV6,
};
use crate::firewall::{try_firewall_table_for_ns, FirewallAction, FirewallPacket, FirewallVerdict};
use crate::fragment::{
    cleanup_expired_fragments, process_fragment as reassemble_fragment, FragmentDropReason,
};
use crate::icmp::{
    build_dest_unreachable_limited, build_echo_reply, parse_icmp, IcmpError, ICMP_RATE_LIMITER,
    ICMP_TYPE_DEST_UNREACHABLE, ICMP_TYPE_ECHO_REPLY, ICMP_TYPE_ECHO_REQUEST,
};
use crate::ipv4::{
    build_ipv4_header, build_ipv4_header_with_tos, compute_checksum, parse_ipv4,
    parse_ipv4_loopback, Ipv4Addr, Ipv4Error, Ipv4Header, Ipv4Proto, IPV4_HEADER_MIN_LEN,
};
use crate::ipv6::{
    build_icmpv6_echo_reply, build_ipv6_header, build_ipv6_header_verbatim,
    build_ndp_neighbor_advertisement, parse_icmpv6, parse_ipv6, parse_ndp_neighbor_solicitation,
    Ipv6Addr, Ipv6Error, ICMPV6_TYPE_ECHO_REQUEST, ICMPV6_TYPE_NEIGHBOR_SOLICITATION,
    IPV6_NEXT_ICMPV6, IPV6_NEXT_TCP, IPV6_NEXT_UDP,
};
use crate::nftables::{
    ct_decision_to_nft_bits, current_generation as nft_current_generation,
    evaluate_hook as nft_evaluate_hook, has_active_hooks as nft_has_active_hooks,
    has_active_hooks_for_ns as nft_has_active_hooks_for_ns, NftPacket, NftVerdict, NFPROTO_IPV4,
    NFPROTO_IPV6, NF_INET_FORWARD, NF_INET_LOCAL_IN, NF_INET_LOCAL_OUT, NF_INET_POST_ROUTING,
    NF_INET_PRE_ROUTING,
};
use crate::route::{
    Ipv4RouteEntry, Ipv6RouteEntry, RouteError, RouteLookupV4, RouteLookupV6, RouteTable,
    DEFAULT_ETH_MTU, DEFAULT_LO_MTU, IFF_BROADCAST, IFF_MULTICAST, IFF_RUNNING, IFF_UP,
    IFINDEX_ETH0, MAX_ETH_MTU, MAX_LO_MTU, MIN_ETH_MTU, MIN_LO_MTU,
};
use crate::socket::{socket_table, TcpConnectResult, TcpReplyBinding};
use crate::tcp::{
    build_tcp_segment, parse_tcp_header, parse_tcp_options, verify_tcp_checksum,
    verify_tcp_checksum_v6, TcpError, TcpHeader, TCP_FLAG_ACK, TCP_FLAG_FIN, TCP_FLAG_RST,
    TCP_FLAG_SYN, TCP_HEADER_MIN_LEN,
};
use crate::udp::{
    parse_udp, parse_udp_header, verify_udp_checksum_v6, UdpError, UdpHeader, UdpStats,
    UDP_HEADER_LEN,
};
use crate::WirePacket;
use crate::{DEFAULT_MTU, ETH_HEADER_SIZE};
use cap::NamespaceId;
use mm::dma::{alloc_dma_buffer, DMA_PAGE_SIZE};

// ============================================================================
// Statistics
// ============================================================================

/// Network stack statistics
#[derive(Debug, Default)]
pub struct NetStats {
    /// Total packets received
    pub rx_packets: AtomicU64,
    /// Packets dropped due to parsing errors
    pub rx_errors: AtomicU64,
    /// IPv4 packets received
    pub ipv4_rx: AtomicU64,
    /// IPv6 packets received
    pub ipv6_rx: AtomicU64,
    /// ICMP packets received
    pub icmp_rx: AtomicU64,
    /// ICMPv6 packets received
    pub icmpv6_rx: AtomicU64,
    /// ICMPv6 replies transmitted
    pub icmpv6_tx: AtomicU64,
    /// ICMP echo requests received
    pub icmp_echo_rx: AtomicU64,
    /// ICMP echo replies sent
    pub icmp_echo_tx: AtomicU64,
    /// Packets dropped by rate limiter
    pub rate_limited: AtomicU64,
    /// Packets dropped due to unsupported protocol
    pub unsupported_proto: AtomicU64,
    /// IP fragments received
    pub fragments_rx: AtomicU64,
    /// Successfully reassembled datagrams
    pub fragments_reassembled: AtomicU64,
    /// Fragments dropped (security limits, overlap, etc.)
    pub fragments_dropped: AtomicU64,
    /// ARP statistics
    pub arp_stats: ArpStats,
    /// UDP statistics
    pub udp_stats: UdpStats,
}

impl NetStats {
    /// Create new stats counter
    pub const fn new() -> Self {
        NetStats {
            rx_packets: AtomicU64::new(0),
            rx_errors: AtomicU64::new(0),
            ipv4_rx: AtomicU64::new(0),
            ipv6_rx: AtomicU64::new(0),
            icmp_rx: AtomicU64::new(0),
            icmpv6_rx: AtomicU64::new(0),
            icmpv6_tx: AtomicU64::new(0),
            icmp_echo_rx: AtomicU64::new(0),
            icmp_echo_tx: AtomicU64::new(0),
            rate_limited: AtomicU64::new(0),
            unsupported_proto: AtomicU64::new(0),
            fragments_rx: AtomicU64::new(0),
            fragments_reassembled: AtomicU64::new(0),
            fragments_dropped: AtomicU64::new(0),
            arp_stats: ArpStats::new(),
            udp_stats: UdpStats::new(),
        }
    }

    #[inline]
    fn inc_rx_packets(&self) {
        self.rx_packets.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_rx_errors(&self) {
        self.rx_errors.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_ipv4_rx(&self) {
        self.ipv4_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_ipv6_rx(&self) {
        self.ipv6_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_icmp_rx(&self) {
        self.icmp_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_icmpv6_rx(&self) {
        self.icmpv6_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_icmpv6_tx(&self) {
        self.icmpv6_tx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_icmp_echo_rx(&self) {
        self.icmp_echo_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_icmp_echo_tx(&self) {
        self.icmp_echo_tx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_rate_limited(&self) {
        self.rate_limited.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_unsupported_proto(&self) {
        self.unsupported_proto.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_fragments_rx(&self) {
        self.fragments_rx.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_fragments_reassembled(&self) {
        self.fragments_reassembled.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn inc_fragments_dropped(&self) {
        self.fragments_dropped.fetch_add(1, Ordering::Relaxed);
    }
}

// ============================================================================
// Packet Processing Result
// ============================================================================

/// Conntrack incarnation binding carried on a [`PreparedReply`] so delayed
/// retries and queued handshake replies remain bound to the exact ingress flow
/// that produced them and never clobber a replacement incarnation (B3-4 / B4-2 /
/// R4-A4 / B4-4).
#[cfg(feature = "conntrack")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedReplyCtPolicy {
    /// Ordinary reply not yet bound to an ingress-observed TCP incarnation
    /// (e.g. non-TCP, deferred outbound data, or manually built test frame).
    Unconstrained,
    /// Explicit firewall/socket RST generated for an originally untracked
    /// packet. Preserved across retries so it can never acquire authority over
    /// a replacement flow created later on the same 5-tuple (B4-2).
    StatelessUntrackedRst,
    /// Tracked TCP reply (RST OR socket-bound handshake reply: passive SYN-ACK,
    /// active final ACK, simultaneous-open SYN-ACK) pinned to the exact
    /// ingress-observed flow incarnation (B3-4 / R4-A4 / B4-4).
    PinnedIncarnation(core::num::NonZeroU64),
}

/// A complete prepared egress frame whose policy decision and conntrack
/// publication remain bound to the eventual device-queue operation. This is
/// used by both ingress-generated replies and outbound frames parked on ARP.
///
/// The type is intentionally non-cloneable and does not expose its owned
/// `WirePacket`. Callers may inspect the bytes, but must consume the owner with
/// [`transmit_prepared_reply`] to obtain the queue/conntrack transaction.
pub struct PreparedReply {
    frame: WirePacket,
    tx_context: Option<u64>,
    tcp_binding: Option<TcpReplyBinding>,
    tcp_close: Option<crate::conntrack::TcpCloseToken>,
    /// Explicit conntrack incarnation policy for TCP replies (tracked
    /// incarnation pin vs originally untracked stateless RST).
    #[cfg(feature = "conntrack")]
    tcp_ct_policy: PreparedReplyCtPolicy,
    stat: PreparedReplyStat,
    reject_count: u8,
    retry_not_before_ms: u64,
    egress_class: PreparedEgressClass,
    deferred_ct: DeferredCt,
    is_firewall_reject: bool,
    out_ifindex: u32,
    nft_gen: Option<u64>,
    /// Original `(device_index, ownership_gen)` pinned when a frame is parked
    /// on an ARP miss (`park_on_link_miss`), verified again in
    /// `transmit_prepared_reply` so a pre-move deferred frame can never egress
    /// even if the NIC moved out and later returned with a newer generation.
    tx_device_pin: Option<(u32, u64)>,
}

/// Firewall semantics for the final prepared-frame policy recheck.
///
/// Ingress-generated replies use the reply-only ESTABLISHED/RELATED floor.
/// Frames parked by direct egress remain outbound data and must retain the
/// direct path's NEW/lookup classification when policy is rechecked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedEgressClass {
    IngressReply,
    DeferredOutbound,
}

/// D3 PENDING-FRAME v2: which egress conntrack transaction was DEFERRED when
/// this frame bypassed the direct-TX path (parked on an on-link miss). The
/// prepared transaction consults this EXPLICITLY — never inferred from the
/// frame's protocol alone — so a future prepared UDP reply that committed
/// conntrack elsewhere stays untouched by default. Parked TCP needs no
/// marker: the transaction's existing TCP arm already runs the direct path's
/// `ct_egress_tcp_with_commit` coupling (`operation = None` for bindingless
/// frames), and ICMP/raw parity is by omission (the direct path does not
/// conntrack-commit them either).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeferredCt {
    /// No deferred transaction.
    None,
    /// Parked UDP data frame: run `ct_egress_udp` at queue-accept.
    Udp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedReplyStat {
    None,
    ArpReply,
    IcmpEcho,
    /// D3 ARP-PROBE: request-TX probe — a queue-accepted commit ticks
    /// `probes_sent` (the same accept-point discipline as `ArpReply`).
    ArpProbe,
}

impl PreparedReply {
    fn new(frame: WirePacket) -> Self {
        Self {
            frame,
            tx_context: None,
            tcp_binding: None,
            tcp_close: None,
            #[cfg(feature = "conntrack")]
            tcp_ct_policy: PreparedReplyCtPolicy::Unconstrained,
            stat: PreparedReplyStat::None,
            reject_count: 0,
            retry_not_before_ms: 0,
            egress_class: PreparedEgressClass::IngressReply,
            deferred_ct: DeferredCt::None,
            is_firewall_reject: false,
            out_ifindex: crate::route::IFINDEX_ETH0,
            nft_gen: None,
            tx_device_pin: None,
        }
    }

    /// Pin a tracked TCP reply (RST or socket-bound handshake reply) to the
    /// exact observed conntrack incarnation so delayed retries never clobber
    /// or attach to a replacement flow on the same 5-tuple (B3-4 / R4-A4 / B4-4).
    #[cfg(feature = "conntrack")]
    #[inline]
    fn pin_tcp_incarnation(&mut self, incarnation: core::num::NonZeroU64) {
        self.tcp_ct_policy = PreparedReplyCtPolicy::PinnedIncarnation(incarnation);
    }

    #[cfg(all(test, feature = "conntrack"))]
    #[inline]
    fn pin_tcp_rst_incarnation(&mut self, incarnation: core::num::NonZeroU64) {
        self.pin_tcp_incarnation(incarnation);
    }

    /// Mark an explicit firewall/socket RST generated for an originally
    /// untracked packet so retries remain stateless and fail closed if a new
    /// tracked flow later occupies the same 5-tuple (B4-2).
    #[cfg(feature = "conntrack")]
    #[inline]
    fn mark_stateless_untracked_rst(&mut self) {
        self.tcp_ct_policy = PreparedReplyCtPolicy::StatelessUntrackedRst;
    }

    /// Pin this deferred frame to the `(device_index, ownership_gen)` token
    /// verified when it was queued so a move-out/move-back cycle cannot
    /// transmit a pre-move parked datagram under a newer ownership generation.
    #[inline]
    fn with_tx_device_pin(mut self, pin: (u32, u64)) -> Self {
        self.tx_device_pin = Some(pin);
        self
    }

    #[inline]
    pub(crate) fn tx_device_pin(&self) -> Option<(u32, u64)> {
        self.tx_device_pin
    }

    fn with_firewall_reject(mut self) -> Self {
        self.is_firewall_reject = true;
        self
    }

    #[inline]
    fn set_out_ifindex(&mut self, ifindex: u32) {
        self.out_ifindex = ifindex;
    }

    #[inline]
    fn mark_nft_checked(&mut self, gen: u64) {
        self.nft_gen = Some(gen);
    }

    /// Preserve direct-egress firewall semantics across an ARP-miss park.
    fn with_deferred_outbound(mut self) -> Self {
        self.egress_class = PreparedEgressClass::DeferredOutbound;
        self
    }

    /// D3 PENDING-FRAME v2: mark this parked UDP data frame's conntrack
    /// egress transaction as deferred to queue-accept (see [`DeferredCt`]).
    fn with_deferred_udp_ct(mut self) -> Self {
        self.deferred_ct = DeferredCt::Udp;
        self
    }

    /// D3 PENDING-FRAME v2: overwrite the frame's destination MAC (bytes
    /// 0..6) — the pop-time patch that turns a parked ZERO-placeholder frame
    /// into a deliverable one, run under the owning ARP cache's mutex so no
    /// unpatched frame can leave the pending queue. Returns `false` (frame
    /// untouched) when the frame is shorter than an Ethernet destination —
    /// structurally unreachable for parked frames, checked fail-closed.
    pub(crate) fn patch_dst_mac(&mut self, mac: EthAddr) -> bool {
        let bytes = self.frame.as_mut_slice();
        let Some(dst) = bytes.get_mut(..6) else {
            return false;
        };
        dst.copy_from_slice(&mac.0);
        true
    }

    fn bind_tcp(&mut self, binding: Option<TcpReplyBinding>) {
        self.tcp_binding = binding;
    }

    fn with_stat(mut self, stat: PreparedReplyStat) -> Self {
        self.stat = stat;
        self
    }

    fn commit_stat(&self, stats: &NetStats) {
        match self.stat {
            PreparedReplyStat::None => {}
            PreparedReplyStat::ArpReply => stats.arp_stats.inc_tx_replies(),
            PreparedReplyStat::IcmpEcho => stats.inc_icmp_echo_tx(),
            PreparedReplyStat::ArpProbe => stats.arp_stats.inc_probes_sent(),
        }
    }

    fn note_queue_rejection(&mut self, now_ms: u64) {
        const BASE_MS: u64 = 10;
        const MAX_MS: u64 = 1_000;
        self.reject_count = self.reject_count.saturating_add(1);
        let shift = self.reject_count.saturating_sub(1).min(7) as u32;
        let delay = BASE_MS.checked_shl(shift).unwrap_or(MAX_MS).min(MAX_MS);
        self.retry_not_before_ms = now_ms.saturating_add(delay);
    }

    fn authorize(&mut self, net_ns_id: u64, _now_ms: u64) {
        self.tx_context = Some(net_ns_id);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.frame.as_slice()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.frame.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frame.is_empty()
    }
}

impl core::ops::Deref for PreparedReply {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for PreparedReply {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl core::fmt::Debug for PreparedReply {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedReply")
            .field("frame", &self.frame)
            .field("authorized", &self.tx_context.is_some())
            .field("tcp_binding", &self.tcp_binding)
            .field("tcp_close", &self.tcp_close)
            .field("stat", &self.stat)
            .field("reject_count", &self.reject_count)
            .field("retry_not_before_ms", &self.retry_not_before_ms)
            .field("deferred_ct", &self.deferred_ct)
            .finish()
    }
}

#[derive(Debug)]
pub enum PreparedReplyTxError {
    /// Nothing reached the device; the exact admitted owner remains retryable.
    Retryable(TxError, PreparedReply),
    /// The device accepted the packet (or the transaction invariant was lost),
    /// so returning the owner would permit an unsafe duplicate transmission.
    Consumed(TxError),
}

/// Result of processing an incoming packet
#[derive(Debug)]
pub enum ProcessResult {
    /// Packet was handled, no response needed
    Handled,
    /// Packet requires a response to be sent
    Reply(PreparedReply),
    /// Packet was dropped with reason
    Dropped(DropReason),
}

/// Reason for dropping a packet
#[derive(Debug, Clone, Copy)]
pub enum DropReason {
    /// Ethernet frame parsing failed
    EthParseError,
    /// IPv4 parsing/validation failed
    Ipv4Error(Ipv4Error),
    /// IPv6 parsing/validation failed
    Ipv6Error(Ipv6Error),
    /// ICMP parsing failed
    IcmpError(IcmpError),
    /// ARP processing error
    ArpError(ArpError),
    /// UDP processing error
    UdpError(UdpError),
    /// TCP processing error
    TcpError(TcpError),
    /// Fragment reassembly error
    FragmentError(FragmentDropReason),
    /// Unsupported EtherType
    UnsupportedEtherType,
    /// Unsupported IP protocol
    UnsupportedProtocol,
    /// Rate limited
    RateLimited,
    /// Conntrack metadata admission failed.
    ConntrackExhausted,
    /// A socket-accepted handshake could not finalize its exact conntrack flow.
    ConntrackInvalid,
    /// RX namespace is unknown/destroyed (or the kernel
    /// namespace hooks are not registered yet), so no per-namespace ARP cache
    /// exists to process the frame against. Fail-closed drop.
    NetNsUnavailable,
    /// Dropped by firewall
    Firewall {
        rule_id: Option<u32>,
        rejected: bool,
    },
    /// The LSM control-plane hook (`hook_net_control`) denied a
    /// kernel-generated control reply (ICMP echo reply or error).
    PolicyDenied,
}

/// Zero-allocation stack buffer holding a resolved interface name (`IFNAMSIZ`).
struct NftIfnameBuf {
    buf: [u8; 16],
    len: usize,
}

impl NftIfnameBuf {
    #[inline]
    fn resolve(ns_id: u64, ifindex: u32) -> Self {
        let mut out = Self {
            buf: [0u8; 16],
            len: 0,
        };
        if ifindex == 0 {
            return out;
        }
        if ifindex == crate::route::IFINDEX_LO {
            out.buf[..2].copy_from_slice(b"lo");
            out.len = 2;
            return out;
        }
        if ifindex == crate::route::IFINDEX_ETH0 {
            out.buf[..4].copy_from_slice(b"eth0");
            out.len = 4;
            return out;
        }
        if crate::veth::is_veth_ifindex(ifindex) {
            out.len = crate::veth::copy_veth_name(ns_id, ifindex, &mut out.buf);
        } else if crate::bridge::is_bridge_ifindex(ifindex) {
            out.len = crate::bridge::copy_bridge_name(ns_id, ifindex, &mut out.buf);
        } else if crate::vlan::is_vlan_ifindex(ifindex) {
            if let Ok(snap) = crate::vlan::lookup_vlan_by_index(ns_id, ifindex) {
                let bytes = snap.name_str().as_bytes();
                let n = bytes.len().min(15);
                out.buf[..n].copy_from_slice(&bytes[..n]);
                out.len = n;
            }
        } else if crate::tuntap::is_tuntap_ifindex(ifindex) {
            out.len = crate::tuntap::copy_tuntap_name(ns_id, ifindex, &mut out.buf);
        }
        out
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

#[inline]
fn eth_header_bytes(eth_hdr: &EthHeader) -> [u8; ETH_HEADER_SIZE] {
    let mut out = [0u8; ETH_HEADER_SIZE];
    out[0..6].copy_from_slice(&eth_hdr.dst.0);
    out[6..12].copy_from_slice(&eth_hdr.src.0);
    out[12..14].copy_from_slice(&eth_hdr.ethertype.to_be_bytes());
    out
}

/// Evaluate an `nf_tables` hook on a zero-copy split `(l3_hdr, l4)` IPv4 packet.
/// Zero-cost fast path (`Acquire` atomic load) when no base chains are active.
#[inline]
#[allow(clippy::too_many_arguments)]
fn nft_check_ipv4_split(
    ns_id: u64,
    hook: u32,
    l3_hdr: &[u8],
    l4: &[u8],
    ll: &[u8],
    l4_proto: u8,
    iif: u32,
    oif: u32,
    ct: Option<crate::conntrack::CtDecision>,
) -> NftVerdict {
    if !nft_has_active_hooks() {
        return NftVerdict::Accept;
    }
    let iif_buf = NftIfnameBuf::resolve(ns_id, iif);
    let oif_buf = NftIfnameBuf::resolve(ns_id, oif);
    let pkt = NftPacket {
        family: NFPROTO_IPV4,
        l3_hdr,
        l4,
        ll,
        l4_proto,
        iif,
        oif,
        iifname: iif_buf.as_str(),
        oifname: oif_buf.as_str(),
        mark: 0,
        ct_state_bits: ct_decision_to_nft_bits(ct),
    };
    nft_evaluate_hook(ns_id, hook, &pkt)
}

/// Evaluate an `nf_tables` hook on an already-serialized exact-length IPv4 slice.
#[inline]
#[allow(clippy::too_many_arguments)]
fn nft_check_ipv4_slice(
    ns_id: u64,
    hook: u32,
    l3_exact: &[u8],
    l4_offset: usize,
    ll: &[u8],
    l4_proto: u8,
    iif: u32,
    oif: u32,
    ct: Option<crate::conntrack::CtDecision>,
) -> NftVerdict {
    if !nft_has_active_hooks() {
        return NftVerdict::Accept;
    }
    let split = l4_offset.min(l3_exact.len());
    nft_check_ipv4_split(
        ns_id,
        hook,
        &l3_exact[..split],
        &l3_exact[split..],
        ll,
        l4_proto,
        iif,
        oif,
        ct,
    )
}

/// Evaluate an `nf_tables` hook from parsed IPv4 header fields + full L4 payload
/// with zero truncation (builds a 20-byte IPv4 header on the stack and borrows `l4_payload` directly).
#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn nft_check_ipv4_parts(
    ns_id: u64,
    hook: u32,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    ttl: u8,
    l4_payload: &[u8],
    ll: &[u8],
    iif: u32,
    oif: u32,
    ct: Option<crate::conntrack::CtDecision>,
) -> NftVerdict {
    nft_check_ipv4_parts_tos(
        ns_id, hook, src_ip, dst_ip, proto, ttl, 0, l4_payload, ll, iif, oif, ct,
    )
}

#[allow(clippy::too_many_arguments)]
fn nft_check_ipv4_parts_tos(
    ns_id: u64,
    hook: u32,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    ttl: u8,
    dscp_ecn: u8,
    l4_payload: &[u8],
    ll: &[u8],
    iif: u32,
    oif: u32,
    ct: Option<crate::conntrack::CtDecision>,
) -> NftVerdict {
    if !nft_has_active_hooks() {
        return NftVerdict::Accept;
    }
    let hdr = build_ipv4_header_with_tos(
        src_ip,
        dst_ip,
        proto,
        l4_payload.len().min(u16::MAX as usize) as u16,
        ttl.max(1),
        dscp_ecn,
    );
    nft_check_ipv4_split(ns_id, hook, &hdr, l4_payload, ll, proto as u8, iif, oif, ct)
}

/// Validate an IPv6 packet slice, trim any trailing L2 Ethernet padding to the
/// exact IPv6 payload length (`40 + payload_len`), and unwrap an optional
/// Hop-by-Hop extension header to return `(l3_exact, l4_offset, upper_next)`.
fn unwrap_ipv6_for_nft(ip6_bytes: &[u8]) -> Option<(&[u8], usize, u8)> {
    let (ip6_hdr, payload) = parse_ipv6(ip6_bytes).ok()?;
    let exact_len = crate::ipv6::IPV6_HEADER_LEN.checked_add(usize::from(ip6_hdr.payload_len))?;
    let l3_exact = ip6_bytes.get(..exact_len)?;
    let (upper_next, l4_off) = if ip6_hdr.next_header == crate::ipv6::IPV6_NEXT_HOP_BY_HOP {
        match crate::ipv6::strip_hop_by_hop_header_with_ra(ip6_hdr.next_header, payload) {
            Ok((next, upper, _)) => (
                next,
                crate::ipv6::IPV6_HEADER_LEN + payload.len().saturating_sub(upper.len()),
            ),
            Err(_) => (ip6_hdr.next_header, crate::ipv6::IPV6_HEADER_LEN),
        }
    } else {
        (ip6_hdr.next_header, crate::ipv6::IPV6_HEADER_LEN)
    };
    Some((l3_exact, l4_off, upper_next))
}

/// Evaluate an `nf_tables` hook on an exact-length IPv6 packet slice.
#[inline]
#[allow(clippy::too_many_arguments)]
fn nft_check_ipv6_slice(
    ns_id: u64,
    hook: u32,
    l3_exact: &[u8],
    l4_offset: usize,
    ll: &[u8],
    l4_proto: u8,
    iif: u32,
    oif: u32,
) -> NftVerdict {
    if !nft_has_active_hooks() {
        return NftVerdict::Accept;
    }
    let split = l4_offset.min(l3_exact.len());
    let iif_buf = NftIfnameBuf::resolve(ns_id, iif);
    let oif_buf = NftIfnameBuf::resolve(ns_id, oif);
    let pkt = NftPacket {
        family: NFPROTO_IPV6,
        l3_hdr: &l3_exact[..split],
        l4: &l3_exact[split..],
        ll,
        l4_proto,
        iif,
        oif,
        iifname: iif_buf.as_str(),
        oifname: oif_buf.as_str(),
        mark: 0,
        ct_state_bits: 0,
    };
    nft_evaluate_hook(ns_id, hook, &pkt)
}

#[inline]
fn nft_allows_ipv6_egress(ns_id: u64, ip6_bytes: &[u8], ll: &[u8], oif: u32) -> bool {
    if !nft_has_active_hooks() {
        return true;
    }
    let Some((l3_exact, l4_off, upper_next)) = unwrap_ipv6_for_nft(ip6_bytes) else {
        return false;
    };
    matches!(
        nft_check_ipv6_slice(
            ns_id,
            NF_INET_LOCAL_OUT,
            l3_exact,
            l4_off,
            ll,
            upper_next,
            0,
            oif
        ),
        NftVerdict::Accept
    ) && matches!(
        nft_check_ipv6_slice(
            ns_id,
            NF_INET_POST_ROUTING,
            l3_exact,
            l4_off,
            ll,
            upper_next,
            0,
            oif
        ),
        NftVerdict::Accept
    )
}

#[inline]
fn nft_allows_ipv6_ingress(ns_id: u64, ip6_bytes: &[u8], ll: &[u8], iif: u32) -> bool {
    if !nft_has_active_hooks() {
        return true;
    }
    let Some((l3_exact, l4_off, upper_next)) = unwrap_ipv6_for_nft(ip6_bytes) else {
        return false;
    };
    matches!(
        nft_check_ipv6_slice(
            ns_id,
            NF_INET_PRE_ROUTING,
            l3_exact,
            l4_off,
            ll,
            upper_next,
            iif,
            0
        ),
        NftVerdict::Accept
    ) && matches!(
        nft_check_ipv6_slice(
            ns_id,
            NF_INET_LOCAL_IN,
            l3_exact,
            l4_off,
            ll,
            upper_next,
            iif,
            0
        ),
        NftVerdict::Accept
    )
}

/// Translate an ingress IPv4 `nf_tables` verdict into `Option<ProcessResult>`,
/// generating a rate-limited ICMP Destination Unreachable or TCP RST reply on
/// `NftVerdict::Reject` (matching Linux `nft_reject_ipv4` / RFC 9293 semantics).
#[allow(clippy::too_many_arguments)]
fn apply_nft_ipv4_verdict(
    verdict: NftVerdict,
    proto: Option<Ipv4Proto>,
    ip_hdr: &Ipv4Header,
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    l4_bytes: &[u8],
    now_ms: u64,
) -> Option<ProcessResult> {
    match verdict {
        NftVerdict::Accept => None,
        NftVerdict::Drop => Some(ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        })),
        NftVerdict::Reject {
            reject_type,
            icmp_code,
        } => {
            if ip_hdr.dst.is_broadcast()
                || ip_hdr.dst.is_multicast()
                || ip_hdr.src.is_broadcast()
                || ip_hdr.src.is_multicast()
                || ip_hdr.src.is_unspecified()
            {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // NFT_REJECT_TCP_RST (1): emit TCP RST ONLY for non-RST TCP segments;
            // non-TCP packets are silently dropped without falling back to ICMP.
            if reject_type == 1 {
                if proto == Some(Ipv4Proto::Tcp) && ICMP_RATE_LIMITER.allow(now_ms) {
                    if let Ok(tcp_hdr) = parse_tcp_header(l4_bytes) {
                        let hdr_len = tcp_hdr.header_len();
                        if (tcp_hdr.flags & TCP_FLAG_RST) == 0
                            && l4_bytes.len() >= hdr_len
                            && hdr_len >= TCP_HEADER_MIN_LEN
                        {
                            let tcp_payload = &l4_bytes[hdr_len..];
                            let is_ack = tcp_hdr.flags & TCP_FLAG_ACK != 0;
                            let is_syn = tcp_hdr.flags & TCP_FLAG_SYN != 0;
                            let is_fin = tcp_hdr.flags & TCP_FLAG_FIN != 0;
                            let (seq_num, ack_num, flags) = if is_ack {
                                (tcp_hdr.ack_num, 0, TCP_FLAG_RST)
                            } else {
                                let mut seg_len = tcp_payload.len() as u32;
                                if is_syn {
                                    seg_len = seg_len.wrapping_add(1);
                                }
                                if is_fin {
                                    seg_len = seg_len.wrapping_add(1);
                                }
                                (
                                    0,
                                    tcp_hdr.seq_num.wrapping_add(seg_len),
                                    TCP_FLAG_RST | TCP_FLAG_ACK,
                                )
                            };
                            let rst_segment = build_tcp_segment(
                                ip_hdr.dst,
                                ip_hdr.src,
                                tcp_hdr.dst_port,
                                tcp_hdr.src_port,
                                seq_num,
                                ack_num,
                                flags,
                                0,
                                &[],
                            );
                            if !rst_segment.is_empty() {
                                let ip_reply = build_ipv4_header(
                                    ip_hdr.dst,
                                    ip_hdr.src,
                                    Ipv4Proto::Tcp,
                                    rst_segment.len() as u16,
                                    64,
                                );
                                let frame = build_ethernet_frame_from_parts(
                                    eth_hdr.src,
                                    our_mac,
                                    ETHERTYPE_IPV4,
                                    &[&ip_reply, &rst_segment],
                                );
                                if !frame.is_empty() {
                                    return Some(ProcessResult::Reply(
                                        PreparedReply::new(frame).with_firewall_reject(),
                                    ));
                                }
                            }
                        }
                    }
                }
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // RFC 1122 §3.2.2: never send ICMP errors in response to ICMP error messages.
            if proto == Some(Ipv4Proto::Icmp)
                && matches!(l4_bytes.first().copied(), Some(3 | 4 | 5 | 11 | 12))
            {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // Translate ICMPX inet reject codes (0=NO_ROUTE, 1=PORT_UNREACH, 2=HOST_UNREACH,
            // 3=ADMIN_PROHIBITED) to IPv4 ICMP wire codes.
            let wire_code = if reject_type == 2 {
                match icmp_code.unwrap_or(1) {
                    0 => 0,  // ICMP_NET_UNREACH
                    1 => 3,  // ICMP_PORT_UNREACH
                    2 => 1,  // ICMP_HOST_UNREACH
                    3 => 13, // ICMP_PKT_FILTERED
                    _ => 3,
                }
            } else {
                icmp_code.unwrap_or(3) // ICMP_PORT_UNREACH
            };
            let quoted = build_original_ip_for_reject(ip_hdr, l4_bytes);
            if quoted.is_empty() {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            let Ok(icmp) = build_dest_unreachable_limited(wire_code, &quoted, now_ms) else {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            };
            if !icmp_control_allowed(
                lsm::NetControlOp::IcmpError,
                ip_hdr.dst,
                ip_hdr.src,
                ICMP_TYPE_DEST_UNREACHABLE,
                wire_code,
            ) {
                return Some(ProcessResult::Dropped(DropReason::PolicyDenied));
            }
            let ip_reply = build_ipv4_header(
                ip_hdr.dst,
                ip_hdr.src,
                Ipv4Proto::Icmp,
                icmp.len() as u16,
                64,
            );
            let frame = build_ethernet_frame_from_parts(
                eth_hdr.src,
                our_mac,
                ETHERTYPE_IPV4,
                &[&ip_reply, &icmp],
            );
            if frame.is_empty() {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            Some(ProcessResult::Reply(
                PreparedReply::new(frame).with_firewall_reject(),
            ))
        }
    }
}

/// Translate an ingress IPv6 `nf_tables` verdict into `Option<ProcessResult>`,
/// emitting a rate-limited ICMPv6 Destination Unreachable or TCPv6 RST on `Reject`.
#[allow(clippy::too_many_arguments)]
fn apply_nft_ipv6_verdict(
    verdict: NftVerdict,
    ip6_hdr: &crate::ipv6::Ipv6Header,
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    l3_exact: &[u8],
    upper_next: u8,
    l4_bytes: &[u8],
    now_ms: u64,
) -> Option<ProcessResult> {
    match verdict {
        NftVerdict::Accept => None,
        NftVerdict::Drop => Some(ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        })),
        NftVerdict::Reject {
            reject_type,
            icmp_code,
        } => {
            if ip6_hdr.dst.is_multicast()
                || ip6_hdr.src.is_multicast()
                || ip6_hdr.src.is_unspecified()
                || !ICMP_RATE_LIMITER.allow(now_ms)
            {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // NFT_REJECT_TCP_RST (1): emit TCPv6 RST ONLY for non-RST TCP segments;
            // non-TCP packets drop silently without falling back to ICMPv6.
            if reject_type == 1 {
                if upper_next == IPV6_NEXT_TCP {
                    if let Ok(tcp_hdr) = parse_tcp_header(l4_bytes) {
                        let hdr_len = tcp_hdr.header_len();
                        if (tcp_hdr.flags & TCP_FLAG_RST) == 0
                            && l4_bytes.len() >= hdr_len
                            && hdr_len >= TCP_HEADER_MIN_LEN
                        {
                            let tcp_payload = &l4_bytes[hdr_len..];
                            let is_ack = tcp_hdr.flags & TCP_FLAG_ACK != 0;
                            let is_syn = tcp_hdr.flags & TCP_FLAG_SYN != 0;
                            let is_fin = tcp_hdr.flags & TCP_FLAG_FIN != 0;
                            let (seq_num, ack_num, flags) = if is_ack {
                                (tcp_hdr.ack_num, 0, TCP_FLAG_RST)
                            } else {
                                let mut seg_len = tcp_payload.len() as u32;
                                if is_syn {
                                    seg_len = seg_len.wrapping_add(1);
                                }
                                if is_fin {
                                    seg_len = seg_len.wrapping_add(1);
                                }
                                (
                                    0,
                                    tcp_hdr.seq_num.wrapping_add(seg_len),
                                    TCP_FLAG_RST | TCP_FLAG_ACK,
                                )
                            };
                            let mut rst = [0u8; TCP_HEADER_MIN_LEN];
                            rst[0..2].copy_from_slice(&tcp_hdr.dst_port.to_be_bytes());
                            rst[2..4].copy_from_slice(&tcp_hdr.src_port.to_be_bytes());
                            rst[4..8].copy_from_slice(&seq_num.to_be_bytes());
                            rst[8..12].copy_from_slice(&ack_num.to_be_bytes());
                            rst[12] = 0x50; // data offset = 5 (20 bytes)
                            rst[13] = flags;
                            let csum = crate::ipv6::compute_ipv6_upper_checksum(
                                ip6_hdr.dst,
                                ip6_hdr.src,
                                IPV6_NEXT_TCP,
                                &rst,
                            );
                            rst[16..18].copy_from_slice(&csum.to_be_bytes());
                            let ip6_reply = build_ipv6_header(
                                ip6_hdr.dst,
                                ip6_hdr.src,
                                IPV6_NEXT_TCP,
                                rst.len() as u16,
                                64,
                                0,
                                0,
                            );
                            if let Ok(frame) = try_build_ethernet_frame_from_parts(
                                eth_hdr.src,
                                our_mac,
                                ETHERTYPE_IPV6,
                                &[&ip6_reply, &rst],
                            ) {
                                return Some(ProcessResult::Reply(
                                    PreparedReply::new(frame).with_firewall_reject(),
                                ));
                            }
                        }
                    }
                }
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // RFC 4443 §2.4(e): never send ICMPv6 errors in response to ICMPv6 error or Redirect messages.
            if upper_next == IPV6_NEXT_ICMPV6
                && l4_bytes
                    .first()
                    .copied()
                    .is_none_or(|t| t < 128 || t == 137)
            {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                }));
            }
            // Translate ICMPX inet reject codes (0=NO_ROUTE, 1=PORT_UNREACH, 2=HOST_UNREACH,
            // 3=ADMIN_PROHIBITED) to ICMPv6 wire codes (default: 4 = ICMPV6_PORT_UNREACH).
            let wire_code = if reject_type == 2 {
                match icmp_code.unwrap_or(1) {
                    0 => 0, // ICMPV6_NOROUTE
                    1 => 4, // ICMPV6_PORT_UNREACH
                    2 => 3, // ICMPV6_ADDR_UNREACH
                    3 => 1, // ICMPV6_ADM_PROHIBITED
                    _ => 4,
                }
            } else {
                icmp_code.unwrap_or(4) // ICMPV6_PORT_UNREACH
            };
            // ICMPv6 Destination Unreachable (RFC 4443 §3.1: type=1, code, csum, 4 unused, invoking pkt).
            let copy_len = l3_exact.len().min(1232);
            let icmp_len = 8 + copy_len;
            if let Ok(mut icmp6) = WirePacket::try_zeroed(icmp_len) {
                let buf = icmp6.as_mut_slice();
                buf[0] = crate::ipv6::ICMPV6_TYPE_DEST_UNREACHABLE;
                buf[1] = wire_code;
                buf[8..8 + copy_len].copy_from_slice(&l3_exact[..copy_len]);
                let csum = crate::ipv6::compute_ipv6_upper_checksum(
                    ip6_hdr.dst,
                    ip6_hdr.src,
                    IPV6_NEXT_ICMPV6,
                    buf,
                );
                buf[2..4].copy_from_slice(&csum.to_be_bytes());
                let ip6_reply = build_ipv6_header(
                    ip6_hdr.dst,
                    ip6_hdr.src,
                    IPV6_NEXT_ICMPV6,
                    icmp_len as u16,
                    64,
                    0,
                    0,
                );
                if let Ok(frame) = try_build_ethernet_frame_from_parts(
                    eth_hdr.src,
                    our_mac,
                    ETHERTYPE_IPV6,
                    &[&ip6_reply, icmp6.as_slice()],
                ) {
                    return Some(ProcessResult::Reply(
                        PreparedReply::new(frame).with_firewall_reject(),
                    ));
                }
            }
            Some(ProcessResult::Dropped(DropReason::Firewall {
                rule_id: None,
                rejected: true,
            }))
        }
    }
}

/// Mediate a kernel-generated ICMP reply through the LSM
/// control-plane hook. `src_ip`/`dst_ip` are the reply's addresses.
#[inline]
fn icmp_control_allowed(
    op: lsm::NetControlOp,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    icmp_type: u8,
    icmp_code: u8,
) -> bool {
    lsm::hook_net_control(&lsm::NetControlCtx {
        op,
        src_ip: u32::from_be_bytes(src_ip.0),
        dst_ip: u32::from_be_bytes(dst_ip.0),
        proto_data: (u32::from(icmp_type) << 8) | u32::from(icmp_code),
    })
    .is_ok()
}

// ============================================================================
// Packet Handler
// ============================================================================

/// Process an incoming Ethernet frame.
///
/// This is the main entry point for packet processing. It:
/// 1. Parses the Ethernet header
/// 2. Validates the frame is addressed to us (unicast or broadcast)
/// 3. Routes to the appropriate protocol handler (IPv4, ARP, etc.)
/// 4. Returns any response packet that should be sent
///
/// # Security
///
/// - Only processes frames addressed to our MAC or broadcast
/// - Silently drops frames to other destinations (no error logged)
/// - R90-2 FIX: Network namespace ID is threaded from the receiving device
///   to socket delivery, ensuring namespace isolation for ingress traffic.
///
/// # Arguments
/// * `frame` - Raw Ethernet frame bytes
/// * `our_mac` - Our MAC address (for filtering and responses)
/// * `our_ip` - Our IP address (for filtering and responses)
/// * `stats` - Statistics counters
/// * `net_ns_id` - Network namespace of the receiving device
/// * `now_ms` - Current time in milliseconds (for rate limiting)
///
/// # Returns
/// `ProcessResult` indicating what action to take
/// Global telemetry counters for XDP `XDP_TX` and `XDP_REDIRECT` (`DEVMAP` / `CPUMAP`).
pub struct XdpRedirectStats {
    pub dev_ok: AtomicU64,
    pub cpu_ok: AtomicU64,
    pub tx_ok: AtomicU64,
    pub drops: AtomicU64,
}

impl XdpRedirectStats {
    const fn new() -> Self {
        Self {
            dev_ok: AtomicU64::new(0),
            cpu_ok: AtomicU64::new(0),
            tx_ok: AtomicU64::new(0),
            drops: AtomicU64::new(0),
        }
    }
}

static XDP_REDIRECT_STATS: XdpRedirectStats = XdpRedirectStats::new();

/// Access global `XDP_REDIRECT` / `XDP_TX` telemetry counters.
#[inline]
pub fn xdp_redirect_stats() -> &'static XdpRedirectStats {
    &XDP_REDIRECT_STATS
}

/// Per-CPU recursion guard capping chained `XDP_REDIRECT(DEVMAP)` hops so a
/// misconfigured `DEVMAP` cycle can never overflow the kernel stack.
const MAX_XDP_REDIRECT_DEPTH: usize = 4;
static XDP_REDIRECT_DEPTH: [AtomicUsize; cpu_local::MAX_CPUS] = {
    const ZERO: AtomicUsize = AtomicUsize::new(0);
    [ZERO; cpu_local::MAX_CPUS]
};

#[inline]
fn xdp_target_cpu_online(cpu: usize) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        cpu_local::is_cpu_online(cpu)
    }
}

/// Per-CPU RAII depth guard bounding nested `XDP_TX` / `XDP_REDIRECT` hops.
struct XdpDepthGuard(usize);

impl Drop for XdpDepthGuard {
    fn drop(&mut self) {
        XDP_REDIRECT_DEPTH[self.0].fetch_sub(1, Ordering::AcqRel);
    }
}

#[inline]
fn try_enter_xdp_depth() -> Option<XdpDepthGuard> {
    let cpu_slot = current_softnet_cpu();
    // lint-fetch-add: allow (bounded per-CPU recursion guard paired with XdpDepthGuard::drop fetch_sub)
    let prev_depth = XDP_REDIRECT_DEPTH[cpu_slot].fetch_add(1, Ordering::AcqRel);
    let guard = XdpDepthGuard(cpu_slot);
    if prev_depth >= MAX_XDP_REDIRECT_DEPTH {
        drop(guard);
        return None;
    }
    Some(guard)
}

/// Transmit a raw Layer-2 Ethernet frame to `dst_ifindex` inside `net_ns_id`
/// for `XDP_TX` or `XDP_REDIRECT(DEVMAP)`. Enforces the same namespace
/// authorization as regular egress (`eth0`, `veth`, `tap`, and VLAN
/// subinterfaces — encapsulating with the target 802.1Q tag when needed).
fn xdp_transmit_eth_frame(
    net_ns_id: u64,
    dst_ifindex: u32,
    frame: &[u8],
    now_ms: u64,
) -> Result<(), TxError> {
    xdp_transmit_eth_frame_pinned(net_ns_id, dst_ifindex, frame, now_ms, None)
}

fn xdp_transmit_eth_frame_pinned(
    net_ns_id: u64,
    dst_ifindex: u32,
    frame: &[u8],
    now_ms: u64,
    tx_device_pin: Option<(u32, u64)>,
) -> Result<(), TxError> {
    xdp_transmit_eth_frame_pinned_gen(net_ns_id, dst_ifindex, None, frame, now_ms, tx_device_pin)
}

fn xdp_transmit_eth_frame_pinned_gen(
    net_ns_id: u64,
    dst_ifindex: u32,
    expected_gen: Option<u64>,
    frame: &[u8],
    now_ms: u64,
    tx_device_pin: Option<(u32, u64)>,
) -> Result<(), TxError> {
    if frame.len() < ETH_HEADER_SIZE {
        return Err(TxError::InvalidBuffer);
    }
    let vlan_meta = if crate::vlan::is_vlan_ifindex(dst_ifindex) {
        Some(
            crate::vlan::resolve_vlan_tx_gen(net_ns_id, dst_ifindex, expected_gen)
                .ok_or(TxError::Unreachable)?,
        )
    } else {
        None
    };
    let leaf_gen = if let Some(ref vlan) = vlan_meta {
        Some(vlan.parent_link_gen)
    } else {
        expected_gen
    };
    let target_ifindex = vlan_meta
        .as_ref()
        .map(|v| v.parent_ifindex)
        .unwrap_or(dst_ifindex);
    let mut tagged_buf: Option<WirePacket> = None;
    if let Some(ref vlan) = vlan_meta {
        let (eth_hdr, vlan_tag, eth_payload) =
            crate::ethernet::parse_ethernet_vlan(frame).map_err(|_| TxError::InvalidBuffer)?;
        if vlan_tag.map(|t| t.vid) != Some(vlan.vlan_id) {
            let encapsulated = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
                eth_hdr.dst,
                eth_hdr.src,
                crate::ethernet::VlanTag::new(vlan.vlan_id),
                eth_hdr.ethertype,
                &[eth_payload],
            )
            .map_err(|_| TxError::NoMemory)?;
            tagged_buf = Some(encapsulated);
        }
    }
    let tx_frame = tagged_buf.as_deref().unwrap_or(frame);

    let res = if target_ifindex == crate::route::IFINDEX_ETH0 {
        if leaf_gen.is_some_and(|g| g != 0) {
            return Err(TxError::Unreachable);
        }
        if let Some((pin_idx, pin_gen)) = tx_device_pin {
            if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id, pin_gen) {
                return Err(TxError::FirewallDenied);
            }
        }
        let dev = resolve_authorized_tx_device(net_ns_id)?;
        if let Some((pin_idx, pin_gen)) = tx_device_pin {
            if !dev.matches_pin(pin_idx, pin_gen) {
                return Err(TxError::FirewallDenied);
            }
        }
        let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
        let mut buf = NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?;
        let data = buf
            .push_tail(tx_frame.len())
            .ok_or(TxError::InvalidBuffer)?;
        data.copy_from_slice(tx_frame);
        crate::packet_sock::tap_packet_frame(
            net_ns_id,
            crate::route::IFINDEX_ETH0,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            buf.data(),
        );
        dev.transmit(buf).map_err(|(err, _)| err)
    } else if let Some(peer) =
        crate::veth::resolve_veth_tx_peer_gen(net_ns_id, target_ifindex, leaf_gen)
    {
        let (eth_hdr, vlan_tag, eth_payload) =
            crate::ethernet::parse_ethernet_vlan(tx_frame).map_err(|_| TxError::InvalidBuffer)?;
        if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            let ip_pkt = match WirePacket::try_copy_from_slice(eth_payload) {
                Ok(pkt) => pkt,
                Err(_) => {
                    record_veth_hop_drop(target_ifindex, false);
                    return Err(TxError::NoMemory);
                }
            };
            // XDP reinjection gets a fresh virtual-hop delivery pass bounded by
            // `MAX_VETH_HOP_BUDGET` under its independent `MAX_XDP_REDIRECT_DEPTH` guard.
            let mut queue = VirtualHopQueue::new();
            match queue.push(VethHop {
                dst_ns_id: peer.peer_ns_id,
                in_ifindex: peer.peer_ifindex,
                link_gen: Some(peer.peer_link_gen),
                src_mac: eth_hdr.src,
                dst_mac: eth_hdr.dst,
                vlan_id: vlan_tag.map(|t| t.vid),
                depth: 0,
                ip_pkt,
            }) {
                Ok(()) => {
                    crate::veth::record_veth_transfer(
                        target_ifindex,
                        peer.peer_ifindex,
                        tx_frame.len(),
                    );
                    deliver_veth_chain_queue(&mut queue, now_ms);
                    Ok(())
                }
                Err(err) => {
                    record_veth_hop_drop(target_ifindex, true);
                    Err(err)
                }
            }
        } else if eth_hdr.ethertype == ETHERTYPE_IPV6 {
            let wire_frame = match WirePacket::try_copy_from_slice(tx_frame) {
                Ok(frame) => frame,
                Err(_) => {
                    record_veth_hop_drop(target_ifindex, false);
                    return Err(TxError::NoMemory);
                }
            };
            // Align initial IPv6 receiving-veth depth (`1`) with `transmit_ipv6_eth_frame_on_if`
            // (which starts egress at `0` and queues the receiving peer at `depth + 1 = 1`).
            // XDP reinjection runs with a fresh hop budget under `MAX_XDP_REDIRECT_DEPTH`.
            let mut queue = Ipv6VirtualHopQueue::new();
            match queue.push(Ipv6VirtualHop {
                ns_id: peer.peer_ns_id,
                ifindex: peer.peer_ifindex,
                link_gen: Some(peer.peer_link_gen),
                egress: false,
                vlan_id: vlan_tag.map(|t| t.vid),
                rx_mac: peer.peer_mac,
                depth: 1,
                frame: wire_frame,
            }) {
                Ok(()) => {
                    crate::veth::record_veth_transfer(
                        target_ifindex,
                        peer.peer_ifindex,
                        tx_frame.len(),
                    );
                    drain_ipv6_virtual_hops(&mut queue, now_ms);
                    Ok(())
                }
                Err(err) => {
                    record_veth_hop_drop(target_ifindex, true);
                    Err(err)
                }
            }
        } else {
            crate::veth::record_veth_transfer(target_ifindex, peer.peer_ifindex, tx_frame.len());
            // Non-IP L2 frame (ARP/etc.): tap onto peer AF_PACKET sockets.
            let pkttype = if eth_hdr.dst.is_broadcast() {
                crate::packet_sock::PACKET_BROADCAST
            } else if eth_hdr.dst.is_multicast() {
                crate::packet_sock::PACKET_MULTICAST
            } else if eth_hdr.dst == peer.peer_mac {
                crate::packet_sock::PACKET_HOST
            } else {
                crate::packet_sock::PACKET_OTHERHOST
            };
            crate::packet_sock::tap_packet_frame(
                peer.peer_ns_id,
                peer.peer_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                pkttype,
                tx_frame,
            );
            Ok(())
        }
    } else if let Some((mode, _mtu, _, _)) =
        crate::tuntap::resolve_tuntap_tx_gen(net_ns_id, target_ifindex, leaf_gen)
    {
        if mode == crate::tuntap::TunTapMode::Tap {
            let outer_ethertype = u16::from_be_bytes([tx_frame[12], tx_frame[13]]);
            crate::tuntap::enqueue_kernel_to_tuntap_gen(
                net_ns_id,
                target_ifindex,
                leaf_gen,
                tx_frame,
                outer_ethertype,
            )
            .map_err(tuntap_err_to_tx_error)?;
            crate::packet_sock::tap_packet_frame(
                net_ns_id,
                target_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                tx_frame,
            );
            Ok(())
        } else {
            Err(TxError::Unreachable)
        }
    } else {
        Err(TxError::Unreachable)
    };

    if res.is_ok() && vlan_meta.is_some() {
        crate::vlan::record_vlan_tx(net_ns_id, dst_ifindex, tx_frame.len());
    }
    res
}

/// Execute an `XDP_REDIRECT` verdict (`DEVMAP` / `bpf_redirect` or `CPUMAP`).
fn xdp_execute_redirect(
    target: crate::socket::XdpRedirectTarget,
    net_ns_id: NamespaceId,
    rx_ifindex: u32,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    frame: &[u8],
    now_ms: u64,
) -> bool {
    xdp_execute_redirect_pinned(
        target, net_ns_id, rx_ifindex, our_mac, our_ip, frame, now_ms, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn xdp_execute_redirect_pinned(
    target: crate::socket::XdpRedirectTarget,
    net_ns_id: NamespaceId,
    rx_ifindex: u32,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    frame: &[u8],
    now_ms: u64,
    ingress_pin: Option<(u32, u64)>,
) -> bool {
    xdp_execute_redirect_pinned_gen(
        target,
        net_ns_id,
        rx_ifindex,
        None,
        our_mac,
        our_ip,
        frame,
        now_ms,
        ingress_pin,
    )
}

#[allow(clippy::too_many_arguments)]
fn xdp_execute_redirect_pinned_gen(
    target: crate::socket::XdpRedirectTarget,
    net_ns_id: NamespaceId,
    rx_ifindex: u32,
    rx_link_gen: Option<u64>,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    frame: &[u8],
    now_ms: u64,
    ingress_pin: Option<(u32, u64)>,
) -> bool {
    let Some(_guard) = try_enter_xdp_depth() else {
        // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
        XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
        return false;
    };

    if let Some((pin_idx, pin_gen)) = ingress_pin {
        if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id.0, pin_gen)
            || !crate::socket::netns_device_tx_gate_open(pin_idx)
        {
            // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
            XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
            return false;
        }
    }

    match target {
        crate::socket::XdpRedirectTarget::Dev {
            ifindex: dst_ifindex,
            link_gen,
        } => {
            if xdp_transmit_eth_frame_pinned_gen(
                net_ns_id.0,
                dst_ifindex,
                link_gen,
                frame,
                now_ms,
                ingress_pin,
            )
            .is_ok()
            {
                // lint-fetch-add: allow (monotonic XDP devmap redirect telemetry counter)
                XDP_REDIRECT_STATS.dev_ok.fetch_add(1, Ordering::Relaxed);
                true
            } else {
                // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
        crate::socket::XdpRedirectTarget::Cpu(target_cpu) => {
            if !xdp_target_cpu_online(target_cpu) {
                // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let Ok(wire_frame) = WirePacket::try_copy_from_slice(frame) else {
                // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                return false;
            };
            let virtual_link_gen = if crate::is_virtual_ifindex(rx_ifindex) {
                let Some(vgen) = rx_link_gen
                    .or_else(|| crate::virtual_ifindex_generation(net_ns_id.0, rx_ifindex))
                else {
                    // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                    XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if rx_link_gen.is_some()
                    && crate::virtual_ifindex_generation(net_ns_id.0, rx_ifindex) != Some(vgen)
                {
                    // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                    XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                Some(vgen)
            } else {
                None
            };
            let item = LoopbackBacklogItem::XdpRedirectFrame {
                net_ns_id,
                rx_ifindex,
                virtual_link_gen,
                our_mac,
                our_ip,
                now_ms,
                ingress_pin,
                frame: wire_frame,
            };
            if enqueue_loopback_item_directed(target_cpu, item, true) {
                // lint-fetch-add: allow (monotonic XDP cpumap redirect telemetry counter)
                XDP_REDIRECT_STATS.cpu_ok.fetch_add(1, Ordering::Relaxed);
                // Explicit CPUMAP steering must wake `target_cpu` rather than
                // draining its backlog inline on the originating CPU.
                kick_net_rx_softirq(target_cpu, true);
                true
            } else {
                // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
        crate::socket::XdpRedirectTarget::None => {
            // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
            XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

/// Execute an Ethernet-level XDP verdict (`XDP_DROP`/`XDP_ABORTED`/`XDP_TX`/`XDP_REDIRECT`).
/// Returns `true` if XDP consumed the frame (caller must stop local RX delivery),
/// or `false` if `XDP_PASS` should proceed up the stack.
#[allow(clippy::too_many_arguments)]
fn handle_xdp_eth_verdict_gen(
    net_ns_id: NamespaceId,
    rx_ifindex: u32,
    rx_link_gen: Option<u64>,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    frame: &[u8],
    now_ms: u64,
    verdict: crate::socket::XdpVerdict,
) -> bool {
    handle_xdp_eth_verdict_pinned_gen(
        net_ns_id,
        rx_ifindex,
        rx_link_gen,
        our_mac,
        our_ip,
        frame,
        now_ms,
        verdict,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn handle_xdp_eth_verdict_pinned_gen(
    net_ns_id: NamespaceId,
    rx_ifindex: u32,
    rx_link_gen: Option<u64>,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    frame: &[u8],
    now_ms: u64,
    verdict: crate::socket::XdpVerdict,
    ingress_pin: Option<(u32, u64)>,
) -> bool {
    match verdict.action {
        crate::socket::XDP_DROP | crate::socket::XDP_ABORTED => true,
        crate::socket::XDP_TX => {
            let Some(_guard) = try_enter_xdp_depth() else {
                // lint-fetch-add: allow (monotonic XDP drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                return true;
            };
            if xdp_transmit_eth_frame_pinned_gen(
                net_ns_id.0,
                rx_ifindex,
                rx_link_gen,
                frame,
                now_ms,
                ingress_pin,
            )
            .is_ok()
            {
                // lint-fetch-add: allow (monotonic XDP_TX telemetry counter)
                XDP_REDIRECT_STATS.tx_ok.fetch_add(1, Ordering::Relaxed);
            } else {
                // lint-fetch-add: allow (monotonic XDP drop telemetry counter)
                XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
            }
            true
        }
        crate::socket::XDP_REDIRECT => {
            let _ = xdp_execute_redirect_pinned_gen(
                verdict.redirect,
                net_ns_id,
                rx_ifindex,
                rx_link_gen,
                our_mac,
                our_ip,
                frame,
                now_ms,
                ingress_pin,
            );
            true
        }
        _ => false,
    }
}

/// Tap an Ethernet frame onto `AF_PACKET` sockets for `ifindex`, decapsulating
/// the 802.1Q tag into the logical untagged Ethernet frame whenever `ifindex`
/// is a VLAN sub-interface while keeping the tagged wire frame for non-VLAN
/// (parent) interfaces.
fn tap_packet_frame_logical(
    ns_id: u64,
    ifindex: u32,
    pkttype: u8,
    eth_hdr: &EthHeader,
    l3_payload: &[u8],
    wire_frame: &[u8],
) {
    if !crate::packet_sock::has_active_packet_sockets() {
        return;
    }
    if crate::vlan::is_vlan_ifindex(ifindex) {
        if let Ok(untagged) = try_build_ethernet_frame_from_parts(
            eth_hdr.dst,
            eth_hdr.src,
            eth_hdr.ethertype,
            &[l3_payload],
        ) {
            crate::packet_sock::tap_packet_frame(
                ns_id,
                ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                pkttype,
                untagged.as_slice(),
            );
        }
    } else {
        crate::packet_sock::tap_packet_frame(
            ns_id,
            ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            pkttype,
            wire_frame,
        );
    }
}

/// Process a received Ethernet frame.
///
/// # D3 NETNS-DATAPLANE-CONFIG: Per-namespace ARP cache
/// Looks up the namespace's ARP cache using `net_ns_id` instead of accepting
/// it as a parameter. This implements per-namespace dataplane state.
pub fn process_frame(
    frame: &[u8],
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
) -> ProcessResult {
    process_frame_inner(
        frame,
        our_mac,
        our_ip,
        stats,
        net_ns_id,
        now_ms,
        true,
        crate::route::IFINDEX_ETH0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn process_frame_for_ingress(
    frame: &[u8],
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
    ingress_pin: Option<(u32, u64)>,
) -> ProcessResult {
    process_frame_inner(
        frame,
        our_mac,
        our_ip,
        stats,
        net_ns_id,
        now_ms,
        true,
        crate::route::IFINDEX_ETH0,
        ingress_pin,
    )
}

#[allow(clippy::too_many_arguments)]
fn process_frame_inner(
    frame: &[u8],
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
    allow_xdp: bool,
    parent_ifindex: u32,
    ingress_pin: Option<(u32, u64)>,
) -> ProcessResult {
    process_frame_inner_gen(
        frame,
        our_mac,
        our_ip,
        stats,
        net_ns_id,
        now_ms,
        allow_xdp,
        parent_ifindex,
        None,
        None,
        ingress_pin,
    )
}

#[allow(clippy::too_many_arguments)]
fn process_frame_inner_gen(
    frame: &[u8],
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
    allow_xdp: bool,
    parent_ifindex: u32,
    parent_link_gen: Option<u64>,
    expected_vlan: Option<(u32, u64)>,
    ingress_pin: Option<(u32, u64)>,
) -> ProcessResult {
    stats.inc_rx_packets();

    // Parse Ethernet header (including optional IEEE 802.1Q VLAN tag).
    let (eth_hdr, vlan_tag, eth_payload) = match crate::ethernet::parse_ethernet_vlan(frame) {
        Ok(result) => result,
        Err(_) => {
            stats.inc_rx_errors();
            return ProcessResult::Dropped(DropReason::EthParseError);
        }
    };
    let (rx_ifindex, rx_link_gen) = if let Some(tag) = vlan_tag {
        let Some((vlan_idx, vlan_gen)) = crate::vlan::lookup_vlan_by_parent_and_vid_checked(
            net_ns_id.0,
            parent_ifindex,
            parent_link_gen,
            tag.vid,
            expected_vlan,
        ) else {
            return ProcessResult::Handled;
        };
        crate::vlan::record_vlan_rx(net_ns_id.0, vlan_idx, frame.len());
        (vlan_idx, Some(vlan_gen))
    } else if expected_vlan.is_some() {
        return ProcessResult::Handled;
    } else {
        (parent_ifindex, parent_link_gen)
    };

    // XDP ingress hook (runs at earliest L2 RX point before MAC/AF_PACKET/IP).
    if allow_xdp {
        if let Some(hooks) = crate::socket::bpf_net_hooks() {
            if hooks.has_active_xdp() {
                let verdict = hooks.run_xdp_verdict(net_ns_id.0, rx_ifindex, frame);
                if handle_xdp_eth_verdict_pinned_gen(
                    net_ns_id,
                    rx_ifindex,
                    rx_link_gen,
                    our_mac,
                    our_ip,
                    frame,
                    now_ms,
                    verdict,
                    ingress_pin,
                ) {
                    return ProcessResult::Handled;
                }
            }
        }
    }

    // MAC filtering: accept frames addressed to us, broadcast, IPv6 Ethernet
    // multicast (33:33:xx:xx:xx:xx, RFC 2464 §7), or IPv4 Ethernet multicast
    // (01:00:5e:00:00:00..01:00:5e:7f:ff:ff, RFC 1112 §6.4).
    let is_ipv6_mcast_mac =
        eth_hdr.ethertype == ETHERTYPE_IPV6 && eth_hdr.dst.0[0] == 0x33 && eth_hdr.dst.0[1] == 0x33;
    let is_ipv4_mcast_mac = eth_hdr.ethertype == ETHERTYPE_IPV4
        && eth_hdr.dst.0[0] == 0x01
        && eth_hdr.dst.0[1] == 0x00
        && eth_hdr.dst.0[2] == 0x5e
        && (eth_hdr.dst.0[3] & 0x80) == 0;
    if eth_hdr.dst != our_mac
        && !eth_hdr.dst.is_broadcast()
        && !is_ipv6_mcast_mac
        && !is_ipv4_mcast_mac
    {
        // Not for us - silently drop without incrementing error counter
        return ProcessResult::Handled;
    }

    let pkttype = if eth_hdr.dst.is_broadcast() {
        crate::packet_sock::PACKET_BROADCAST
    } else if eth_hdr.dst.is_multicast() {
        crate::packet_sock::PACKET_MULTICAST
    } else {
        crate::packet_sock::PACKET_HOST
    };
    tap_packet_frame_logical(
        net_ns_id.0,
        rx_ifindex,
        pkttype,
        &eth_hdr,
        eth_payload,
        frame,
    );

    // Route to protocol handler
    let mut result = match eth_hdr.ethertype {
        ETHERTYPE_IPV4 => {
            // Validate IPv4 header and enforce nf_tables NF_INET_PRE_ROUTING
            // BEFORE PREROUTING NAT and the local-vs-forward split so forwarded
            // and DNAT'd packets can never bypass PRE_ROUTING.
            let pre_verdict_result = if nft_has_active_hooks() {
                match parse_ipv4(eth_payload) {
                    Ok((pre_hdr, _, _pre_l4)) => {
                        let exact_len = usize::from(pre_hdr.total_len).min(eth_payload.len());
                        let eth_bytes = eth_header_bytes(&eth_hdr);
                        match nft_check_ipv4_slice(
                            net_ns_id.0,
                            NF_INET_PRE_ROUTING,
                            &eth_payload[..exact_len],
                            pre_hdr.header_len(),
                            &eth_bytes,
                            pre_hdr.protocol,
                            rx_ifindex,
                            0,
                            None,
                        ) {
                            NftVerdict::Accept => None,
                            NftVerdict::Drop => {
                                Some(ProcessResult::Dropped(DropReason::Firewall {
                                    rule_id: None,
                                    rejected: false,
                                }))
                            }
                            // PRE_ROUTING forbids reject replies before local-dst validation.
                            NftVerdict::Reject { .. } => {
                                Some(ProcessResult::Dropped(DropReason::Firewall {
                                    rule_id: None,
                                    rejected: true,
                                }))
                            }
                        }
                    }
                    Err(err) => {
                        stats.inc_rx_errors();
                        Some(ProcessResult::Dropped(DropReason::Ipv4Error(err)))
                    }
                }
            } else {
                None
            };
            if let Some(early) = pre_verdict_result {
                early
            } else if crate::nat::has_nat_or_forward(net_ns_id.0) {
                if let Err(err) = parse_ipv4(eth_payload) {
                    stats.inc_rx_errors();
                    return ProcessResult::Dropped(DropReason::Ipv4Error(err));
                }
                let Ok(mut ip_pkt) = WirePacket::try_copy_from_slice(eth_payload) else {
                    stats.inc_rx_errors();
                    return ProcessResult::Handled;
                };
                let prerouting =
                    crate::nat::apply_prerouting_nat(net_ns_id.0, ip_pkt.as_mut_slice(), now_ms);
                if prerouting.is_drop() {
                    stats.inc_rx_errors();
                    return ProcessResult::Handled;
                }
                let pending_dnat = prerouting.pending_binding();
                if let Ok((ip_hdr, _, _)) = parse_ipv4(ip_pkt.as_slice()) {
                    let is_local = if crate::vlan::is_vlan_ifindex(rx_ifindex) {
                        crate::vlan::vlan_has_ip(net_ns_id.0, rx_ifindex, ip_hdr.dst)
                            || ip_hdr.dst.is_broadcast()
                            || ip_hdr.dst.is_multicast()
                    } else {
                        ip_hdr.dst == our_ip
                            || ip_hdr.dst.is_broadcast()
                            || ip_hdr.dst.is_multicast()
                            || is_local_non_vlan_virtual_ip(net_ns_id.0, ip_hdr.dst)
                    };
                    if !is_local && crate::nat::is_ip_forward_enabled(net_ns_id.0) {
                        forward_ipv4_packet(
                            net_ns_id.0,
                            ip_pkt,
                            now_ms,
                            prerouting.is_reverse_reply(),
                            pending_dnat,
                            rx_ifindex,
                        );
                        return ProcessResult::Handled;
                    }
                }
                let mut local_res = process_ipv4_inner(
                    ip_pkt.as_slice(),
                    &eth_hdr,
                    our_mac,
                    our_ip,
                    stats,
                    net_ns_id,
                    now_ms,
                    false,
                    rx_ifindex,
                    true,
                );
                if let Some(binding) = pending_dnat {
                    let accepted_by_firewall = match &local_res {
                        ProcessResult::Dropped(_) => false,
                        ProcessResult::Reply(r) if r.is_firewall_reject => false,
                        _ => true,
                    };
                    if accepted_by_firewall && !crate::nat::commit_nat_binding(binding) {
                        local_res = ProcessResult::Handled;
                    }
                }
                // Fall through to egress-firewall check and `PreparedReply::authorize()` below.
                local_res
            } else {
                // Pass network namespace and ingress ifindex to IPv4 handler
                process_ipv4_inner(
                    eth_payload,
                    &eth_hdr,
                    our_mac,
                    our_ip,
                    stats,
                    net_ns_id,
                    now_ms,
                    false,
                    rx_ifindex,
                    true,
                )
            }
        }
        ETHERTYPE_IPV6 => process_ipv6_on_if_gen(
            eth_payload,
            &eth_hdr,
            our_mac,
            stats,
            net_ns_id,
            rx_ifindex,
            rx_link_gen,
            now_ms,
        ),
        ETHERTYPE_ARP => {
            // Do not process VLAN-tagged ARP against untagged eth0 ARP cache or emit untagged ARP replies.
            if vlan_tag.is_some() {
                return ProcessResult::Handled;
            }
            // Resolve the RECEIVING namespace's ARP cache
            // through the kernel_core hook. Fail-closed: an ARP frame may only
            // be learned into (and answered from) the cache of a LIVE, resolved
            // namespace — an unknown/destroyed ns, or a pre-registration RX
            // (no hook yet), drops the frame rather than touching any shared
            // cache. The hook returns the cache Arc, never a namespace handle,
            // so no namespace reference is held across ARP processing.
            //
            // RX-WIRING CONTRACT (Codex round-2): pre-registration this drops
            // root-ns ARP too. There is no production RX caller today; the
            // future ingress loop MUST start only after kernel_core registers
            // the hooks (assert at wiring time), and must decide its own
            // policy for a namespace dying mid-frame (the `Some` below proves
            // liveness at lookup only — see `NetNsDeviceHooks::ns_arp_cache`).
            let arp_cache = match crate::socket::netns_arp_cache(net_ns_id.0) {
                Some(cache) => cache,
                None => {
                    stats.inc_rx_errors();
                    return ProcessResult::Dropped(DropReason::NetNsUnavailable);
                }
            };
            let mut arp_cache_guard = arp_cache.lock();
            if !arp_cache_guard.allows_identity(our_ip, our_mac) {
                return ProcessResult::Dropped(DropReason::NetNsUnavailable);
            }
            // Validate physical ingress device ownership generation AND primary-NIC
            // status strictly under `arp_cache_guard` so a paused RX poll from a
            // moved-out or demoted NIC (even sharing the same MAC on another LAN)
            // cannot insert stale peer mappings into the new primary LAN's cache.
            if let Some((pin_idx, pin_gen)) = ingress_pin {
                if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id.0, pin_gen) {
                    return ProcessResult::Dropped(DropReason::NetNsUnavailable);
                }
                let still_primary = !(0..pin_idx).any(|earlier| {
                    crate::socket::netns_device_ownership(earlier)
                        .is_some_and(|(o, _)| o == net_ns_id.0)
                });
                if !still_primary {
                    return ProcessResult::Dropped(DropReason::NetNsUnavailable);
                }
            }

            // Process ARP packet
            match process_arp(
                eth_payload,
                our_mac,
                our_ip,
                &mut arp_cache_guard,
                &stats.arp_stats,
                now_ms,
            ) {
                ArpResult::Handled => ProcessResult::Handled,
                ArpResult::Reply(frame) => ProcessResult::Reply(
                    PreparedReply::new(frame).with_stat(PreparedReplyStat::ArpReply),
                ),
                ArpResult::Dropped(e) => ProcessResult::Dropped(DropReason::ArpError(e)),
            }
        }
        _ => {
            stats.inc_unsupported_proto();
            ProcessResult::Dropped(DropReason::UnsupportedEtherType)
        }
    };

    // If ingress arrived on an 802.1Q VLAN over eth0, re-tag any generated reply
    // with the ingress VLAN tag before egress firewall evaluation so VLAN replies
    // never leak untagged onto the native LAN.
    if let (Some(tag), ProcessResult::Reply(ref mut reply_frame)) = (vlan_tag, &mut result) {
        match crate::ethernet::try_retag_ethernet_frame(&reply_frame.frame, tag) {
            Ok(tagged) => {
                reply_frame.frame = tagged;
            }
            Err(_) => {
                return ProcessResult::Handled;
            }
        }
    }

    // All ingress reply frames (ICMP echo replies, TCP RSTs, firewall REJECT
    // responses, ARP replies) were previously returned directly to the caller, bypassing the
    // egress firewall added in R161-7. Intercept every Reply here and apply the egress
    // firewall before allowing the frame to leave. Frames that fail the egress check are
    // silently dropped so the caller sees Dropped(Firewall) instead of Reply.
    if let ProcessResult::Reply(ref mut reply_frame) = result {
        reply_frame.set_out_ifindex(rx_ifindex);
        let egress_class = reply_frame.egress_class;
        let gen_before = nft_current_generation();
        if !matches!(
            egress_firewall_allows_prepared(
                reply_frame,
                net_ns_id.0,
                now_ms,
                egress_class,
                false,
                rx_ifindex,
                reply_frame.nft_gen,
            ),
            EgressFirewallDecision::Allow
        ) {
            return ProcessResult::Dropped(DropReason::Firewall {
                rule_id: None,
                rejected: false,
            });
        }
        reply_frame.mark_nft_checked(gen_before);
        // REVIEW FIX: policy acceptance authorizes preparation only.
        // Conntrack and socket-visible completion remain deferred until the
        // caller successfully queues this non-cloneable reply owner.
        reply_frame.authorize(net_ns_id.0, now_ms);
    }
    result
}

/// Structurally validated transport metadata used by both direct egress and
/// prepared-reply policy evaluation.
///
/// Firewall classification must never run on raw port bytes from
/// a malformed TCP/UDP packet. Keeping the parsed header here also prevents the
/// transmit path from validating one representation and committing another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidatedTransport {
    Tcp(TcpHeader),
    Udp(UdpHeader),
    Other,
}

impl ValidatedTransport {
    #[inline]
    fn ports(self) -> (Option<u16>, Option<u16>) {
        match self {
            Self::Tcp(header) => (Some(header.src_port), Some(header.dst_port)),
            Self::Udp(header) => (Some(header.src_port), Some(header.dst_port)),
            Self::Other => (None, None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportValidationError {
    Tcp(TcpError),
    Udp(UdpError),
}

fn validate_transport_payload(
    proto: Ipv4Proto,
    payload: &[u8],
) -> Result<ValidatedTransport, TransportValidationError> {
    match proto {
        Ipv4Proto::Tcp => parse_tcp_header(payload)
            .map(ValidatedTransport::Tcp)
            .map_err(TransportValidationError::Tcp),
        Ipv4Proto::Udp => {
            let header = parse_udp_header(payload).map_err(TransportValidationError::Udp)?;
            if header.length as usize != payload.len() {
                return Err(TransportValidationError::Udp(UdpError::LengthMismatch));
            }
            Ok(ValidatedTransport::Udp(header))
        }
        _ => Ok(ValidatedTransport::Other),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgressFirewallDecision {
    Allow,
    Deny,
    Malformed,
}

#[cfg(feature = "conntrack")]
fn egress_ct_decision_and_observation(
    net_ns_id: u64,
    proto: Ipv4Proto,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: Option<u16>,
    dst_port: Option<u16>,
    egress_class: PreparedEgressClass,
) -> (
    Option<crate::conntrack::CtDecision>,
    crate::conntrack::CtIngressObservation,
) {
    use crate::conntrack::{conntrack_table, CtDecision, FlowKey};

    let proto_u8 = match proto {
        Ipv4Proto::Tcp => 6u8,
        Ipv4Proto::Udp => 17u8,
        Ipv4Proto::Icmp => 1u8,
        Ipv4Proto::Igmp => 2u8,
    };
    let (key, packet_dir) = FlowKey::from_packet(
        net_ns_id,
        proto_u8,
        src_ip,
        dst_ip,
        src_port.unwrap_or(0),
        dst_port.unwrap_or(0),
    );
    let table = conntrack_table();
    let (entry, obs) = table.lookup_with_observation(&key);

    let decision = match egress_class {
        PreparedEgressClass::IngressReply => Some(match entry {
            Some(_) => CtDecision::Established,
            None => CtDecision::Related,
        }),
        PreparedEgressClass::DeferredOutbound => entry.map(|entry| {
            let is_stateless_reply = matches!(
                entry.state,
                crate::conntrack::CtProtoState::Udp(_) | crate::conntrack::CtProtoState::Icmp(_)
            ) && packet_dir != entry.initiator_dir;
            if entry.seen_reply || is_stateless_reply {
                CtDecision::Established
            } else {
                CtDecision::New
            }
        }),
    };
    (decision, obs)
}

#[cfg(feature = "conntrack")]
fn egress_ct_decision_and_incarnation(
    net_ns_id: u64,
    proto: Ipv4Proto,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: Option<u16>,
    dst_port: Option<u16>,
    egress_class: PreparedEgressClass,
) -> (
    Option<crate::conntrack::CtDecision>,
    Option<core::num::NonZeroU64>,
) {
    let (decision, obs) = egress_ct_decision_and_observation(
        net_ns_id,
        proto,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        egress_class,
    );
    (decision, obs.committed_incarnation())
}

#[cfg(feature = "conntrack")]
fn egress_ct_decision(
    net_ns_id: u64,
    proto: Ipv4Proto,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: Option<u16>,
    dst_port: Option<u16>,
    egress_class: PreparedEgressClass,
) -> Option<crate::conntrack::CtDecision> {
    egress_ct_decision_and_incarnation(
        net_ns_id,
        proto,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        egress_class,
    )
    .0
}

/// Evaluate a prepared frame against the egress firewall.
///
/// Parses the complete Ethernet+IPv4 frame, extracts protocol/port information,
/// and evaluates the egress firewall rules for the given namespace. Returns
/// Returns a typed decision so prepared-reply callers can distinguish a
/// malformed generated frame from a valid frame denied by policy.
///
/// ARP frames (non-IPv4) are always allowed because ARP has no IP-level firewall
/// semantics. Malformed kernel-generated frames fail closed.
#[cfg(feature = "conntrack")]
fn egress_firewall_allows_prepared(
    frame: &[u8],
    net_ns_id: u64,
    now_ms: u64,
    egress_class: PreparedEgressClass,
    is_loopback: bool,
    oif: u32,
    already_checked_nft_gen: Option<u64>,
) -> EgressFirewallDecision {
    // Parse Ethernet header (including optional 802.1Q VLAN tag); non-IPv4 frames
    // (ARP, etc.) are passed through. Nested QinQ tags fail closed as Malformed.
    let (eth_hdr, _vlan_tag, ip_payload) = match crate::ethernet::parse_ethernet_vlan(frame) {
        Ok(r) => r,
        Err(_) => return EgressFirewallDecision::Malformed,
    };
    let eth_bytes = eth_header_bytes(&eth_hdr);
    let skip_nft = already_checked_nft_gen.is_some_and(|g| g == nft_current_generation());
    if eth_hdr.ethertype != ETHERTYPE_IPV4 {
        if eth_hdr.ethertype == ETHERTYPE_IPV6 {
            // Fail closed on malformed kernel-generated IPv6 replies and enforce
            // nf_tables LOCAL_OUT + POST_ROUTING unless already evaluated at this generation.
            let Some((l3_exact, l4_off, upper_next)) = unwrap_ipv6_for_nft(ip_payload) else {
                return EgressFirewallDecision::Malformed;
            };
            if !skip_nft
                && (!matches!(
                    nft_check_ipv6_slice(
                        net_ns_id,
                        NF_INET_LOCAL_OUT,
                        l3_exact,
                        l4_off,
                        &eth_bytes,
                        upper_next,
                        0,
                        oif,
                    ),
                    NftVerdict::Accept
                ) || !matches!(
                    nft_check_ipv6_slice(
                        net_ns_id,
                        NF_INET_POST_ROUTING,
                        l3_exact,
                        l4_off,
                        &eth_bytes,
                        upper_next,
                        0,
                        oif,
                    ),
                    NftVerdict::Accept
                ))
            {
                return EgressFirewallDecision::Deny;
            }
            return EgressFirewallDecision::Allow;
        }
        return EgressFirewallDecision::Allow;
    }

    // Parse IPv4 header (loopback replies may carry 127.0.0.0/8 source).
    let (ip_hdr, _opts, l4_bytes) = if is_loopback {
        match parse_ipv4_loopback(ip_payload) {
            Ok(r) => r,
            Err(_) => return EgressFirewallDecision::Malformed,
        }
    } else {
        match parse_ipv4(ip_payload) {
            Ok(r) => r,
            Err(_) => return EgressFirewallDecision::Malformed,
        }
    };

    let proto = match ip_hdr.proto() {
        Some(p) => p,
        None => return EgressFirewallDecision::Malformed,
    };

    let transport = match validate_transport_payload(proto, l4_bytes) {
        Ok(transport) => transport,
        Err(_) => return EgressFirewallDecision::Malformed,
    };
    let (src_port, dst_port) = transport.ports();

    // Ingress replies must never be classified `New`; an unmatched
    // reply floors to Related so default policy can admit legitimate responses.
    // Parked outbound data is different: policy may have changed while ARP was
    // unresolved, so it retains the direct path's actual NEW/lookup result and
    // cannot inherit the reply-only Related floor.
    let ct_decision = egress_ct_decision(
        net_ns_id,
        proto,
        ip_hdr.src,
        ip_hdr.dst,
        src_port,
        dst_port,
        egress_class,
    );

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto,
        src_port,
        dst_port,
        ct_state: ct_decision,
        is_loopback,
    };

    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return EgressFirewallDecision::Deny;
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    crate::firewall::log_match(&fw_verdict, &fw_pkt, now_ms);

    if !matches!(fw_verdict.action, FirewallAction::Accept) {
        return EgressFirewallDecision::Deny;
    }
    if !skip_nft {
        let exact_len = usize::from(ip_hdr.total_len).min(ip_payload.len());
        let l3_exact = &ip_payload[..exact_len];
        let l4_off = ip_hdr.header_len();
        if !matches!(
            nft_check_ipv4_slice(
                net_ns_id,
                NF_INET_LOCAL_OUT,
                l3_exact,
                l4_off,
                &eth_bytes,
                proto as u8,
                0,
                oif,
                ct_decision,
            ),
            NftVerdict::Accept
        ) || !matches!(
            nft_check_ipv4_slice(
                net_ns_id,
                NF_INET_POST_ROUTING,
                l3_exact,
                l4_off,
                &eth_bytes,
                proto as u8,
                0,
                oif,
                ct_decision,
            ),
            NftVerdict::Accept
        ) {
            return EgressFirewallDecision::Deny;
        }
    }
    EgressFirewallDecision::Allow
}

/// Evaluate STATELESS egress rules on prepared frames in
/// non-conntrack builds instead of bypassing the firewall entirely.
///
/// The previous non-conntrack variant returned `true` unconditionally, so a
/// stateless egress DROP/REJECT rule (src/dst IP, port, proto — all evaluable
/// without conntrack since `CtStateMask::matches(None)` is true for ANY-masked
/// rules) was enforced on the TX path but silently bypassed for every
/// locally-generated reply frame (ICMP echo replies, TCP RSTs, REJECT responses).
/// This mirrors the conntrack variant's parse+evaluate path with `ct_state: None`,
/// closing the asymmetric-enforcement gap; parked outbound data takes the same
/// stateless path because no conntrack classification exists in this build.
///
/// Non-IPv4 (ARP, etc.) passes through; malformed generated frames fail closed, matching
/// the conntrack variant's behavior for kernel-generated replies.
#[cfg(not(feature = "conntrack"))]
fn egress_firewall_allows_prepared(
    frame: &[u8],
    net_ns_id: u64,
    now_ms: u64,
    _egress_class: PreparedEgressClass,
    is_loopback: bool,
    oif: u32,
    already_checked_nft_gen: Option<u64>,
) -> EgressFirewallDecision {
    let (eth_hdr, _vlan_tag, ip_payload) = match crate::ethernet::parse_ethernet_vlan(frame) {
        Ok(r) => r,
        Err(_) => return EgressFirewallDecision::Malformed,
    };
    let eth_bytes = eth_header_bytes(&eth_hdr);
    let skip_nft = already_checked_nft_gen.is_some_and(|g| g == nft_current_generation());
    if eth_hdr.ethertype != ETHERTYPE_IPV4 {
        if eth_hdr.ethertype == ETHERTYPE_IPV6 {
            let Some((l3_exact, l4_off, upper_next)) = unwrap_ipv6_for_nft(ip_payload) else {
                return EgressFirewallDecision::Malformed;
            };
            if !skip_nft
                && (!matches!(
                    nft_check_ipv6_slice(
                        net_ns_id,
                        NF_INET_LOCAL_OUT,
                        l3_exact,
                        l4_off,
                        &eth_bytes,
                        upper_next,
                        0,
                        oif,
                    ),
                    NftVerdict::Accept
                ) || !matches!(
                    nft_check_ipv6_slice(
                        net_ns_id,
                        NF_INET_POST_ROUTING,
                        l3_exact,
                        l4_off,
                        &eth_bytes,
                        upper_next,
                        0,
                        oif,
                    ),
                    NftVerdict::Accept
                ))
            {
                return EgressFirewallDecision::Deny;
            }
            return EgressFirewallDecision::Allow;
        }
        return EgressFirewallDecision::Allow;
    }

    let (ip_hdr, _opts, l4_bytes) = if is_loopback {
        match parse_ipv4_loopback(ip_payload) {
            Ok(r) => r,
            Err(_) => return EgressFirewallDecision::Malformed,
        }
    } else {
        match parse_ipv4(ip_payload) {
            Ok(r) => r,
            Err(_) => return EgressFirewallDecision::Malformed,
        }
    };

    let proto = match ip_hdr.proto() {
        Some(p) => p,
        None => return EgressFirewallDecision::Malformed,
    };

    let transport = match validate_transport_payload(proto, l4_bytes) {
        Ok(transport) => transport,
        Err(_) => return EgressFirewallDecision::Malformed,
    };
    let (src_port, dst_port) = transport.ports();

    // No conntrack: only stateless rules can match (ct_state = None).
    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto,
        src_port,
        dst_port,
        ct_state: None,
        is_loopback,
    };

    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return EgressFirewallDecision::Deny;
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    crate::firewall::log_match(&fw_verdict, &fw_pkt, now_ms);

    if !matches!(fw_verdict.action, FirewallAction::Accept) {
        return EgressFirewallDecision::Deny;
    }
    if !skip_nft {
        let exact_len = usize::from(ip_hdr.total_len).min(ip_payload.len());
        let l3_exact = &ip_payload[..exact_len];
        let l4_off = ip_hdr.header_len();
        if !matches!(
            nft_check_ipv4_slice(
                net_ns_id,
                NF_INET_LOCAL_OUT,
                l3_exact,
                l4_off,
                &eth_bytes,
                proto as u8,
                0,
                oif,
                None,
            ),
            NftVerdict::Accept
        ) || !matches!(
            nft_check_ipv4_slice(
                net_ns_id,
                NF_INET_POST_ROUTING,
                l3_exact,
                l4_off,
                &eth_bytes,
                proto as u8,
                0,
                oif,
                None,
            ),
            NftVerdict::Accept
        ) {
            return EgressFirewallDecision::Deny;
        }
    }
    EgressFirewallDecision::Allow
}

/// Process an incoming wire IPv6 packet on `eth0` (RFC 8200 / ICMPv6 / NDP / MLD / UDP / TCP).
#[cfg(test)]
fn process_ipv6(
    packet: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
) -> ProcessResult {
    process_ipv6_on_if(
        packet,
        eth_hdr,
        our_mac,
        stats,
        net_ns_id,
        crate::route::IFINDEX_ETH0,
        now_ms,
    )
}

/// Walk IPv6 extension headers starting at a Hop-by-Hop Options payload to check
/// RFC 4443 §2.4(e) ICMPv6 error suppression rules: return `true` (suppress reply)
/// when the invoking packet is an ICMPv6 error (`type < 128`), an ICMPv6 Redirect
/// (`type == 137`), a non-initial fragment, or when extension headers prevent
/// establishing the upper-layer protocol cleanly.
fn invoking_hbh_suppresses_icmpv6_error(hbh_payload: &[u8]) -> bool {
    if hbh_payload.len() < 8 {
        return true;
    }
    let mut cur_next = hbh_payload[0];
    let mut off = (usize::from(hbh_payload[1]) + 1) * 8;
    for _ in 0..8 {
        if off > hbh_payload.len() {
            return true;
        }
        match cur_next {
            // Hop-by-Hop (0), Routing (43), Destination Options (60)
            0 | 43 | 60 => {
                if off + 2 > hbh_payload.len() {
                    return true;
                }
                let next = hbh_payload[off];
                let hdr_len = (usize::from(hbh_payload[off + 1]) + 1) * 8;
                cur_next = next;
                off = off.saturating_add(hdr_len);
            }
            // Fragment (44): RFC 4443 §2.4(e) suppresses errors for non-initial fragments
            44 => {
                if off + 8 > hbh_payload.len() {
                    return true;
                }
                let frag_off =
                    u16::from_be_bytes([hbh_payload[off + 2], hbh_payload[off + 3]]) >> 3;
                if frag_off != 0 {
                    return true;
                }
                cur_next = hbh_payload[off];
                off = off.saturating_add(8);
            }
            // Authentication Header (51)
            51 => {
                if off + 2 > hbh_payload.len() {
                    return true;
                }
                let next = hbh_payload[off];
                let hdr_len = (usize::from(hbh_payload[off + 1]) + 2) * 4;
                cur_next = next;
                off = off.saturating_add(hdr_len);
            }
            IPV6_NEXT_ICMPV6 => {
                return hbh_payload
                    .get(off)
                    .is_none_or(|&icmp_type| icmp_type < 128 || icmp_type == 137);
            }
            // Confirmed non-ICMPv6 upper/terminal protocols:
            // TCP(6), UDP(17), DCCP(33), GRE(47), ESP(50), No Next Header(59),
            // SCTP(132), UDP-Lite(136)
            6 | 17 | 33 | 47 | 50 | 59 | 132 | 136 => return false,
            // Unknown extension/upper header: fail closed (suppress error reply)
            _ => return true,
        }
    }
    true
}

/// Process an incoming wire IPv6 packet arriving on `ingress_ifindex`.
fn process_ipv6_on_if(
    packet: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    ingress_ifindex: u32,
    now_ms: u64,
) -> ProcessResult {
    process_ipv6_on_if_gen(
        packet,
        eth_hdr,
        our_mac,
        stats,
        net_ns_id,
        ingress_ifindex,
        None,
        now_ms,
    )
}

#[allow(clippy::too_many_arguments)]
fn process_ipv6_on_if_gen(
    packet: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    ingress_ifindex: u32,
    ingress_link_gen: Option<u64>,
    now_ms: u64,
) -> ProcessResult {
    stats.inc_ipv6_rx();

    let (ip6_hdr, payload) = match parse_ipv6(packet) {
        Ok(parsed) => parsed,
        Err(e) => {
            stats.inc_rx_errors();
            return ProcessResult::Dropped(DropReason::Ipv6Error(e));
        }
    };

    // Slice exact IPv6 length (`40 + payload_len`) so trailing Ethernet padding
    // cannot perturb L4 offsets or byte counters, and unwrap Hop-by-Hop for PRE_ROUTING.
    let v6_exact_len = crate::ipv6::IPV6_HEADER_LEN + usize::from(ip6_hdr.payload_len);
    let v6_exact = &packet[..v6_exact_len.min(packet.len())];
    let eth_bytes = eth_header_bytes(eth_hdr);
    if nft_has_active_hooks() {
        let (pre_l4_off, pre_next) = unwrap_ipv6_for_nft(v6_exact)
            .map(|(_, off, next)| (off, next))
            .unwrap_or((crate::ipv6::IPV6_HEADER_LEN, ip6_hdr.next_header));
        match nft_check_ipv6_slice(
            net_ns_id.0,
            NF_INET_PRE_ROUTING,
            v6_exact,
            pre_l4_off,
            &eth_bytes,
            pre_next,
            ingress_ifindex,
            0,
        ) {
            NftVerdict::Accept => {}
            NftVerdict::Drop => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: false,
                });
            }
            // PRE_ROUTING forbids reject replies before local-dst / martian validation.
            NftVerdict::Reject { .. } => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                });
            }
        }
    }

    // RFC 8200 / RFC 4291 §2.5.3: never accept multicast source addresses, and
    // never accept loopback (`::1`) source or destination on external ingress.
    if ip6_hdr.src.is_multicast()
        || (ingress_ifindex != crate::route::IFINDEX_LO
            && (ip6_hdr.src.is_loopback() || ip6_hdr.dst.is_loopback()))
    {
        stats.inc_rx_errors();
        return ProcessResult::Dropped(DropReason::Ipv6Error(Ipv6Error::MulticastSource));
    }

    let our_ll6 = Ipv6Addr::from_eui64(our_mac);
    let our_sn_mcast = our_ll6.map(|a| a.solicited_node_multicast());
    let dst_for_us = our_ll6 == Some(ip6_hdr.dst)
        || (ingress_ifindex == crate::route::IFINDEX_LO && ip6_hdr.dst == Ipv6Addr::LOOPBACK)
        || ip6_hdr.dst == Ipv6Addr::ALL_NODES_LINK_LOCAL
        || our_sn_mcast == Some(ip6_hdr.dst)
        || (ip6_hdr.dst.is_multicast()
            && crate::mld::is_member_v6(net_ns_id.0, ingress_ifindex, ip6_hdr.dst));
    if !dst_for_us {
        return ProcessResult::Handled;
    }

    let (upper_next, upper_payload, has_mld_router_alert) =
        match crate::ipv6::strip_hop_by_hop_header_with_ra(ip6_hdr.next_header, payload) {
            Ok(v) => v,
            Err(crate::ipv6::Ipv6Error::UnrecognizedOptionParamProblem {
                offset,
                send_on_multicast,
            }) => {
                stats.inc_rx_errors();
                // RFC 4443 §2.4(e): walk any remaining IPv6 extension headers and
                // suppress ICMPv6 error replies for ICMPv6 errors (type < 128),
                // Redirects (type 137), non-initial fragments, or unestablished types.
                let invoking_is_icmpv6_error_or_redirect =
                    invoking_hbh_suppresses_icmpv6_error(payload);
                if !invoking_is_icmpv6_error_or_redirect
                    && (send_on_multicast || !ip6_hdr.dst.is_multicast())
                    && !ip6_hdr.src.is_unspecified()
                    && !ip6_hdr.src.is_multicast()
                    && ICMP_RATE_LIMITER.allow(now_ms)
                {
                    let reply_src = if ip6_hdr.dst.is_multicast() {
                        our_ll6
                    } else {
                        Some(ip6_hdr.dst)
                    };
                    if let Some(reply_src) = reply_src {
                        if let Ok(icmp_err) = crate::ipv6::build_icmpv6_param_problem(
                            reply_src,
                            ip6_hdr.src,
                            crate::ipv6::ICMPV6_PARAM_UNRECOGNIZED_OPTION,
                            offset,
                            packet,
                        ) {
                            let reply_ip6 = build_ipv6_header(
                                reply_src,
                                ip6_hdr.src,
                                IPV6_NEXT_ICMPV6,
                                icmp_err.len() as u16,
                                64,
                                0,
                                0,
                            );
                            if let Ok(frame) = try_build_ethernet_frame_from_parts(
                                eth_hdr.src,
                                our_mac,
                                ETHERTYPE_IPV6,
                                &[&reply_ip6, icmp_err.as_slice()],
                            ) {
                                stats.inc_icmpv6_tx();
                                return ProcessResult::Reply(PreparedReply::new(frame));
                            }
                        }
                    }
                }
                return ProcessResult::Dropped(DropReason::Ipv6Error(
                    crate::ipv6::Ipv6Error::UnrecognizedOptionParamProblem {
                        offset,
                        send_on_multicast,
                    },
                ));
            }
            Err(e) => {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::Ipv6Error(e));
            }
        };

    // nf_tables NF_INET_LOCAL_IN hook on IPv6 local delivery using exact L3 length
    // and exact post-Hop-by-Hop L4 offset (immune to trailing Ethernet frame padding).
    let v6_l4_off =
        crate::ipv6::IPV6_HEADER_LEN + payload.len().saturating_sub(upper_payload.len());
    let in_v = nft_check_ipv6_slice(
        net_ns_id.0,
        NF_INET_LOCAL_IN,
        v6_exact,
        v6_l4_off,
        &eth_bytes,
        upper_next,
        ingress_ifindex,
        0,
    );
    if let Some(res) = apply_nft_ipv6_verdict(
        in_v,
        &ip6_hdr,
        eth_hdr,
        our_mac,
        v6_exact,
        upper_next,
        upper_payload,
        now_ms,
    ) {
        return res;
    }

    match upper_next {
        IPV6_NEXT_ICMPV6 => {
            stats.inc_icmpv6_rx();
            let (icmp6, icmp6_body) = match parse_icmpv6(ip6_hdr.src, ip6_hdr.dst, upper_payload) {
                Ok(parsed) => parsed,
                Err(e) => {
                    stats.inc_rx_errors();
                    return ProcessResult::Dropped(DropReason::Ipv6Error(e));
                }
            };

            match icmp6.msg_type {
                ICMPV6_TYPE_ECHO_REQUEST => {
                    if ip6_hdr.src.is_unspecified() {
                        return ProcessResult::Handled;
                    }
                    // Enforce per-namespace default-deny FirewallTable on ICMPv6 Echo
                    // Request (loopback accepted by default rule 3; external Echo requires
                    // explicit allow/accept policy, matching IPv4 ICMP).
                    let is_loopback = ingress_ifindex == crate::route::IFINDEX_LO;
                    let fw_packet = FirewallPacket {
                        net_ns_id: net_ns_id.0,
                        src_ip: Ipv4Addr([0, 0, 0, 0]),
                        dst_ip: Ipv4Addr([0, 0, 0, 0]),
                        proto: Ipv4Proto::Icmp,
                        src_port: None,
                        dst_port: None,
                        ct_state: Some(crate::conntrack::CtDecision::New),
                        is_loopback,
                    };
                    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
                        return ProcessResult::Dropped(DropReason::Firewall {
                            rule_id: None,
                            rejected: false,
                        });
                    };
                    let fw_verdict = fw_table.evaluate(&fw_packet);
                    if !matches!(fw_verdict.action, FirewallAction::Accept) {
                        return ProcessResult::Dropped(DropReason::Firewall {
                            rule_id: fw_verdict.rule_id,
                            rejected: matches!(fw_verdict.action, FirewallAction::Reject { .. }),
                        });
                    }
                    if !ICMP_RATE_LIMITER.allow(now_ms) {
                        stats.inc_rate_limited();
                        return ProcessResult::Dropped(DropReason::RateLimited);
                    }
                    let reply_src = if ip6_hdr.dst.is_multicast() {
                        match our_ll6 {
                            Some(ll) => ll,
                            None => return ProcessResult::Handled,
                        }
                    } else {
                        ip6_hdr.dst
                    };
                    let Ok(icmp_reply) =
                        build_icmpv6_echo_reply(reply_src, ip6_hdr.src, icmp6_body)
                    else {
                        return ProcessResult::Handled;
                    };
                    if icmp_reply.len() > u16::MAX as usize {
                        return ProcessResult::Handled;
                    }
                    let reply_ip6 = build_ipv6_header(
                        reply_src,
                        ip6_hdr.src,
                        IPV6_NEXT_ICMPV6,
                        icmp_reply.len() as u16,
                        64,
                        0,
                        0,
                    );
                    let Ok(frame) = try_build_ethernet_frame_from_parts(
                        eth_hdr.src,
                        our_mac,
                        ETHERTYPE_IPV6,
                        &[&reply_ip6, icmp_reply.as_slice()],
                    ) else {
                        return ProcessResult::Handled;
                    };
                    stats.inc_icmpv6_tx();
                    ProcessResult::Reply(PreparedReply::new(frame))
                }
                ICMPV6_TYPE_NEIGHBOR_SOLICITATION => {
                    // RFC 4861 §7.1.1: Neighbor Solicitation MUST have Hop Limit == 255.
                    if ip6_hdr.hop_limit != 255 {
                        stats.inc_rx_errors();
                        return ProcessResult::Dropped(DropReason::Ipv6Error(
                            Ipv6Error::UnsupportedMessage,
                        ));
                    }
                    let (target, _src_ll_mac) = match parse_ndp_neighbor_solicitation(icmp6_body) {
                        Ok(ns) => ns,
                        Err(e) => {
                            stats.inc_rx_errors();
                            return ProcessResult::Dropped(DropReason::Ipv6Error(e));
                        }
                    };
                    let Some(ll6) = our_ll6 else {
                        return ProcessResult::Handled;
                    };
                    if target != ll6 {
                        return ProcessResult::Handled;
                    }
                    if !ICMP_RATE_LIMITER.allow(now_ms) {
                        stats.inc_rate_limited();
                        return ProcessResult::Dropped(DropReason::RateLimited);
                    }
                    let solicited = !ip6_hdr.src.is_unspecified();
                    let reply_dst = if solicited {
                        ip6_hdr.src
                    } else {
                        Ipv6Addr::ALL_NODES_LINK_LOCAL
                    };
                    let reply_eth_dst = if solicited {
                        eth_hdr.src
                    } else {
                        // All-nodes multicast Ethernet MAC: 33:33:00:00:00:01
                        EthAddr([0x33, 0x33, 0x00, 0x00, 0x00, 0x01])
                    };
                    let na =
                        build_ndp_neighbor_advertisement(ll6, reply_dst, ll6, our_mac, solicited);
                    let reply_ip6 = build_ipv6_header(
                        ll6,
                        reply_dst,
                        IPV6_NEXT_ICMPV6,
                        na.len() as u16,
                        255,
                        0,
                        0,
                    );
                    let Ok(frame) = try_build_ethernet_frame_from_parts(
                        reply_eth_dst,
                        our_mac,
                        ETHERTYPE_IPV6,
                        &[&reply_ip6, &na],
                    ) else {
                        return ProcessResult::Handled;
                    };
                    stats.inc_icmpv6_tx();
                    ProcessResult::Reply(PreparedReply::new(frame))
                }
                crate::mld::ICMPV6_TYPE_MLD_QUERY => {
                    // RFC 2710 §3 / RFC 3810 §5: MLD Queries MUST carry Hop Limit 1,
                    // a link-local IPv6 source address (never `::`), and an IPv6
                    // Hop-by-Hop Router Alert option with value 0 (MLD).
                    if ip6_hdr.hop_limit != 1
                        || !ip6_hdr.src.is_link_local()
                        || !has_mld_router_alert
                    {
                        stats.inc_rx_errors();
                        return ProcessResult::Dropped(DropReason::Ipv6Error(
                            Ipv6Error::UnsupportedMessage,
                        ));
                    }
                    let Ok(crate::mld::MldMessage::Query {
                        max_resp_code,
                        group,
                        is_v2,
                        num_sources,
                    }) = crate::mld::parse_mld(ip6_hdr.src, ip6_hdr.dst, upper_payload)
                    else {
                        stats.inc_rx_errors();
                        return ProcessResult::Dropped(DropReason::Ipv6Error(
                            Ipv6Error::UnsupportedMessage,
                        ));
                    };
                    let Some(ll6) = our_ll6 else {
                        return ProcessResult::Handled;
                    };
                    if !is_v2 {
                        // RFC 3810 §8.2.1: observing an MLDv1 Query activates MLDv1
                        // compatibility mode on this interface.
                        crate::mld::note_mld_v1_querier(net_ns_id.0, ingress_ifindex, now_ms);
                    }
                    let mut groups = [Ipv6Addr::UNSPECIFIED; 32];
                    let (mut count, mut has_more) = if group.is_unspecified() {
                        crate::mld::joined_groups_v6_for_ns_if(
                            net_ns_id.0,
                            ingress_ifindex,
                            0,
                            &mut groups,
                        )
                    } else if crate::mld::is_explicit_member_v6(net_ns_id.0, ingress_ifindex, group)
                    {
                        groups[0] = group;
                        (1, false)
                    } else {
                        (0, false)
                    };
                    if count == 0 {
                        return ProcessResult::Handled;
                    }
                    // RFC 3810 §6.3: preserve the queried source list for MLDv2
                    // Address-and-Source-Specific Queries (`group != ::` and `num_sources > 0`).
                    let query_sources = if is_v2 && !group.is_unspecified() && num_sources > 0 {
                        crate::mld::extract_mld_v2_query_sources(upper_payload, num_sources)
                    } else {
                        crate::admitted::AdmittedVec::new(mm::HeapClass::SocketPayload)
                    };
                    // RFC 3810 §8.2.1: while the Older Version Querier Present timer is
                    // active on this interface, respond using MLDv1 Reports even to an
                    // MLDv2 Query until the compatibility timer expires.
                    let use_v2_report = is_v2
                        && !crate::mld::is_mld_v1_compat(net_ns_id.0, ingress_ifindex, now_ms);
                    // RFC 3810 §6.2 / RFC 2710 §5: when the querier advertises a response
                    // window wide enough to absorb the 200 ms timer sweep phase (`>= 250 ms`),
                    // ALWAYS schedule a randomized delay in `[0, mrd_ms - 200]` so listeners
                    // on the same link do not synchronize report bursts.
                    const MLD_TIMER_PHASE_MS: u64 = 200;
                    let mrd_ms = crate::mld::decode_mld_max_resp_delay_ms(max_resp_code, is_v2);
                    if mrd_ms >= MLD_TIMER_PHASE_MS + 50 {
                        let max_delay_ms = mrd_ms - MLD_TIMER_PHASE_MS;
                        let rand_delay = |salt: u64| -> u64 {
                            let mut bytes = [0u8; 8];
                            let raw = if security::fill_random(&mut bytes).is_ok() {
                                u64::from_ne_bytes(bytes)
                            } else {
                                // SplitMix64 mix of link identity & timestamp for hosted tests
                                // when global CSPRNG was not initialized.
                                let mac_u64 = u64::from_be_bytes([
                                    0,
                                    0,
                                    our_mac.0[0],
                                    our_mac.0[1],
                                    our_mac.0[2],
                                    our_mac.0[3],
                                    our_mac.0[4],
                                    our_mac.0[5],
                                ]);
                                let mut z = mac_u64
                                    ^ now_ms.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                    ^ (u64::from(ingress_ifindex) << 32)
                                    ^ salt;
                                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                                z ^ (z >> 31)
                            };
                            raw % (max_delay_ms + 1)
                        };
                        if !use_v2_report && group.is_unspecified() {
                            // RFC 2710 §5: in MLDv1 mode, schedule per-group timers so a valid
                            // MLDv1 Report heard for one group suppresses only that group.
                            // If any group cannot be scheduled (table/admission pressure),
                            // answer that group immediately (bounded per-group) instead of
                            // dropping it or falling through on a stale page slice.
                            let mut immediate_reply: Option<WirePacket> = None;
                            let mut offset = 0usize;
                            let mut fallback_rate_limited = false;
                            loop {
                                for (idx, &g) in groups[..count].iter().enumerate() {
                                    let delay_ms =
                                        rand_delay((offset + idx) as u64 ^ (g.to_u128() as u64));
                                    if !crate::mld::schedule_mld_query_reply(
                                        net_ns_id.0,
                                        ingress_ifindex,
                                        g,
                                        now_ms.saturating_add(delay_ms),
                                        false,
                                        &[],
                                    ) {
                                        if fallback_rate_limited
                                            || !crate::mld::allow_mld_query_reply(
                                                net_ns_id.0,
                                                ingress_ifindex,
                                                group,
                                                now_ms,
                                            )
                                        {
                                            if !fallback_rate_limited {
                                                stats.inc_rate_limited();
                                                fallback_rate_limited = true;
                                            }
                                            continue;
                                        }
                                        let rep = crate::mld::build_mld_v1_report(ll6, g);
                                        if let Some(frame) =
                                            build_mld_eth_ipv6_frame(our_mac, ll6, g, &rep)
                                        {
                                            stats.inc_icmpv6_tx();
                                            if immediate_reply.is_none() {
                                                immediate_reply = Some(frame);
                                            } else {
                                                transmit_mld_frame_on_if(
                                                    net_ns_id.0,
                                                    ingress_ifindex,
                                                    frame,
                                                    now_ms,
                                                );
                                            }
                                        }
                                    }
                                }
                                offset += count;
                                if !has_more
                                    || offset >= crate::mld::MAX_IPV6_MULTICAST_GROUPS_PER_NS
                                {
                                    break;
                                }
                                let (next_n, next_more) = crate::mld::joined_groups_v6_for_ns_if(
                                    net_ns_id.0,
                                    ingress_ifindex,
                                    offset,
                                    &mut groups,
                                );
                                count = next_n;
                                has_more = next_more;
                                if count == 0 {
                                    break;
                                }
                            }
                            if let Some(frame) = immediate_reply {
                                return ProcessResult::Reply(PreparedReply::new(frame));
                            }
                            return ProcessResult::Handled;
                        } else if crate::mld::schedule_mld_query_reply(
                            net_ns_id.0,
                            ingress_ifindex,
                            group,
                            now_ms.saturating_add(rand_delay(group.to_u128() as u64)),
                            use_v2_report,
                            query_sources.as_slice(),
                        ) {
                            return ProcessResult::Handled;
                        }
                    }
                    if !crate::mld::allow_mld_query_reply(
                        net_ns_id.0,
                        ingress_ifindex,
                        group,
                        now_ms,
                    ) {
                        stats.inc_rate_limited();
                        return ProcessResult::Dropped(DropReason::RateLimited);
                    }
                    if use_v2_report {
                        if !group.is_unspecified() && !query_sources.is_empty() {
                            // RFC 3810 §6.3: for an any-source (`EXCLUDE{}`) membership
                            // queried about specific sources, reply `MODE_IS_INCLUDE`
                            // with the queried source list rather than refreshing the
                            // whole group.
                            let Ok(v2_report) = crate::mld::build_mld_v2_source_report(
                                ll6,
                                group,
                                query_sources.as_slice(),
                                crate::mld::MLDV2_MODE_IS_INCLUDE,
                            ) else {
                                return ProcessResult::Handled;
                            };
                            let Some(first_frame) = build_mld_eth_ipv6_frame(
                                our_mac,
                                ll6,
                                crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
                                v2_report.as_slice(),
                            ) else {
                                return ProcessResult::Handled;
                            };
                            stats.inc_icmpv6_tx();
                            return ProcessResult::Reply(PreparedReply::new(first_frame));
                        }
                        let Ok(v2_report) = crate::mld::build_mld_v2_report(
                            ll6,
                            &groups[..count],
                            crate::mld::MLDV2_MODE_IS_EXCLUDE,
                        ) else {
                            return ProcessResult::Handled;
                        };
                        let Some(first_frame) = build_mld_eth_ipv6_frame(
                            our_mac,
                            ll6,
                            crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
                            v2_report.as_slice(),
                        ) else {
                            return ProcessResult::Handled;
                        };
                        stats.inc_icmpv6_tx();
                        // Paginate any remaining groups beyond the first 32 across additional
                        // MLDv2 Report packets (RFC 3810 §5.2.15), charging one query-reply
                        // rate-limit token per extra emitted report frame.
                        let mut offset = count;
                        while has_more && offset < crate::mld::MAX_IPV6_MULTICAST_GROUPS_PER_NS {
                            if !crate::mld::allow_mld_query_reply(
                                net_ns_id.0,
                                ingress_ifindex,
                                group,
                                now_ms,
                            ) {
                                stats.inc_rate_limited();
                                break;
                            }
                            let (n, more) = crate::mld::joined_groups_v6_for_ns_if(
                                net_ns_id.0,
                                ingress_ifindex,
                                offset,
                                &mut groups,
                            );
                            count = n;
                            has_more = more;
                            if count == 0 {
                                break;
                            }
                            if let Ok(next_rep) = crate::mld::build_mld_v2_report(
                                ll6,
                                &groups[..count],
                                crate::mld::MLDV2_MODE_IS_EXCLUDE,
                            ) {
                                if let Some(extra_frame) = build_mld_eth_ipv6_frame(
                                    our_mac,
                                    ll6,
                                    crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
                                    next_rep.as_slice(),
                                ) {
                                    transmit_mld_frame_on_if(
                                        net_ns_id.0,
                                        ingress_ifindex,
                                        extra_frame,
                                        now_ms,
                                    );
                                    stats.inc_icmpv6_tx();
                                }
                            }
                            offset += count;
                        }
                        ProcessResult::Reply(PreparedReply::new(first_frame))
                    } else {
                        if count == 0 {
                            return ProcessResult::Handled;
                        }
                        let report0 = crate::mld::build_mld_v1_report(ll6, groups[0]);
                        let Some(first_frame) =
                            build_mld_eth_ipv6_frame(our_mac, ll6, groups[0], &report0)
                        else {
                            return ProcessResult::Handled;
                        };
                        stats.inc_icmpv6_tx();
                        // RFC 2710 §5: emit individual MLDv1 Reports for additional joined
                        // groups, charging one rate-limit token per emitted report frame so
                        // a General Query cannot trigger 256x synchronous amplification.
                        let mut offset = count;
                        let mut start_idx = 1usize;
                        let mut rate_limited = false;
                        loop {
                            for &g in &groups[start_idx..count] {
                                if !crate::mld::allow_mld_query_reply(
                                    net_ns_id.0,
                                    ingress_ifindex,
                                    group,
                                    now_ms,
                                ) {
                                    stats.inc_rate_limited();
                                    rate_limited = true;
                                    break;
                                }
                                let rep = crate::mld::build_mld_v1_report(ll6, g);
                                if let Some(extra_frame) =
                                    build_mld_eth_ipv6_frame(our_mac, ll6, g, &rep)
                                {
                                    transmit_mld_frame_on_if(
                                        net_ns_id.0,
                                        ingress_ifindex,
                                        extra_frame,
                                        now_ms,
                                    );
                                    stats.inc_icmpv6_tx();
                                }
                            }
                            if rate_limited
                                || !has_more
                                || offset >= crate::mld::MAX_IPV6_MULTICAST_GROUPS_PER_NS
                            {
                                break;
                            }
                            let (n, more) = crate::mld::joined_groups_v6_for_ns_if(
                                net_ns_id.0,
                                ingress_ifindex,
                                offset,
                                &mut groups,
                            );
                            if n == 0 {
                                break;
                            }
                            count = n;
                            has_more = more;
                            start_idx = 0;
                            offset += n;
                        }
                        ProcessResult::Reply(PreparedReply::new(first_frame))
                    }
                }
                crate::mld::ICMPV6_TYPE_MLD_V1_REPORT => {
                    // RFC 2710 §3 & §6: only a valid link-local MLDv1 Report (Hop Limit 1,
                    // Router Alert, link-local source, valid checksum, group == dst) is
                    // accepted by routers and may suppress our pending local group timer.
                    if ip6_hdr.hop_limit == 1 && has_mld_router_alert && ip6_hdr.src.is_link_local()
                    {
                        if let Ok(crate::mld::MldMessage::V1Report { group }) =
                            crate::mld::parse_mld(ip6_hdr.src, ip6_hdr.dst, upper_payload)
                        {
                            if group.is_multicast()
                                && group == ip6_hdr.dst
                                && crate::mld::is_mld_v1_compat(
                                    net_ns_id.0,
                                    ingress_ifindex,
                                    now_ms,
                                )
                            {
                                crate::mld::cancel_pending_mld_v1_report(
                                    net_ns_id.0,
                                    ingress_ifindex,
                                    group,
                                );
                            }
                        }
                    }
                    ProcessResult::Handled
                }
                _ => ProcessResult::Handled,
            }
        }
        IPV6_NEXT_UDP => {
            if ip6_hdr.src.is_unspecified() {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::Ipv6Error(
                    Ipv6Error::UnsupportedMessage,
                ));
            }
            let udp_hdr = match parse_udp_header(upper_payload) {
                Ok(h) => h,
                Err(e) => {
                    stats.inc_rx_errors();
                    return ProcessResult::Dropped(DropReason::UdpError(e));
                }
            };
            if udp_hdr.length as usize != upper_payload.len()
                || upper_payload.len() < UDP_HEADER_LEN
            {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::UdpError(UdpError::LengthMismatch));
            }
            if !verify_udp_checksum_v6(ip6_hdr.src, ip6_hdr.dst, upper_payload) {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::UdpError(UdpError::ChecksumInvalid));
            }
            // Enforce per-namespace default-deny FirewallTable on IPv6 UDP ingress.
            let is_loopback = ingress_ifindex == crate::route::IFINDEX_LO;
            let fw_packet = FirewallPacket {
                net_ns_id: net_ns_id.0,
                src_ip: Ipv4Addr([0, 0, 0, 0]),
                dst_ip: Ipv4Addr([0, 0, 0, 0]),
                proto: Ipv4Proto::Udp,
                src_port: Some(udp_hdr.src_port),
                dst_port: Some(udp_hdr.dst_port),
                ct_state: Some(crate::conntrack::CtDecision::New),
                is_loopback,
            };
            let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: false,
                });
            };
            let fw_verdict = fw_table.evaluate(&fw_packet);
            if !matches!(fw_verdict.action, FirewallAction::Accept) {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: fw_verdict.rule_id,
                    rejected: matches!(fw_verdict.action, FirewallAction::Reject { .. }),
                });
            }
            let udp_data = &upper_payload[UDP_HEADER_LEN..];
            let rx_meta = crate::socket::UdpRxMetaV6 {
                dst_ip6: ip6_hdr.dst.0,
                rx_ifindex: ingress_ifindex,
                hop_limit: ip6_hdr.hop_limit,
                tclass: ip6_hdr.traffic_class,
                realtime_ns: crate::socket::socket_wait_hooks_realtime_ns(),
            };
            let _ = socket_table().deliver_udp_v6_with_meta(
                net_ns_id,
                ingress_ifindex,
                ip6_hdr.src,
                udp_hdr.src_port,
                ip6_hdr.dst,
                udp_hdr.dst_port,
                udp_data,
                now_ms,
                rx_meta,
            );
            ProcessResult::Handled
        }
        IPV6_NEXT_TCP => {
            if ip6_hdr.src.is_unspecified() || ip6_hdr.dst.is_multicast() {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::Ipv6Error(
                    Ipv6Error::UnsupportedMessage,
                ));
            }
            let tcp_hdr = match parse_tcp_header(upper_payload) {
                Ok(h) => h,
                Err(e) => {
                    stats.inc_rx_errors();
                    return ProcessResult::Dropped(DropReason::TcpError(e));
                }
            };
            if tcp_hdr.header_len() > upper_payload.len() {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::TcpError(TcpError::Truncated));
            }
            if !verify_tcp_checksum_v6(ip6_hdr.src, ip6_hdr.dst, upper_payload) {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::TcpError(TcpError::BadChecksum));
            }
            // Enforce per-namespace default-deny FirewallTable on IPv6 TCP ingress.
            // Replies belonging to an existing outbound/established v6 TCP connection
            // classify as Established (accepted by default rule 2); unsolicited
            // external SYNs classify as New and require an explicit allow rule.
            let is_loopback = ingress_ifindex == crate::route::IFINDEX_LO;
            let is_established = socket_table().has_tcp_v6_conn(
                net_ns_id,
                ip6_hdr.dst,
                tcp_hdr.dst_port,
                ip6_hdr.src,
                tcp_hdr.src_port,
            );
            let fw_packet = FirewallPacket {
                net_ns_id: net_ns_id.0,
                src_ip: Ipv4Addr([0, 0, 0, 0]),
                dst_ip: Ipv4Addr([0, 0, 0, 0]),
                proto: Ipv4Proto::Tcp,
                src_port: Some(tcp_hdr.src_port),
                dst_port: Some(tcp_hdr.dst_port),
                ct_state: Some(if is_established {
                    crate::conntrack::CtDecision::Established
                } else {
                    crate::conntrack::CtDecision::New
                }),
                is_loopback,
            };
            let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: false,
                });
            };
            let fw_verdict = fw_table.evaluate(&fw_packet);
            if !matches!(fw_verdict.action, FirewallAction::Accept) {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: fw_verdict.rule_id,
                    rejected: matches!(fw_verdict.action, FirewallAction::Reject { .. }),
                });
            }
            let tcp_data = &upper_payload[tcp_hdr.header_len()..];
            let ingress_link = if ingress_ifindex != crate::route::IFINDEX_LO {
                ingress_link_gen
                    .or_else(|| crate::ifindex_link_generation(net_ns_id.0, ingress_ifindex))
                    .map(|link_gen| (ingress_ifindex, eth_hdr.src, link_gen))
            } else {
                None
            };
            if let Some((r_src, r_dst, r_tcp)) = socket_table().handle_tcp_v6_segment_on_if(
                net_ns_id,
                ip6_hdr.src,
                ip6_hdr.dst,
                &tcp_hdr,
                tcp_data,
                ingress_link,
            ) {
                if r_tcp.len() <= u16::MAX as usize {
                    let reply_ip6 = build_ipv6_header(
                        r_src,
                        r_dst,
                        IPV6_NEXT_TCP,
                        r_tcp.len() as u16,
                        64,
                        0,
                        0,
                    );
                    if let Ok(frame) = try_build_ethernet_frame_from_parts(
                        eth_hdr.src,
                        our_mac,
                        ETHERTYPE_IPV6,
                        &[&reply_ip6, &r_tcp],
                    ) {
                        return ProcessResult::Reply(PreparedReply::new(frame));
                    }
                }
            }
            ProcessResult::Handled
        }
        _ => {
            stats.inc_unsupported_proto();
            ProcessResult::Dropped(DropReason::UnsupportedProtocol)
        }
    }
}

/// Process an IPv4 packet.
///
/// # R90-2 FIX
///
/// Network namespace ID is threaded to UDP/TCP handlers for proper socket delivery.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn process_ipv4(
    packet: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
    rx_ifindex: u32,
) -> ProcessResult {
    process_ipv4_inner(
        packet, eth_hdr, our_mac, our_ip, stats, net_ns_id, now_ms, false, rx_ifindex, false,
    )
}

/// Process a loopback (`lo`) IPv4 packet in process context.
fn process_ipv4_loopback(
    packet: &[u8],
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
) -> ProcessResult {
    let synth_eth = EthHeader {
        dst: EthAddr::ZERO,
        src: EthAddr::ZERO,
        ethertype: ETHERTYPE_IPV4,
    };
    process_ipv4_inner(
        packet,
        &synth_eth,
        EthAddr::ZERO,
        Ipv4Addr::LOCALHOST,
        stats,
        net_ns_id,
        now_ms,
        true,
        crate::route::IFINDEX_LO,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn process_ipv4_inner(
    packet: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
    is_loopback: bool,
    rx_ifindex: u32,
    prerouting_checked: bool,
) -> ProcessResult {
    stats.inc_ipv4_rx();

    // Parse and validate IPv4 header first (external wire keeps strict R44-3 anti-spoofing)
    let (ip_hdr, _options, payload) = if is_loopback {
        match parse_ipv4_loopback(packet) {
            Ok(result) => result,
            Err(e) => {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::Ipv4Error(e));
            }
        }
    } else {
        match parse_ipv4(packet) {
            Ok(result) => result,
            Err(e) => {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::Ipv4Error(e));
            }
        }
    };

    // nf_tables NF_INET_PRE_ROUTING hook for direct entrypoints that bypassed
    // `process_frame` / `deliver_veth_chain_queue` (e.g. loopback / unit tests).
    if !prerouting_checked && nft_has_active_hooks() {
        let exact_len = usize::from(ip_hdr.total_len).min(packet.len());
        let eth_bytes = eth_header_bytes(eth_hdr);
        let ll: &[u8] = if is_loopback { &[] } else { &eth_bytes };
        match nft_check_ipv4_slice(
            net_ns_id.0,
            NF_INET_PRE_ROUTING,
            &packet[..exact_len],
            ip_hdr.header_len(),
            ll,
            ip_hdr.protocol,
            rx_ifindex,
            0,
            None,
        ) {
            NftVerdict::Accept => {}
            NftVerdict::Drop => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: false,
                });
            }
            NftVerdict::Reject { .. } => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                });
            }
        }
    }

    // Check if packet is destined for us (unicast only for responses)
    // Security: We accept broadcast for informational purposes but will NOT
    // generate responses to broadcast destinations (Smurf attack prevention)
    let is_broadcast_dst = ip_hdr.dst.is_broadcast();
    let effective_our_ip = if is_loopback {
        let local_match = ip_hdr.dst.is_loopback()
            || tx_net_config(net_ns_id.0).is_ok_and(|cfg| cfg.our_ip == ip_hdr.dst)
            || is_local_virtual_ip(net_ns_id.0, ip_hdr.dst);
        if !local_match {
            return ProcessResult::Handled;
        }
        ip_hdr.dst
    } else if crate::vlan::is_vlan_ifindex(rx_ifindex) {
        // Strict 802.1Q VLAN tenant isolation: frames arriving on a VLAN interface
        // may only match IPs assigned to THAT exact VLAN interface (or broadcast/multicast).
        let is_accepted_mcast = ip_hdr.dst.is_multicast()
            && (ip_hdr.proto() == Some(Ipv4Proto::Igmp)
                || crate::igmp::is_member(net_ns_id.0, ip_hdr.dst));
        let vlan_unicast_match = crate::vlan::vlan_has_ip(net_ns_id.0, rx_ifindex, ip_hdr.dst);
        if !vlan_unicast_match && !is_broadcast_dst && !is_accepted_mcast {
            return ProcessResult::Handled;
        }
        if vlan_unicast_match {
            ip_hdr.dst
        } else {
            crate::vlan::vlan_primary_ip(net_ns_id.0, rx_ifindex).unwrap_or(our_ip)
        }
    } else {
        // Untagged ingress: never deliver to VLAN-only IPs (prevents untagged-to-VLAN bypass).
        let is_accepted_mcast = ip_hdr.dst.is_multicast()
            && (ip_hdr.proto() == Some(Ipv4Proto::Igmp)
                || crate::igmp::is_member(net_ns_id.0, ip_hdr.dst));
        let non_vlan_virt = is_local_non_vlan_virtual_ip(net_ns_id.0, ip_hdr.dst);
        if ip_hdr.dst != our_ip && !is_broadcast_dst && !is_accepted_mcast && !non_vlan_virt {
            // Not for us, silently drop (no error)
            return ProcessResult::Handled;
        }
        if non_vlan_virt {
            ip_hdr.dst
        } else {
            our_ip
        }
    };

    // Fragment handling with secure reassembly
    // Process fragments through reassembly cache with anti-DoS limits.
    // Non-fragmented packets borrow `payload` directly without an extra heap copy.
    let reassembled_payload: Option<WirePacket>;
    let final_payload: &[u8] = if ip_hdr.is_fragment() {
        stats.inc_fragments_rx();
        // Pass net_ns_id to isolate fragment reassembly per namespace.
        match reassemble_fragment(net_ns_id.raw(), &ip_hdr, payload, now_ms) {
            Ok(Some(reassembled)) => {
                // Reassembly complete - use the reassembled payload
                stats.inc_fragments_reassembled();
                reassembled_payload = Some(reassembled);
                reassembled_payload.as_deref().unwrap_or(&[])
            }
            Ok(None) => {
                // More fragments needed - handled, no response
                return ProcessResult::Handled;
            }
            Err(reason) => {
                // Fragment dropped due to security limit or error
                stats.inc_fragments_dropped();
                return ProcessResult::Dropped(DropReason::FragmentError(reason));
            }
        }
    } else {
        payload
    };

    // Original IPv4 header slice (preserving TTL, DSCP/ECN, and IP options) for
    // post-conntrack `nf_tables` NF_INET_LOCAL_IN evaluation inside each protocol handler.
    let l3_hdr_bytes = &packet[..ip_hdr.header_len().min(packet.len())];

    // Route to protocol handler (AF_INET SOCK_RAW tapping and nf_tables LOCAL_IN
    // happen strictly after conntrack classification inside each protocol handler).
    match ip_hdr.proto() {
        Some(Ipv4Proto::Icmp) => {
            // Pass broadcast flag to ICMP handler for response suppression
            process_icmp(
                final_payload,
                &ip_hdr,
                l3_hdr_bytes,
                eth_hdr,
                our_mac,
                effective_our_ip,
                stats,
                net_ns_id,
                now_ms,
                is_broadcast_dst,
                is_loopback,
                rx_ifindex,
            )
        }
        Some(Ipv4Proto::Igmp) => process_igmp(
            final_payload,
            &ip_hdr,
            l3_hdr_bytes,
            eth_hdr,
            our_mac,
            effective_our_ip,
            net_ns_id,
            now_ms,
            is_loopback,
            rx_ifindex,
        ),
        Some(Ipv4Proto::Udp) => {
            // Process UDP packet
            process_udp(
                final_payload,
                &ip_hdr,
                l3_hdr_bytes,
                eth_hdr,
                our_mac,
                stats,
                is_broadcast_dst,
                net_ns_id,
                now_ms,
                is_loopback,
                rx_ifindex,
            )
        }
        Some(Ipv4Proto::Tcp) => {
            // Process TCP packet
            process_tcp(
                final_payload,
                &ip_hdr,
                l3_hdr_bytes,
                eth_hdr,
                our_mac,
                stats,
                is_broadcast_dst,
                net_ns_id,
                now_ms,
                is_loopback,
                rx_ifindex,
            )
        }
        None => {
            stats.inc_unsupported_proto();
            ProcessResult::Dropped(DropReason::UnsupportedProtocol)
        }
    }
}

/// Deliver a firewall-accepted IPv4 packet (or reassembled datagram) to matching
/// `AF_INET` `SOCK_RAW` sockets. Zero-cost when no raw IPv4 sockets are open.
#[inline]
fn tap_accepted_raw_ipv4(ns_id: u64, ip_hdr: &Ipv4Header, proto: Ipv4Proto, payload: &[u8]) {
    if !crate::packet_sock::has_active_raw_ipv4_sockets() {
        return;
    }
    tap_accepted_raw_ipv4_slow(ns_id, ip_hdr, proto, payload);
}

#[inline(never)]
fn tap_accepted_raw_ipv4_slow(ns_id: u64, ip_hdr: &Ipv4Header, proto: Ipv4Proto, payload: &[u8]) {
    if payload.len() + IPV4_HEADER_MIN_LEN > u16::MAX as usize {
        return;
    }
    let hdr = build_ipv4_header(
        ip_hdr.src,
        ip_hdr.dst,
        proto,
        payload.len() as u16,
        ip_hdr.ttl,
    );
    if let Ok(pkt) = WirePacket::try_from_slices(&[&hdr, payload]) {
        crate::packet_sock::tap_raw_ipv4(ns_id, pkt.as_slice());
    }
}

/// Evaluate per-namespace egress firewall policy for a raw IPv4 packet (fail-closed).
#[inline(never)]
fn egress_firewall_allows_raw_ipv4(
    ns_id: u64,
    ip_hdr: &Ipv4Header,
    l3_hdr_bytes: &[u8],
    payload: &[u8],
    is_loopback: bool,
    out_ifindex: u32,
) -> Result<(), TxError> {
    let Some(proto) = ip_hdr.proto() else {
        return Err(TxError::FirewallDenied);
    };
    let (src_port, dst_port, invalid_l4) = if ip_hdr.fragment_offset() != 0 {
        (None, None, true)
    } else {
        match proto {
            Ipv4Proto::Tcp if payload.len() >= TCP_HEADER_MIN_LEN => {
                let flags = payload[13];
                let bad = (flags & TCP_FLAG_SYN != 0) && (flags & TCP_FLAG_FIN != 0);
                (
                    Some(u16::from_be_bytes([payload[0], payload[1]])),
                    Some(u16::from_be_bytes([payload[2], payload[3]])),
                    bad,
                )
            }
            Ipv4Proto::Tcp => (None, None, true),
            Ipv4Proto::Udp if payload.len() >= UDP_HEADER_LEN => (
                Some(u16::from_be_bytes([payload[0], payload[1]])),
                Some(u16::from_be_bytes([payload[2], payload[3]])),
                false,
            ),
            Ipv4Proto::Udp => (None, None, true),
            Ipv4Proto::Icmp => (None, None, payload.len() < 8),
            Ipv4Proto::Igmp => (None, None, payload.len() < crate::igmp::IGMP_V2_LEN),
        }
    };
    let ct_state = if invalid_l4 {
        Some(crate::conntrack::CtDecision::Invalid)
    } else {
        Some(crate::conntrack::CtDecision::New)
    };
    let fw_pkt = FirewallPacket {
        net_ns_id: ns_id,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto,
        src_port,
        dst_port,
        ct_state,
        is_loopback,
    };
    let Some(fw_table) = try_firewall_table_for_ns(ns_id) else {
        return Err(TxError::FirewallDenied);
    };
    let verdict = fw_table.evaluate(&fw_pkt);
    if matches!(
        verdict.action,
        FirewallAction::Drop | FirewallAction::Reject { .. }
    ) {
        return Err(TxError::FirewallDenied);
    }
    if !matches!(
        nft_check_ipv4_split(
            ns_id,
            NF_INET_LOCAL_OUT,
            l3_hdr_bytes,
            payload,
            &[],
            proto as u8,
            0,
            out_ifindex,
            ct_state,
        ),
        NftVerdict::Accept
    ) || !matches!(
        nft_check_ipv4_split(
            ns_id,
            NF_INET_POST_ROUTING,
            l3_hdr_bytes,
            payload,
            &[],
            proto as u8,
            0,
            out_ifindex,
            ct_state,
        ),
        NftVerdict::Accept
    ) {
        return Err(TxError::FirewallDenied);
    }
    Ok(())
}

/// Process a UDP datagram.
///
/// # Security
///
/// - Does NOT process datagrams sent to broadcast/multicast addresses
///   (prevents amplification attacks)
/// - Validates checksum strictly (zero checksums rejected)
/// - Validates length fields
/// - Delivers to bound sockets via socket_table()
///
/// # R90-2 FIX
///
/// Uses the provided network namespace ID from the receiving device
/// instead of hardcoded ROOT_NET_NS_ID, ensuring proper namespace isolation.
#[allow(clippy::too_many_arguments)]
fn process_udp(
    payload: &[u8],
    ip_hdr: &Ipv4Header,
    l3_hdr_bytes: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    stats: &NetStats,
    is_broadcast_dst: bool,
    net_ns_id: NamespaceId,
    now_ms: u64,
    is_loopback: bool,
    rx_ifindex: u32,
) -> ProcessResult {
    stats.udp_stats.inc_rx_packets();

    // Security: Reject UDP to broadcast or unjoined multicast destinations
    // to prevent amplification attacks. Joined multicast groups fan out below.
    let is_multicast_dst = ip_hdr.dst.is_multicast();
    if is_broadcast_dst || (is_multicast_dst && !crate::igmp::is_member(net_ns_id.0, ip_hdr.dst)) {
        stats.udp_stats.inc_rx_errors();
        return ProcessResult::Dropped(DropReason::UdpError(UdpError::BroadcastDest));
    }

    // Parse and validate UDP datagram
    let (header, data) = match parse_udp(payload, ip_hdr.src, ip_hdr.dst) {
        Ok(result) => result,
        Err(e) => {
            match e {
                UdpError::ChecksumInvalid | UdpError::ZeroChecksum => {
                    stats.udp_stats.inc_checksum_errors();
                }
                _ => {
                    stats.udp_stats.inc_rx_errors();
                }
            }
            return ProcessResult::Dropped(DropReason::UdpError(e));
        }
    };

    // Record bytes received
    stats.udp_stats.add_rx_bytes(data.len() as u64);

    // Conntrack: Update connection tracking state (used by firewall).
    // On loopback RX, the TX leg already committed this exact packet's conntrack
    // state; query read-only instead of double-advancing/double-counting.
    #[cfg(feature = "conntrack")]
    let (ct_decision, ct_exhausted) = if is_loopback {
        (
            egress_ct_decision(
                net_ns_id.0,
                Ipv4Proto::Udp,
                ip_hdr.src,
                ip_hdr.dst,
                Some(header.src_port),
                Some(header.dst_port),
                PreparedEgressClass::DeferredOutbound,
            ),
            false,
        )
    } else {
        use crate::conntrack::ct_process_udp;
        let r = ct_process_udp(
            // Include network namespace in conntrack key.
            net_ns_id.0,
            ip_hdr.src,
            ip_hdr.dst,
            header.src_port,
            header.dst_port,
            payload.len(),
            now_ms,
        );
        (Some(r.decision), r.resource_exhausted)
    };
    #[cfg(not(feature = "conntrack"))]
    let (ct_decision, ct_exhausted): (Option<crate::conntrack::CtDecision>, bool) = (None, false);

    // Resource failure is an ingress hard drop, not merely an
    // INVALID state that a broader firewall ACCEPT rule could override.
    if ct_exhausted {
        return ProcessResult::Dropped(DropReason::ConntrackExhausted);
    }

    // Evaluate packet against per-namespace firewall rule table.
    let fw_packet = FirewallPacket {
        net_ns_id: net_ns_id.0,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto: Ipv4Proto::Udp,
        src_port: Some(header.src_port),
        dst_port: Some(header.dst_port),
        ct_state: ct_decision,
        is_loopback,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
        return ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        });
    };
    let fw_verdict = fw_table.evaluate(&fw_packet);
    if let Some(result) =
        apply_firewall_verdict(&fw_verdict, &fw_packet, ip_hdr, eth_hdr, payload, now_ms)
    {
        return result;
    }
    if nft_has_active_hooks() {
        let eth_bytes = eth_header_bytes(eth_hdr);
        let ll: &[u8] = if is_loopback { &[] } else { &eth_bytes };
        let nft_v = nft_check_ipv4_split(
            net_ns_id.0,
            NF_INET_LOCAL_IN,
            l3_hdr_bytes,
            payload,
            ll,
            Ipv4Proto::Udp as u8,
            rx_ifindex,
            0,
            ct_decision,
        );
        if let Some(result) = apply_nft_ipv4_verdict(
            nft_v,
            Some(Ipv4Proto::Udp),
            ip_hdr,
            eth_hdr,
            our_mac,
            payload,
            now_ms,
        ) {
            return result;
        }
    }

    tap_accepted_raw_ipv4(net_ns_id.0, ip_hdr, Ipv4Proto::Udp, payload);

    // Deliver to socket layer
    // Multicast datagrams fan out to all joined sockets; unicast selects one.
    let rx_meta = crate::socket::UdpRxMeta {
        dst_ip: ip_hdr.dst,
        rx_ifindex,
        ttl: ip_hdr.ttl,
        tos: ip_hdr.dscp_ecn,
        realtime_ns: crate::socket::socket_wait_hooks_realtime_ns(),
    };
    let delivered = if is_multicast_dst {
        socket_table().deliver_udp_multicast_with_meta(
            net_ns_id,
            ip_hdr.dst,
            header.dst_port,
            ip_hdr.src,
            header.src_port,
            data,
            now_ms,
            rx_meta,
        )
    } else {
        socket_table().deliver_udp_for_dst_with_meta(
            net_ns_id,
            ip_hdr.dst,
            header.dst_port,
            ip_hdr.src,
            header.src_port,
            data,
            now_ms,
            rx_meta,
        )
    };
    if delivered {
        return ProcessResult::Handled;
    }

    // No listener - silently drop to avoid port scanning feedback
    // Note: We could send ICMP Port Unreachable, but that requires:
    // 1. Rate limiting (to prevent reflection attacks)
    // 2. Building the ICMP response
    // For now, silent drop is the safer default
    stats.udp_stats.inc_no_listener();
    ProcessResult::Handled
}

/// Lock-free rate limiter for inbound IGMP Membership Query responses (max 4/sec).
static IGMP_QUERY_RL_WINDOW_MS: AtomicU64 = AtomicU64::new(0);
static IGMP_QUERY_RL_COUNT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
const IGMP_QUERY_RL_MAX_PER_SEC: u32 = 4;

fn allow_igmp_query_response(now_ms: u64) -> bool {
    let window = now_ms / 1_000;
    let prev = IGMP_QUERY_RL_WINDOW_MS.load(Ordering::Relaxed);
    if prev != window {
        if IGMP_QUERY_RL_WINDOW_MS
            .compare_exchange(prev, window, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            IGMP_QUERY_RL_COUNT.store(1, Ordering::Relaxed);
            return true;
        }
    }
    let count = IGMP_QUERY_RL_COUNT.fetch_add(1, Ordering::Relaxed);
    count < IGMP_QUERY_RL_MAX_PER_SEC
}

/// Process an inbound IGMPv2/v3 packet (RFC 2236 / RFC 3376).
///
/// Enforces per-namespace firewall policy before accepting, rate-limits query
/// responses, excludes `224.0.0.1` per RFC 2236 §6 / RFC 3376 §5.2, and reports
/// all joined groups (chunking IGMPv3 / emitting per-group IGMPv2 reports).
#[allow(clippy::too_many_arguments)]
fn process_igmp(
    payload: &[u8],
    ip_hdr: &Ipv4Header,
    l3_hdr_bytes: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    net_ns_id: NamespaceId,
    now_ms: u64,
    is_loopback: bool,
    rx_ifindex: u32,
) -> ProcessResult {
    // Enforce per-namespace firewall policy (fail closed on missing table or Drop/Reject).
    let fw_pkt = FirewallPacket {
        net_ns_id: net_ns_id.0,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto: Ipv4Proto::Igmp,
        src_port: None,
        dst_port: None,
        ct_state: None,
        is_loopback,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
        return ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        });
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    crate::firewall::log_match(&fw_verdict, &fw_pkt, now_ms);
    if !matches!(fw_verdict.action, FirewallAction::Accept) {
        return ProcessResult::Dropped(DropReason::Firewall {
            rule_id: fw_verdict.rule_id,
            rejected: matches!(fw_verdict.action, FirewallAction::Reject { .. }),
        });
    }
    if nft_has_active_hooks() {
        let eth_bytes = eth_header_bytes(eth_hdr);
        let ll: &[u8] = if is_loopback { &[] } else { &eth_bytes };
        let nft_v = nft_check_ipv4_split(
            net_ns_id.0,
            NF_INET_LOCAL_IN,
            l3_hdr_bytes,
            payload,
            ll,
            Ipv4Proto::Igmp as u8,
            rx_ifindex,
            0,
            None,
        );
        if let Some(result) = apply_nft_ipv4_verdict(
            nft_v,
            Some(Ipv4Proto::Igmp),
            ip_hdr,
            eth_hdr,
            our_mac,
            payload,
            now_ms,
        ) {
            return result;
        }
    }

    let Ok(msg) = crate::igmp::parse_igmp(payload) else {
        return ProcessResult::Handled;
    };
    let crate::igmp::IgmpMessage::MembershipQuery { group, is_v3, .. } = msg else {
        return ProcessResult::Handled;
    };

    // Never emit IGMP reports for 224.0.0.1 (All-Hosts) per RFC 2236 §6 / RFC 3376 §5.2.
    let mut groups = [Ipv4Addr::UNSPECIFIED; 64];
    let count = if group.is_unspecified() {
        crate::igmp::joined_groups_for_ns(net_ns_id.0, &mut groups)
    } else if group.is_multicast() && crate::igmp::is_explicit_member(net_ns_id.0, group) {
        groups[0] = group;
        1
    } else {
        0
    };
    if count == 0 {
        return ProcessResult::Handled;
    }
    if !allow_igmp_query_response(now_ms) {
        return ProcessResult::Handled;
    }

    if is_v3 {
        let Ok(report) = crate::igmp::build_igmp_v3_report(
            &groups[..count],
            crate::igmp::IGMPV3_MODE_IS_EXCLUDE,
        ) else {
            return ProcessResult::Handled;
        };
        let dst_ip = Ipv4Addr::IGMPV3_ROUTERS_MULTICAST;
        if let Some(frame) = build_multicast_eth_ipv4_frame(
            our_mac,
            our_ip,
            dst_ip,
            Ipv4Proto::Igmp,
            report.as_slice(),
            crate::igmp::DEFAULT_IP_MULTICAST_TTL,
        ) {
            return ProcessResult::Reply(PreparedReply::new(frame));
        }
        return ProcessResult::Handled;
    }

    // IGMPv2 General Query: send additional reports for groups[1..count] and
    // return groups[0] as the immediate Reply.
    for &extra_group in &groups[1..count] {
        transmit_igmp_v2(net_ns_id.0, extra_group, false);
    }
    let report = crate::igmp::build_igmp_v2_report(groups[0]);
    if let Some(frame) = build_multicast_eth_ipv4_frame(
        our_mac,
        our_ip,
        groups[0],
        Ipv4Proto::Igmp,
        &report,
        crate::igmp::DEFAULT_IP_MULTICAST_TTL,
    ) {
        return ProcessResult::Reply(PreparedReply::new(frame));
    }
    ProcessResult::Handled
}

/// Build an admitted Ethernet + IPv4 frame targeting a multicast IPv4 destination
/// using its RFC 1112 Ethernet MAC (`01:00:5e:xx:xx:xx`).
fn build_multicast_eth_ipv4_frame(
    src_mac: EthAddr,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    payload: &[u8],
    ttl: u8,
) -> Option<WirePacket> {
    build_multicast_eth_ipv4_frame_tos(src_mac, src_ip, dst_ip, proto, payload, ttl, 0)
}

fn build_multicast_eth_ipv4_frame_tos(
    src_mac: EthAddr,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    payload: &[u8],
    ttl: u8,
    dscp_ecn: u8,
) -> Option<WirePacket> {
    let payload_len = u16::try_from(payload.len()).ok()?;
    let ip_hdr = crate::ipv4::try_build_ipv4_header_with_tos(
        src_ip,
        dst_ip,
        proto,
        payload_len,
        ttl,
        dscp_ecn,
    )?;
    let eth_hdr = EthHeader {
        dst: dst_ip.multicast_mac(),
        src: src_mac,
        ethertype: ETHERTYPE_IPV4,
    };
    let eth_len = crate::ethernet::ETH_HEADER_LEN;
    let total_len = eth_len
        .checked_add(ip_hdr.len())?
        .checked_add(payload.len())?;
    let mut frame = WirePacket::try_zeroed(total_len).ok()?;
    let buf = frame.as_mut_slice();
    buf[0..6].copy_from_slice(&eth_hdr.dst.0);
    buf[6..12].copy_from_slice(&eth_hdr.src.0);
    buf[12..14].copy_from_slice(&eth_hdr.ethertype.to_be_bytes());
    buf[eth_len..eth_len + ip_hdr.len()].copy_from_slice(&ip_hdr);
    buf[eth_len + ip_hdr.len()..].copy_from_slice(payload);
    Some(frame)
}

/// Process an ICMP packet.
///
/// # Security
///
/// - Does NOT respond to echo requests sent to broadcast/multicast IP addresses
///   (Smurf attack prevention per RFC 1122 section 3.2.2.6)
/// - Rate limits all ICMP responses
#[allow(clippy::too_many_arguments)]
fn process_icmp(
    packet: &[u8],
    ip_hdr: &Ipv4Header,
    l3_hdr_bytes: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    stats: &NetStats,
    // ICMP conntrack must be namespace-isolated.
    net_ns_id: NamespaceId,
    now_ms: u64,
    is_broadcast_dst: bool,
    is_loopback: bool,
    rx_ifindex: u32,
) -> ProcessResult {
    stats.inc_icmp_rx();

    // Parse ICMP header
    let (icmp_hdr, icmp_payload) = match parse_icmp(packet) {
        Ok(result) => result,
        Err(e) => {
            stats.inc_rx_errors();
            return ProcessResult::Dropped(DropReason::IcmpError(e));
        }
    };

    // Add firewall evaluation for ICMP traffic
    // ICMP uses conntrack for RELATED state (e.g., ICMP errors for tracked connections)
    #[cfg(feature = "conntrack")]
    let (ct_decision, ct_exhausted) = if is_loopback {
        (
            egress_ct_decision(
                net_ns_id.0,
                Ipv4Proto::Icmp,
                ip_hdr.src,
                ip_hdr.dst,
                None,
                None,
                PreparedEgressClass::DeferredOutbound,
            ),
            false,
        )
    } else {
        use crate::conntrack::ct_process_icmp_with_payload;
        let r = ct_process_icmp_with_payload(
            // Include network namespace in conntrack key.
            net_ns_id.0,
            ip_hdr.src,
            ip_hdr.dst,
            icmp_hdr.icmp_type,
            icmp_hdr.code,
            if icmp_hdr.is_echo_request() || icmp_hdr.is_echo_reply() {
                icmp_hdr.echo_id()
            } else {
                0
            },
            icmp_payload,
            packet.len(),
            now_ms,
        );
        (Some(r.decision), r.resource_exhausted)
    };
    #[cfg(not(feature = "conntrack"))]
    let (ct_decision, ct_exhausted): (Option<crate::conntrack::CtDecision>, bool) = (None, false);

    // Conntrack admission failure is fail-closed before firewall.
    if ct_exhausted {
        return ProcessResult::Dropped(DropReason::ConntrackExhausted);
    }

    // Evaluate ICMP packet against per-namespace firewall rule table.
    let fw_packet = FirewallPacket {
        net_ns_id: net_ns_id.0,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto: Ipv4Proto::Icmp,
        src_port: None, // ICMP has no ports
        dst_port: None,
        ct_state: ct_decision,
        is_loopback,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
        return ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        });
    };
    let fw_verdict = fw_table.evaluate(&fw_packet);
    if let Some(result) =
        apply_firewall_verdict(&fw_verdict, &fw_packet, ip_hdr, eth_hdr, packet, now_ms)
    {
        return result;
    }
    if nft_has_active_hooks() {
        let eth_bytes = eth_header_bytes(eth_hdr);
        let ll: &[u8] = if is_loopback { &[] } else { &eth_bytes };
        let nft_v = nft_check_ipv4_split(
            net_ns_id.0,
            NF_INET_LOCAL_IN,
            l3_hdr_bytes,
            packet,
            ll,
            Ipv4Proto::Icmp as u8,
            rx_ifindex,
            0,
            ct_decision,
        );
        if let Some(result) = apply_nft_ipv4_verdict(
            nft_v,
            Some(Ipv4Proto::Icmp),
            ip_hdr,
            eth_hdr,
            our_mac,
            packet,
            now_ms,
        ) {
            return result;
        }
    }

    tap_accepted_raw_ipv4(net_ns_id.0, ip_hdr, Ipv4Proto::Icmp, packet);

    // Handle echo request (ping)
    if icmp_hdr.icmp_type == ICMP_TYPE_ECHO_REQUEST {
        stats.inc_icmp_echo_rx();

        // SECURITY: Never respond to echo requests sent to broadcast/multicast
        // This prevents Smurf attacks (RFC 1122 section 3.2.2.6)
        if is_broadcast_dst {
            return ProcessResult::Handled;
        }

        // Also check if destination MAC was broadcast (belt and suspenders)
        if eth_hdr.dst.is_broadcast() || eth_hdr.dst.is_multicast() {
            return ProcessResult::Handled;
        }

        // Rate limit ICMP responses
        if !ICMP_RATE_LIMITER.allow(now_ms) {
            stats.inc_rate_limited();
            return ProcessResult::Dropped(DropReason::RateLimited);
        }

        if !icmp_control_allowed(
            lsm::NetControlOp::IcmpEchoReply,
            our_ip,
            ip_hdr.src,
            ICMP_TYPE_ECHO_REPLY,
            0,
        ) {
            return ProcessResult::Dropped(DropReason::PolicyDenied);
        }

        // Build ICMP echo reply
        let icmp_reply = match build_echo_reply(packet) {
            Ok(reply) => reply,
            Err(e) => {
                stats.inc_rx_errors();
                return ProcessResult::Dropped(DropReason::IcmpError(e));
            }
        };

        // Build IPv4 header (swap src/dst)
        let ip_reply = build_ipv4_header(
            our_ip,     // Our IP as source
            ip_hdr.src, // Original source as destination
            Ipv4Proto::Icmp,
            icmp_reply.len() as u16,
            64, // Default TTL
        );

        // Construct the final frame in one admitted allocation;
        // do not retain a second heap-backed IPv4 concatenation concurrently.
        let frame = build_ethernet_frame_from_parts(
            eth_hdr.src,
            our_mac,
            ETHERTYPE_IPV4,
            &[&ip_reply, &icmp_reply],
        );
        if frame.is_empty() {
            return ProcessResult::Dropped(DropReason::EthParseError);
        }

        // Removed the R159-14 outbound echo-reply conntrack seeding.
        // It created a SEPARATE flow (echo-reply pseudo-port 0x000) that never
        // matched the request flow (0x800) and always carried seen_reply=false,
        // so the egress reply firewall still saw it as `New`. The reply path now
        // floors kernel-generated replies to Related/Established in
        // egress_firewall_allows_prepared, which is what actually lets the default
        // ESTABLISHED/RELATED accept rule pass legitimate ping replies. Seeding a
        // bogus half-open flow served no purpose and only polluted the table.

        return ProcessResult::Reply(
            PreparedReply::new(frame).with_stat(PreparedReplyStat::IcmpEcho),
        );
    }

    // Other ICMP types are just handled (logged but no response)
    ProcessResult::Handled
}

/// Construct the complete TCP reply owner without another allocator request.
///
/// REVIEW FIX: every non-empty `WirePacket` carries admitted L2/L3
/// headroom. Stateful TCP code therefore allocates the segment and its final
/// encapsulation backing before committing handshake/retransmission state;
/// this helper only fills that already-owned prefix.
fn try_prepare_tcp_reply_frame(
    peer_mac: EthAddr,
    local_mac: EthAddr,
    peer_ip: Ipv4Addr,
    local_ip: Ipv4Addr,
    mut resp_seg: WirePacket,
) -> Option<WirePacket> {
    let ip_reply = build_ipv4_header(local_ip, peer_ip, Ipv4Proto::Tcp, resp_seg.len() as u16, 64);
    let eth_reply = EthHeader {
        dst: peer_mac,
        src: local_mac,
        ethertype: ETHERTYPE_IPV4,
    }
    .to_bytes();
    resp_seg
        .try_prepend_from_slices(&[&eth_reply, &ip_reply])
        .ok()?;
    Some(resp_seg)
}

/// Process a TCP segment.
///
/// # Security
///
/// - Does NOT process segments sent to broadcast/multicast addresses
///   (prevents amplification attacks)
/// - Validates checksum before processing
/// - Sends RST for unknown connections
///
/// # R90-2 FIX
///
/// Uses the provided network namespace ID from the receiving device
/// instead of hardcoded ROOT_NET_NS_ID, ensuring proper namespace isolation.
#[allow(clippy::too_many_arguments)]
fn process_tcp(
    payload: &[u8],
    ip_hdr: &Ipv4Header,
    l3_hdr_bytes: &[u8],
    eth_hdr: &EthHeader,
    our_mac: EthAddr,
    stats: &NetStats,
    is_broadcast_dst: bool,
    net_ns_id: NamespaceId,
    now_ms: u64,
    is_loopback: bool,
    rx_ifindex: u32,
) -> ProcessResult {
    // Security: ignore TCP to broadcast/multicast destinations
    if is_broadcast_dst || ip_hdr.dst.is_multicast() {
        stats.inc_unsupported_proto();
        return ProcessResult::Handled;
    }

    // Parse TCP header
    let tcp_hdr = match parse_tcp_header(payload) {
        Ok(h) => h,
        Err(e) => {
            stats.inc_rx_errors();
            return ProcessResult::Dropped(DropReason::TcpError(e));
        }
    };

    // Validate header length
    let hdr_len = tcp_hdr.header_len();
    if payload.len() < hdr_len || hdr_len < TCP_HEADER_MIN_LEN {
        stats.inc_rx_errors();
        return ProcessResult::Dropped(DropReason::TcpError(TcpError::Truncated));
    }

    // Verify checksum on all external wire frames. Kernel-generated loopback
    // frames (`is_loopback == true`) are constructed and delivered synchronously
    // in kernel memory without wire transit (matching Linux `lo`
    // `CHECKSUM_UNNECESSARY`), avoiding a redundant full-payload checksum pass.
    if !is_loopback && !verify_tcp_checksum(ip_hdr.src, ip_hdr.dst, payload) {
        stats.inc_rx_errors();
        return ProcessResult::Dropped(DropReason::TcpError(TcpError::BadChecksum));
    }

    // Extract payload (data after TCP header)
    let tcp_payload = &payload[hdr_len..];

    // Conntrack: Update connection tracking state (used by firewall).
    // On loopback RX, the TX side already committed this packet's conntrack
    // transition; query read-only to avoid double-updating the shared flow.
    // Capture `CtIngressObservation` atomically during the SINGLE classification
    // so reply-policy construction never performs a second racy lookup (R5-A4 / B5-3).
    #[cfg(feature = "conntrack")]
    let (ct_decision, ct_obs, ct_exhausted) = if is_loopback {
        let (decision, obs) = egress_ct_decision_and_observation(
            net_ns_id.0,
            Ipv4Proto::Tcp,
            ip_hdr.src,
            ip_hdr.dst,
            Some(tcp_hdr.src_port),
            Some(tcp_hdr.dst_port),
            PreparedEgressClass::DeferredOutbound,
        );
        (decision, obs, false)
    } else {
        use crate::conntrack::ct_process_tcp_with_observation;
        let (r, obs) = ct_process_tcp_with_observation(
            // Include network namespace in conntrack key.
            net_ns_id.0,
            ip_hdr.src,
            ip_hdr.dst,
            tcp_hdr.src_port,
            tcp_hdr.dst_port,
            tcp_hdr.flags,
            tcp_payload.len(),
            now_ms,
        );
        (Some(r.decision), obs, r.resource_exhausted)
    };
    #[cfg(feature = "conntrack")]
    let ct_incarnation = ct_obs.committed_incarnation();
    #[cfg(not(feature = "conntrack"))]
    let (ct_decision, ct_incarnation, ct_exhausted): (
        Option<crate::conntrack::CtDecision>,
        Option<core::num::NonZeroU64>,
        bool,
    ) = (None, None, false);

    // Conntrack admission failure is fail-closed before firewall.
    if ct_exhausted {
        return ProcessResult::Dropped(DropReason::ConntrackExhausted);
    }

    // Evaluate TCP packet against per-namespace firewall rule table.
    let fw_packet = FirewallPacket {
        net_ns_id: net_ns_id.0,
        src_ip: ip_hdr.src,
        dst_ip: ip_hdr.dst,
        proto: Ipv4Proto::Tcp,
        src_port: Some(tcp_hdr.src_port),
        dst_port: Some(tcp_hdr.dst_port),
        ct_state: ct_decision,
        is_loopback,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id.0) else {
        return ProcessResult::Dropped(DropReason::Firewall {
            rule_id: None,
            rejected: false,
        });
    };
    let fw_verdict = fw_table.evaluate(&fw_packet);
    #[cfg_attr(not(feature = "conntrack"), allow(unused_mut))]
    if let Some(mut result) =
        apply_firewall_verdict(&fw_verdict, &fw_packet, ip_hdr, eth_hdr, payload, now_ms)
    {
        #[cfg(feature = "conntrack")]
        if let ProcessResult::Reply(ref mut reply) = result {
            if let Some(incarnation) = ct_obs.reply_pin_incarnation() {
                reply.pin_tcp_incarnation(incarnation);
            } else {
                reply.mark_stateless_untracked_rst();
            }
        }
        return result;
    }
    if nft_has_active_hooks() {
        let eth_bytes = eth_header_bytes(eth_hdr);
        let ll: &[u8] = if is_loopback { &[] } else { &eth_bytes };
        let nft_v = nft_check_ipv4_split(
            net_ns_id.0,
            NF_INET_LOCAL_IN,
            l3_hdr_bytes,
            payload,
            ll,
            Ipv4Proto::Tcp as u8,
            rx_ifindex,
            0,
            ct_decision,
        );
        #[cfg_attr(not(feature = "conntrack"), allow(unused_mut))]
        if let Some(mut result) = apply_nft_ipv4_verdict(
            nft_v,
            Some(Ipv4Proto::Tcp),
            ip_hdr,
            eth_hdr,
            our_mac,
            payload,
            now_ms,
        ) {
            #[cfg(feature = "conntrack")]
            if let ProcessResult::Reply(ref mut reply) = result {
                if let Some(incarnation) = ct_obs.reply_pin_incarnation() {
                    reply.pin_tcp_incarnation(incarnation);
                } else {
                    reply.mark_stateless_untracked_rst();
                }
            }
            return result;
        }
    }

    tap_accepted_raw_ipv4(net_ns_id.0, ip_hdr, Ipv4Proto::Tcp, payload);

    // Parse TCP options for window scaling support
    // Use the full segment so parse_tcp_options can validate header_len
    let tcp_options = parse_tcp_options(payload, &tcp_hdr);

    // Delegate to socket layer for stateful TCP processing
    // Use namespace ID from receiving device instead of hardcoded root
    let mut reply_binding = None;
    let mut ingress_handshake_committed = false;
    let mut ingress_closed = None;
    let mut ct_handshake_committed = false;
    let response = socket_table().process_tcp_segment_with_ct_binding(
        net_ns_id,
        ip_hdr.src,
        ip_hdr.dst,
        &tcp_hdr,
        tcp_payload,
        &tcp_options,
        &mut reply_binding,
        &mut ingress_handshake_committed,
        &mut ingress_closed,
        &mut ct_handshake_committed,
        crate::conntrack::CtIngressBinding::Tracked(ct_incarnation),
    );

    #[cfg(feature = "conntrack")]
    if ingress_handshake_committed && !ct_handshake_committed {
        let committed = ct_incarnation.is_some_and(|incarnation| {
            crate::conntrack::ct_commit_tcp_ingress_handshake_for_incarnation(
                net_ns_id.0,
                ip_hdr.src,
                ip_hdr.dst,
                tcp_hdr.src_port,
                tcp_hdr.dst_port,
                incarnation,
            )
        });
        if !committed {
            return ProcessResult::Dropped(DropReason::ConntrackInvalid);
        }
    }

    if let Some(resp_seg) = response {
        // Compatibility TCP builders use an empty packet as the
        // admission-failure sentinel. Never encapsulate that sentinel as a
        // header-only malformed TCP response.
        if resp_seg.is_empty() {
            return ProcessResult::Handled;
        }
        #[cfg(feature = "conntrack")]
        let is_rst_reply = parse_tcp_header(&resp_seg)
            .is_ok_and(|hdr| (hdr.flags & crate::tcp::TCP_FLAG_RST) != 0);
        // The completing ACK advances SynRecv→Established.
        // use parse_tcp_header instead of a fragile byte offset.
        let frame = match try_prepare_tcp_reply_frame(
            eth_hdr.src,
            eth_hdr.dst,
            ip_hdr.src,
            ip_hdr.dst,
            resp_seg,
        ) {
            Some(frame) => frame,
            None => return ProcessResult::Handled,
        };

        let mut reply = PreparedReply::new(frame);
        reply.bind_tcp(reply_binding);
        reply.tcp_close = ingress_closed;
        #[cfg(feature = "conntrack")]
        if let Some(incarnation) = ct_obs.reply_pin_incarnation() {
            // Pin EVERY tracked TCP reply (RST, passive SYN-ACK, active final
            // ACK, simultaneous-open SYN-ACK, challenge ACK) to the exact
            // ingress-observed conntrack incarnation without a second tuple
            // lookup (R4-A4 / B4-4 / R5-A4 / B5-3).
            reply.pin_tcp_incarnation(incarnation);
        } else if is_rst_reply {
            reply.mark_stateless_untracked_rst();
        }
        return ProcessResult::Reply(reply);
    }

    #[cfg(feature = "conntrack")]
    if let Some(token) = ingress_closed {
        let (key, _) = crate::conntrack::FlowKey::from_packet(
            net_ns_id.0,
            crate::conntrack::IPPROTO_TCP,
            ip_hdr.src,
            ip_hdr.dst,
            tcp_hdr.src_port,
            tcp_hdr.dst_port,
        );
        crate::conntrack::conntrack_table().commit_tcp_close(&key, token);
    }
    ProcessResult::Handled
}

// ============================================================================
// Outbound Transmission (TX path)
// ============================================================================

/// Default IP address for Zero-OS in QEMU user-mode networking.
const DEFAULT_OUR_IP: Ipv4Addr = Ipv4Addr([10, 0, 2, 15]);

/// Default gateway IP in QEMU user-mode networking.
const DEFAULT_GATEWAY_IP: Ipv4Addr = Ipv4Addr([10, 0, 2, 2]);

/// Default gateway MAC (QEMU's SLIRP virtual router for 10.0.2.2).
/// libslirp assigns `52:55:<gateway_ip>` = `52:55:0a:00:02:02` to 10.0.2.2
/// (distinct from the default guest NIC MAC `52:54:00:12:34:56`).
const DEFAULT_GATEWAY_MAC: EthAddr = EthAddr([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);

/// D3 NETNS-CONFIG: default subnet prefix length for the root namespace's
/// addressing (QEMU SLIRP provisions 10.0.2.0/24).
const DEFAULT_SUBNET_PREFIX_LEN: u8 = 24;

/// Network configuration for TX path.
///
/// D3 NETNS-CONFIG: this global is the ROOT namespace's addressing
/// authority AND the pre-hook-registration fallback — one object, so the
/// two can never drift (the kernel_core `ns_net_config` hook DELEGATES ns 0
/// here instead of storing a root copy). Child namespaces never read it:
/// their addressing lives on `NetNamespace` and reaches the TX path through
/// the hook. A zero `our_mac` means "autodetect pending" (the lazy eth0
/// fill below retries at every snapshot) — a root-only state; child configs
/// reject zero MACs at the kernel_core setter, so for children the
/// zero-MAC/administratively-down ambiguity is unrepresentable.
#[derive(Clone, Copy)]
struct NetConfig {
    our_ip: Ipv4Addr,
    our_mac: EthAddr,
    gateway_ip: Ipv4Addr,
    gateway_mac: EthAddr,
    subnet_prefix_len: u8,
}

impl Default for NetConfig {
    fn default() -> Self {
        NetConfig {
            our_ip: DEFAULT_OUR_IP,
            our_mac: EthAddr::ZERO,
            gateway_ip: DEFAULT_GATEWAY_IP,
            gateway_mac: DEFAULT_GATEWAY_MAC,
            subnet_prefix_len: DEFAULT_SUBNET_PREFIX_LEN,
        }
    }
}

/// Public snapshot of network configuration.
///
/// D3 NETNS-CONFIG: also the per-namespace configuration VALUE — what a
/// child namespace stores and what `tx_net_config` returns for every
/// namespace. `Copy` by design: dataplane consumers hold an inert
/// by-value snapshot, never a reference into namespace state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetConfigSnapshot {
    pub our_ip: Ipv4Addr,
    pub our_mac: EthAddr,
    pub gateway_ip: Ipv4Addr,
    pub gateway_mac: EthAddr,
    /// D3 NETNS-CONFIG: prefix length of the namespace's on-link subnet.
    /// Carried in the SAME atomic snapshot as the addresses (Codex
    /// round-9: the routing leg's on-link determination must never mix a
    /// prefix from one configuration generation with addresses from
    /// another). Consumed by `next_hop` (per-ns routing, PO-NET-01 §4.3
    /// Phase 3) for the on-link/off-link/host-part determination.
    pub subnet_prefix_len: u8,
}

/// Global network state for TX path.
struct NetState {
    config: Mutex<NetConfig>,
    arp: Mutex<ArpCache>,
    routes: Mutex<RouteTable>,
    eth0_flags: AtomicU16,
    eth0_mtu: AtomicU32,
    lo_mtu: AtomicU32,
    primary_device_idx: AtomicU32,
}

static NET_STATE: Once<NetState> = Once::new();

/// Lockless seqlock-stamped FIB snapshot mirroring `NET_STATE.routes` for zero-lock
/// root-namespace IPv4/IPv6 LPM lookups on packet RX/TX/forward fast paths.
static ROOT_FIB_RCU: crate::route::FibRcuTable = crate::route::FibRcuTable::new();

#[inline]
fn net_state() -> &'static NetState {
    NET_STATE.call_once(|| {
        let cfg = NetConfig::default();
        let snap = NetConfigSnapshot {
            our_ip: cfg.our_ip,
            our_mac: cfg.our_mac,
            gateway_ip: cfg.gateway_ip,
            gateway_mac: cfg.gateway_mac,
            subnet_prefix_len: cfg.subnet_prefix_len,
        };
        let routes = RouteTable::default_for_config(&snap);
        ROOT_FIB_RCU.publish(&routes);
        NetState {
            config: Mutex::new(cfg),
            arp: Mutex::new(ArpCache::with_defaults()),
            routes: Mutex::new(routes),
            eth0_flags: AtomicU16::new(IFF_UP | IFF_BROADCAST | IFF_RUNNING | IFF_MULTICAST),
            eth0_mtu: AtomicU32::new(DEFAULT_ETH_MTU),
            lo_mtu: AtomicU32::new(DEFAULT_LO_MTU),
            primary_device_idx: AtomicU32::new(u32::MAX),
        }
    })
}

/// Get root namespace `eth0` interface flags (`IFF_*`).
pub fn root_eth0_flags() -> u16 {
    net_state().eth0_flags.load(Ordering::Acquire)
}

/// Update root namespace `eth0` interface flags (`SIOCSIFFLAGS`).
///
/// Preserves hardware capability bits (`IFF_BROADCAST | IFF_MULTICAST`) and keeps
/// `IFF_RUNNING` coherent with `IFF_UP`.
pub fn set_root_eth0_flags(requested: u16) -> u16 {
    let up = (requested & IFF_UP) != 0;
    let mut normalized = (requested & !(IFF_RUNNING)) | IFF_BROADCAST | IFF_MULTICAST;
    if up {
        normalized |= IFF_UP | IFF_RUNNING;
    } else {
        normalized &= !(IFF_UP | IFF_RUNNING);
    }
    net_state().eth0_flags.store(normalized, Ordering::Release);
    normalized
}

/// Serialize hosted unit tests that temporarily mutate `root_eth0_mtu` so
/// parallel `cargo test --lib` runs never observe each other's temporary MTU.
#[cfg(test)]
pub(crate) static TEST_ETH0_MTU_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Get root namespace `eth0` MTU.
pub fn root_eth0_mtu() -> u32 {
    net_state().eth0_mtu.load(Ordering::Acquire)
}

/// Clamp a requested TCPv4 GSO MSS to the maximum payload that fits within
/// `eth0_mtu` after subtracting the IPv4 header and the full TCP header
/// (including any TCP options). Returns `None` if the headers alone exceed
/// `eth0_mtu`.
#[inline]
fn clamp_tcp_gso_mss_for_mtu(
    eth0_mtu: usize,
    tcp_hdr_len: usize,
    requested_mss: u16,
) -> Option<u16> {
    let mtu_mss = eth0_mtu
        .saturating_sub(IPV4_HEADER_MIN_LEN.saturating_add(tcp_hdr_len))
        .min(usize::from(u16::MAX)) as u16;
    if mtu_mss == 0 {
        None
    } else {
        Some(requested_mss.min(mtu_mss))
    }
}

/// Set root namespace `eth0` MTU (`MIN_ETH_MTU..=MAX_ETH_MTU`).
pub fn set_root_eth0_mtu(mtu: u32) -> Result<(), RouteError> {
    if !(MIN_ETH_MTU..=MAX_ETH_MTU).contains(&mtu) {
        return Err(RouteError::InvalidAddress);
    }
    net_state().eth0_mtu.store(mtu, Ordering::Release);
    Ok(())
}

/// Compute the effective IPv4 path MTU for outbound TCP traffic to `dst_ip` in
/// namespace `net_ns_id`, or `None` when traffic stays on loopback
/// (`127.0.0.0/8`, a local virtual IP, or `NextHop::Local`).
pub(crate) fn ipv4_tcp_path_mtu(net_ns_id: u64, dst_ip: Ipv4Addr) -> Option<usize> {
    if dst_ip.is_loopback() || is_local_virtual_ip(net_ns_id, dst_ip) {
        return None;
    }
    let eth0_cfg = tx_net_config(net_ns_id).ok();
    let eth0_ip_opt = eth0_cfg.map(|c| c.our_ip);
    if let Some(
        crate::route::RouteLookupV4::OnLink { ifindex }
        | crate::route::RouteLookupV4::Gateway { ifindex, .. },
    ) = route_lookup_v4_for_ns(net_ns_id, dst_ip, eth0_ip_opt)
    {
        if crate::is_virtual_ifindex(ifindex) {
            return resolve_virtual_egress_meta(net_ns_id, ifindex).map(|(mtu, _, _)| mtu as usize);
        }
    }
    if let Some(cfg) = eth0_cfg {
        if next_hop(dst_ip, &cfg) == NextHop::Local {
            return None;
        }
    }
    Some(crate::socket::netns_eth0_mtu(net_ns_id) as usize)
}

/// Compute the maximum IPv4 TCP payload length that fits within the egress
/// interface MTU for `dst_ip` in `net_ns_id`, deducting the IPv4 header and
/// the full TCP header length (including any TCP options such as timestamps).
/// Returns `None` for loopback / local-delivery destinations.
pub(crate) fn ipv4_tcp_payload_cap(
    net_ns_id: u64,
    dst_ip: Ipv4Addr,
    tcp_hdr_len: usize,
) -> Option<usize> {
    let path_mtu = ipv4_tcp_path_mtu(net_ns_id, dst_ip)?;
    Some(
        path_mtu
            .saturating_sub(IPV4_HEADER_MIN_LEN.saturating_add(tcp_hdr_len))
            .max(1),
    )
}

/// Get root namespace `lo` MTU.
pub fn root_lo_mtu() -> u32 {
    net_state().lo_mtu.load(Ordering::Acquire)
}

/// Set root namespace `lo` MTU (`MIN_LO_MTU..=MAX_LO_MTU`).
pub fn set_root_lo_mtu(mtu: u32) -> Result<(), RouteError> {
    if !(MIN_LO_MTU..=MAX_LO_MTU).contains(&mtu) {
        return Err(RouteError::InvalidAddress);
    }
    net_state().lo_mtu.store(mtu, Ordering::Release);
    Ok(())
}

/// Validate that `ip` is a legal host IPv4 address under `prefix_len`.
fn validate_root_ipv4_for_prefix(ip: Ipv4Addr, prefix_len: u8) -> Result<(), RouteError> {
    if prefix_len == 0 || prefix_len > 32 {
        return Err(RouteError::InvalidPrefix);
    }
    if ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_loopback()
        || ip.octets()[0] == 0
    {
        return Err(RouteError::InvalidAddress);
    }
    if prefix_len <= 30 {
        let mask: u32 = u32::MAX << (32 - u32::from(prefix_len));
        let host = u32::from_be_bytes(ip.octets()) & !mask;
        if host == 0 || host == !mask {
            return Err(RouteError::InvalidAddress);
        }
    }
    Ok(())
}

/// Validate whether an existing `(gateway_ip, gateway_mac)` pair remains a
/// distinct, valid host address inside the new `(ip, prefix_len)` subnet.
/// If the address or prefix moved off-subnet (or collides with `gateway_ip`),
/// returns `(Ipv4Addr::UNSPECIFIED, EthAddr::ZERO)` so off-subnet gateways are
/// neither re-installed into the routing table nor authorized in the ARP cache.
fn preserve_on_subnet_gateway(
    ip: Ipv4Addr,
    prefix_len: u8,
    gateway_ip: Ipv4Addr,
    gateway_mac: EthAddr,
) -> (Ipv4Addr, EthAddr) {
    if gateway_ip.is_unspecified()
        || gateway_ip == ip
        || validate_root_ipv4_for_prefix(gateway_ip, prefix_len).is_err()
    {
        return (Ipv4Addr::UNSPECIFIED, EthAddr::ZERO);
    }
    let same_subnet = if prefix_len == 32 {
        false
    } else {
        let mask: u32 = u32::MAX << (32 - u32::from(prefix_len));
        (u32::from_be_bytes(ip.octets()) & mask) == (u32::from_be_bytes(gateway_ip.octets()) & mask)
    };
    if same_subnet {
        (gateway_ip, gateway_mac)
    } else {
        (Ipv4Addr::UNSPECIFIED, EthAddr::ZERO)
    }
}

/// Atomically validate and update root namespace `eth0` IPv4 address and subnet
/// prefix length together (`RTM_NEWADDR`), reserving route-table capacity before
/// publishing the new configuration so `TableFull` leaves root state unchanged.
pub fn set_root_ipv4_and_prefix(ip: Ipv4Addr, prefix_len: u8) -> Result<(), RouteError> {
    validate_root_ipv4_for_prefix(ip, prefix_len)?;
    let state = net_state();
    let snap = {
        let cfg = state.config.lock();
        let (gateway_ip, gateway_mac) =
            preserve_on_subnet_gateway(ip, prefix_len, cfg.gateway_ip, cfg.gateway_mac);
        NetConfigSnapshot {
            our_ip: ip,
            our_mac: cfg.our_mac,
            gateway_ip,
            gateway_mac,
            subnet_prefix_len: prefix_len,
        }
    };
    {
        let mut rt = state.routes.lock();
        rt.try_sync_connected_and_default(&snap)?;
        ROOT_FIB_RCU.publish(&rt);
    }
    let (changed, our_mac, gw) = {
        let mut cfg = state.config.lock();
        let changed = cfg.our_ip != ip
            || cfg.subnet_prefix_len != prefix_len
            || cfg.gateway_ip != snap.gateway_ip
            || cfg.gateway_mac != snap.gateway_mac;
        cfg.our_ip = ip;
        cfg.subnet_prefix_len = prefix_len;
        cfg.gateway_ip = snap.gateway_ip;
        cfg.gateway_mac = snap.gateway_mac;
        let gw = (!cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != EthAddr::ZERO)
            .then_some((cfg.gateway_ip, cfg.gateway_mac));
        (changed, cfg.our_mac, gw)
    };
    if changed {
        let active_identity = (our_mac != EthAddr::ZERO).then_some(Some((ip, our_mac)));
        flush_root_arp_cache_for_identity(active_identity, gw);
    }
    Ok(())
}

/// Update root namespace `eth0` IPv4 address (`SIOCSIFADDR`) and sync connected route.
pub fn set_root_ipv4(ip: Ipv4Addr) -> Result<(), RouteError> {
    let state = net_state();
    let snap = {
        let cfg = state.config.lock();
        validate_root_ipv4_for_prefix(ip, cfg.subnet_prefix_len)?;
        let (gateway_ip, gateway_mac) =
            preserve_on_subnet_gateway(ip, cfg.subnet_prefix_len, cfg.gateway_ip, cfg.gateway_mac);
        NetConfigSnapshot {
            our_ip: ip,
            our_mac: cfg.our_mac,
            gateway_ip,
            gateway_mac,
            subnet_prefix_len: cfg.subnet_prefix_len,
        }
    };
    {
        let mut rt = state.routes.lock();
        rt.try_sync_connected_and_default(&snap)?;
        ROOT_FIB_RCU.publish(&rt);
    }
    let (changed, our_mac, gw) = {
        let mut cfg = state.config.lock();
        let changed = cfg.our_ip != ip
            || cfg.gateway_ip != snap.gateway_ip
            || cfg.gateway_mac != snap.gateway_mac;
        cfg.our_ip = ip;
        cfg.gateway_ip = snap.gateway_ip;
        cfg.gateway_mac = snap.gateway_mac;
        let gw = (!cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != EthAddr::ZERO)
            .then_some((cfg.gateway_ip, cfg.gateway_mac));
        (changed, cfg.our_mac, gw)
    };
    if changed {
        let active_identity = (our_mac != EthAddr::ZERO).then_some(Some((ip, our_mac)));
        flush_root_arp_cache_for_identity(active_identity, gw);
    }
    Ok(())
}

/// Update root namespace `eth0` subnet prefix length (`SIOCSIFNETMASK`) and sync connected route.
pub fn set_root_prefix_len(prefix_len: u8) -> Result<(), RouteError> {
    if prefix_len == 0 || prefix_len > 32 {
        return Err(RouteError::InvalidPrefix);
    }
    let state = net_state();
    let snap = {
        let cfg = state.config.lock();
        validate_root_ipv4_for_prefix(cfg.our_ip, prefix_len)?;
        let (gateway_ip, gateway_mac) =
            preserve_on_subnet_gateway(cfg.our_ip, prefix_len, cfg.gateway_ip, cfg.gateway_mac);
        NetConfigSnapshot {
            our_ip: cfg.our_ip,
            our_mac: cfg.our_mac,
            gateway_ip,
            gateway_mac,
            subnet_prefix_len: prefix_len,
        }
    };
    {
        let mut rt = state.routes.lock();
        rt.try_sync_connected_and_default(&snap)?;
        ROOT_FIB_RCU.publish(&rt);
    }
    let (changed, our_ip, our_mac, gw) = {
        let mut cfg = state.config.lock();
        let changed = cfg.subnet_prefix_len != prefix_len
            || cfg.gateway_ip != snap.gateway_ip
            || cfg.gateway_mac != snap.gateway_mac;
        cfg.subnet_prefix_len = prefix_len;
        cfg.gateway_ip = snap.gateway_ip;
        cfg.gateway_mac = snap.gateway_mac;
        let gw = (!cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != EthAddr::ZERO)
            .then_some((cfg.gateway_ip, cfg.gateway_mac));
        (changed, cfg.our_ip, cfg.our_mac, gw)
    };
    if changed {
        let active_identity = (our_mac != EthAddr::ZERO).then_some(Some((our_ip, our_mac)));
        flush_root_arp_cache_for_identity(active_identity, gw);
    }
    Ok(())
}

/// Add an IPv4 route to the root namespace routing table.
pub fn root_add_v4_route(entry: Ipv4RouteEntry) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.add_v4(entry);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Delete an IPv4 route from the root namespace routing table.
pub fn root_del_v4_route(
    dst: Ipv4Addr,
    prefix_len: u8,
    gateway: Option<Ipv4Addr>,
) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.del_v4(dst, prefix_len, gateway);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Remove all routes referencing `ifindex` from the root namespace routing table.
pub fn root_remove_routes_for_ifindex(ifindex: u32) {
    if let Some(state) = NET_STATE.get() {
        let mut rt = state.routes.lock();
        rt.remove_routes_for_ifindex(ifindex);
        ROOT_FIB_RCU.publish(&rt);
    }
}

/// Look up an IPv4 destination in the root namespace routing table (lockless RCU fast path).
///
/// When `netns_device_hooks` are registered and root no longer owns any physical
/// NIC (`netns_net_config(0)` is `None`), excludes root's `eth0` IP and
/// `IFINDEX_ETH0` routes so traffic to the moved IP can route over virtual links
/// (such as `veth`) instead of looping back locally.
pub fn root_lookup_v4_route(dst: Ipv4Addr) -> Option<RouteLookupV4> {
    if crate::socket::netns_device_hooks_registered()
        && crate::socket::netns_net_config(0).is_none()
    {
        return Some(root_lookup_v4_route_excluding_eth0(dst));
    }
    let state = net_state();
    let our_ip = state.config.lock().our_ip;
    if let Some(hit) = ROOT_FIB_RCU.try_lookup_v4(dst, Some(our_ip)) {
        return Some(hit);
    }
    Some(state.routes.lock().lookup_v4(dst, Some(our_ip)))
}

/// Look up an IPv4 destination in the root namespace routing table while
/// excluding `IFINDEX_ETH0` routes and root's `eth0` local IP.
pub fn root_lookup_v4_route_excluding_eth0(dst: Ipv4Addr) -> RouteLookupV4 {
    net_state()
        .routes
        .lock()
        .lookup_v4_excluding_ifindex(dst, None, IFINDEX_ETH0)
}

/// Snapshot all IPv4 routes in the root namespace routing table excluding
/// `IFINDEX_ETH0` (used when root currently owns no physical NIC).
pub fn root_list_v4_routes_excluding_eth0() -> Result<mm::AdmittedVec<Ipv4RouteEntry>, RouteError> {
    net_state()
        .routes
        .lock()
        .try_list_v4_excluding_ifindex(IFINDEX_ETH0)
}

/// Delete an IPv4 route from the root namespace routing table optionally scoped to `ifindex`.
pub fn root_del_v4_route_scoped(
    dst: Ipv4Addr,
    prefix_len: u8,
    gateway: Option<Ipv4Addr>,
    ifindex: Option<u32>,
) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.del_v4_scoped(dst, prefix_len, gateway, ifindex);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Delete an IPv4 route from the root routing table while excluding hidden
/// `IFINDEX_ETH0` entries (used when root currently owns no physical NIC).
pub fn root_del_v4_route_scoped_excluding_eth0(
    dst: Ipv4Addr,
    prefix_len: u8,
    gateway: Option<Ipv4Addr>,
    ifindex: Option<u32>,
) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.del_v4_scoped_excluding_eth0(dst, prefix_len, gateway, ifindex);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Snapshot all IPv4 routes in the root namespace routing table (fallible, heap-accounted).
pub fn root_list_v4_routes() -> Result<mm::AdmittedVec<Ipv4RouteEntry>, RouteError> {
    net_state().routes.lock().try_list_v4()
}

/// Add an IPv6 route to the root namespace routing table.
pub fn root_add_v6_route(entry: Ipv6RouteEntry) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.add_v6(entry);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Delete an IPv6 route from the root namespace routing table.
pub fn root_del_v6_route(
    dst: Ipv6Addr,
    prefix_len: u8,
    gateway: Option<Ipv6Addr>,
) -> Result<(), RouteError> {
    let mut rt = net_state().routes.lock();
    let res = rt.del_v6(dst, prefix_len, gateway);
    if res.is_ok() {
        ROOT_FIB_RCU.publish(&rt);
    }
    res
}

/// Look up an IPv6 destination in the root namespace routing table (lockless RCU fast path).
pub fn root_lookup_v6_route(dst: Ipv6Addr) -> Option<RouteLookupV6> {
    let state = net_state();
    let ll = {
        let cfg = network_config();
        Ipv6Addr::from_eui64(cfg.our_mac)
    };
    if let Some(hit) = ROOT_FIB_RCU.try_lookup_v6(dst, None, ll) {
        return Some(hit);
    }
    Some(state.routes.lock().lookup_v6(dst, None, ll))
}

/// Snapshot all IPv6 routes in the root namespace routing table.
pub fn root_list_v6_routes() -> Vec<Ipv6RouteEntry> {
    net_state().routes.lock().routes_v6().to_vec()
}

/// Resolve MAC address from network device if not yet set.
fn resolve_mac_from_device(cfg: &mut NetConfig) {
    if cfg.our_mac != EthAddr::ZERO {
        return;
    }
    // metadata-only read — no transmit-capable handle egresses the registry.
    if let Some(mac) = crate::device_mac("eth0") {
        cfg.our_mac = EthAddr(mac);
    }
}

/// Get a snapshot of the current network configuration.
///
/// Lazily initializes our MAC address from the network device.
pub fn network_config() -> NetConfigSnapshot {
    let state = net_state();
    let mut cfg = state.config.lock();
    resolve_mac_from_device(&mut cfg);
    NetConfigSnapshot {
        our_ip: cfg.our_ip,
        our_mac: cfg.our_mac,
        gateway_ip: cfg.gateway_ip,
        gateway_mac: cfg.gateway_mac,
        subnet_prefix_len: cfg.subnet_prefix_len,
    }
}

/// Restore a previously captured root [`NetConfigSnapshot`] (including its
/// static gateway IP/MAC, connected/default routes, and root ARP static
/// gateway seed). Used by runtime test fixtures that temporarily move `eth0`
/// away from root on multi-NIC setups where promoting a secondary NIC clears
/// root's static gateway.
pub fn restore_root_network_config(snapshot: NetConfigSnapshot) {
    let state = net_state();
    {
        let mut cfg = state.config.lock();
        cfg.our_ip = snapshot.our_ip;
        cfg.our_mac = snapshot.our_mac;
        cfg.gateway_ip = snapshot.gateway_ip;
        cfg.gateway_mac = snapshot.gateway_mac;
        cfg.subnet_prefix_len = snapshot.subnet_prefix_len;
    }
    let gw = (!snapshot.gateway_ip.is_unspecified() && snapshot.gateway_mac != EthAddr::ZERO)
        .then_some((snapshot.gateway_ip, snapshot.gateway_mac));
    flush_root_arp_cache_for_identity(None, gw);
    {
        let mut rt = state.routes.lock();
        let _ = rt.try_sync_connected_and_default(&snapshot);
        ROOT_FIB_RCU.publish(&rt);
    }
}

/// Flush root namespace's live ARP cache (discarding stale neighbor entries
/// and parked frames carrying a withdrawn IP/MAC) and publish the authorized
/// active `(our_ip, our_mac)` identity and static gateway policy atomically
/// under the cache lock.
fn flush_root_arp_cache_for_identity(
    active_identity: Option<Option<(Ipv4Addr, EthAddr)>>,
    gw: Option<(Ipv4Addr, EthAddr)>,
) {
    if let Some(cache) = crate::socket::netns_arp_cache(0) {
        let flushed = cache.lock().clear_all_for_identity(active_identity, gw);
        drop(flushed);
    } else if !crate::socket::netns_device_hooks_registered() {
        let flushed = net_state()
            .arp
            .lock()
            .clear_all_for_identity(active_identity, gw);
        drop(flushed);
    }
}

fn root_arp_allows_identity(our_ip: Ipv4Addr, our_mac: EthAddr) -> bool {
    if let Some(cache) = crate::socket::netns_arp_cache(0) {
        cache.lock().allows_identity(our_ip, our_mac)
    } else if !crate::socket::netns_device_hooks_registered() {
        net_state().arp.lock().allows_identity(our_ip, our_mac)
    } else {
        false
    }
}

/// Flush root namespace's live ARP cache and revoke its active `(our_ip, our_mac)`
/// ARP identity when root loses its last physical NIC, so an in-flight RX poll
/// carrying a pre-move `frame_cfg` cannot learn a stale dynamic neighbor before
/// the NIC returns.
pub fn revoke_root_arp_identity() {
    flush_root_arp_cache_for_identity(Some(None), None);
}

/// Rebind root namespace's active `our_mac` to `hw_mac` when root's primary
/// physical NIC changes (e.g. `eth0` moved out so a secondary NIC became
/// primary, or a lower-index NIC moved/re-homed back to root).
///
/// Allocation-free and infallible: updates `our_mac`, clears stale gateway
/// IP/MAC and any auto-installed default gateway route, republishes the RCU
/// FIB, and flushes root's live ARP cache whenever the active NIC identity
/// changed or was previously revoked on last-NIC loss (even if the same MAC
/// returned). Returns `true` if `our_mac` changed.
pub fn rebind_root_primary_mac(hw_mac: EthAddr) -> bool {
    rebind_root_primary_inner(None, hw_mac)
}

/// Rebind root namespace's active primary physical device `(primary_idx, hw_mac)`.
///
/// Tracks `primary_idx` alongside `hw_mac` so switching between two distinct
/// physical NICs on different LANs that happen to share the same MAC still
/// clears stale link-specific gateway and ARP neighbor state.
pub fn rebind_root_primary_device(primary_idx: u32, hw_mac: EthAddr) -> bool {
    rebind_root_primary_inner(Some(primary_idx), hw_mac)
}

fn rebind_root_primary_inner(primary_idx: Option<u32>, hw_mac: EthAddr) -> bool {
    if hw_mac == EthAddr::ZERO || (hw_mac.0[0] & 0x01) != 0 {
        return false;
    }
    let eth0_mac = crate::device_mac("eth0");
    let state = net_state();
    let index_switched = match primary_idx {
        Some(idx) => {
            let prev = state.primary_device_idx.swap(idx, Ordering::AcqRel);
            if prev == u32::MAX {
                crate::device_index("eth0").map_or(idx != 0, |e0| e0 != idx as usize)
            } else {
                prev != idx
            }
        }
        None => false,
    };
    let (changed, clear_neighbor_state, our_ip, orig_gw) = {
        let mut cfg = state.config.lock();
        let preserved_gw = (!cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != EthAddr::ZERO)
            .then_some((cfg.gateway_ip, cfg.gateway_mac));
        let mac_changed = cfg.our_mac != hw_mac;
        let was_zero = cfg.our_mac == EthAddr::ZERO;
        let moved_off_eth0 = was_zero && eth0_mac.is_some_and(|m| m != hw_mac.0);
        if mac_changed {
            cfg.our_mac = hw_mac;
        }
        let clear_neighbor = index_switched || (mac_changed && (!was_zero || moved_off_eth0));
        if clear_neighbor {
            cfg.gateway_ip = Ipv4Addr::UNSPECIFIED;
            cfg.gateway_mac = EthAddr::ZERO;
        }
        (
            mac_changed || index_switched,
            clear_neighbor,
            cfg.our_ip,
            preserved_gw,
        )
    };
    if clear_neighbor_state {
        {
            let mut rt = state.routes.lock();
            rt.clear_auto_default_gateway_v4();
            ROOT_FIB_RCU.publish(&rt);
        }
        flush_root_arp_cache_for_identity(Some(Some((our_ip, hw_mac))), None);
    } else if !root_arp_allows_identity(our_ip, hw_mac) {
        // Root previously lost its last physical NIC (revoking its ARP
        // identity) and has now reacquired the same NIC. Restore authorization
        // on a clean cache.
        flush_root_arp_cache_for_identity(Some(Some((our_ip, hw_mac))), orig_gw);
    }
    changed
}

/// D3 NETNS-CONFIG: Resolve the network configuration the TX path must use
/// for namespace `net_ns_id` — the namespace's OWN addressing, never another
/// namespace's (per-ns identity is the Phase 2 half of PO-NET-01 §4.3;
/// before this, every namespace transmitted with the root's IP/MAC and the
/// egress firewall evaluated a child's packet against the ROOT's source IP).
///
/// # Selection (fail-closed)
///
/// - Hooks registered: exactly the hook's answer. Root (ns 0) resolves to
///   the global config (the hook delegates — root has no second stored copy
///   to drift); a child resolves to its stored per-ns config.
/// - Hooks registered + `None` (unknown, destroyed, or alive-but-
///   unconfigured namespace — deliberately collapsed: all three mean "this
///   namespace has no usable network identity"):
///   `Err(TxError::LinkDown)` (ENETDOWN). The send must fail BEFORE
///   firewall/conntrack evaluation — evaluating policy against a borrowed
///   identity is the vulnerability class this leg closes.
/// - Hooks unregistered (early boot / host tests): root only, from the
///   global config; non-root ids fail closed at the access itself (no child
///   ns can exist in this window — same enforcement style as
///   `resolve_dst_mac`'s pre-registration arm).
///
/// # Contract for callers
///
/// Call ONCE per send and thread the returned snapshot through every
/// downstream consumer (conntrack key, firewall packet, L3 source, L2
/// source, ARP gateway seed) — the RF180-41 single-snapshot invariant.
/// Reconfiguration is NOT a quiescence barrier: a send that already
/// acquired its snapshot completes with the old identity (bounded by one
/// in-flight send, mirroring the move_device TX-revocation contract).
pub fn tx_net_config(net_ns_id: u64) -> Result<NetConfigSnapshot, TxError> {
    match crate::socket::netns_net_config(net_ns_id) {
        Some(cfg) => Ok(cfg),
        None if net_ns_id == 0 && !crate::socket::netns_device_hooks_registered() => {
            Ok(network_config())
        }
        None => Err(TxError::LinkDown),
    }
}

/// D3 NETNS-ROUTING: where a destination must be sent, decided from the
/// sending namespace's OWN configuration snapshot.
///
/// This is the per-namespace next-hop selection PO-NET-01 §4.3 Phase 3
/// item 8 requires. A mutable routing TABLE is deliberately NOT built yet:
/// with one egress interface and no veth/admin surface, exactly two routes
/// exist and both derive from the snapshot (connected = the configured
/// subnet, default = the configured gateway). The table becomes a real
/// structure when veth / multi-interface / route-admin land (recorded as
/// their prerequisite).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NextHop {
    /// Destination is this namespace itself (`dst == our_ip`, or 127/8).
    /// NOT deliverable yet — the TX-loopback leg owns delivery; until it
    /// lands the TX path fails these closed rather than leaking
    /// self-addressed frames to the gateway.
    Local,
    /// Destination is a neighbor on the configured subnet: the frame's L2
    /// destination is the neighbor itself (resolved from the namespace's
    /// ARP cache).
    OnLink,
    /// Destination is off-link: the frame's L2 destination is the
    /// configured gateway, ALWAYS — a cached mapping for an off-link IP
    /// must never override the routing decision.
    Gateway,
    /// Destination can never be a unicast egress target: unspecified,
    /// multicast, limited broadcast, the configured subnet's network /
    /// directed-broadcast address (for /1../30), or a malformed prefix
    /// (defensive: unreachable through validated configs). Fail-closed.
    Unroutable,
}

/// D3 NETNS-ROUTING: classify `dst` against namespace addressing `cfg`.
///
/// Pure and non-panicking for ANY input (public API contract): a prefix
/// outside 1..=32 classifies `Unroutable` (fail-closed) instead of
/// panicking on shift overflow — real snapshots are setter-validated, so
/// this arm is defensive only.
///
/// Special destinations are classified BEFORE subnet math so none of them
/// can ever become gateway-unicast traffic (Codex round-13): unspecified /
/// limited-broadcast / multicast → [`NextHop::Unroutable`]; `our_ip` /
/// loopback → [`NextHop::Local`]. On the configured subnet, the network
/// address (host part all-zeros) and directed broadcast (all-ones) are
/// `Unroutable` for /1../30; /31 (RFC 3021 — both values are hosts) and
/// /32 have no such special addresses. The configured gateway itself
/// classifies `OnLink` (it IS a neighbor; setter-validated on-subnet).
pub fn next_hop(dst: Ipv4Addr, cfg: &NetConfigSnapshot) -> NextHop {
    if dst.is_unspecified() || dst.is_broadcast() || dst.is_multicast() {
        return NextHop::Unroutable;
    }
    if dst == cfg.our_ip || dst.is_loopback() {
        return NextHop::Local;
    }
    let prefix = cfg.subnet_prefix_len;
    if prefix == 0 || prefix > 32 {
        // Defensive fail-closed arm — unreachable through setter-validated
        // snapshots. Deliberately NO debug_assert: this is a public
        // non-panicking API on ANY input, debug kernels included (Codex
        // round-14).
        return NextHop::Unroutable;
    }
    // Prefix is 1..=32, so the shift is 0..=31 — never undefined.
    let mask: u32 = u32::MAX << (32 - u32::from(prefix));
    let our = u32::from_be_bytes(cfg.our_ip.octets());
    let d = u32::from_be_bytes(dst.octets());
    if (our ^ d) & mask != 0 {
        // Off-link: a host forwards to its gateway; any farther-subnet
        // special addresses are the routers' problem, not ours.
        return NextHop::Gateway;
    }
    if prefix <= 30 {
        let host = d & !mask;
        if host == 0 || host == !mask {
            // The subnet's network address / directed broadcast — never a
            // unicast egress target.
            return NextHop::Unroutable;
        }
    }
    NextHop::OnLink
}

/// D3 ARP-PROBE: an ADMITTED probe intent — the on-link target plus the
/// sender identity COPIED from the data packet's own config snapshot.
/// Emission never re-acquires configuration: the probe stays bound to the
/// exact identity whose data frame motivated it (round-20 — a re-acquired
/// snapshot could name a different post-reconfiguration identity than that
/// frame; `prepare_arp_probe` re-acquires and remains the external/test
/// seam). D3 PENDING-FRAME v2: intents are built at the PARK site (after
/// the ownership pre-gate) and by the pending sweep's interval re-probes —
/// never at resolution.
struct ProbeIntent {
    our_mac: EthAddr,
    our_ip: Ipv4Addr,
    target_ip: Ipv4Addr,
    net_ns_id: u64,
    tx_device_pin: Option<(u32, u64)>,
}

/// D3 PENDING-FRAME v2: the resolver's routing outcome. An on-link miss is
/// CONTROL FLOW, not an error and no longer a gateway fallback: the TX path
/// parks the data frame and probes; the pub [`resolve_dst_mac`] seam maps it
/// to [`TxError::NeighborUnresolved`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedDst {
    /// A deliverable L2 destination (neighbor entry, or the configured
    /// gateway for off-link routes).
    Mac(EthAddr),
    /// On-link destination or custom next-hop gateway IP with no neighbor entry
    /// in a LIVE per-ns cache — park-and-probe territory for the carried IP.
    OnLinkMiss(Ipv4Addr),
}

/// Resolve the L2 destination for `dst_ip` in namespace `net_ns_id`.
///
/// D3 NETNS-ROUTING: routing-aware. The [`next_hop`] decision (computed
/// from the caller's OWN snapshot) governs:
///
/// - `Local` / `Unroutable` → `Err(TxError::Unreachable)` — fail-closed
///   BEFORE any cache access; a self-addressed, loopback, multicast,
///   broadcast, or subnet-special destination must never egress as
///   gateway-unicast (`Local` becomes deliverable when the TX-loopback
///   leg lands).
/// - `Gateway` (off-link) → the configured gateway MAC, ALWAYS. The dst
///   cache lookup is deliberately SKIPPED: a cached mapping for an
///   off-link IP (plantable by a spoofed reply addressed to us) must not
///   override the routing decision.
/// - `OnLink` → the neighbor's cached MAC. D3 PENDING-FRAME v2: a miss is
///   `Err(TxError::NeighborUnresolved)` (EHOSTUNREACH) at this seam — the
///   metered temporary gateway fallback is RETIRED. The TX path does not
///   take this error: it parks the data frame post-ownership-gate and
///   probes; the frame retransmits when the neighbor is learned (see
///   [`drain_parked_ready`]) and drops on expiry.
///
/// # Cache selection (fail-closed)
///
/// - Hooks registered + live namespace: that namespace's own cache.
/// - Hooks registered + unknown/destroyed namespace: NO cache is read or
///   written. Off-link still resolves to the snapshot gateway (the TX
///   ownership gate downstream denies the transmit); an on-link miss is
///   `Err(TxError::LinkDown)` (the unknown/destroyed-namespace convention,
///   matching `tx_net_config`) — v2 also closes the sliver where such a
///   frame could egress bearing the gateway MAC.
/// - Hooks unregistered (early boot / host tests): the global cache, for
///   the ROOT namespace only — enforced at the access itself. An on-link
///   miss here is `Err(TxError::NeighborUnresolved)`: no drain choke point
///   exists pre-registration, so parking would strand frames.
///
/// # Lock context
///
/// Takes exactly one ARP-cache mutex (leaf). The namespace hook itself
/// holds no lock across its return (see `NetNsDeviceHooks::ns_arp_cache`),
/// and send paths hold their per-socket locks only while the sending
/// process pins the namespace, so the hook's internal namespace-handle drop
/// never runs teardown here.
///
/// # Visibility
///
/// `pub` as the runtime tests' real-seam observable (Codex round-13: the
/// routing proof must exercise the ACTUAL resolution path, and frame bytes
/// stay unobservable until TX-loopback). Capability-safe: this resolves
/// addressing only — no transmit authority egresses (that is
/// `tx_auth::AuthorizedTxDevice`). Side effects: seeds the namespace's
/// static gateway entry — NEVER probe or pending-queue state (those belong
/// to the TX path's post-gate park site).
pub fn resolve_dst_mac(
    dst_ip: Ipv4Addr,
    cfg: &NetConfigSnapshot,
    net_ns_id: u64,
) -> Result<EthAddr, TxError> {
    match resolve_dst_mac_inner(dst_ip, cfg, net_ns_id)? {
        ResolvedDst::Mac(mac) => Ok(mac),
        ResolvedDst::OnLinkMiss(_) => Err(TxError::NeighborUnresolved),
    }
}

/// D3 PENDING-FRAME v2: the full resolver — [`resolve_dst_mac`] semantics
/// with the on-link miss surfaced as CONTROL FLOW ([`ResolvedDst`]) for the
/// TX path's park-and-probe arm. Probe admission no longer happens here:
/// it moved behind the TX ownership gate (the v1 round-27 F3 residual —
/// an ownership-denied send must not draw even its own cache's claims).
fn resolve_dst_mac_inner(
    dst_ip: Ipv4Addr,
    cfg: &NetConfigSnapshot,
    net_ns_id: u64,
) -> Result<ResolvedDst, TxError> {
    let mut hop = match next_hop(dst_ip, cfg) {
        NextHop::Local | NextHop::Unroutable => return Err(TxError::Unreachable),
        routable => routable,
    };

    // Consult the per-namespace routing table when a custom route overrides
    // the default snapshot next-hop (e.g., an added via-gateway or on-link route).
    let mut custom_gw: Option<Ipv4Addr> = None;
    let route_lookup = if crate::socket::netns_device_hooks_registered() {
        crate::socket::netns_route_lookup_v4(net_ns_id, dst_ip, Some(cfg.our_ip))
    } else if net_ns_id == 0 {
        root_lookup_v4_route(dst_ip)
    } else {
        None
    };
    if let Some(lookup) = route_lookup {
        match lookup {
            RouteLookupV4::Local => return Err(TxError::Unreachable),
            RouteLookupV4::OnLink { ifindex } if ifindex == IFINDEX_ETH0 => {
                hop = NextHop::OnLink;
            }
            RouteLookupV4::Gateway { gw, ifindex } if ifindex == IFINDEX_ETH0 => {
                hop = NextHop::Gateway;
                if gw != cfg.gateway_ip {
                    custom_gw = Some(gw);
                }
            }
            _ => {}
        }
    }

    let has_static_gateway = !cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != EthAddr::ZERO;
    if hop == NextHop::Gateway && custom_gw.is_none() && !has_static_gateway {
        return Err(TxError::Unreachable);
    }

    // Use actual kernel time for ARP cache TTL checks.
    // Previously hardcoded to 0, causing dynamic entries to never expire.
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    let arp_target = custom_gw.unwrap_or(dst_ip);
    let needs_arp = hop == NextHop::OnLink || custom_gw.is_some();

    match crate::socket::netns_arp_cache(net_ns_id) {
        Some(cache) => {
            let mut cache = cache.lock();
            if !cache.allows_identity(cfg.our_ip, cfg.our_mac) {
                return Err(TxError::FirewallDenied);
            }

            // Seed the static gateway mapping ONLY when a concrete gateway IP
            // and MAC pair were explicitly configured for this link. Address-only
            // configs (`gateway_ip = 0.0.0.0`, `gateway_mac = 00:..:00`) leave
            // ARP unseeded so on-link peers and dynamically added gateways
            // resolve through real ARP instead of a fabricated MAC.
            if has_static_gateway {
                let _ = cache.seed_static_gateway(cfg.gateway_ip, cfg.gateway_mac, now_ms);
            } else {
                cache.clear_static_gateways();
            }

            if needs_arp {
                if let Some(mac) = cache.lookup(arp_target, now_ms) {
                    return Ok(ResolvedDst::Mac(mac));
                }
                // v2: no fallback, no metering, no probe claims — the TX
                // path parks post-gate; the pub seam maps this to
                // NeighborUnresolved.
                return Ok(ResolvedDst::OnLinkMiss(arp_target));
            }
        }
        None if net_ns_id == 0 && !crate::socket::netns_device_hooks_registered() => {
            // Pre-registration window (early boot / host tests): only the
            // root namespace may touch the global cache, ENFORCED here (not
            // just implied by "no child ns exists pre-registration" / "the
            // TX gate admits only root when unregistered" — Codex review
            // finding: the root-only claim must hold at the cache access
            // itself). Non-root ids in this window fall through to the
            // cache-free arm below.
            let state = net_state();
            let mut cache = state.arp.lock();
            if !cache.allows_identity(cfg.our_ip, cfg.our_mac) {
                return Err(TxError::FirewallDenied);
            }

            if has_static_gateway {
                let _ = cache.seed_static_gateway(cfg.gateway_ip, cfg.gateway_mac, now_ms);
            } else {
                cache.clear_static_gateways();
            }

            if needs_arp {
                if let Some(mac) = cache.lookup(arp_target, now_ms) {
                    return Ok(ResolvedDst::Mac(mac));
                }
                // Pre-registration parking would STRAND frames (the drain
                // choke point does not exist yet) — fail closed instead.
                return Err(TxError::NeighborUnresolved);
            }
        }
        None => {
            // Namespace unknown/destroyed (hooks registered), or a non-root
            // id in the pre-registration window: fail-closed — touch no
            // shared cache. Off-link falls through to the snapshot gateway
            // (the TX ownership gate downstream denies the transmit); an
            // on-link miss fails HERE — v2 retired the sliver where a
            // dead-namespace frame could leave carrying the gateway MAC.
            if needs_arp {
                return Err(TxError::LinkDown);
            }
        }
    }

    // Off-link destinations resolve through the configured gateway.
    Ok(ResolvedDst::Mac(cfg.gateway_mac))
}

/// `tx_auth` owns the ONLY path to the driver `transmit`.
/// A transmit-capable `NetDeviceHandle` no longer egresses the `net` registry
/// (its accessor is `pub(crate)` + sole-caller-pinned); the sole way to reach
/// `NetDevice::transmit` is `AuthorizedTxDevice`, minted only by the namespace-
/// gated resolver below. This turns the TX device-ownership gate from convention
/// (a resolver a new call site could forget) into a type-enforced capability:
/// adding a new physical-TX site is impossible without obtaining a token, and a
/// token is impossible to obtain without the ownership check.
///
/// Fail-closed contract (Safety > Efficiency > Speed):
/// - the handle + its stable registry index come from ONE registry critical
///   section, so ownership binds to the SAME device object the token transmits on;
/// - a namespace that does not own the device gets `TxError::FirewallDenied`
///   (EPERM) — a CLONE_NEWNET child starts with NO devices;
/// - an unregistered hook (early boot / host tests) admits only the root ns.
///
/// Scope of the type barrier: OUT-OF-CRATE bypass is impossible by construction
/// (no transmit-capable handle egresses the `net` crate). In-crate, the raw
/// registry lookup (`get_device_with_index`) is a one-caller audited TCB
/// (contract pinned in lib.rs), not a type barrier.
mod tx_auth {
    use super::TxError;
    use crate::{NetBuf, NetDeviceHandle};

    /// A single-use capability authorizing exactly one driver enqueue on the device
    /// whose ownership `resolve_authorized_tx_device` verified. Deliberately NOT
    /// Clone/Copy/Default and exposes no accessor returning the raw handle — so a
    /// transmit-capable handle can be neither forged nor duplicated, and every
    /// physical-TX site must route through this type.
    pub(super) struct AuthorizedTxDevice {
        dev: NetDeviceHandle,
        device_index: u32,
        owner_ns_id: u64,
        ownership_gen: u64,
    }

    impl AuthorizedTxDevice {
        /// Consume the token and enqueue `buf` on the authorized device — the SOLE
        /// `NetDevice::transmit` call in the tree. Takes ONLY the per-device spin
        /// Mutex (no registry/namespace lock), so it is safe inside conntrack egress
        /// closures (RF180-41 context: no conntrack lock is held across the device
        /// callback) and adds no allocation. Dropping an UNCONSUMED token is safe
        /// (authorized-but-unsent); the registry keeps a strong ref to every
        /// registered device for the kernel's lifetime (no unregister API), so
        /// dropping the token's Arc clone never runs a device destructor — re-audit
        /// destructor timing if hot-unregister is ever added.
        ///
        /// Phase I.3 revocation contract: the token captures `(device_index,
        /// owner_ns_id, ownership_gen)` at mint time and performs a lock-free
        /// non-blocking atomic re-check inside `self.dev.lock()` right before
        /// `device.transmit(buf)` (never acquires namespace locks or upgrades
        /// `Weak<NetNamespace>` refs). Paired with `quiesce_device_tx()` after
        /// `move_device` bumps the seqlock generation, no frame from a prior
        /// owner can be enqueued after `move_device` returns.
        #[cfg(test)]
        pub(super) fn from_handle_for_test(
            dev: NetDeviceHandle,
            device_index: u32,
            owner_ns_id: u64,
            ownership_gen: u64,
        ) -> Self {
            Self {
                dev,
                device_index,
                owner_ns_id,
                ownership_gen,
            }
        }

        pub(super) fn capabilities(&self) -> crate::DeviceCaps {
            self.dev.lock().capabilities()
        }

        /// Return `(device_index, ownership_gen)` for pinning deferred frames
        /// across ARP resolution.
        #[inline]
        pub(super) fn device_pin(&self) -> (u32, u64) {
            (self.device_index, self.ownership_gen)
        }

        /// Check whether this token resolves the exact `(device_index,
        /// ownership_gen)` captured when a deferred frame was queued.
        #[inline]
        pub(super) fn matches_pin(&self, device_index: u32, ownership_gen: u64) -> bool {
            self.device_index == device_index && self.ownership_gen == ownership_gen
        }

        /// Lock-free seqlock verification that this token's `(device_index,
        /// owner_ns_id, ownership_gen)` still matches current physical device
        /// ownership and is not gated behind a primary-NIC rebind (safe to
        /// call while holding an ARP cache mutex).
        #[inline]
        pub(super) fn ownership_still_valid(&self) -> bool {
            crate::socket::netns_device_ownership_matches(
                self.device_index,
                self.owner_ns_id,
                self.ownership_gen,
            ) && crate::socket::netns_device_tx_gate_open(self.device_index)
        }

        pub(super) fn transmit_ref(&self, buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
            self.transmit_ref_on_accept(buf, || {})
        }

        /// Transmit `buf` under `self.dev.lock()` and, strictly on `Ok(())`,
        /// invoke `on_accept` BEFORE dropping `self.dev.lock()`. Because
        /// `AuthorizedRxDevice::receive_one_if_owned` must acquire `self.dev.lock()`
        /// to pop any received frame, conntrack settlement and socket
        /// `queue_marker` publication performed inside `on_accept` are
        /// guaranteed globally visible before any RX thread can observe a peer
        /// response (R4-A2). On `Err(...)`, `on_accept` is never invoked.
        pub(super) fn transmit_ref_on_accept<A: FnOnce()>(
            &self,
            buf: NetBuf,
            on_accept: A,
        ) -> Result<(), (TxError, NetBuf)> {
            let mut device = self.dev.lock();
            if !crate::socket::netns_device_ownership_matches(
                self.device_index,
                self.owner_ns_id,
                self.ownership_gen,
            ) || !crate::socket::netns_device_tx_gate_open(self.device_index)
            {
                return Err((TxError::FirewallDenied, buf));
            }
            if !super::flush_rx_boundary_under_device_lock(
                &mut **device,
                self.device_index as usize,
                self.owner_ns_id,
                self.ownership_gen,
                super::rx_ingress_pool_if_ready(),
            ) {
                return Err((TxError::LinkDown, buf));
            }
            let res = device.transmit(buf);
            if res.is_ok() {
                on_accept();
            }
            res
        }

        pub(super) fn transmit(self, buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
            self.transmit_ref(buf)
        }
    }

    /// Resolve the egress device for `net_ns_id`, fail-closed, minting a token only
    /// when the namespace stably owns the device.
    ///
    /// Fast-paths `"eth0"` when owned by `net_ns_id`, and falls back to scanning
    /// registered devices `0..MAX_NET_DEVICES` so namespaces owning a secondary
    /// physical device (e.g. `eth1` moved via `sys_move_net_device`) can also
    /// transmit through their owned NIC without widening the `tx_auth` boundary.
    pub(super) fn resolve_authorized_tx_device(
        net_ns_id: u64,
    ) -> Result<AuthorizedTxDevice, TxError> {
        resolve_authorized_tx_device_for_src_mac(net_ns_id, None)
    }

    /// Resolve the egress device for `net_ns_id` optionally pinned to a
    /// pre-captured Ethernet source MAC (`required_src_mac`).
    ///
    /// When `required_src_mac` is supplied (e.g. for stack-generated frames,
    /// ARP probes, and drained pending-frame batches):
    /// - Multi-NIC environments require the selected physical device's hardware
    ///   MAC to match `required_src_mac` even on the `"eth0"` fast path so a
    ///   frame built for one NIC/LAN can never egress out a different NIC.
    /// - Single-NIC environments preserve synthetic test MAC configurations
    ///   (`net_ns_tx_isolation`) while still checking `live_cfg.our_mac` in
    ///   `transmit_prepared_reply`.
    pub(super) fn resolve_authorized_tx_device_for_src_mac(
        net_ns_id: u64,
        required_src_mac: Option<[u8; 6]>,
    ) -> Result<AuthorizedTxDevice, TxError> {
        let mut saw_any_device = false;
        let reg_count = crate::device_count().min(crate::MAX_NET_DEVICES);
        if let Some((dev, index)) = crate::get_device_with_index("eth0") {
            saw_any_device = true;
            if let Ok(index) = u32::try_from(index) {
                if crate::socket::netns_owns_device(net_ns_id, index) {
                    if let Some((owner_ns_id, ownership_gen)) =
                        crate::socket::netns_device_ownership(index)
                    {
                        if owner_ns_id == net_ns_id {
                            if !crate::socket::netns_device_tx_gate_open(index) {
                                return Err(TxError::FirewallDenied);
                            }
                            let mac_ok = match required_src_mac {
                                Some(src_mac) => {
                                    let dev_mac = dev.lock().mac_address();
                                    dev_mac == [0u8; 6] || dev_mac == src_mac
                                }
                                None => true,
                            };
                            if mac_ok
                                && crate::socket::netns_device_ownership_matches(
                                    index,
                                    owner_ns_id,
                                    ownership_gen,
                                )
                                && crate::socket::netns_device_tx_gate_open(index)
                            {
                                return Ok(AuthorizedTxDevice {
                                    dev,
                                    device_index: index,
                                    owner_ns_id,
                                    ownership_gen,
                                });
                            }
                            return Err(TxError::FirewallDenied);
                        }
                    }
                }
            }
        }

        if reg_count == 0 && !saw_any_device {
            return Err(TxError::LinkDown);
        }
        let mut expected_mac: Option<[u8; 6]> = required_src_mac;
        for idx in 0..reg_count {
            let idx_u32 = idx as u32;
            let Some((owner_ns_id, ownership_gen)) = crate::socket::netns_device_ownership(idx_u32)
            else {
                continue;
            };
            if owner_ns_id != net_ns_id {
                continue;
            }
            if !crate::socket::netns_owns_device(net_ns_id, idx_u32) {
                continue;
            }
            if !crate::socket::netns_device_tx_gate_open(idx_u32) {
                return Err(TxError::FirewallDenied);
            }
            let Some((dev, reg_idx)) = crate::get_device_by_index_for_tx(idx) else {
                continue;
            };
            if reg_idx != idx {
                continue;
            }
            // Bind fallback NIC selection to the frame's source MAC (when
            // supplied) or the namespace's configured MAC so TX can never
            // stamp one NIC's MAC onto a different physical device.
            let configured_mac = match expected_mac {
                Some(mac) => mac,
                None => {
                    let Ok(cfg) = super::tx_net_config(net_ns_id) else {
                        return Err(TxError::LinkDown);
                    };
                    if cfg.our_mac.0 == [0u8; 6] {
                        return Err(TxError::LinkDown);
                    }
                    expected_mac = Some(cfg.our_mac.0);
                    cfg.our_mac.0
                }
            };
            if dev.lock().mac_address() != configured_mac {
                return Err(TxError::FirewallDenied);
            }
            if !crate::socket::netns_device_ownership_matches(idx_u32, owner_ns_id, ownership_gen)
                || !crate::socket::netns_device_tx_gate_open(idx_u32)
            {
                return Err(TxError::FirewallDenied);
            }
            return Ok(AuthorizedTxDevice {
                dev,
                device_index: idx_u32,
                owner_ns_id,
                ownership_gen,
            });
        }

        Err(TxError::FirewallDenied)
    }
}
use tx_auth::{resolve_authorized_tx_device, resolve_authorized_tx_device_for_src_mac};

/// Select the IPv4 source address for an outbound packet from a socket.
///
/// Matches the source address that `build_frame_and_transmit_opts` will stamp
/// in the IPv4 header so transport pseudo-header checksums (UDP/TCP) always
/// agree with the IPv4 header, both on loopback (`lo`) and external (`eth0`).
pub fn select_source_ip(bound_ip: Option<[u8; 4]>, dst_ip: Ipv4Addr, net_ns_id: u64) -> Ipv4Addr {
    if let Some(ip) = bound_ip {
        let addr = Ipv4Addr(ip);
        if !addr.is_unspecified() {
            return addr;
        }
    }
    if dst_ip.is_loopback() {
        return Ipv4Addr::LOCALHOST;
    }
    if is_local_virtual_ip(net_ns_id, dst_ip) {
        return dst_ip;
    }
    let eth0_ip = tx_net_config(net_ns_id).ok().map(|cfg| cfg.our_ip);
    if let Some(
        crate::route::RouteLookupV4::OnLink { ifindex }
        | crate::route::RouteLookupV4::Gateway { ifindex, .. },
    ) = route_lookup_v4_for_ns(net_ns_id, dst_ip, eth0_ip)
    {
        if crate::is_virtual_ifindex(ifindex) {
            if let Some(virt_ip) = virtual_ifindex_primary_ip(net_ns_id, ifindex) {
                return virt_ip;
            }
        }
    }
    if let Some(ip) = eth0_ip {
        return ip;
    }
    Ipv4Addr::UNSPECIFIED
}

/// Look up an IPv4 route in `net_ns_id`, falling back to `NET_STATE`'s root
/// routing table when `netns_device_hooks` are unregistered (hosted unit tests).
fn route_lookup_v4_for_ns(
    net_ns_id: u64,
    dst_ip: Ipv4Addr,
    our_ip: Option<Ipv4Addr>,
) -> Option<crate::route::RouteLookupV4> {
    if crate::socket::netns_device_hooks_registered() {
        crate::socket::netns_route_lookup_v4(net_ns_id, dst_ip, our_ip)
    } else if net_ns_id == 0 {
        NET_STATE.get().map(|s| {
            ROOT_FIB_RCU
                .try_lookup_v4(dst_ip, our_ip)
                .unwrap_or_else(|| s.routes.lock().lookup_v4(dst_ip, our_ip))
        })
    } else {
        None
    }
}

/// Returns `true` iff `ip` is assigned to any virtual interface (`veth`,
/// `bridge`, `tuntap`, or `vlan`) inside `ns_id`.
#[inline]
pub fn is_local_virtual_ip(ns_id: u64, ip: Ipv4Addr) -> bool {
    is_local_non_vlan_virtual_ip(ns_id, ip) || crate::vlan::is_local_vlan_ip(ns_id, ip)
}

/// Returns `true` iff `ip` is assigned to a non-VLAN virtual interface (`veth`,
/// `bridge`, or `tuntap`) inside `ns_id`. Used on untagged RX so untagged frames
/// can never bypass 802.1Q segmentation to reach VLAN-only IPs.
#[inline]
fn is_local_non_vlan_virtual_ip(ns_id: u64, ip: Ipv4Addr) -> bool {
    crate::veth::is_local_veth_ip(ns_id, ip)
        || crate::bridge::is_local_bridge_ip(ns_id, ip)
        || crate::tuntap::is_local_tuntap_ip(ns_id, ip)
}

/// Return the primary IPv4 address assigned to a virtual interface in `ns_id`.
#[inline]
fn virtual_ifindex_primary_ip(ns_id: u64, ifindex: u32) -> Option<Ipv4Addr> {
    if crate::veth::is_veth_ifindex(ifindex) {
        crate::veth::veth_primary_ip(ns_id, ifindex)
    } else if crate::bridge::is_bridge_ifindex(ifindex) {
        crate::bridge::bridge_primary_ip(ns_id, ifindex)
    } else if crate::tuntap::is_tuntap_ifindex(ifindex) {
        crate::tuntap::tuntap_primary_ip(ns_id, ifindex)
    } else if crate::vlan::is_vlan_ifindex(ifindex) {
        crate::vlan::vlan_primary_ip(ns_id, ifindex)
    } else {
        None
    }
}

/// Return `(mtu, primary_ip, mac)` for a live virtual egress interface in `ns_id`.
fn resolve_virtual_egress_meta(
    ns_id: u64,
    ifindex: u32,
) -> Option<(u32, Option<Ipv4Addr>, EthAddr)> {
    if crate::veth::is_veth_ifindex(ifindex) {
        let peer = crate::veth::resolve_veth_tx_peer(ns_id, ifindex)?;
        Some((peer.mtu, peer.src_ip, peer.src_mac))
    } else if crate::bridge::is_bridge_ifindex(ifindex) {
        let br = crate::bridge::lookup_bridge_by_index(ns_id, ifindex).ok()?;
        if (br.flags & crate::route::IFF_UP) == 0 {
            return None;
        }
        Some((br.mtu, br.addrs.first().map(|a| a.addr), br.mac))
    } else if crate::tuntap::is_tuntap_ifindex(ifindex) {
        let (_, mtu, mac, ip) = crate::tuntap::resolve_tuntap_tx(ns_id, ifindex)?;
        Some((mtu, ip, mac))
    } else if crate::vlan::is_vlan_ifindex(ifindex) {
        let v = crate::vlan::resolve_vlan_tx(ns_id, ifindex)?;
        let effective_mtu = if v.parent_ifindex == crate::route::IFINDEX_ETH0 {
            v.mtu.min(crate::socket::netns_eth0_mtu(ns_id))
        } else if crate::veth::is_veth_ifindex(v.parent_ifindex) {
            crate::veth::resolve_veth_tx_peer(ns_id, v.parent_ifindex)
                .map_or(v.mtu, |peer| v.mtu.min(peer.mtu))
        } else if crate::tuntap::is_tuntap_ifindex(v.parent_ifindex) {
            crate::tuntap::resolve_tuntap_tx(ns_id, v.parent_ifindex)
                .map_or(v.mtu, |(_, parent_mtu, _, _)| v.mtu.min(parent_mtu))
        } else {
            v.mtu
        };
        Some((effective_mtu, v.src_ip, v.mac))
    } else {
        None
    }
}

/// Maximum per-frame forwarding depth across virtual interfaces (prevents loops).
const MAX_VETH_FORWARD_DEPTH: u8 = 16;

/// Maximum queued/delivered hops per virtual-interface delivery pass — sized for
/// a full `MAX_BRIDGE_PORTS` (32) bridge flood plus chained forwards/replies.
const MAX_VETH_HOP_BUDGET: usize = 128;

/// Heap-admitted FIFO queue of pending virtual interface hops (avoids large
/// stack arrays on the 16 KiB guarded kernel stack).
///
/// Tracks `total_enqueued` across the entire delivery pass so every accepted
/// hop is guaranteed to be popped and delivered within `MAX_VETH_HOP_BUDGET`
/// steps (eliminating inflated transfer counters on budget exhaustion).
struct VirtualHopQueue {
    hops: mm::AdmittedDeque<VethHop>,
    total_enqueued: usize,
}

impl VirtualHopQueue {
    const fn new() -> Self {
        Self {
            hops: mm::AdmittedDeque::new(mm::HeapClass::SocketPayload),
            total_enqueued: 0,
        }
    }

    /// Pre-validate depth + cumulative pass budget and reserve heap capacity for
    /// one hop before committing protocol/conntrack state.
    fn try_reserve_slot(&mut self, depth: u8) -> Result<(), TxError> {
        if depth >= MAX_VETH_FORWARD_DEPTH || self.total_enqueued >= MAX_VETH_HOP_BUDGET {
            return Err(TxError::QueueFull);
        }
        self.hops.try_reserve(1).map_err(|_| TxError::NoMemory)
    }

    /// Publish a hop into capacity previously reserved with `try_reserve_slot`.
    fn push_reserved(&mut self, hop: VethHop) {
        debug_assert!(hop.depth < MAX_VETH_FORWARD_DEPTH);
        debug_assert!(self.total_enqueued < MAX_VETH_HOP_BUDGET);
        if self.hops.push_back_reserved(hop).is_ok() {
            self.total_enqueued += 1;
        }
    }

    fn try_reserve(&mut self, additional: usize) -> Result<(), TxError> {
        self.hops
            .try_reserve(additional)
            .map_err(|_| TxError::NoMemory)
    }

    /// Enqueue `hop` if its forwarding depth and cumulative delivery budget are
    /// within bounds and memory admission succeeds. Callers MUST record transfer
    /// stats only when this returns `Ok(())`, and record a drop on `Err`.
    fn push(&mut self, hop: VethHop) -> Result<(), TxError> {
        if hop.depth >= MAX_VETH_FORWARD_DEPTH || self.total_enqueued >= MAX_VETH_HOP_BUDGET {
            return Err(TxError::QueueFull);
        }
        self.hops
            .try_push_back(hop)
            .map_err(|_| TxError::NoMemory)?;
        self.total_enqueued += 1;
        Ok(())
    }

    fn try_push(&mut self, hop: VethHop) -> Result<(), TxError> {
        self.push(hop)
    }

    fn pop(&mut self) -> Option<VethHop> {
        self.hops.pop_front_retaining_capacity()
    }

    fn back(&self) -> Option<&VethHop> {
        self.hops.back()
    }

    fn is_empty(&self) -> bool {
        self.hops.is_empty()
    }

    fn len(&self) -> usize {
        self.hops.len()
    }
}

#[inline]
fn record_veth_hop_drop(src_ifindex: u32, count_global: bool) {
    crate::veth::record_veth_tx_drop(src_ifindex);
    if count_global {
        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn tuntap_err_to_tx_error(err: crate::tuntap::TunTapError) -> TxError {
    match err {
        crate::tuntap::TunTapError::WouldBlock => TxError::QueueFull,
        crate::tuntap::TunTapError::NoMemory => TxError::NoMemory,
        crate::tuntap::TunTapError::InvalidPacket | crate::tuntap::TunTapError::InvalidMtu => {
            TxError::InvalidBuffer
        }
        crate::tuntap::TunTapError::NotFound | crate::tuntap::TunTapError::LinkDown => {
            TxError::LinkDown
        }
        _ => TxError::IoError,
    }
}

/// Return `true` if `out_ifindex` targets a single veth hop (either direct veth
/// or VLAN whose parent is a veth) that consumes one `VirtualHopQueue` slot.
fn is_single_veth_hop_egress(ns_id: u64, out_ifindex: u32) -> bool {
    if crate::veth::is_veth_ifindex(out_ifindex) {
        return true;
    }
    if crate::vlan::is_vlan_ifindex(out_ifindex) {
        return crate::vlan::resolve_vlan_tx(ns_id, out_ifindex)
            .is_some_and(|t| crate::veth::is_veth_ifindex(t.parent_ifindex));
    }
    false
}

/// Build an Ethernet frame wrapping `ip_pkt` and enqueue it into a TAP device,
/// enforcing MTU and tapping `PACKET_OUTGOING` only if enqueue succeeds.
fn enqueue_ipv4_to_tap(
    ns_id: u64,
    tap_ifindex: u32,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    ip_pkt: &[u8],
) -> Result<(), TxError> {
    enqueue_ipv4_to_tap_gen(ns_id, tap_ifindex, None, src_mac, dst_mac, ip_pkt)
}

fn enqueue_ipv4_to_tap_gen(
    ns_id: u64,
    tap_ifindex: u32,
    expected_gen: Option<u64>,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    ip_pkt: &[u8],
) -> Result<(), TxError> {
    let (mode, mtu, _, _) = crate::tuntap::resolve_tuntap_tx_gen(ns_id, tap_ifindex, expected_gen)
        .ok_or(TxError::LinkDown)?;
    if mode != crate::tuntap::TunTapMode::Tap {
        return Err(TxError::InvalidBuffer);
    }
    if ip_pkt.len() > mtu as usize {
        return Err(TxError::MessageTooLarge);
    }
    let mut eth_hdr = [0u8; ETH_HEADER_SIZE];
    eth_hdr[0..6].copy_from_slice(&dst_mac.0);
    eth_hdr[6..12].copy_from_slice(&src_mac.0);
    eth_hdr[12..14].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
    let frame = WirePacket::try_from_slices(&[&eth_hdr, ip_pkt]).map_err(|_| TxError::NoMemory)?;
    crate::tuntap::enqueue_kernel_to_tuntap_gen(
        ns_id,
        tap_ifindex,
        expected_gen,
        frame.as_slice(),
        ETHERTYPE_IPV4,
    )
    .map_err(tuntap_err_to_tx_error)?;
    crate::packet_sock::tap_packet_frame(
        ns_id,
        tap_ifindex,
        crate::packet_sock::ARPHRD_ETHER,
        crate::packet_sock::PACKET_OUTGOING,
        frame.as_slice(),
    );
    Ok(())
}

/// Dispatch an IPv4 packet out a virtual interface (`veth`, `bridge`, `vlan`, or
/// `tuntap`) in `ns_id`, applying POSTROUTING NAT once, tapping `AF_PACKET` after
/// admission succeeds, and appending any peer `VethHop`s into `out_hops`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn dispatch_ipv4_out_virtual(
    ns_id: u64,
    out_ifindex: u32,
    mut ip_pkt: WirePacket,
    now_ms: u64,
    out_hops: &mut VirtualHopQueue,
    is_forwarded: bool,
    nft_checked_gen: Option<u64>,
    next_depth: u8,
) -> Result<(), TxError> {
    if crate::vlan::is_vlan_ifindex(out_ifindex) {
        let target = crate::vlan::resolve_vlan_tx(ns_id, out_ifindex).ok_or(TxError::LinkDown)?;
        if ip_pkt.len() > target.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        if crate::nat::has_nat_or_forward(ns_id)
            && crate::nat::apply_postrouting_nat(
                ns_id,
                out_ifindex,
                target.src_ip,
                ip_pkt.as_mut_slice(),
                now_ms,
            ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return Err(TxError::FirewallDenied);
        }
        let parent = target.parent_ifindex;
        if crate::veth::is_veth_ifindex(parent) {
            let peer =
                crate::veth::resolve_veth_tx_peer_gen(ns_id, parent, Some(target.parent_link_gen))
                    .ok_or(TxError::LinkDown)?;
            if ip_pkt.len() > peer.mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            let frame_bytes = ETH_HEADER_SIZE + crate::ethernet::ETH_VLAN_TAG_LEN + ip_pkt.len();
            match out_hops.push(VethHop {
                dst_ns_id: peer.peer_ns_id,
                in_ifindex: peer.peer_ifindex,
                link_gen: Some(peer.peer_link_gen),
                src_mac: target.mac,
                dst_mac: peer.peer_mac,
                vlan_id: Some(target.vlan_id),
                depth: next_depth,
                ip_pkt,
            }) {
                Ok(()) => {
                    if crate::packet_sock::has_active_packet_sockets() {
                        if let Some(pushed) = out_hops.back() {
                            if let Ok(tap_frame) = try_build_ethernet_frame_from_parts(
                                peer.peer_mac,
                                target.mac,
                                ETHERTYPE_IPV4,
                                &[pushed.ip_pkt.as_slice()],
                            ) {
                                crate::packet_sock::tap_packet_frame(
                                    ns_id,
                                    out_ifindex,
                                    crate::packet_sock::ARPHRD_ETHER,
                                    crate::packet_sock::PACKET_OUTGOING,
                                    tap_frame.as_slice(),
                                );
                            }
                        }
                    }
                    crate::vlan::record_vlan_tx(ns_id, out_ifindex, frame_bytes);
                    crate::veth::record_veth_transfer(
                        peer.src_ifindex,
                        peer.peer_ifindex,
                        frame_bytes,
                    );
                    return Ok(());
                }
                Err(err) => {
                    crate::veth::record_veth_tx_drop(peer.src_ifindex);
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        if crate::tuntap::is_tuntap_ifindex(parent) {
            let (mode, parent_mtu, _, _) =
                crate::tuntap::resolve_tuntap_tx_gen(ns_id, parent, Some(target.parent_link_gen))
                    .ok_or(TxError::LinkDown)?;
            if mode != crate::tuntap::TunTapMode::Tap {
                return Err(TxError::LinkDown);
            }
            if ip_pkt.len() > parent_mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            let frame = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
                EthAddr::BROADCAST,
                target.mac,
                crate::ethernet::VlanTag::new(target.vlan_id),
                ETHERTYPE_IPV4,
                &[ip_pkt.as_slice()],
            )
            .map_err(|_| TxError::NoMemory)?;
            crate::tuntap::enqueue_kernel_to_tuntap_gen(
                ns_id,
                parent,
                Some(target.parent_link_gen),
                frame.as_slice(),
                crate::ethernet::ETHERTYPE_VLAN,
            )
            .map_err(tuntap_err_to_tx_error)?;
            let vlan_eth_hdr = EthHeader {
                dst: EthAddr::BROADCAST,
                src: target.mac,
                ethertype: ETHERTYPE_IPV4,
            };
            tap_packet_frame_logical(
                ns_id,
                out_ifindex,
                crate::packet_sock::PACKET_OUTGOING,
                &vlan_eth_hdr,
                ip_pkt.as_slice(),
                frame.as_slice(),
            );
            crate::vlan::record_vlan_tx(ns_id, out_ifindex, frame.len());
            return Ok(());
        }
        if parent == crate::route::IFINDEX_ETH0 {
            if !crate::socket::netns_eth0_is_up(ns_id) {
                return Err(TxError::LinkDown);
            }
            let eth0_mtu = crate::socket::netns_eth0_mtu(ns_id);
            if ip_pkt.len() > eth0_mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            let cfg = tx_net_config(ns_id)?;
            if cfg.our_mac.0 == [0u8; 6] {
                return Err(TxError::LinkDown);
            }
            // Acquire the authorized physical TX token and re-verify `cfg`
            // BEFORE neighbor/ARP resolution (matching `forward_ipv4_out_eth0`)
            // so a concurrent primary-NIC promotion cannot pair an old LAN's
            // neighbor MAC with a newly promoted NIC sharing the same MAC.
            let dev = resolve_authorized_tx_device_for_src_mac(ns_id, Some(target.mac.0))?;
            if tx_net_config(ns_id).ok() != Some(cfg) {
                return Err(TxError::LinkDown);
            }
            let dev_pin = dev.device_pin();
            let dst_mac = parse_ipv4(ip_pkt.as_slice())
                .ok()
                .map(|(hdr, _, _)| {
                    if hdr.dst.is_multicast() {
                        hdr.dst.multicast_mac()
                    } else {
                        resolve_dst_mac(hdr.dst, &cfg, ns_id).unwrap_or(EthAddr::BROADCAST)
                    }
                })
                .unwrap_or(EthAddr::BROADCAST);
            let frame = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
                dst_mac,
                target.mac,
                crate::ethernet::VlanTag::new(target.vlan_id),
                ETHERTYPE_IPV4,
                &[ip_pkt.as_slice()],
            )
            .map_err(|_| TxError::NoMemory)?;
            let frame_len = frame.len();
            let tap_bytes = crate::packet_sock::has_active_packet_sockets()
                .then(|| {
                    try_build_ethernet_frame_from_parts(
                        dst_mac,
                        target.mac,
                        ETHERTYPE_IPV4,
                        &[ip_pkt.as_slice()],
                    )
                    .ok()
                })
                .flatten();
            let tx_res = if is_forwarded {
                // Forwarded packets already passed firewall + NF_INET_FORWARD +
                // NF_INET_POST_ROUTING in `route_forwarded_ipv4_step`; transmit
                // directly on `eth0` using the pinned token acquired above.
                let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoMemory)?;
                let mut buf = NetBuf::with_defaults(dma).ok_or(TxError::NoMemory)?;
                let data = buf.push_tail(frame.len()).ok_or(TxError::InvalidBuffer)?;
                data.copy_from_slice(frame.as_slice());
                dev.transmit(buf).map_err(|(err, _)| err)
            } else {
                drop(dev);
                let mut reply = PreparedReply::new(frame)
                    .with_deferred_outbound()
                    .with_tx_device_pin(dev_pin);
                reply.set_out_ifindex(out_ifindex);
                if let Some(g) = nft_checked_gen {
                    reply.mark_nft_checked(g);
                }
                reply.authorize(ns_id, 0);
                transmit_prepared_reply(reply, now_ms, rx_ingress_net_stats()).map_err(
                    |e| match e {
                        PreparedReplyTxError::Retryable(err, _)
                        | PreparedReplyTxError::Consumed(err) => err,
                    },
                )
            };
            tx_res?;
            crate::vlan::record_vlan_tx(ns_id, out_ifindex, frame_len);
            if let Some(tap) = tap_bytes {
                crate::packet_sock::tap_packet_frame(
                    ns_id,
                    out_ifindex,
                    crate::packet_sock::ARPHRD_ETHER,
                    crate::packet_sock::PACKET_OUTGOING,
                    tap.as_slice(),
                );
            }
            return Ok(());
        }
        return Err(TxError::LinkDown);
    }

    if crate::veth::is_veth_ifindex(out_ifindex) {
        let peer =
            crate::veth::resolve_veth_tx_peer(ns_id, out_ifindex).ok_or(TxError::LinkDown)?;
        if ip_pkt.len() > peer.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        if crate::nat::has_nat_or_forward(ns_id)
            && crate::nat::apply_postrouting_nat(
                ns_id,
                out_ifindex,
                peer.src_ip,
                ip_pkt.as_mut_slice(),
                now_ms,
            ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return Err(TxError::FirewallDenied);
        }
        let frame_bytes = ETH_HEADER_SIZE + ip_pkt.len();
        match out_hops.push(VethHop {
            dst_ns_id: peer.peer_ns_id,
            in_ifindex: peer.peer_ifindex,
            link_gen: Some(peer.peer_link_gen),
            src_mac: peer.src_mac,
            dst_mac: peer.peer_mac,
            vlan_id: None,
            depth: next_depth,
            ip_pkt,
        }) {
            Ok(()) => {
                if let Some(pushed) = out_hops.back() {
                    crate::packet_sock::tap_packet_ipv4(
                        ns_id,
                        out_ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        peer.src_mac,
                        peer.peer_mac,
                        pushed.ip_pkt.as_slice(),
                    );
                }
                crate::veth::record_veth_transfer(peer.src_ifindex, peer.peer_ifindex, frame_bytes);
                return Ok(());
            }
            Err(err) => {
                crate::veth::record_veth_tx_drop(peer.src_ifindex);
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        }
    }

    if crate::bridge::is_bridge_ifindex(out_ifindex) {
        let br_mac = crate::bridge::bridge_mac(ns_id, out_ifindex).ok_or(TxError::LinkDown)?;
        let br_ip = crate::bridge::bridge_primary_ip(ns_id, out_ifindex);
        // Apply POSTROUTING NAT before looking up learned destination MAC or accounting TX.
        if crate::nat::has_nat_or_forward(ns_id)
            && crate::nat::apply_postrouting_nat(
                ns_id,
                out_ifindex,
                br_ip,
                ip_pkt.as_mut_slice(),
                now_ms,
            ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return Err(TxError::FirewallDenied);
        }
        let target_mac = parse_ipv4(ip_pkt.as_slice())
            .ok()
            .and_then(|(hdr, _, _)| {
                crate::bridge::bridge_lookup_ipv4_mac(ns_id, out_ifindex, hdr.dst, now_ms)
            })
            .unwrap_or(EthAddr::BROADCAST);
        let plan = crate::bridge::bridge_forward_decision(
            ns_id,
            out_ifindex,
            None,
            br_mac,
            target_mac,
            ETH_HEADER_SIZE + ip_pkt.len(),
            now_ms,
        )
        .ok_or(TxError::LinkDown)?;
        if !plan.bridge_up {
            return Err(TxError::LinkDown);
        }
        if ip_pkt.len() > plan.bridge_mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        let mut attempted = 0usize;
        let mut succeeded = 0usize;
        let mut first_err: Option<TxError> = None;
        for (&port, &port_gen) in plan
            .egress_slice()
            .iter()
            .zip(plan.egress_gens_slice().iter())
        {
            attempted += 1;
            if crate::veth::is_veth_ifindex(port) {
                let Some(peer) = crate::veth::resolve_veth_tx_peer_gen(ns_id, port, Some(port_gen))
                else {
                    first_err.get_or_insert(TxError::LinkDown);
                    continue;
                };
                if ip_pkt.len() > peer.mtu as usize {
                    crate::veth::record_veth_tx_drop(peer.src_ifindex);
                    first_err.get_or_insert(TxError::MessageTooLarge);
                    continue;
                }
                match WirePacket::try_copy_from_slice(ip_pkt.as_slice()) {
                    Ok(cloned) => {
                        let hop_dst_mac = if target_mac.is_broadcast() {
                            peer.peer_mac
                        } else {
                            target_mac
                        };
                        let frame_bytes = ETH_HEADER_SIZE + cloned.len();
                        match out_hops.push(VethHop {
                            dst_ns_id: peer.peer_ns_id,
                            in_ifindex: peer.peer_ifindex,
                            link_gen: Some(peer.peer_link_gen),
                            src_mac: br_mac,
                            dst_mac: hop_dst_mac,
                            vlan_id: None,
                            depth: next_depth,
                            ip_pkt: cloned,
                        }) {
                            Ok(()) => {
                                crate::packet_sock::tap_packet_ipv4(
                                    ns_id,
                                    port,
                                    crate::packet_sock::ARPHRD_ETHER,
                                    crate::packet_sock::PACKET_OUTGOING,
                                    br_mac,
                                    hop_dst_mac,
                                    ip_pkt.as_slice(),
                                );
                                crate::veth::record_veth_transfer(
                                    peer.src_ifindex,
                                    peer.peer_ifindex,
                                    frame_bytes,
                                );
                                succeeded += 1;
                            }
                            Err(err) => {
                                crate::veth::record_veth_tx_drop(peer.src_ifindex);
                                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                                first_err.get_or_insert(err);
                            }
                        }
                    }
                    Err(_) => {
                        crate::veth::record_veth_tx_drop(peer.src_ifindex);
                        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                        first_err.get_or_insert(TxError::NoMemory);
                    }
                }
            } else if crate::tuntap::is_tuntap_ifindex(port) {
                match enqueue_ipv4_to_tap_gen(
                    ns_id,
                    port,
                    Some(port_gen),
                    br_mac,
                    target_mac,
                    ip_pkt.as_slice(),
                ) {
                    Ok(()) => succeeded += 1,
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            } else {
                first_err.get_or_insert(TxError::LinkDown);
            }
        }
        if attempted > 0 && succeeded == 0 {
            return Err(first_err.unwrap_or(TxError::QueueFull));
        }
        crate::bridge::record_bridge_tx(ns_id, out_ifindex, ETH_HEADER_SIZE + ip_pkt.len());
        crate::packet_sock::tap_packet_ipv4(
            ns_id,
            out_ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            br_mac,
            target_mac,
            ip_pkt.as_slice(),
        );
        return Ok(());
    }

    if crate::tuntap::is_tuntap_ifindex(out_ifindex) {
        let (mode, mtu, mac, primary_ip) =
            crate::tuntap::resolve_tuntap_tx(ns_id, out_ifindex).ok_or(TxError::LinkDown)?;
        if ip_pkt.len() > mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        if crate::nat::has_nat_or_forward(ns_id)
            && crate::nat::apply_postrouting_nat(
                ns_id,
                out_ifindex,
                primary_ip,
                ip_pkt.as_mut_slice(),
                now_ms,
            ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return Err(TxError::FirewallDenied);
        }
        match mode {
            crate::tuntap::TunTapMode::Tun => {
                crate::tuntap::enqueue_kernel_to_tuntap(
                    ns_id,
                    out_ifindex,
                    ip_pkt.as_slice(),
                    ETHERTYPE_IPV4,
                )
                .map_err(tuntap_err_to_tx_error)?;
                crate::packet_sock::tap_packet_ipv4(
                    ns_id,
                    out_ifindex,
                    crate::packet_sock::ARPHRD_NONE,
                    crate::packet_sock::PACKET_OUTGOING,
                    EthAddr::ZERO,
                    EthAddr::ZERO,
                    ip_pkt.as_slice(),
                );
            }
            crate::tuntap::TunTapMode::Tap => {
                enqueue_ipv4_to_tap(
                    ns_id,
                    out_ifindex,
                    mac,
                    EthAddr::BROADCAST,
                    ip_pkt.as_slice(),
                )?;
            }
        }
        return Ok(());
    }

    Err(TxError::LinkDown)
}

/// One queued virtual Ethernet delivery hop across network namespaces.
struct VethHop {
    dst_ns_id: u64,
    /// Ingress interface index inside `dst_ns_id` (used to prevent hairpin loops).
    in_ifindex: u32,
    /// Optional expected link generation for `in_ifindex` inside `dst_ns_id`.
    link_gen: Option<u64>,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    /// Optional IEEE 802.1Q VLAN ID carried across virtual L2 links (`veth`/`TAP`).
    vlan_id: Option<u16>,
    /// Per-frame virtual forwarding depth (bounded by `MAX_VETH_FORWARD_DEPTH`).
    depth: u8,
    ip_pkt: WirePacket,
}

/// Forward an already-built IPv4 packet out `eth0` in `net_ns_id`.
fn forward_ipv4_out_eth0(net_ns_id: u64, ip_pkt: &[u8]) -> Result<(), TxError> {
    let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
    if ip_pkt.is_empty() || ip_pkt.len() > eth0_mtu {
        return Err(TxError::InvalidBuffer);
    }
    let (ip_hdr, _, _) = parse_ipv4(ip_pkt).map_err(|_| TxError::InvalidBuffer)?;
    let cfg = tx_net_config(net_ns_id)?;
    if cfg.our_mac == EthAddr::ZERO {
        return Err(TxError::LinkDown);
    }
    let dev = resolve_authorized_tx_device_for_src_mac(net_ns_id, Some(cfg.our_mac.0))?;
    if tx_net_config(net_ns_id)? != cfg {
        return Err(TxError::FirewallDenied);
    }
    if !crate::socket::netns_eth0_is_up(net_ns_id) {
        return Err(TxError::LinkDown);
    }
    let dst_mac = match resolve_dst_mac_inner(ip_hdr.dst, &cfg, net_ns_id)? {
        ResolvedDst::Mac(mac) => mac,
        ResolvedDst::OnLinkMiss(arp_target) => {
            // Trigger a rate-limited, device-pinned ARP probe for the missing
            // on-link peer or gateway so forwarded traffic on a moved NIC
            // without a static gateway MAC resolves instead of staying
            // blackholed.
            if let Some(cache) = crate::socket::netns_arp_cache(net_ns_id) {
                let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
                let stats = &RX_INGRESS_NET_STATS;
                let probe = {
                    let mut guard = cache.lock();
                    if dev.ownership_still_valid() && guard.allows_identity(cfg.our_ip, cfg.our_mac)
                    {
                        match guard.admit_probe(arp_target, now_ms) {
                            crate::arp::ProbeAdmission::Admitted => Some(ProbeIntent {
                                our_mac: cfg.our_mac,
                                our_ip: cfg.our_ip,
                                target_ip: arp_target,
                                net_ns_id,
                                tx_device_pin: Some(dev.device_pin()),
                            }),
                            crate::arp::ProbeAdmission::DuplicateSuppressed => {
                                stats.arp_stats.inc_probe_duplicate_suppressed();
                                None
                            }
                            crate::arp::ProbeAdmission::RateLimited => {
                                stats.arp_stats.inc_probe_rate_limited();
                                None
                            }
                        }
                    } else {
                        None
                    }
                };
                if let Some(intent) = probe {
                    emit_arp_probe(intent);
                }
            }
            return Err(TxError::NeighborUnresolved);
        }
    };
    let frame =
        try_build_ethernet_frame_from_parts(dst_mac, cfg.our_mac, ETHERTYPE_IPV4, &[ip_pkt])
            .map_err(|_| TxError::NoMemory)?;
    crate::packet_sock::tap_packet_frame(
        net_ns_id,
        crate::route::IFINDEX_ETH0,
        crate::packet_sock::ARPHRD_ETHER,
        crate::packet_sock::PACKET_OUTGOING,
        &frame,
    );
    let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
    let mut buf = NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?;
    let data = buf.push_tail(frame.len()).ok_or(TxError::InvalidBuffer)?;
    data.copy_from_slice(&frame);
    dev.transmit(buf).map_err(|(err, _)| err)
}

/// Route and forward a non-local IPv4 packet from `ns_id` after PREROUTING NAT.
/// Appends any peer `VethHop`s into `out_hops` so the caller's iterative queue
/// handles them without recursion or large stack frames.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn route_forwarded_ipv4_step(
    ns_id: u64,
    mut ip_pkt: WirePacket,
    now_ms: u64,
    decrement_ttl: bool,
    nat_reverse_reply: bool,
    pending_dnat: Option<crate::nat::NatBinding>,
    in_ifindex: u32,
    out_hops: &mut VirtualHopQueue,
    prechecked_nft_gen: Option<u64>,
    next_depth: u8,
) {
    // Parse and validate IPv4 header BEFORE mutating TTL or evaluating policy.
    let Ok((ip_hdr, _, payload)) = parse_ipv4(ip_pkt.as_slice()) else {
        return;
    };
    let eth0_ip = tx_net_config(ns_id).ok().map(|c| c.our_ip);
    let out_ifindex = match route_lookup_v4_for_ns(ns_id, ip_hdr.dst, eth0_ip) {
        Some(
            crate::route::RouteLookupV4::OnLink { ifindex }
            | crate::route::RouteLookupV4::Gateway { ifindex, .. },
        ) => ifindex,
        _ => return,
    };

    // Refuse non-NAT hairpinning back out the exact same ingress interface
    // (prevents subnet-broadcast / unassigned-IP ping-pong loops).
    if decrement_ttl
        && in_ifindex != 0
        && out_ifindex == in_ifindex
        && pending_dnat.is_none()
        && !nat_reverse_reply
    {
        return;
    }

    // Evaluate per-namespace firewall on forwarded traffic.
    // Locally generated replies (`!decrement_ttl`) were already authorized by
    // `egress_firewall_allows_prepared` before calling this function.
    // Unrecognized IPv4 protocols fail closed.
    let mut effective_nft_gen = prechecked_nft_gen;
    if decrement_ttl {
        let Some(proto) = ip_hdr.proto() else {
            return;
        };
        let is_nat_reply =
            nat_reverse_reply || crate::nat::has_reverse_dnat_binding(ns_id, ip_pkt.as_slice());
        let (src_port, dst_port, invalid_l4) = match proto {
            Ipv4Proto::Tcp if payload.len() >= TCP_HEADER_MIN_LEN => {
                let flags = payload[13];
                // Reject illegal SYN+FIN combinations as INVALID.
                let bad = (flags & TCP_FLAG_SYN != 0) && (flags & TCP_FLAG_FIN != 0);
                (
                    Some(u16::from_be_bytes([payload[0], payload[1]])),
                    Some(u16::from_be_bytes([payload[2], payload[3]])),
                    bad,
                )
            }
            Ipv4Proto::Tcp => (None, None, true),
            Ipv4Proto::Udp if payload.len() >= UDP_HEADER_LEN => (
                Some(u16::from_be_bytes([payload[0], payload[1]])),
                Some(u16::from_be_bytes([payload[2], payload[3]])),
                false,
            ),
            Ipv4Proto::Udp => (None, None, true),
            Ipv4Proto::Icmp => (None, None, payload.len() < 8),
            Ipv4Proto::Igmp => (None, None, payload.len() < crate::igmp::IGMP_V2_LEN),
        };
        let ct_state = if invalid_l4 {
            Some(crate::conntrack::CtDecision::Invalid)
        } else if is_nat_reply {
            Some(crate::conntrack::CtDecision::Established)
        } else {
            Some(crate::conntrack::CtDecision::New)
        };
        let fw_pkt = FirewallPacket {
            net_ns_id: ns_id,
            src_ip: ip_hdr.src,
            dst_ip: ip_hdr.dst,
            proto,
            src_port,
            dst_port,
            ct_state,
            is_loopback: false,
        };
        let Some(fw_table) = try_firewall_table_for_ns(ns_id) else {
            return;
        };
        let verdict = fw_table.evaluate(&fw_pkt);
        if matches!(
            verdict.action,
            FirewallAction::Drop | FirewallAction::Reject { .. }
        ) {
            return;
        }
        let gen_before = nft_current_generation();
        let exact_len = usize::from(ip_hdr.total_len).min(ip_pkt.len());
        let l3_exact = &ip_pkt.as_slice()[..exact_len];
        if !matches!(
            nft_check_ipv4_slice(
                ns_id,
                NF_INET_FORWARD,
                l3_exact,
                ip_hdr.header_len(),
                &[],
                proto as u8,
                in_ifindex,
                out_ifindex,
                ct_state,
            ),
            NftVerdict::Accept
        ) || !matches!(
            nft_check_ipv4_slice(
                ns_id,
                NF_INET_POST_ROUTING,
                l3_exact,
                ip_hdr.header_len(),
                &[],
                proto as u8,
                0,
                out_ifindex,
                ct_state,
            ),
            NftVerdict::Accept
        ) {
            return;
        }
        effective_nft_gen = Some(gen_before);
    }

    // Decrement TTL only after packet validation & firewall acceptance.
    if decrement_ttl && !crate::nat::decrement_ipv4_ttl(ip_pkt.as_mut_slice()) {
        return;
    }

    // Commit pending DNAT binding strictly AFTER firewall acceptance and TTL check.
    if let Some(binding) = pending_dnat {
        if !crate::nat::commit_nat_binding(binding) {
            return;
        }
    }

    if crate::is_virtual_ifindex(out_ifindex) {
        let _ = dispatch_ipv4_out_virtual(
            ns_id,
            out_ifindex,
            ip_pkt,
            now_ms,
            out_hops,
            decrement_ttl,
            effective_nft_gen,
            next_depth,
        );
    } else if out_ifindex == crate::route::IFINDEX_ETH0 {
        if crate::nat::apply_postrouting_nat(
            ns_id,
            crate::route::IFINDEX_ETH0,
            eth0_ip,
            ip_pkt.as_mut_slice(),
            now_ms,
        ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return;
        }
        let _ = forward_ipv4_out_eth0(ns_id, ip_pkt.as_slice());
    }
}

/// Forward a single IPv4 packet arriving on physical `eth0` into a virtual interface or `eth0`.
fn forward_ipv4_packet(
    ns_id: u64,
    ip_pkt: WirePacket,
    now_ms: u64,
    nat_reverse_reply: bool,
    pending_dnat: Option<crate::nat::NatBinding>,
    in_ifindex: u32,
) {
    let mut queue = VirtualHopQueue::new();
    route_forwarded_ipv4_step(
        ns_id,
        ip_pkt,
        now_ms,
        true,
        nat_reverse_reply,
        pending_dnat,
        in_ifindex,
        &mut queue,
        None,
        0,
    );
    if !queue.is_empty() {
        deliver_veth_chain_queue(&mut queue, now_ms);
    }
}

/// Iteratively deliver one `VethHop` through [`deliver_veth_chain_queue`].
fn deliver_veth_chain(initial_hop: VethHop, now_ms: u64) -> Result<(), TxError> {
    let mut queue = VirtualHopQueue::new();
    match queue.push(initial_hop) {
        Ok(()) => {
            deliver_veth_chain_queue(&mut queue, now_ms);
            Ok(())
        }
        Err(err) => {
            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
            Err(err)
        }
    }
}

/// Iteratively deliver one or more virtual interface IPv4 hops (including L2
/// bridge switching, L3 NAT/routed forwards, TUN/TAP egress, and replies) across
/// namespaces with O(1) stack depth and zero held locks.
#[inline(never)]
fn deliver_veth_chain_queue(queue: &mut VirtualHopQueue, now_ms: u64) {
    let stats = rx_ingress_net_stats();
    let mut steps = 0usize;

    while steps < MAX_VETH_HOP_BUDGET {
        let Some(mut hop) = queue.pop() else {
            break;
        };
        steps += 1;

        stats.inc_rx_packets();
        let ns_id = hop.dst_ns_id;

        if let Some(expected_gen) = hop.link_gen {
            if crate::ifindex_link_generation(ns_id, hop.in_ifindex) != Some(expected_gen) {
                continue;
            }
        }

        // 802.1Q VLAN ingress demux on virtual links (`veth` / `TAP`):
        // Tagged frames MUST match an UP VLAN sub-interface on `hop.in_ifindex`;
        // unmatched VLAN IDs are strictly dropped for L2 tenant isolation.
        let ingress_vlan_id = hop.vlan_id.take();
        if let Some(vid) = ingress_vlan_id {
            let Some((vlan_idx, vlan_gen)) = crate::vlan::lookup_vlan_by_parent_and_vid_checked(
                ns_id,
                hop.in_ifindex,
                hop.link_gen,
                vid,
                None,
            ) else {
                continue;
            };
            crate::vlan::record_vlan_rx(
                ns_id,
                vlan_idx,
                ETH_HEADER_SIZE + crate::ethernet::ETH_VLAN_TAG_LEN + hop.ip_pkt.len(),
            );
            hop.in_ifindex = vlan_idx;
            hop.link_gen = Some(vlan_gen);
        }

        if let Some(hooks) = crate::socket::bpf_net_hooks() {
            if hooks.has_active_xdp() {
                // Reconstruct the full L2 Ethernet frame (preserving any ingress
                // 802.1Q VLAN tag) BEFORE invoking XDP so programs inspecting
                // L2 headers / EtherType observe consistent wire layout across
                // physical, IPv6, and IPv4 virtual ingress, and reuse the same
                // frame for `XDP_TX` / `XDP_REDIRECT`.
                let l2_frame = if let Some(vid) = ingress_vlan_id {
                    crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
                        hop.dst_mac,
                        hop.src_mac,
                        crate::ethernet::VlanTag::new(vid),
                        ETHERTYPE_IPV4,
                        &[hop.ip_pkt.as_slice()],
                    )
                } else {
                    try_build_ethernet_frame_from_parts(
                        hop.dst_mac,
                        hop.src_mac,
                        ETHERTYPE_IPV4,
                        &[hop.ip_pkt.as_slice()],
                    )
                };
                let Ok(frame) = l2_frame else {
                    // lint-fetch-add: allow (monotonic XDP drop telemetry counter)
                    XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let verdict = hooks.run_xdp_verdict(ns_id, hop.in_ifindex, frame.as_slice());
                let our_ip = virtual_ifindex_primary_ip(ns_id, hop.in_ifindex)
                    .unwrap_or(Ipv4Addr::UNSPECIFIED);
                if handle_xdp_eth_verdict_gen(
                    NamespaceId::new(ns_id),
                    hop.in_ifindex,
                    hop.link_gen,
                    hop.dst_mac,
                    our_ip,
                    frame.as_slice(),
                    now_ms,
                    verdict,
                ) {
                    continue;
                }
            }
        }

        let is_lo_in = hop.in_ifindex == crate::route::IFINDEX_LO;

        // Validate incoming IPv4 header BEFORE PREROUTING NAT / bridge L2 switch.
        let initial_parse = if is_lo_in {
            parse_ipv4_loopback(hop.ip_pkt.as_slice())
        } else {
            parse_ipv4(hop.ip_pkt.as_slice())
        };
        let Ok((initial_hdr, _, _)) = initial_parse else {
            stats.inc_rx_errors();
            continue;
        };
        // SECURITY: Drop martian 127.0.0.0/8 destinations arriving on non-loopback
        // interfaces so external/veth/bridge/TUN peers can never bypass ingress
        // firewall rules or reach localhost-only services.
        if !is_lo_in && initial_hdr.dst.is_loopback() {
            stats.inc_rx_errors();
            continue;
        }

        // Tap `AF_PACKET` listeners on the ingress virtual interface (zero-cost if none).
        let in_hatype = if crate::tuntap::is_tuntap_ifindex(hop.in_ifindex)
            && !crate::tuntap::is_tuntap_tap_in_ns(ns_id, hop.in_ifindex)
        {
            crate::packet_sock::ARPHRD_NONE
        } else if hop.in_ifindex == crate::route::IFINDEX_LO {
            crate::packet_sock::ARPHRD_LOOPBACK
        } else {
            crate::packet_sock::ARPHRD_ETHER
        };
        let in_pkttype = if hop.dst_mac.is_broadcast() {
            crate::packet_sock::PACKET_BROADCAST
        } else if hop.dst_mac.is_multicast() {
            crate::packet_sock::PACKET_MULTICAST
        } else {
            crate::packet_sock::PACKET_HOST
        };
        crate::packet_sock::tap_packet_ipv4(
            ns_id,
            hop.in_ifindex,
            in_hatype,
            in_pkttype,
            hop.src_mac,
            hop.dst_mac,
            hop.ip_pkt.as_slice(),
        );

        // 0. Layer-2 Bridge interception: if `hop.in_ifindex` is enslaved to a
        //    bridge in `ns_id`, run FDB MAC learning and switch/flood to peer
        //    bridge ports before deciding whether to deliver to L3 in `ns_id`.
        if !is_lo_in {
            if let Some(br_ifindex) =
                crate::bridge::bridge_master_of_gen(ns_id, hop.in_ifindex, hop.link_gen)
            {
                // Record `(src_ip -> src_mac)` on the bridge for unicast FDB resolution;
                // drop frames whose source IP violates an explicit per-port allowlist
                // or whose ingress port generation no longer matches.
                if !crate::bridge::bridge_learn_ipv4_mac_gen(
                    ns_id,
                    br_ifindex,
                    hop.in_ifindex,
                    hop.link_gen,
                    initial_hdr.src,
                    hop.src_mac,
                    now_ms,
                ) {
                    continue;
                }
                let eth0_ip_br = tx_net_config(ns_id).ok().map(|c| c.our_ip);
                let dst_for_host_or_routed = is_local_virtual_ip(ns_id, initial_hdr.dst)
                    || eth0_ip_br == Some(initial_hdr.dst)
                    || (crate::nat::is_ip_forward_enabled(ns_id)
                        && matches!(
                            route_lookup_v4_for_ns(ns_id, initial_hdr.dst, eth0_ip_br),
                            Some(
                                crate::route::RouteLookupV4::OnLink { ifindex }
                                    | crate::route::RouteLookupV4::Gateway { ifindex, .. }
                            ) if ifindex != br_ifindex
                        ));
                let effective_dst_mac = if dst_for_host_or_routed {
                    crate::bridge::bridge_mac(ns_id, br_ifindex).unwrap_or(hop.dst_mac)
                } else if let Some(learned_mac) = crate::bridge::bridge_lookup_ipv4_mac(
                    ns_id,
                    br_ifindex,
                    initial_hdr.dst,
                    now_ms,
                ) {
                    learned_mac
                } else {
                    hop.dst_mac
                };
                if let Some(plan) = crate::bridge::bridge_forward_decision_with_gens(
                    ns_id,
                    br_ifindex,
                    None,
                    Some((hop.in_ifindex, hop.link_gen)),
                    hop.src_mac,
                    effective_dst_mac,
                    ETH_HEADER_SIZE + hop.ip_pkt.len(),
                    now_ms,
                ) {
                    if !plan.bridge_up || hop.ip_pkt.len() > plan.bridge_mtu as usize {
                        continue;
                    }
                    for (&port, &port_gen) in plan
                        .egress_slice()
                        .iter()
                        .zip(plan.egress_gens_slice().iter())
                    {
                        if crate::veth::is_veth_ifindex(port) {
                            if let Some(peer) =
                                crate::veth::resolve_veth_tx_peer_gen(ns_id, port, Some(port_gen))
                            {
                                if hop.ip_pkt.len() <= peer.mtu as usize {
                                    match WirePacket::try_copy_from_slice(hop.ip_pkt.as_slice()) {
                                        Ok(cloned) => {
                                            let frame_bytes = ETH_HEADER_SIZE + cloned.len();
                                            if queue
                                                .push(VethHop {
                                                    dst_ns_id: peer.peer_ns_id,
                                                    in_ifindex: peer.peer_ifindex,
                                                    link_gen: Some(peer.peer_link_gen),
                                                    src_mac: hop.src_mac,
                                                    dst_mac: effective_dst_mac,
                                                    vlan_id: None,
                                                    depth: hop.depth.saturating_add(1),
                                                    ip_pkt: cloned,
                                                })
                                                .is_ok()
                                            {
                                                crate::packet_sock::tap_packet_ipv4(
                                                    ns_id,
                                                    port,
                                                    crate::packet_sock::ARPHRD_ETHER,
                                                    crate::packet_sock::PACKET_OUTGOING,
                                                    hop.src_mac,
                                                    effective_dst_mac,
                                                    hop.ip_pkt.as_slice(),
                                                );
                                                crate::veth::record_veth_transfer(
                                                    peer.src_ifindex,
                                                    peer.peer_ifindex,
                                                    frame_bytes,
                                                );
                                            } else {
                                                crate::veth::record_veth_tx_drop(peer.src_ifindex);
                                                NET_RX_SOFTIRQ_STATS
                                                    .dropped
                                                    .fetch_add(1, Ordering::Relaxed);
                                            }
                                        }
                                        Err(_) => {
                                            record_veth_hop_drop(peer.src_ifindex, true);
                                        }
                                    }
                                } else {
                                    crate::veth::record_veth_tx_drop(peer.src_ifindex);
                                }
                            }
                        } else if crate::tuntap::is_tuntap_ifindex(port) {
                            let _ = enqueue_ipv4_to_tap_gen(
                                ns_id,
                                port,
                                Some(port_gen),
                                hop.src_mac,
                                effective_dst_mac,
                                hop.ip_pkt.as_slice(),
                            );
                        }
                    }
                    if !plan.deliver_local {
                        continue;
                    }
                    // Treat bridge as the L3 ingress interface to prevent L3 hairpin back out `br_ifindex`.
                    hop.in_ifindex = br_ifindex;
                    hop.link_gen = Some(plan.bridge_link_gen);
                    hop.dst_mac = effective_dst_mac;
                    crate::packet_sock::tap_packet_ipv4(
                        ns_id,
                        br_ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        in_pkttype,
                        hop.src_mac,
                        hop.dst_mac,
                        hop.ip_pkt.as_slice(),
                    );
                }
            }
        }

        // 0.5 nf_tables NF_INET_PRE_ROUTING hook BEFORE PREROUTING NAT and the
        //     local-vs-forward split so forwarded virtual-interface traffic never
        //     bypasses PRE_ROUTING.
        if nft_has_active_hooks() {
            let exact_len = usize::from(initial_hdr.total_len).min(hop.ip_pkt.len());
            let synth_eth = EthHeader {
                dst: hop.dst_mac,
                src: hop.src_mac,
                ethertype: ETHERTYPE_IPV4,
            };
            let eth_bytes = eth_header_bytes(&synth_eth);
            let ll: &[u8] = if is_lo_in { &[] } else { &eth_bytes };
            let pre_v = nft_check_ipv4_slice(
                ns_id,
                NF_INET_PRE_ROUTING,
                &hop.ip_pkt.as_slice()[..exact_len],
                initial_hdr.header_len(),
                ll,
                initial_hdr.protocol,
                hop.in_ifindex,
                0,
                None,
            );
            if !matches!(pre_v, NftVerdict::Accept) {
                continue;
            }
        }

        // 1. PREROUTING NAT (reverse-SNAT/Masquerade or DNAT) — never applied to `lo`.
        let prerouting = if !is_lo_in && crate::nat::has_nat_or_forward(ns_id) {
            crate::nat::apply_prerouting_nat(ns_id, hop.ip_pkt.as_mut_slice(), now_ms)
        } else {
            crate::nat::NatPreroutingOutcome::Unmodified
        };
        if prerouting.is_drop() {
            stats.inc_rx_errors();
            continue;
        }
        let pending_dnat = prerouting.pending_binding();

        let Ok((ip_hdr, _, _)) = (if is_lo_in {
            parse_ipv4_loopback(hop.ip_pkt.as_slice())
        } else {
            parse_ipv4(hop.ip_pkt.as_slice())
        }) else {
            stats.inc_rx_errors();
            continue;
        };
        if !is_lo_in && ip_hdr.dst.is_loopback() {
            stats.inc_rx_errors();
            continue;
        }

        let eth0_ip = tx_net_config(ns_id).ok().map(|c| c.our_ip);
        let is_local = if crate::vlan::is_vlan_ifindex(hop.in_ifindex) {
            crate::vlan::vlan_has_ip(ns_id, hop.in_ifindex, ip_hdr.dst)
                || ip_hdr.dst.is_broadcast()
                || ip_hdr.dst.is_multicast()
        } else {
            is_local_non_vlan_virtual_ip(ns_id, ip_hdr.dst)
                || eth0_ip == Some(ip_hdr.dst)
                || (is_lo_in && ip_hdr.dst.is_loopback())
                || ip_hdr.dst.is_broadcast()
                || ip_hdr.dst.is_multicast()
        };

        if !is_local {
            if !is_lo_in && crate::nat::is_ip_forward_enabled(ns_id) {
                route_forwarded_ipv4_step(
                    ns_id,
                    hop.ip_pkt,
                    now_ms,
                    true,
                    prerouting.is_reverse_reply(),
                    pending_dnat,
                    hop.in_ifindex,
                    queue,
                    None,
                    hop.depth.saturating_add(1),
                );
            }
            continue;
        }

        // 2. Local delivery inside `ns_id`.
        let eth_hdr = EthHeader {
            dst: hop.dst_mac,
            src: hop.src_mac,
            ethertype: ETHERTYPE_IPV4,
        };
        let is_lo_hop = is_lo_in;
        let mut result = process_ipv4_inner(
            hop.ip_pkt.as_slice(),
            &eth_hdr,
            hop.dst_mac,
            ip_hdr.dst,
            stats,
            NamespaceId::new(ns_id),
            now_ms,
            is_lo_hop,
            hop.in_ifindex,
            true,
        );
        if let Some(binding) = pending_dnat {
            let accepted_by_firewall = match &result {
                ProcessResult::Dropped(_) => false,
                ProcessResult::Reply(r) if r.is_firewall_reject => false,
                _ => true,
            };
            if accepted_by_firewall && !crate::nat::commit_nat_binding(binding) {
                result = ProcessResult::Handled;
            }
        }

        // 3. If local processing produced a reply (TCP SYN-ACK/ACK/RST, ICMP Echo Reply),
        //    preflight egress routing/peer/MTU BEFORE committing conntrack & TCP state,
        //    then enqueue the reply hop iteratively.
        if let ProcessResult::Reply(mut reply) = result {
            // Resolve the real egress interface BEFORE running egress firewall /
            // nf_tables LOCAL_OUT + POST_ROUTING so `oif`/`oifname` reflect the
            // actual routed interface (never guessed from `hop.in_ifindex`).
            let Some(ip_slice) = reply.as_slice().get(ETH_HEADER_SIZE..) else {
                continue;
            };
            let Ok(reply_ip_pkt) = WirePacket::try_copy_from_slice(ip_slice) else {
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let Ok((reply_hdr, _, _)) = parse_ipv4_loopback(reply_ip_pkt.as_slice()) else {
                continue;
            };
            let reply_is_local = reply_hdr.dst.is_loopback()
                || is_local_virtual_ip(ns_id, reply_hdr.dst)
                || eth0_ip == Some(reply_hdr.dst);
            let reply_oif = if reply_is_local {
                crate::route::IFINDEX_LO
            } else {
                match route_lookup_v4_for_ns(ns_id, reply_hdr.dst, eth0_ip) {
                    Some(
                        crate::route::RouteLookupV4::OnLink { ifindex }
                        | crate::route::RouteLookupV4::Gateway { ifindex, .. },
                    ) => ifindex,
                    _ => continue,
                }
            };
            reply.set_out_ifindex(reply_oif);
            let egress_class = reply.egress_class;
            let gen_before = nft_current_generation();
            if !matches!(
                egress_firewall_allows_prepared(
                    &reply,
                    ns_id,
                    now_ms,
                    egress_class,
                    reply_is_local,
                    reply_oif,
                    reply.nft_gen,
                ),
                EgressFirewallDecision::Allow
            ) {
                continue;
            }
            reply.mark_nft_checked(gen_before);
            reply.authorize(ns_id, now_ms);
            if reply_is_local {
                // Locally generated replies begin a fresh forwarding depth (`0`)
                // while remaining bounded by the shared `MAX_VETH_HOP_BUDGET`.
                // Reserve queue capacity BEFORE committing protocol state so
                // budget exhaustion or deque OOM aborts cleanly without stale stats.
                if queue.try_reserve_slot(0).is_err() {
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if complete_prepared_reply_transaction(
                    reply,
                    now_ms,
                    ns_id,
                    stats,
                    is_lo_hop,
                    || Ok(()),
                )
                .is_ok()
                {
                    queue.push_reserved(VethHop {
                        dst_ns_id: ns_id,
                        in_ifindex: crate::route::IFINDEX_LO,
                        link_gen: None,
                        src_mac: EthAddr::ZERO,
                        dst_mac: EthAddr::ZERO,
                        vlan_id: None,
                        depth: 0,
                        ip_pkt: reply_ip_pkt,
                    });
                }
                continue;
            }
            if crate::is_virtual_ifindex(reply_oif) {
                let Some((mtu, _, _)) = resolve_virtual_egress_meta(ns_id, reply_oif) else {
                    continue;
                };
                if reply_ip_pkt.len() > mtu as usize {
                    continue;
                }
                if is_single_veth_hop_egress(ns_id, reply_oif) && queue.try_reserve_slot(0).is_err()
                {
                    let drop_if = if crate::vlan::is_vlan_ifindex(reply_oif) {
                        crate::vlan::resolve_vlan_tx(ns_id, reply_oif)
                            .map(|t| t.parent_ifindex)
                            .unwrap_or(reply_oif)
                    } else {
                        reply_oif
                    };
                    crate::veth::record_veth_tx_drop(drop_if);
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            if complete_prepared_reply_transaction(reply, now_ms, ns_id, stats, false, || Ok(()))
                .is_ok()
            {
                route_forwarded_ipv4_step(
                    ns_id,
                    reply_ip_pkt,
                    now_ms,
                    false,
                    false,
                    None,
                    0,
                    queue,
                    Some(gen_before),
                    0,
                );
            }
        }
    }

    debug_assert!(queue.is_empty());
    if !queue.is_empty() {
        NET_RX_SOFTIRQ_STATS
            .dropped
            .fetch_add(queue.len() as u64, Ordering::Relaxed);
    }
}

/// Transmit an IPv4 packet out a virtual interface (`veth`, `bridge`, or `tuntap`).
#[allow(clippy::too_many_arguments)]
fn transmit_veth(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    transport: ValidatedTransport,
    net_ns_id: u64,
    out_ifindex: u32,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
) -> Result<(), TxError> {
    let (mtu, primary_ip, _src_mac) =
        resolve_virtual_egress_meta(net_ns_id, out_ifindex).ok_or(TxError::LinkDown)?;
    if payload.is_empty() {
        return Err(TxError::InvalidBuffer);
    }
    if payload.len() + IPV4_HEADER_MIN_LEN > mtu as usize {
        return Err(TxError::MessageTooLarge);
    }

    let effective_src = src_ip_hint
        .filter(|ip| !ip.is_unspecified())
        .or(primary_ip)
        .ok_or(TxError::LinkDown)?;

    let (src_port, dst_port) = transport.ports();

    #[cfg(feature = "conntrack")]
    let ct_decision = egress_ct_decision(
        net_ns_id,
        proto,
        effective_src,
        dst_ip,
        src_port,
        dst_port,
        PreparedEgressClass::DeferredOutbound,
    );
    #[cfg(not(feature = "conntrack"))]
    let ct_decision: Option<crate::conntrack::CtDecision> = None;

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip: effective_src,
        dst_ip,
        proto,
        src_port,
        dst_port,
        ct_state: ct_decision,
        is_loopback: false,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return Err(TxError::FirewallDenied);
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    if matches!(
        fw_verdict.action,
        FirewallAction::Drop | FirewallAction::Reject { .. }
    ) {
        return Err(TxError::FirewallDenied);
    }
    let nft_gen_before = nft_current_generation();
    if !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_LOCAL_OUT,
            effective_src,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            out_ifindex,
            ct_decision,
        ),
        NftVerdict::Accept
    ) || !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_POST_ROUTING,
            effective_src,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            out_ifindex,
            ct_decision,
        ),
        NftVerdict::Accept
    ) {
        return Err(TxError::FirewallDenied);
    }

    let eff_ttl = ttl.max(1);
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    let ip_hdr = build_ipv4_header_with_tos(
        effective_src,
        dst_ip,
        proto,
        payload.len() as u16,
        eff_ttl,
        dscp_ecn,
    );
    let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, payload]).map_err(|_| TxError::NoMemory)?;

    // Pre-reserve single-veth hop queue capacity BEFORE conntrack/TCP commit so
    // an allocation failure cannot leave committed protocol state behind.
    let mut queue = VirtualHopQueue::new();
    if is_single_veth_hop_egress(net_ns_id, out_ifindex) {
        if let Err(err) = queue.try_reserve_slot(0) {
            let drop_if = if crate::vlan::is_vlan_ifindex(out_ifindex) {
                crate::vlan::resolve_vlan_tx(net_ns_id, out_ifindex)
                    .map(|t| t.parent_ifindex)
                    .unwrap_or(out_ifindex)
            } else {
                out_ifindex
            };
            crate::veth::record_veth_tx_drop(drop_if);
            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
            return Err(err);
        }
    }

    // Run POSTROUTING NAT and virtual egress strictly AFTER conntrack/socket commit.
    let mut send_hop = |pkt: WirePacket| -> Result<(), TxError> {
        dispatch_ipv4_out_virtual(
            net_ns_id,
            out_ifindex,
            pkt,
            now_ms,
            &mut queue,
            false,
            Some(nft_gen_before),
            0,
        )?;
        if !queue.is_empty() {
            deliver_veth_chain_queue(&mut queue, now_ms);
        }
        Ok(())
    };

    #[cfg(feature = "conntrack")]
    {
        use crate::conntrack::{
            ct_egress_tcp, ct_egress_tcp_with_hooks, ct_egress_udp, CtEgressResult,
        };

        let outcome = match proto {
            Ipv4Proto::Tcp => {
                let ValidatedTransport::Tcp(tcp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                let header_len = tcp.header_len();
                if header_len < TCP_HEADER_MIN_LEN || header_len > payload.len() {
                    return Err(TxError::InvalidBuffer);
                }
                if let Some(binding) = tcp_binding.as_ref() {
                    let mut operation = socket_table()
                        .lock_tcp_reply_operation(binding, &tcp)
                        .ok_or(TxError::InvalidBuffer)?;
                    let queue_marker = operation.queue_marker();
                    let outcome = ct_egress_tcp_with_hooks(
                        net_ns_id,
                        effective_src,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        now_ms,
                        None,
                        || Ok(()),
                        || queue_marker.mark_queued(now_ms),
                        || operation.commit(&tcp, now_ms),
                    );
                    drop(operation);
                    outcome
                } else {
                    ct_egress_tcp(
                        net_ns_id,
                        effective_src,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        now_ms,
                        || Ok(()),
                    )
                }
            }
            Ipv4Proto::Udp => {
                let ValidatedTransport::Udp(udp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                if udp.length as usize != payload.len() || payload.len() < UDP_HEADER_LEN {
                    return Err(TxError::InvalidBuffer);
                }
                ct_egress_udp(
                    net_ns_id,
                    effective_src,
                    dst_ip,
                    udp.src_port,
                    udp.dst_port,
                    payload.len() - UDP_HEADER_LEN,
                    now_ms,
                    || Ok(()),
                )
            }
            _ => {
                return send_hop(ip_pkt);
            }
        };

        match outcome {
            CtEgressResult::Committed(_) => send_hop(ip_pkt),
            CtEgressResult::Rejected(res) if res.resource_exhausted => Err(TxError::NoBuffers),
            CtEgressResult::Rejected(_) => Err(TxError::InvalidBuffer),
            CtEgressResult::Contended => Err(TxError::QueueFull),
            CtEgressResult::QueueFailed(error) => Err(error),
            CtEgressResult::QueuedOwnerStale(_) => Err(TxError::InvalidBuffer),
            CtEgressResult::StateLost { .. } => Err(TxError::IoError),
        }
    }

    #[cfg(not(feature = "conntrack"))]
    {
        if let Some(binding) = tcp_binding.as_ref() {
            let ValidatedTransport::Tcp(tcp) = transport else {
                return Err(TxError::InvalidBuffer);
            };
            let mut operation = socket_table()
                .lock_tcp_reply_operation(binding, &tcp)
                .ok_or(TxError::InvalidBuffer)?;
            if !operation.commit(&tcp, now_ms) {
                return Err(TxError::InvalidBuffer);
            }
        }
        send_hop(ip_pkt)
    }
}

/// Maximum loopback IPv4 payload length (fits in IPv4 `total_len` u16 without fragmentation).
const LOOPBACK_MAX_L4_PAYLOAD: usize = (u16::MAX as usize) - IPV4_HEADER_MIN_LEN;

/// Maximum iterative loopback reply hops per packet chain (prevents infinite ping-pong).
const MAX_LOOPBACK_CHAIN: usize = 16;

/// Per-CPU `NET_RX_SOFTIRQ` backlog queue depth (mirrors Linux `netdev_max_backlog`
/// bounded cleanly in `.bss`).
pub const NET_RX_BACKLOG_CAPACITY: usize = 256;

/// Maximum loopback packets processed per `NET_RX_SOFTIRQ` activation (mirrors
/// Linux `net.core.netdev_budget` = 300). Excess items are deferred to kernel
/// `soft_progress` so long bursts never starve scheduling or syscall exit.
pub const NET_RX_SOFTIRQ_BUDGET: usize = 300;

/// Observable counters for the per-CPU `NET_RX_SOFTIRQ` loopback backlog.
#[derive(Debug, Default)]
pub struct NetRxSoftirqStats {
    /// Total loopback packets enqueued onto a CPU's `softnet_data` backlog.
    pub enqueued: AtomicU64,
    /// Total loopback packets drained and delivered by `NET_RX_SOFTIRQ`.
    pub processed: AtomicU64,
    /// Loopback packets dropped due to backlog full, OOM, or exceeding `MAX_LOOPBACK_CHAIN`.
    pub dropped: AtomicU64,
    /// Times `NET_RX_SOFTIRQ` hit `NET_RX_SOFTIRQ_BUDGET` and deferred remaining work.
    pub deferred: AtomicU64,
    /// Loopback enqueues from hard-IRQ or nested softirq context (zero stack recursion).
    pub nested_enqueues: AtomicU64,
}

impl NetRxSoftirqStats {
    const fn new() -> Self {
        Self {
            enqueued: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            deferred: AtomicU64::new(0),
            nested_enqueues: AtomicU64::new(0),
        }
    }
}

static NET_RX_SOFTIRQ_STATS: NetRxSoftirqStats = NetRxSoftirqStats::new();

/// Access global `NET_RX_SOFTIRQ` backlog statistics.
#[inline]
pub fn net_rx_softirq_stats() -> &'static NetRxSoftirqStats {
    &NET_RX_SOFTIRQ_STATS
}

/// Optional kernel callback raised whenever `NET_RX_SOFTIRQ` defers backlog work
/// (wired during boot to `kernel_core::request_soft_progress_from_irq`).
static NET_RX_SOFTIRQ_RAISE_HOOK: Once<fn()> = Once::new();

/// Optional kernel callback raised when RPS steers a packet onto a remote CPU's
/// `SOFTNET_DATA[target_cpu]` ring (wired during boot to `softirq::raise_softirq_on_cpu`).
static NET_RX_SOFTIRQ_CPU_HOOK: Once<fn(usize)> = Once::new();

/// Register the kernel soft-progress wakeup hook for `NET_RX_SOFTIRQ`.
pub fn register_net_rx_softirq_hook(cb: fn()) {
    NET_RX_SOFTIRQ_RAISE_HOOK.call_once(|| cb);
}

/// Register the per-CPU `NET_RX_SOFTIRQ` wakeup hook used by remote RPS steering.
pub fn register_net_rx_softirq_cpu_hook(cb: fn(usize)) {
    NET_RX_SOFTIRQ_CPU_HOOK.call_once(|| cb);
}

#[inline]
fn raise_net_rx_softirq() {
    if let Some(cb) = NET_RX_SOFTIRQ_RAISE_HOOK.get() {
        cb();
    }
}

#[inline]
fn raise_net_rx_softirq_on_cpu(target_cpu: usize) {
    if let Some(cb) = NET_RX_SOFTIRQ_CPU_HOOK.get() {
        cb(target_cpu);
    } else {
        raise_net_rx_softirq();
    }
}

/// One queued loopback packet in a CPU's `softnet_data` backlog (`NET_RX_SOFTIRQ`).
enum LoopbackBacklogItem {
    /// Hop-0 IPv4 loopback delivery directly from validated L4 payload (avoids
    /// header serialize + checksum + reparse overhead while preserving exact
    /// local-IP matching semantics).
    Ipv4Direct {
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        proto: Ipv4Proto,
        ttl: u8,
        dscp_ecn: u8,
        net_ns_id: u64,
        now_ms: u64,
        hop: u8,
        payload: WirePacket,
    },
    /// Subsequent IPv4 loopback reply packet (`ProcessResult::Reply`).
    Ipv4Packet {
        net_ns_id: u64,
        now_ms: u64,
        hop: u8,
        pkt: WirePacket,
    },
    /// IPv6 loopback packet (hop 0 and subsequent TCP reply hops).
    Ipv6Packet {
        net_ns_id: u64,
        ingress_ifindex: u32,
        link_gen: u64,
        now_ms: u64,
        hop: u8,
        pkt: WirePacket,
    },
    /// Ethernet frame redirected onto this CPU by `XDP_REDIRECT(CPUMAP)`.
    /// Delivered via `process_frame_inner(..., allow_xdp = false)` (mirroring
    /// Linux `cpu_map_kthread_run` -> `netif_receive_skb`) to prevent redirect loops.
    XdpRedirectFrame {
        net_ns_id: NamespaceId,
        rx_ifindex: u32,
        virtual_link_gen: Option<u64>,
        our_mac: EthAddr,
        our_ip: Ipv4Addr,
        now_ms: u64,
        ingress_pin: Option<(u32, u64)>,
        frame: WirePacket,
    },
}

/// Zero-discriminant slot wrapper so `SOFTNET_DATA` lives in ELF `.bss` (0 bytes on disk)
/// instead of `.data` even at `NET_RX_BACKLOG_CAPACITY = 256`.
#[repr(u8)]
enum LoopbackBacklogSlot {
    Empty = 0,
    Occupied(LoopbackBacklogItem, bool) = 1,
}

impl LoopbackBacklogSlot {
    #[inline]
    fn take(&mut self) -> Option<(LoopbackBacklogItem, bool)> {
        match core::mem::replace(self, Self::Empty) {
            Self::Empty => None,
            Self::Occupied(item, cpu_directed) => Some((item, cpu_directed)),
        }
    }
}

struct SoftnetBacklog {
    ring: [LoopbackBacklogSlot; NET_RX_BACKLOG_CAPACITY],
    head: usize,
    tail: usize,
    len: usize,
    /// Slots reserved via `SoftnetSlotReservation` awaiting post-commit publish.
    reserved: usize,
    /// Number of queued entries explicitly steered to this CPU (XDP CPUMAP or
    /// active RPS). Remote CPUs must never drain a queue while this is non-zero
    /// unless this CPU has been explicitly marked `offline` for teardown.
    directed_count: usize,
    /// Closed to new admission while this CPU is offline / tearing down;
    /// serialized strictly under `with_softnet_lock(cpu)`.
    offline: bool,
    /// Deferred reactivation requested by `mark_cpu_net_rx_online()` while
    /// reserved slots or an active drainer were still in flight. Cleared
    /// atomically once `is_empty() && reserved == 0 && !draining`.
    reactivate_pending: bool,
}

impl SoftnetBacklog {
    const fn new() -> Self {
        Self {
            ring: [const { LoopbackBacklogSlot::Empty }; NET_RX_BACKLOG_CAPACITY],
            head: 0,
            tail: 0,
            len: 0,
            reserved: 0,
            directed_count: 0,
            offline: false,
            reactivate_pending: false,
        }
    }

    #[inline]
    fn push(
        &mut self,
        item: LoopbackBacklogItem,
        cpu_directed: bool,
    ) -> Result<(), LoopbackBacklogItem> {
        if self.offline || self.len.saturating_add(self.reserved) >= NET_RX_BACKLOG_CAPACITY {
            return Err(item);
        }
        self.ring[self.tail] = LoopbackBacklogSlot::Occupied(item, cpu_directed);
        self.tail = (self.tail + 1) % NET_RX_BACKLOG_CAPACITY;
        self.len += 1;
        if cpu_directed {
            self.directed_count += 1;
        }
        Ok(())
    }

    #[inline]
    fn reserve_slot(&mut self) -> bool {
        if self.offline || self.len.saturating_add(self.reserved) >= NET_RX_BACKLOG_CAPACITY {
            return false;
        }
        self.reserved += 1;
        true
    }

    #[inline]
    fn cancel_slot(&mut self) {
        debug_assert!(self.reserved > 0);
        self.reserved = self.reserved.saturating_sub(1);
    }

    /// Publish a previously reserved slot, ALWAYS honoring the two-phase
    /// capacity guarantee even if the target CPU entered offline teardown
    /// between `reserve_slot` and `publish`. Returns `true` when the target
    /// backlog is currently offline so the caller can arm `OFFLINE_TEARDOWN_MASK`
    /// and schedule an online CPU to drain it.
    #[inline]
    fn publish_reserved(&mut self, item: LoopbackBacklogItem, cpu_directed: bool) -> bool {
        debug_assert!(self.reserved > 0 && self.len < NET_RX_BACKLOG_CAPACITY);
        self.reserved = self.reserved.saturating_sub(1);
        self.ring[self.tail] = LoopbackBacklogSlot::Occupied(item, cpu_directed);
        self.tail = (self.tail + 1) % NET_RX_BACKLOG_CAPACITY;
        self.len += 1;
        if cpu_directed {
            self.directed_count += 1;
        }
        self.offline
    }

    #[inline]
    fn pop(&mut self, allow_directed: bool) -> Option<(LoopbackBacklogItem, bool)> {
        if self.len == 0 || (!allow_directed && self.directed_count > 0) {
            return None;
        }
        let popped = self.ring[self.head].take();
        self.head = (self.head + 1) % NET_RX_BACKLOG_CAPACITY;
        self.len -= 1;
        if let Some((_, true)) = popped {
            self.directed_count = self.directed_count.saturating_sub(1);
        }
        popped
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Per-CPU softirq receive backlog (mirrors Linux `struct softnet_data`).
/// Cache-line aligned to prevent cross-CPU false sharing on `backlog` / `pending`.
#[repr(align(64))]
struct SoftnetData {
    backlog: Mutex<SoftnetBacklog>,
    pending: AtomicBool,
    draining: AtomicBool,
    /// Per-executing-CPU depth of active `drain_softnet_cpu` frames so cross-CPU
    /// draining cannot recurse back into `drain_softnet_cpu` on the same CPU.
    softirq_depth: AtomicUsize,
    /// Number of explicitly CPU-directed items (XDP CPUMAP or RPS-steered)
    /// currently queued in `backlog`. Mirrors `backlog.directed_count` for
    /// lock-free checks in remote drain/kick paths.
    directed_pending: AtomicUsize,
}

impl SoftnetData {
    const fn new() -> Self {
        Self {
            backlog: Mutex::new(SoftnetBacklog::new()),
            pending: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            softirq_depth: AtomicUsize::new(0),
            directed_pending: AtomicUsize::new(0),
        }
    }
}

static SOFTNET_DATA: [SoftnetData; cpu_local::MAX_CPUS] = {
    const INIT: SoftnetData = SoftnetData::new();
    [INIT; cpu_local::MAX_CPUS]
};

/// Exact sum of queued loopback packets across all CPUs' `SOFTNET_DATA` rings.
/// Gives `drain_net_rx_softirq()` an O(1) lock-free idle check and allows
/// cross-CPU draining if a task migrates between enqueue and soft-progress drain.
static GLOBAL_NET_RX_PENDING: AtomicUsize = AtomicUsize::new(0);
/// Bitmask of CPUs undergoing offline `SOFTNET_DATA` teardown whose pending
/// backlogs (including directed items and late-published reserved slots) must
/// be serviced by online CPUs in `drain_net_rx_softirq()`.
static OFFLINE_TEARDOWN_MASK: AtomicU64 = AtomicU64::new(0);
/// Rotating starting CPU index for `OFFLINE_TEARDOWN_MASK` scans so sustained
/// local traffic or multiple retiring CPUs can never starve any offline queue.
static OFFLINE_TEARDOWN_CURSOR: AtomicUsize = AtomicUsize::new(0);
/// Bounded share of `NET_RX_SOFTIRQ_BUDGET` guaranteed to pending offline
/// teardown before local/ordinary queues consume the full budget.
const OFFLINE_TEARDOWN_RESERVED_BUDGET: usize = NET_RX_SOFTIRQ_BUDGET / 4;

#[inline]
fn current_softnet_cpu() -> usize {
    cpu_local::current_cpu_id() % cpu_local::MAX_CPUS
}

// ============================================================================
// RPS (Receive Packet Steering) & XPS (Transmit Packet Steering)
// ============================================================================

/// Maximum logical transmit queues supported by XPS mapping tables.
pub const MAX_TX_QUEUES: usize = 16;

/// Sentinel value in `XPS_CPU_TO_QUEUE` meaning no explicit CPU→TX-queue pin.
const XPS_UNMAPPED: u8 = u8::MAX;

/// Bitmask of CPUs eligible for Receive Packet Steering (`0` = disabled, local CPU).
static RPS_CPU_MASK: AtomicU64 = AtomicU64::new(0);

/// Per-CPU transmit queue affinity table for XPS (`u8::MAX` = unmapped).
static XPS_CPU_TO_QUEUE: [AtomicU8; cpu_local::MAX_CPUS] = {
    const INIT: AtomicU8 = AtomicU8::new(XPS_UNMAPPED);
    [INIT; cpu_local::MAX_CPUS]
};

static RPS_STEERED: AtomicU64 = AtomicU64::new(0);
static RPS_REMOTE_STEERED: AtomicU64 = AtomicU64::new(0);
static XPS_HITS: AtomicU64 = AtomicU64::new(0);
static XPS_HASH_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Global RPS / XPS steering telemetry snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RpsXpsStats {
    /// Packets steered by RPS using a configured `RPS_CPU_MASK`.
    pub rps_steered: u64,
    /// Packets steered by RPS onto a CPU other than the local ingress CPU.
    pub rps_remote_steered: u64,
    /// Transmits resolved via an explicit XPS CPU→TX-queue pin.
    pub xps_hits: u64,
    /// Transmits resolved via symmetric flow-hash TX-queue fallback.
    pub xps_hash_fallbacks: u64,
}

/// Snapshot global RPS and XPS counters.
pub fn rps_xps_stats() -> RpsXpsStats {
    RpsXpsStats {
        rps_steered: RPS_STEERED.load(Ordering::Relaxed),
        rps_remote_steered: RPS_REMOTE_STEERED.load(Ordering::Relaxed),
        xps_hits: XPS_HITS.load(Ordering::Relaxed),
        xps_hash_fallbacks: XPS_HASH_FALLBACKS.load(Ordering::Relaxed),
    }
}

/// Mix a 64-bit state with Murmur/SplitMix finalizer into a 32-bit flow hash.
#[inline]
fn finalize_flow_hash(mut h: u64) -> u32 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    (h as u32) ^ ((h >> 32) as u32)
}

/// Compute a symmetric 4-tuple L3/L4 flow hash for IPv4 packets.
///
/// Sorting `(src_ip, dst_ip)` and `(src_port, dst_port)` ensures both directions
/// of a bidirectional TCP/UDP flow map to the same RPS CPU / XPS TX queue.
pub fn compute_l3_flow_hash_v4(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: u8,
    src_port: u16,
    dst_port: u16,
) -> u32 {
    let a = u32::from_be_bytes(src_ip.0);
    let b = u32::from_be_bytes(dst_ip.0);
    let (ip_lo, ip_hi) = if a <= b { (a, b) } else { (b, a) };
    let (p_lo, p_hi) = if src_port <= dst_port {
        (src_port, dst_port)
    } else {
        (dst_port, src_port)
    };
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(proto);
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ ((u64::from(ip_lo) << 32) | u64::from(ip_hi));
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ ((u64::from(p_lo) << 16) | u64::from(p_hi));
    finalize_flow_hash(h)
}

/// Compute a symmetric 4-tuple L3/L4 flow hash for IPv6 packets.
pub fn compute_l3_flow_hash_v6(
    src_ip: Ipv6Addr,
    dst_ip: Ipv6Addr,
    next_hdr: u8,
    src_port: u16,
    dst_port: u16,
) -> u32 {
    let (ip_lo, ip_hi) = if src_ip.0 <= dst_ip.0 {
        (src_ip.0, dst_ip.0)
    } else {
        (dst_ip.0, src_ip.0)
    };
    let (p_lo, p_hi) = if src_port <= dst_port {
        (src_port, dst_port)
    } else {
        (dst_port, src_port)
    };
    let lo0 = u64::from_be_bytes([
        ip_lo[0], ip_lo[1], ip_lo[2], ip_lo[3], ip_lo[4], ip_lo[5], ip_lo[6], ip_lo[7],
    ]);
    let lo1 = u64::from_be_bytes([
        ip_lo[8], ip_lo[9], ip_lo[10], ip_lo[11], ip_lo[12], ip_lo[13], ip_lo[14], ip_lo[15],
    ]);
    let hi0 = u64::from_be_bytes([
        ip_hi[0], ip_hi[1], ip_hi[2], ip_hi[3], ip_hi[4], ip_hi[5], ip_hi[6], ip_hi[7],
    ]);
    let hi1 = u64::from_be_bytes([
        ip_hi[8], ip_hi[9], ip_hi[10], ip_hi[11], ip_hi[12], ip_hi[13], ip_hi[14], ip_hi[15],
    ]);
    let mut h = 0x517c_c1b7_2722_0a95u64 ^ u64::from(next_hdr);
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ lo0 ^ lo1.rotate_left(17);
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ hi0 ^ hi1.rotate_left(29);
    h ^= (u64::from(p_lo) << 16) | u64::from(p_hi);
    finalize_flow_hash(h)
}

/// Extract a symmetric L3/L4 packet flow hash from a raw Ethernet frame
/// (handling optional single 802.1Q VLAN tags, IPv4, IPv6, TCP, and UDP).
pub fn compute_packet_flow_hash(eth_frame: &[u8]) -> u32 {
    if eth_frame.len() < ETH_HEADER_SIZE {
        return 0;
    }
    let mut ethertype = u16::from_be_bytes([eth_frame[12], eth_frame[13]]);
    let mut l3_off = ETH_HEADER_SIZE;
    if ethertype == crate::ethernet::ETHERTYPE_VLAN {
        if eth_frame.len() < ETH_HEADER_SIZE + crate::ethernet::ETH_VLAN_TAG_LEN {
            return 0;
        }
        ethertype = u16::from_be_bytes([eth_frame[16], eth_frame[17]]);
        l3_off += crate::ethernet::ETH_VLAN_TAG_LEN;
    }
    let l3 = &eth_frame[l3_off..];
    match ethertype {
        ETHERTYPE_IPV4 => {
            if l3.len() < IPV4_HEADER_MIN_LEN || (l3[0] >> 4) != 4 {
                return 0;
            }
            let ihl = usize::from(l3[0] & 0x0f) * 4;
            if ihl < IPV4_HEADER_MIN_LEN || l3.len() < ihl {
                return 0;
            }
            let proto = l3[9];
            let src = Ipv4Addr([l3[12], l3[13], l3[14], l3[15]]);
            let dst = Ipv4Addr([l3[16], l3[17], l3[18], l3[19]]);
            let frag_off = u16::from_be_bytes([l3[6], l3[7]]) & 0x1fff;
            let (sport, dport) = if frag_off == 0
                && (proto == crate::tcp::TCP_PROTO || proto == crate::udp::UDP_PROTO)
                && l3.len() >= ihl + 4
            {
                (
                    u16::from_be_bytes([l3[ihl], l3[ihl + 1]]),
                    u16::from_be_bytes([l3[ihl + 2], l3[ihl + 3]]),
                )
            } else {
                (0, 0)
            };
            compute_l3_flow_hash_v4(src, dst, proto, sport, dport)
        }
        ETHERTYPE_IPV6 => {
            if l3.len() < crate::ipv6::IPV6_HEADER_LEN || (l3[0] >> 4) != 6 {
                return 0;
            }
            let next_hdr = l3[6];
            let mut src_b = [0u8; 16];
            let mut dst_b = [0u8; 16];
            src_b.copy_from_slice(&l3[8..24]);
            dst_b.copy_from_slice(&l3[24..40]);
            let (sport, dport) = if (next_hdr == crate::ipv6::IPV6_NEXT_TCP
                || next_hdr == crate::ipv6::IPV6_NEXT_UDP)
                && l3.len() >= crate::ipv6::IPV6_HEADER_LEN + 4
            {
                let off = crate::ipv6::IPV6_HEADER_LEN;
                (
                    u16::from_be_bytes([l3[off], l3[off + 1]]),
                    u16::from_be_bytes([l3[off + 2], l3[off + 3]]),
                )
            } else {
                (0, 0)
            };
            compute_l3_flow_hash_v6(Ipv6Addr(src_b), Ipv6Addr(dst_b), next_hdr, sport, dport)
        }
        _ => 0,
    }
}

#[inline]
fn valid_rps_mask(raw_mask: u64) -> u64 {
    if cpu_local::MAX_CPUS >= 64 {
        raw_mask
    } else {
        raw_mask & ((1u64 << cpu_local::MAX_CPUS) - 1)
    }
}

/// Read the active Receive Packet Steering CPU bitmask (`0` = disabled).
#[inline]
pub fn rps_cpu_mask() -> u64 {
    RPS_CPU_MASK.load(Ordering::Relaxed)
}

/// Configure the Receive Packet Steering CPU bitmask (`0` disables RPS).
/// Bits beyond `cpu_local::MAX_CPUS` are masked off.
#[inline]
pub fn rps_set_cpu_mask(mask: u64) {
    RPS_CPU_MASK.store(valid_rps_mask(mask), Ordering::Release);
}

/// Pure RPS CPU selector for a given `flow_hash`, explicit `cpu_mask`, and
/// `fallback_cpu`. Selects the `(flow_hash % popcount)`-th set bit in `cpu_mask`.
pub fn rps_select_cpu_with_mask(flow_hash: u32, cpu_mask: u64, fallback_cpu: usize) -> usize {
    let mask = valid_rps_mask(cpu_mask);
    let count = mask.count_ones() as usize;
    if count == 0 {
        return fallback_cpu % cpu_local::MAX_CPUS;
    }
    let mut target_idx = (flow_hash as usize) % count;
    let mut bits = mask;
    while bits != 0 {
        let cpu = bits.trailing_zeros() as usize;
        if target_idx == 0 {
            return cpu;
        }
        target_idx -= 1;
        bits &= bits - 1;
    }
    fallback_cpu % cpu_local::MAX_CPUS
}

/// Select the target `SOFTNET_DATA` CPU together with steering provenance
/// (`true` when RPS actively steered the packet onto an online CPU via a
/// non-zero `RPS_CPU_MASK`, `false` when RPS was disabled or had no online
/// candidate and the local fallback CPU was selected).
fn rps_select_cpu_with_provenance(flow_hash: u32, fallback_cpu: usize) -> (usize, bool) {
    let fallback = fallback_cpu % cpu_local::MAX_CPUS;
    let mask = rps_cpu_mask() & cpu_local::online_cpu_mask();
    if mask == 0 {
        return (fallback, false);
    }
    let chosen = rps_select_cpu_with_mask(flow_hash, mask, fallback);
    // lint-fetch-add: allow (monotonic RPS steering telemetry counter)
    RPS_STEERED.fetch_add(1, Ordering::Relaxed);
    if chosen != fallback {
        // lint-fetch-add: allow (monotonic RPS remote-steering telemetry counter)
        RPS_REMOTE_STEERED.fetch_add(1, Ordering::Relaxed);
    }
    (chosen, true)
}

/// Select the target `SOFTNET_DATA` CPU for an incoming flow hash using the
/// active global RPS CPU mask, falling back to `fallback_cpu` when RPS is off.
pub fn rps_select_cpu(flow_hash: u32, fallback_cpu: usize) -> usize {
    rps_select_cpu_with_provenance(flow_hash, fallback_cpu).0
}

/// Bind `cpu` to a preferred transmit queue (`Some(q)`) or clear its XPS pin (`None`).
pub fn xps_set_cpu_queue(cpu: usize, queue: Option<u8>) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    match queue {
        Some(q) if usize::from(q) < MAX_TX_QUEUES => {
            XPS_CPU_TO_QUEUE[cpu].store(q, Ordering::Release);
            true
        }
        None => {
            XPS_CPU_TO_QUEUE[cpu].store(XPS_UNMAPPED, Ordering::Release);
            true
        }
        _ => false,
    }
}

/// Query the explicit XPS transmit queue pin for `cpu`, if any.
#[inline]
pub fn xps_cpu_queue(cpu: usize) -> Option<u8> {
    if cpu >= cpu_local::MAX_CPUS {
        return None;
    }
    let q = XPS_CPU_TO_QUEUE[cpu].load(Ordering::Acquire);
    (q != XPS_UNMAPPED).then_some(q)
}

/// Select a transmit queue index in `0..num_queues` using XPS CPU affinity,
/// falling back to a deterministic flow-hash modulo when no XPS pin matches.
pub fn xps_select_tx_queue(cpu: usize, flow_hash: u32, num_queues: usize) -> usize {
    if num_queues <= 1 {
        return 0;
    }
    if let Some(pinned) = xps_cpu_queue(cpu % cpu_local::MAX_CPUS) {
        let q = usize::from(pinned);
        if q < num_queues {
            // lint-fetch-add: allow (monotonic XPS hit telemetry counter)
            XPS_HITS.fetch_add(1, Ordering::Relaxed);
            return q;
        }
    }
    // lint-fetch-add: allow (monotonic XPS fallback telemetry counter)
    XPS_HASH_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    (flow_hash as usize) % num_queues
}

#[inline]
fn with_softnet_lock<R>(cpu: usize, f: impl FnOnce(&mut SoftnetBacklog) -> R) -> R {
    #[cfg(not(test))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = SOFTNET_DATA[cpu].backlog.lock();
            f(&mut guard)
        })
    }
    #[cfg(test)]
    {
        let mut guard = SOFTNET_DATA[cpu].backlog.lock();
        f(&mut guard)
    }
}

#[inline]
fn interrupts_enabled() -> bool {
    #[cfg(not(test))]
    {
        x86_64::instructions::interrupts::are_enabled()
    }
    #[cfg(test)]
    {
        true
    }
}

/// Two-phase `SOFTNET_DATA[cpu]` capacity reservation.
///
/// Reserving a slot inside a conntrack/socket egress transaction proves
/// queue capacity (`Err(TxError::QueueFull)` if full) WITHOUT making the
/// packet visible to remote CPUs before `finalize_egress_reservation()` and
/// `operation.commit()` complete. Dropping an unpublished reservation
/// automatically returns the slot to `SoftnetBacklog`.
struct SoftnetSlotReservation {
    cpu: usize,
    active: bool,
}

impl SoftnetSlotReservation {
    fn publish(self, item: LoopbackBacklogItem) {
        self.publish_directed(item, false);
    }

    fn publish_directed(mut self, item: LoopbackBacklogItem, cpu_directed: bool) {
        debug_assert!(self.active);
        self.active = false;
        let was_offline = with_softnet_lock(self.cpu, |backlog| {
            let offline = backlog.publish_reserved(item, cpu_directed);
            if cpu_directed {
                SOFTNET_DATA[self.cpu]
                    .directed_pending
                    .store(backlog.directed_count, Ordering::Release);
            }
            GLOBAL_NET_RX_PENDING.fetch_add(1, Ordering::AcqRel);
            SOFTNET_DATA[self.cpu].pending.store(true, Ordering::SeqCst);
            if offline && self.cpu < 64 {
                OFFLINE_TEARDOWN_MASK.fetch_or(1u64 << self.cpu, Ordering::SeqCst);
            }
            offline
        });
        NET_RX_SOFTIRQ_STATS
            .enqueued
            .fetch_add(1, Ordering::Relaxed);
        if was_offline {
            // Target CPU entered offline teardown after reservation: keep the
            // guaranteed reserved slot on `self.cpu` and wake an online CPU to
            // drain it via `OFFLINE_TEARDOWN_MASK`.
            raise_net_rx_softirq();
        }
    }
}

impl Drop for SoftnetSlotReservation {
    fn drop(&mut self) {
        if self.active {
            with_softnet_lock(self.cpu, |backlog| {
                backlog.cancel_slot();
                try_complete_reactivation_locked(self.cpu, backlog);
            });
        }
    }
}

/// Complete a deferred `mark_cpu_net_rx_online(cpu)` once the retiring backlog
/// is completely quiescent (`is_empty() && reserved == 0 && !draining`).
/// Caller MUST hold `with_softnet_lock(cpu)`.
#[inline]
fn try_complete_reactivation_locked(cpu: usize, backlog: &mut SoftnetBacklog) -> bool {
    if backlog.reactivate_pending
        && backlog.is_empty()
        && backlog.reserved == 0
        && !SOFTNET_DATA[cpu].draining.load(Ordering::SeqCst)
    {
        backlog.offline = false;
        backlog.reactivate_pending = false;
        if cpu < 64 {
            OFFLINE_TEARDOWN_MASK.fetch_and(!(1u64 << cpu), Ordering::SeqCst);
        }
        true
    } else {
        false
    }
}

#[inline]
fn try_complete_reactivation(cpu: usize) {
    with_softnet_lock(cpu, |backlog| {
        let _ = try_complete_reactivation_locked(cpu, backlog);
    });
}

/// Reserve one capacity slot on CPU `cpu`'s `NET_RX_SOFTIRQ` backlog,
/// distinguishing an offline/retiring backlog from a genuinely full online ring.
fn reserve_softnet_slot_checked(cpu: usize) -> Result<SoftnetSlotReservation, bool> {
    let outcome = with_softnet_lock(cpu, |backlog| {
        if backlog.reserve_slot() {
            Ok(())
        } else {
            Err(backlog.offline)
        }
    });
    match outcome {
        Ok(()) => Ok(SoftnetSlotReservation { cpu, active: true }),
        Err(was_offline) => Err(was_offline),
    }
}

/// Reserve one capacity slot on CPU `cpu`'s `NET_RX_SOFTIRQ` backlog without
/// publishing a packet yet. Allocation-free and drop-free under the leaf lock.
fn reserve_softnet_slot(cpu: usize) -> Result<SoftnetSlotReservation, TxError> {
    match reserve_softnet_slot_checked(cpu) {
        Ok(res) => Ok(res),
        Err(_) => {
            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
            Err(TxError::QueueFull)
        }
    }
}

/// Enqueue one loopback packet onto CPU `cpu`'s `NET_RX_SOFTIRQ` backlog
/// (mirrors Linux `enqueue_to_backlog`). Drops any rejected item strictly
/// outside `SOFTNET_DATA[cpu].backlog` and with interrupts restored.
fn enqueue_loopback_item(cpu: usize, item: LoopbackBacklogItem) -> bool {
    enqueue_loopback_item_directed(cpu, item, false)
}

fn enqueue_loopback_item_directed(
    cpu: usize,
    item: LoopbackBacklogItem,
    cpu_directed: bool,
) -> bool {
    let push_res = with_softnet_lock(cpu, |backlog| match backlog.push(item, cpu_directed) {
        Ok(()) => {
            if cpu_directed {
                SOFTNET_DATA[cpu]
                    .directed_pending
                    .store(backlog.directed_count, Ordering::Release);
            }
            GLOBAL_NET_RX_PENDING.fetch_add(1, Ordering::AcqRel);
            SOFTNET_DATA[cpu].pending.store(true, Ordering::SeqCst);
            Ok(())
        }
        Err(rejected) => Err(rejected),
    });
    match push_res {
        Ok(()) => {
            NET_RX_SOFTIRQ_STATS
                .enqueued
                .fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(rejected) => {
            drop(rejected);
            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

#[cfg(test)]
fn pop_loopback_item(cpu: usize) -> Option<LoopbackBacklogItem> {
    pop_loopback_item_checked(cpu, true, true, false)
}

/// Pin the executing thread to its current CPU via `PerCpuData::preempt_disable`
/// with a loop re-verification matching `cpu_local::try_enter_soft_progress`,
/// guaranteeing no migration can occur until the caller calls `preempt_enable`.
#[inline]
fn pin_softnet_exec_cpu() -> (&'static cpu_local::PerCpuData, usize) {
    loop {
        let per_cpu = cpu_local::current_cpu();
        per_cpu.preempt_disable();
        let cpu = current_softnet_cpu();
        if per_cpu.cpu_id.load(Ordering::Relaxed) % cpu_local::MAX_CPUS == cpu {
            return (per_cpu, cpu);
        }
        per_cpu.preempt_enable();
    }
}

/// Dequeue the next item from `SOFTNET_DATA[cpu]`.
///
/// When `allow_directed` is `true` and `force_target_match` is `false`,
/// execution-CPU locality is re-verified INSIDE the IRQ-masked backlog lock
/// (`current_softnet_cpu() == cpu || (offline_teardown && backlog.offline)`) so
/// a caller can never steal directed items from an active remote CPU, while
/// explicit offline teardown remains strictly serialized with reactivation via
/// `backlog.offline` under the same lock.
fn pop_loopback_item_checked(
    cpu: usize,
    allow_directed: bool,
    force_target_match: bool,
    offline_teardown: bool,
) -> Option<LoopbackBacklogItem> {
    with_softnet_lock(cpu, |backlog| {
        // Leave retiring backlogs exclusively to explicit offline teardown so
        // ordinary inline kicks never dequeue offline items with `reply_cpu = cpu`
        // and drop generated replies against a closed queue.
        if !offline_teardown && backlog.offline {
            return None;
        }
        let effective_allow_directed = allow_directed
            && (force_target_match
                || current_softnet_cpu() == cpu
                || (offline_teardown && backlog.offline));
        let popped = backlog.pop(effective_allow_directed);
        if let Some((item, was_directed)) = popped {
            if was_directed {
                SOFTNET_DATA[cpu]
                    .directed_pending
                    .store(backlog.directed_count, Ordering::Release);
            }
            GLOBAL_NET_RX_PENDING.fetch_sub(1, Ordering::AcqRel);
            if backlog.is_empty() {
                SOFTNET_DATA[cpu].pending.store(false, Ordering::Release);
            }
            Some(item)
        } else {
            if backlog.is_empty() {
                SOFTNET_DATA[cpu].pending.store(false, Ordering::Release);
            }
            None
        }
    })
}

/// Process a single IPv4 loopback backlog item and enqueue any generated reply
/// back onto CPU `cpu`'s `NET_RX_SOFTIRQ` backlog (zero recursion).
#[inline(never)]
fn process_softirq_ipv4_result(
    result: ProcessResult,
    net_ns_id: u64,
    now_ms: u64,
    next_hop: u8,
    cpu: usize,
    stats: &NetStats,
) {
    let ProcessResult::Reply(mut reply) = result else {
        return;
    };
    if usize::from(next_hop) >= MAX_LOOPBACK_CHAIN {
        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
        return;
    }
    reply.set_out_ifindex(crate::route::IFINDEX_LO);
    let egress_class = reply.egress_class;
    let gen_before = nft_current_generation();
    if !matches!(
        egress_firewall_allows_prepared(
            &reply,
            net_ns_id,
            now_ms,
            egress_class,
            true,
            crate::route::IFINDEX_LO,
            reply.nft_gen,
        ),
        EgressFirewallDecision::Allow
    ) {
        return;
    }
    reply.mark_nft_checked(gen_before);
    reply.authorize(net_ns_id, now_ms);
    let Some(ip_slice) = reply.as_slice().get(ETH_HEADER_SIZE..) else {
        return;
    };
    let Ok(next_ip_pkt) = WirePacket::try_copy_from_slice(ip_slice) else {
        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let next_item = LoopbackBacklogItem::Ipv4Packet {
        net_ns_id,
        now_ms,
        hop: next_hop,
        pkt: next_ip_pkt,
    };
    #[cfg_attr(not(feature = "conntrack"), allow(unused_mut))]
    let mut slot: Option<SoftnetSlotReservation> = None;
    let mut redirected_to_exec = false;
    if complete_prepared_reply_transaction(reply, now_ms, net_ns_id, stats, true, || {
        match reserve_softnet_slot_checked(cpu) {
            Ok(res) => {
                slot = Some(res);
                Ok(())
            }
            Err(was_offline) => {
                if was_offline {
                    let exec_cpu = current_softnet_cpu();
                    if exec_cpu != cpu {
                        if let Ok(res) = reserve_softnet_slot_checked(exec_cpu) {
                            slot = Some(res);
                            redirected_to_exec = true;
                            return Ok(());
                        }
                    }
                }
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                Err(TxError::QueueFull)
            }
        }
    })
    .is_ok()
    {
        if let Some(reservation) = slot.take() {
            reservation.publish(next_item);
            if redirected_to_exec {
                raise_net_rx_softirq();
            }
        }
    } else {
        drop(slot);
        drop(next_item);
    }
}

/// Process a single dequeued loopback packet in flat `NET_RX_SOFTIRQ` context.
#[inline(never)]
fn process_softirq_item(item: LoopbackBacklogItem, cpu: usize, stats: &NetStats) {
    match item {
        LoopbackBacklogItem::Ipv4Direct {
            src_ip,
            dst_ip,
            proto,
            ttl,
            dscp_ecn,
            net_ns_id,
            now_ms,
            hop,
            payload,
        } => {
            if crate::packet_sock::has_active_capture_sockets() {
                let ip_hdr = build_ipv4_header_with_tos(
                    src_ip,
                    dst_ip,
                    proto,
                    payload.len() as u16,
                    ttl,
                    dscp_ecn,
                );
                if let Ok(ip_pkt) = WirePacket::try_from_slices(&[&ip_hdr, payload.as_slice()]) {
                    crate::packet_sock::tap_packet_ipv4(
                        net_ns_id,
                        crate::route::IFINDEX_LO,
                        crate::packet_sock::ARPHRD_LOOPBACK,
                        crate::packet_sock::PACKET_HOST,
                        EthAddr::ZERO,
                        EthAddr::ZERO,
                        ip_pkt.as_slice(),
                    );
                }
            }
            stats.inc_rx_packets();
            let result = process_ipv4_loopback_direct(
                src_ip,
                dst_ip,
                proto,
                ttl,
                dscp_ecn,
                payload.as_slice(),
                stats,
                NamespaceId::new(net_ns_id),
                now_ms,
            );
            process_softirq_ipv4_result(
                result,
                net_ns_id,
                now_ms,
                hop.saturating_add(1),
                cpu,
                stats,
            );
        }
        LoopbackBacklogItem::Ipv4Packet {
            net_ns_id,
            now_ms,
            hop,
            pkt,
        } => {
            crate::packet_sock::tap_packet_ipv4(
                net_ns_id,
                crate::route::IFINDEX_LO,
                crate::packet_sock::ARPHRD_LOOPBACK,
                crate::packet_sock::PACKET_HOST,
                EthAddr::ZERO,
                EthAddr::ZERO,
                pkt.as_slice(),
            );
            stats.inc_rx_packets();
            let result = process_ipv4_loopback(&pkt, stats, NamespaceId::new(net_ns_id), now_ms);
            process_softirq_ipv4_result(
                result,
                net_ns_id,
                now_ms,
                hop.saturating_add(1),
                cpu,
                stats,
            );
        }
        LoopbackBacklogItem::Ipv6Packet {
            net_ns_id,
            ingress_ifindex,
            link_gen,
            now_ms,
            hop,
            pkt,
        } => {
            if crate::ifindex_link_generation(net_ns_id, ingress_ifindex) != Some(link_gen) {
                return;
            }
            stats.inc_rx_packets();
            stats.inc_ipv6_rx();
            let Ok((hdr, payload)) = parse_ipv6(&pkt) else {
                stats.inc_rx_errors();
                return;
            };
            if !nft_allows_ipv6_ingress(net_ns_id, pkt.as_slice(), &[], ingress_ifindex) {
                return;
            }
            match hdr.next_header {
                IPV6_NEXT_UDP => {
                    let Ok(udp_hdr) = parse_udp_header(payload) else {
                        stats.inc_rx_errors();
                        return;
                    };
                    if udp_hdr.length as usize != payload.len()
                        || payload.len() < UDP_HEADER_LEN
                        || !verify_udp_checksum_v6(hdr.src, hdr.dst, payload)
                    {
                        stats.inc_rx_errors();
                        return;
                    }
                    let rx_meta = crate::socket::UdpRxMetaV6 {
                        dst_ip6: hdr.dst.0,
                        rx_ifindex: ingress_ifindex,
                        hop_limit: hdr.hop_limit,
                        tclass: hdr.traffic_class,
                        realtime_ns: crate::socket::socket_wait_hooks_realtime_ns(),
                    };
                    let _ = socket_table().deliver_udp_v6_with_meta(
                        NamespaceId::new(net_ns_id),
                        ingress_ifindex,
                        hdr.src,
                        udp_hdr.src_port,
                        hdr.dst,
                        udp_hdr.dst_port,
                        &payload[UDP_HEADER_LEN..],
                        now_ms,
                        rx_meta,
                    );
                }
                IPV6_NEXT_TCP => {
                    let Ok(tcp_hdr) = parse_tcp_header(payload) else {
                        stats.inc_rx_errors();
                        return;
                    };
                    if tcp_hdr.header_len() > payload.len()
                        || !verify_tcp_checksum_v6(hdr.src, hdr.dst, payload)
                    {
                        stats.inc_rx_errors();
                        return;
                    }
                    let tcp_data = &payload[tcp_hdr.header_len()..];
                    if let Some((r_src, r_dst, r_tcp)) = socket_table().handle_tcp_v6_segment(
                        NamespaceId::new(net_ns_id),
                        hdr.src,
                        hdr.dst,
                        &tcp_hdr,
                        tcp_data,
                    ) {
                        let next_hop = hop.saturating_add(1);
                        if usize::from(next_hop) >= MAX_LOOPBACK_CHAIN {
                            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        if r_tcp.len() <= u16::MAX as usize {
                            let reply_hdr = build_ipv6_header(
                                r_src,
                                r_dst,
                                IPV6_NEXT_TCP,
                                r_tcp.len() as u16,
                                64,
                                0,
                                0,
                            );
                            if let Ok(next_pkt) = WirePacket::try_from_slices(&[&reply_hdr, &r_tcp])
                            {
                                if !nft_allows_ipv6_egress(
                                    net_ns_id,
                                    next_pkt.as_slice(),
                                    &[],
                                    ingress_ifindex,
                                ) {
                                    return;
                                }
                                let _ = enqueue_loopback_item(
                                    cpu,
                                    LoopbackBacklogItem::Ipv6Packet {
                                        net_ns_id,
                                        ingress_ifindex,
                                        link_gen,
                                        now_ms,
                                        hop: next_hop,
                                        pkt: next_pkt,
                                    },
                                );
                            } else {
                                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        LoopbackBacklogItem::XdpRedirectFrame {
            net_ns_id,
            rx_ifindex,
            virtual_link_gen,
            our_mac,
            our_ip,
            now_ms,
            ingress_pin,
            frame,
        } => {
            if let Some((pin_idx, pin_gen)) = ingress_pin {
                if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id.0, pin_gen)
                    || !crate::socket::netns_device_tx_gate_open(pin_idx)
                {
                    // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                    XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            if let Some(vgen) = virtual_link_gen {
                if crate::virtual_ifindex_generation(net_ns_id.0, rx_ifindex) != Some(vgen) {
                    // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                    XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            let (parent_ifindex, parent_link_gen, expected_vlan) =
                if crate::vlan::is_vlan_ifindex(rx_ifindex) {
                    match crate::vlan::resolve_vlan_tx_gen(
                        net_ns_id.0,
                        rx_ifindex,
                        virtual_link_gen,
                    ) {
                        Some(v) => (
                            v.parent_ifindex,
                            Some(v.parent_link_gen),
                            Some((v.vlan_ifindex, v.link_gen)),
                        ),
                        None => {
                            // lint-fetch-add: allow (monotonic XDP redirect drop telemetry counter)
                            XDP_REDIRECT_STATS.drops.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                } else {
                    (rx_ifindex, virtual_link_gen, None)
                };
            if let ProcessResult::Reply(reply) = process_frame_inner_gen(
                frame.as_slice(),
                our_mac,
                our_ip,
                stats,
                net_ns_id,
                now_ms,
                false,
                parent_ifindex,
                parent_link_gen,
                expected_vlan,
                ingress_pin,
            ) {
                let reply = match ingress_pin {
                    Some(pin) => reply.with_tx_device_pin(pin),
                    None => reply,
                };
                let tx_ok = if parent_ifindex == crate::route::IFINDEX_ETH0 {
                    transmit_prepared_reply(reply, now_ms, stats).is_ok()
                } else if let Ok(reply_copy) =
                    WirePacket::try_copy_from_slice(reply.frame.as_slice())
                {
                    complete_prepared_reply_transaction(
                        reply,
                        now_ms,
                        net_ns_id.0,
                        stats,
                        false,
                        move || {
                            xdp_transmit_eth_frame_pinned_gen(
                                net_ns_id.0,
                                rx_ifindex,
                                virtual_link_gen,
                                reply_copy.as_slice(),
                                now_ms,
                                ingress_pin,
                            )
                        },
                    )
                    .is_ok()
                } else {
                    false
                };
                if !tx_ok {
                    // lint-fetch-add: allow (monotonic reply TX failure telemetry counter)
                    RX_INGRESS_STATS
                        .reply_tx_failures
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Drain up to `budget` queued loopback packets from `SOFTNET_DATA[cpu]`
/// (mirrors Linux `net_rx_action` -> `process_backlog`). Non-reentrant per CPU.
#[inline(never)]
#[cfg(test)]
fn drain_softnet_cpu(cpu: usize, budget: usize) -> usize {
    drain_softnet_cpu_inner(cpu, budget, true, true, false)
}

#[inline(never)]
fn drain_softnet_cpu_inner(
    cpu: usize,
    budget: usize,
    allow_directed: bool,
    force_target_match: bool,
    offline_teardown: bool,
) -> usize {
    if budget == 0 || !SOFTNET_DATA[cpu].pending.load(Ordering::Acquire) {
        return 0;
    }
    if !allow_directed && SOFTNET_DATA[cpu].directed_pending.load(Ordering::Acquire) > 0 {
        raise_net_rx_softirq_on_cpu(cpu);
        return 0;
    }
    // Pin execution to a single CPU before sampling `exec_cpu` and hold
    // preemption disabled across dequeue, packet processing, and recursion-depth
    // cleanup so migration can neither skew `softirq_depth` nor move a directed
    // packet off its target CPU mid-drain.
    let (preempt_cpu, exec_cpu) = pin_softnet_exec_cpu();
    if SOFTNET_DATA[cpu]
        .draining
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        preempt_cpu.preempt_enable();
        return 0;
    }
    SOFTNET_DATA[exec_cpu]
        .softirq_depth
        .fetch_add(1, Ordering::AcqRel);
    struct DrainGuard<'a> {
        draining: &'a AtomicBool,
        exec_depth: &'a AtomicUsize,
        preempt_cpu: &'static cpu_local::PerCpuData,
    }
    impl Drop for DrainGuard<'_> {
        fn drop(&mut self) {
            self.exec_depth.fetch_sub(1, Ordering::Release);
            // Store `draining = false` with SeqCst before the caller re-checks
            // `pending` (also SeqCst) so no concurrent enqueue can be stranded.
            self.draining.store(false, Ordering::SeqCst);
            self.preempt_cpu.preempt_enable();
        }
    }
    let guard = DrainGuard {
        draining: &SOFTNET_DATA[cpu].draining,
        exec_depth: &SOFTNET_DATA[exec_cpu].softirq_depth,
        preempt_cpu,
    };

    let stats = rx_ingress_net_stats();
    let reply_cpu = if offline_teardown { exec_cpu } else { cpu };
    let mut processed = 0usize;
    while processed < budget {
        let Some(item) =
            pop_loopback_item_checked(cpu, allow_directed, force_target_match, offline_teardown)
        else {
            break;
        };
        process_softirq_item(item, reply_cpu, stats);
        processed += 1;
    }
    if processed > 0 {
        NET_RX_SOFTIRQ_STATS
            .processed
            .fetch_add(processed as u64, Ordering::Relaxed);
    }
    // Release `draining`, `softirq_depth`, and preemption pin BEFORE checking
    // `pending` or deferred reactivation so any concurrent caller observes
    // `draining == false`.
    drop(guard);
    if offline_teardown
        || (cpu < 64 && (OFFLINE_TEARDOWN_MASK.load(Ordering::SeqCst) & (1u64 << cpu)) != 0)
    {
        try_complete_reactivation(cpu);
    }
    if offline_teardown && SOFTNET_DATA[exec_cpu].pending.load(Ordering::SeqCst) {
        raise_net_rx_softirq();
    }
    if SOFTNET_DATA[cpu].pending.load(Ordering::SeqCst) {
        NET_RX_SOFTIRQ_STATS
            .deferred
            .fetch_add(1, Ordering::Relaxed);
        if offline_teardown {
            raise_net_rx_softirq();
        } else {
            raise_net_rx_softirq_on_cpu(cpu);
        }
    }
    processed
}

/// Close `SOFTNET_DATA[cpu]` admission under its backlog lock prior to offline
/// teardown so new reservations fail and any in-flight `SoftnetSlotReservation`
/// that publishes onto `cpu` is drained by online CPUs via `OFFLINE_TEARDOWN_MASK`.
pub fn mark_cpu_net_rx_offline(cpu: usize) {
    if cpu >= cpu_local::MAX_CPUS {
        return;
    }
    with_softnet_lock(cpu, |backlog| {
        backlog.offline = true;
        backlog.reactivate_pending = false;
        if cpu < 64 {
            OFFLINE_TEARDOWN_MASK.fetch_or(1u64 << cpu, Ordering::SeqCst);
        }
    });
}

/// Drain any queued `SOFTNET_DATA[cpu]` backlog belonging to a CPU that has
/// been taken offline (CPU hotplug teardown), preventing stranded packets.
///
/// Closes admission under `with_softnet_lock(cpu)` first, registers `cpu` in
/// `OFFLINE_TEARDOWN_MASK` so online `drain_net_rx_softirq()` passes resume
/// teardown on contention or budget exhaustion, and routes any replies generated
/// during teardown onto the executing online CPU.
pub fn drain_offline_cpu_net_rx_backlog(cpu: usize) -> usize {
    if cpu >= cpu_local::MAX_CPUS || cpu_local::is_cpu_online(cpu) {
        return 0;
    }
    mark_cpu_net_rx_offline(cpu);
    let mut total = 0usize;
    let mut spin_retries = 0usize;
    while SOFTNET_DATA[cpu].pending.load(Ordering::SeqCst) {
        let drained = drain_softnet_cpu_inner(cpu, NET_RX_SOFTIRQ_BUDGET, true, false, true);
        total = total.saturating_add(drained);
        if drained == 0 {
            if !SOFTNET_DATA[cpu].pending.load(Ordering::SeqCst) {
                break;
            }
            if SOFTNET_DATA[cpu].draining.load(Ordering::SeqCst) && spin_retries < 64 {
                spin_retries += 1;
                core::hint::spin_loop();
                continue;
            }
            // Remain registered in `OFFLINE_TEARDOWN_MASK` and schedule an
            // online softirq pass to retry ownership acquisition.
            raise_net_rx_softirq();
            break;
        }
        spin_retries = 0;
    }
    total
}

/// Re-open `SOFTNET_DATA[cpu]` admission when bringing a CPU back online.
///
/// Non-blocking and deadlock-free: performs one bounded opportunistic drain,
/// marks `reactivate_pending = true` under `with_softnet_lock(cpu)`, and clears
/// `offline` + `OFFLINE_TEARDOWN_MASK` immediately if quiescent (`is_empty() &&
/// reserved == 0 && !draining`). If reservations or an active drainer are still
/// in flight, admission stays closed and the final reservation cancellation,
/// late-publish drain, or exiting drainer completes reactivation automatically
/// with zero busy-waiting.
pub fn mark_cpu_net_rx_online(cpu: usize) {
    if cpu >= cpu_local::MAX_CPUS {
        return;
    }
    if SOFTNET_DATA[cpu].pending.load(Ordering::SeqCst) {
        let _ = drain_softnet_cpu_inner(cpu, NET_RX_SOFTIRQ_BUDGET, true, false, true);
    }
    let need_kick = with_softnet_lock(cpu, |backlog| {
        backlog.reactivate_pending = true;
        if try_complete_reactivation_locked(cpu, backlog) {
            false
        } else {
            if cpu < 64 {
                OFFLINE_TEARDOWN_MASK.fetch_or(1u64 << cpu, Ordering::SeqCst);
            }
            !backlog.is_empty()
        }
    });
    if need_kick {
        raise_net_rx_softirq();
    }
}

/// Trigger `NET_RX_SOFTIRQ` processing at the outermost TX exit boundary
/// (mirrors Linux `local_bh_enable() -> __do_softirq()`). Nested, IRQ-disabled,
/// or hard-IRQ callers return immediately without recursing, deferring delivery
/// to the enclosing softirq drain or kernel `soft_progress` loop.
///
/// `cpu_directed` carries the enqueue-time steering provenance (`true` for
/// explicit XDP CPUMAP redirects or active RPS steering; `false` for unsteered
/// local loopback). Remote inline draining is permitted only when `cpu_directed`
/// is `false` AND `SOFTNET_DATA[cpu]` holds zero CPU-directed entries, so an
/// ordinary migrated loopback sender can never steal explicitly steered frames
/// from a remote target CPU.
#[inline(never)]
fn kick_net_rx_softirq(cpu: usize, cpu_directed: bool) {
    let exec_cpu = current_softnet_cpu();
    if cpu_local::current_cpu().in_irq()
        || !interrupts_enabled()
        || SOFTNET_DATA[exec_cpu].softirq_depth.load(Ordering::Acquire) > 0
        || SOFTNET_DATA[cpu].draining.load(Ordering::SeqCst)
    {
        NET_RX_SOFTIRQ_STATS
            .nested_enqueues
            .fetch_add(1, Ordering::Relaxed);
        raise_net_rx_softirq_on_cpu(cpu);
        return;
    }
    if cpu < 64 && (OFFLINE_TEARDOWN_MASK.load(Ordering::Acquire) & (1u64 << cpu)) != 0 {
        // Retiring CPU: never drain via ordinary inline path (which routes
        // replies to `cpu`); let offline teardown service it on an online CPU.
        raise_net_rx_softirq();
        return;
    }
    if cpu != exec_cpu
        && (cpu_directed || SOFTNET_DATA[cpu].directed_pending.load(Ordering::Acquire) > 0)
    {
        // Remote steering (explicit XDP CPUMAP or active RPS): wake the target
        // CPU's NET_RX softirq / ksoftirqd instead of draining its backlog
        // inline on the originating CPU.
        raise_net_rx_softirq_on_cpu(cpu);
        return;
    }
    let _ = drain_softnet_cpu_inner(cpu, NET_RX_SOFTIRQ_BUDGET, cpu == exec_cpu, false, false);
}

/// Return `true` if the current CPU's `SOFTNET_DATA` loopback backlog still has
/// pending packets waiting for `NET_RX_SOFTIRQ`.
#[inline]
pub fn has_local_net_rx_backlog_pending() -> bool {
    SOFTNET_DATA[current_softnet_cpu()]
        .pending
        .load(Ordering::Acquire)
}

/// Process-context `NET_RX_SOFTIRQ` deferred drain registered with
/// `kernel_core::register_soft_progress_callback`. Reserves a bounded,
/// round-robin share of the budget for pending offline teardown queues so
/// sustained local traffic can never starve retiring CPUs, then drains the
/// local CPU's backlog and falls back to other CPUs with unsteered work.
pub fn drain_net_rx_softirq() {
    let initial_offline = OFFLINE_TEARDOWN_MASK.load(Ordering::Acquire);
    if GLOBAL_NET_RX_PENDING.load(Ordering::Acquire) == 0 && initial_offline == 0 {
        return;
    }
    let cur = current_softnet_cpu();
    let mut remaining = NET_RX_SOFTIRQ_BUDGET;
    let mut woken_mask = 0u64;
    let mut need_local_rearm = false;

    // 1. Service `OFFLINE_TEARDOWN_MASK` with a guaranteed bounded share of
    //    the budget using a rotating cursor so sustained local traffic can
    //    never starve retiring CPUs.
    if initial_offline != 0 {
        let mut offline_budget = remaining.min(OFFLINE_TEARDOWN_RESERVED_BUDGET).max(1);
        let start = OFFLINE_TEARDOWN_CURSOR.fetch_add(1, Ordering::Relaxed) % cpu_local::MAX_CPUS;
        for step in 0..cpu_local::MAX_CPUS {
            let cpu = (start + step) % cpu_local::MAX_CPUS;
            if cpu >= 64 || (initial_offline & (1u64 << cpu)) == 0 {
                continue;
            }
            let slot = &SOFTNET_DATA[cpu];
            if slot.pending.load(Ordering::Acquire) {
                if offline_budget == 0 {
                    need_local_rearm = true;
                    woken_mask |= 1u64 << cpu;
                    continue;
                }
                let drained = drain_softnet_cpu_inner(cpu, offline_budget, true, false, true);
                offline_budget = offline_budget.saturating_sub(drained);
                remaining = remaining.saturating_sub(drained);
                if slot.pending.load(Ordering::SeqCst) {
                    need_local_rearm = true;
                    woken_mask |= 1u64 << cpu;
                }
            } else {
                try_complete_reactivation(cpu);
            }
        }
    }

    // 2. Drain the local executing CPU with the remaining budget.
    if remaining > 0 {
        remaining =
            remaining.saturating_sub(drain_softnet_cpu_inner(cur, remaining, true, false, false));
    }

    // 3. Service any remaining pending remote CPUs (including additional
    //    offline teardown work if budget remains after local draining).
    let offline_mask = OFFLINE_TEARDOWN_MASK.load(Ordering::Acquire);
    if remaining > 0 && GLOBAL_NET_RX_PENDING.load(Ordering::Acquire) > 0 {
        for (cpu, slot) in SOFTNET_DATA.iter().enumerate() {
            if cpu == cur {
                continue;
            }
            if GLOBAL_NET_RX_PENDING.load(Ordering::Acquire) == 0 || remaining == 0 {
                break;
            }
            if slot.pending.load(Ordering::Acquire) {
                let is_offline_teardown = cpu < 64 && (offline_mask & (1u64 << cpu)) != 0;
                if is_offline_teardown {
                    remaining = remaining
                        .saturating_sub(drain_softnet_cpu_inner(cpu, remaining, true, false, true));
                    if slot.pending.load(Ordering::SeqCst) {
                        need_local_rearm = true;
                        if cpu < 64 {
                            woken_mask |= 1u64 << cpu;
                        }
                    }
                } else if slot.directed_pending.load(Ordering::Acquire) > 0 {
                    raise_net_rx_softirq_on_cpu(cpu);
                    if cpu < 64 {
                        woken_mask |= 1u64 << cpu;
                    }
                } else {
                    remaining = remaining.saturating_sub(drain_softnet_cpu_inner(
                        cpu, remaining, false, false, false,
                    ));
                    if cpu < 64 && slot.pending.load(Ordering::SeqCst) {
                        woken_mask |= 1u64 << cpu;
                    }
                }
            }
        }
    }
    // Re-arm any still-pending CPU that was not already notified during this pass
    // (for example after exact-budget exhaustion on `cur` or an earlier CPU).
    if GLOBAL_NET_RX_PENDING.load(Ordering::SeqCst) > 0 {
        let cur_offline_mask = OFFLINE_TEARDOWN_MASK.load(Ordering::SeqCst);
        if need_local_rearm || SOFTNET_DATA[cur].pending.load(Ordering::SeqCst) {
            raise_net_rx_softirq();
        }
        for (cpu, slot) in SOFTNET_DATA.iter().enumerate() {
            if cpu != cur
                && (cpu >= 64 || (woken_mask & (1u64 << cpu)) == 0)
                && slot.pending.load(Ordering::SeqCst)
            {
                if cpu < 64 && (cur_offline_mask & (1u64 << cpu)) != 0 {
                    raise_net_rx_softirq();
                } else {
                    raise_net_rx_softirq_on_cpu(cpu);
                }
            }
        }
    }
}

/// Verify that `net_ns_id` is a live namespace with loopback (`lo`) enabled.
///
/// Every live `NetNamespace` (root and `CLONE_NEWNET` children) owns a private
/// loopback interface even before any physical NIC (`eth0`) or `NetConfigSnapshot`
/// is configured. Destroyed/unknown namespaces fail closed with `LinkDown`.
fn netns_has_live_loopback(net_ns_id: u64) -> bool {
    if crate::socket::netns_device_hooks_registered() {
        crate::socket::netns_arp_cache(net_ns_id).is_some()
    } else {
        net_ns_id == 0
    }
}

/// Deliver a loopback IPv6 packet (UDP or TCP) and any resulting TCP reply chain
/// iteratively in process context with genuine 40-byte IPv6 headers and RFC 8200
/// pseudo-header checksum verification.
pub fn deliver_loopback_v6_chain(
    net_ns_id: u64,
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    traffic_class: u8,
    l4_payload: &[u8],
) -> Result<(), TxError> {
    deliver_loopback_v6_chain_on_if(
        net_ns_id,
        crate::route::IFINDEX_LO,
        src,
        dst,
        next_header,
        hop_limit,
        traffic_class,
        l4_payload,
    )
}

/// Deliver an IPv6 packet locally inside `net_ns_id` scoped to `ingress_ifindex`
/// (used for `lo` unicast/multicast and `IPV6_MULTICAST_LOOP` local copies on non-`lo` links).
/// Enqueues onto the current CPU's `NET_RX_SOFTIRQ` backlog (`SOFTNET_DATA`) and
/// kicks softirq drain at the outermost TX boundary (zero TX->RX recursion).
#[allow(clippy::too_many_arguments)]
pub fn deliver_loopback_v6_chain_on_if(
    net_ns_id: u64,
    ingress_ifindex: u32,
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    traffic_class: u8,
    l4_payload: &[u8],
) -> Result<(), TxError> {
    deliver_loopback_v6_chain_on_if_inner(
        net_ns_id,
        ingress_ifindex,
        src,
        dst,
        next_header,
        hop_limit.max(1),
        traffic_class,
        l4_payload,
        false,
    )
    .map(|_| ())
}

/// Deliver one IPv6 TCP loopback segment synchronously and return the exact payload
/// byte count accepted by the receiver under its TCP lock on the first hop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deliver_loopback_v6_tcp_counted(
    net_ns_id: u64,
    src: Ipv6Addr,
    dst: Ipv6Addr,
    hop_limit: u8,
    traffic_class: u8,
    l4_payload: &[u8],
) -> Result<usize, TxError> {
    deliver_loopback_v6_chain_on_if_inner(
        net_ns_id,
        crate::route::IFINDEX_LO,
        src,
        dst,
        IPV6_NEXT_TCP,
        hop_limit.max(1),
        traffic_class,
        l4_payload,
        false,
    )
}

/// Deliver an IPv6 packet locally preserving an explicit `hop_limit == 0` verbatim
/// (for UDP `IPV6_HOPLIMIT = 0` cmsg delivery on loopback).
#[allow(clippy::too_many_arguments)]
pub fn deliver_loopback_v6_chain_on_if_verbatim(
    net_ns_id: u64,
    ingress_ifindex: u32,
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    traffic_class: u8,
    l4_payload: &[u8],
) -> Result<(), TxError> {
    deliver_loopback_v6_chain_on_if_inner(
        net_ns_id,
        ingress_ifindex,
        src,
        dst,
        next_header,
        hop_limit,
        traffic_class,
        l4_payload,
        true,
    )
    .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn deliver_loopback_v6_chain_on_if_inner(
    net_ns_id: u64,
    ingress_ifindex: u32,
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    traffic_class: u8,
    l4_payload: &[u8],
    verbatim_hop: bool,
) -> Result<usize, TxError> {
    if ingress_ifindex == crate::route::IFINDEX_LO && !netns_has_live_loopback(net_ns_id) {
        return Err(TxError::LinkDown);
    }
    if l4_payload.is_empty() || l4_payload.len() > u16::MAX as usize {
        return Err(TxError::InvalidBuffer);
    }
    let ip6_hdr = if verbatim_hop {
        build_ipv6_header_verbatim(
            src,
            dst,
            next_header,
            l4_payload.len() as u16,
            hop_limit,
            traffic_class,
            0,
        )
    } else {
        build_ipv6_header(
            src,
            dst,
            next_header,
            l4_payload.len() as u16,
            hop_limit.max(1),
            traffic_class,
            0,
        )
    };
    let initial_pkt =
        WirePacket::try_from_slices(&[&ip6_hdr, l4_payload]).map_err(|_| TxError::NoMemory)?;

    // Enforce nf_tables LOCAL_OUT + POST_ROUTING on IPv6 loopback egress.
    if !nft_allows_ipv6_egress(net_ns_id, initial_pkt.as_slice(), &[], ingress_ifindex) {
        return Err(TxError::FirewallDenied);
    }

    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    // IPv6 loopback TCP (`tcp_v6_connect` / `tcp_v6_send_loopback` / `tcp_v6_shutdown_wr`)
    // does not yet maintain a retransmission queue or async connect wait loop, so it must
    // complete its bounded iterative handshake/segment chain isolated from shared UDP floods.
    if next_header == IPV6_NEXT_TCP {
        let stats = rx_ingress_net_stats();
        let mut current = Some(initial_pkt);
        let mut hop = 0usize;
        let mut first_hop_accepted = 0usize;
        while let Some(pkt) = current.take() {
            if hop >= MAX_LOOPBACK_CHAIN {
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                break;
            }
            hop += 1;
            stats.inc_rx_packets();
            stats.inc_ipv6_rx();
            let Ok((hdr, payload)) = parse_ipv6(&pkt) else {
                stats.inc_rx_errors();
                break;
            };
            if !nft_allows_ipv6_ingress(net_ns_id, pkt.as_slice(), &[], ingress_ifindex) {
                break;
            }
            if hdr.next_header != IPV6_NEXT_TCP {
                break;
            }
            let Ok(tcp_hdr) = parse_tcp_header(payload) else {
                stats.inc_rx_errors();
                break;
            };
            if tcp_hdr.header_len() > payload.len()
                || !verify_tcp_checksum_v6(hdr.src, hdr.dst, payload)
            {
                stats.inc_rx_errors();
                break;
            }
            let tcp_data = &payload[tcp_hdr.header_len()..];
            let (accepted, reply) = socket_table().handle_tcp_v6_segment_counted(
                NamespaceId::new(net_ns_id),
                hdr.src,
                hdr.dst,
                &tcp_hdr,
                tcp_data,
            );
            if hop == 1 {
                first_hop_accepted = accepted;
            }
            if let Some((r_src, r_dst, r_tcp)) = reply {
                if r_tcp.len() <= u16::MAX as usize {
                    let reply_hdr = build_ipv6_header(
                        r_src,
                        r_dst,
                        IPV6_NEXT_TCP,
                        r_tcp.len() as u16,
                        64,
                        0,
                        0,
                    );
                    if let Ok(next_pkt) = WirePacket::try_from_slices(&[&reply_hdr, &r_tcp]) {
                        if nft_allows_ipv6_egress(
                            net_ns_id,
                            next_pkt.as_slice(),
                            &[],
                            ingress_ifindex,
                        ) {
                            current = Some(next_pkt);
                        }
                    } else {
                        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        return Ok(first_hop_accepted);
    }

    let (sport, dport) = if (next_header == IPV6_NEXT_TCP || next_header == IPV6_NEXT_UDP)
        && l4_payload.len() >= 4
    {
        (
            u16::from_be_bytes([l4_payload[0], l4_payload[1]]),
            u16::from_be_bytes([l4_payload[2], l4_payload[3]]),
        )
    } else {
        (0, 0)
    };
    let Some(link_gen) = crate::ifindex_link_generation(net_ns_id, ingress_ifindex) else {
        return Err(TxError::LinkDown);
    };
    let flow_hash = compute_l3_flow_hash_v6(src, dst, next_header, sport, dport);
    let (cpu, cpu_directed) = rps_select_cpu_with_provenance(flow_hash, current_softnet_cpu());
    if !enqueue_loopback_item_directed(
        cpu,
        LoopbackBacklogItem::Ipv6Packet {
            net_ns_id,
            ingress_ifindex,
            link_gen,
            now_ms,
            hop: 0,
            pkt: initial_pkt,
        },
        cpu_directed,
    ) {
        return Err(TxError::QueueFull);
    }
    kick_net_rx_softirq(cpu, cpu_directed);

    Ok(0)
}

/// Deliver a committed loopback IPv4 packet and any resulting reply chain
/// iteratively in process context with zero socket/conntrack locks held across hops.
fn process_ipv4_loopback_direct(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    ttl: u8,
    dscp_ecn: u8,
    payload: &[u8],
    stats: &NetStats,
    net_ns_id: NamespaceId,
    now_ms: u64,
) -> ProcessResult {
    stats.inc_ipv4_rx();
    let local_match = dst_ip.is_loopback()
        || is_local_virtual_ip(net_ns_id.0, dst_ip)
        || tx_net_config(net_ns_id.0).is_ok_and(|cfg| cfg.our_ip == dst_ip);
    if !local_match {
        return ProcessResult::Handled;
    }
    let total_len = (IPV4_HEADER_MIN_LEN + payload.len()) as u16;
    let ip_hdr = Ipv4Header {
        version: 4,
        ihl: 5,
        dscp_ecn,
        total_len,
        identification: 0,
        flags_fragment: 0x4000, // DF
        ttl,
        protocol: proto as u8,
        checksum: 0,
        src: src_ip,
        dst: dst_ip,
        options_len: 0,
    };
    let ip_hdr_bytes = build_ipv4_header_with_tos(
        src_ip,
        dst_ip,
        proto,
        payload.len().min(u16::MAX as usize) as u16,
        ttl.max(1),
        dscp_ecn,
    );
    let synth_eth = EthHeader {
        dst: EthAddr::ZERO,
        src: EthAddr::ZERO,
        ethertype: ETHERTYPE_IPV4,
    };
    if nft_has_active_hooks() {
        match nft_check_ipv4_split(
            net_ns_id.0,
            NF_INET_PRE_ROUTING,
            &ip_hdr_bytes,
            payload,
            &[],
            proto as u8,
            crate::route::IFINDEX_LO,
            0,
            None,
        ) {
            NftVerdict::Accept => {}
            NftVerdict::Drop => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: false,
                });
            }
            NftVerdict::Reject { .. } => {
                return ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: None,
                    rejected: true,
                });
            }
        }
    }
    match proto {
        Ipv4Proto::Icmp => process_icmp(
            payload,
            &ip_hdr,
            &ip_hdr_bytes,
            &synth_eth,
            EthAddr::ZERO,
            dst_ip,
            stats,
            net_ns_id,
            now_ms,
            dst_ip.is_broadcast(),
            true,
            crate::route::IFINDEX_LO,
        ),
        Ipv4Proto::Udp => process_udp(
            payload,
            &ip_hdr,
            &ip_hdr_bytes,
            &synth_eth,
            EthAddr::ZERO,
            stats,
            dst_ip.is_broadcast(),
            net_ns_id,
            now_ms,
            true,
            crate::route::IFINDEX_LO,
        ),
        Ipv4Proto::Tcp => process_tcp(
            payload,
            &ip_hdr,
            &ip_hdr_bytes,
            &synth_eth,
            EthAddr::ZERO,
            stats,
            dst_ip.is_broadcast(),
            net_ns_id,
            now_ms,
            true,
            crate::route::IFINDEX_LO,
        ),
        Ipv4Proto::Igmp => process_igmp(
            payload,
            &ip_hdr,
            &ip_hdr_bytes,
            &synth_eth,
            EthAddr::ZERO,
            dst_ip,
            net_ns_id,
            now_ms,
            true,
            crate::route::IFINDEX_LO,
        ),
    }
}

fn prepare_loopback_direct_item(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: Ipv4Proto,
    ttl: u8,
    dscp_ecn: u8,
    payload: &[u8],
    net_ns_id: u64,
    now_ms: u64,
) -> Result<LoopbackBacklogItem, TxError> {
    let pkt_payload = WirePacket::try_copy_from_slice(payload).map_err(|_| {
        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
        TxError::NoMemory
    })?;
    Ok(LoopbackBacklogItem::Ipv4Direct {
        src_ip,
        dst_ip,
        proto,
        ttl,
        dscp_ecn,
        net_ns_id,
        now_ms,
        hop: 0,
        payload: pkt_payload,
    })
}

/// Read-only egress/ingress firewall policy check for direct IPv4 TCP loopback
/// delivery (`SocketTable::tcp_send_loopback_fast`). Returns `true` iff the
/// per-namespace firewall explicitly allows loopback TCP traffic for this 4-tuple
/// (with read-only conntrack state); any non-Allow decision falls back to the
/// full `transmit_loopback` path so Drop/Reject/logging/RST semantics remain exact.
pub(crate) fn loopback_tcp_direct_policy_check(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
) -> bool {
    #[cfg(feature = "conntrack")]
    let ct_decision = egress_ct_decision(
        net_ns_id,
        Ipv4Proto::Tcp,
        src_ip,
        dst_ip,
        Some(src_port),
        Some(dst_port),
        PreparedEgressClass::DeferredOutbound,
    );
    #[cfg(not(feature = "conntrack"))]
    let ct_decision: Option<crate::conntrack::CtDecision> = None;

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip,
        dst_ip,
        proto: Ipv4Proto::Tcp,
        src_port: Some(src_port),
        dst_port: Some(dst_port),
        ct_state: ct_decision,
        is_loopback: true,
    };
    // When nf_tables base chains are active in this namespace, route loopback TCP
    // through the full `transmit_loopback` -> `process_ipv4_loopback_direct` path
    // so real payload bytes, TCP flags, exact packet length, and single-pass hook counters apply.
    if nft_has_active_hooks_for_ns(net_ns_id) {
        return false;
    }
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return false;
    };
    matches!(fw_table.evaluate(&fw_pkt).action, FirewallAction::Accept)
}

/// Commit conntrack and RX packet accounting after a direct IPv4 TCP loopback
/// payload transfer has succeeded.
pub(crate) fn loopback_tcp_direct_commit(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    payload_len: usize,
    now_ms: u64,
) {
    #[cfg(feature = "conntrack")]
    {
        let _ = crate::conntrack::ct_egress_tcp(
            net_ns_id,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            crate::tcp::TCP_FLAG_PSH | crate::tcp::TCP_FLAG_ACK,
            payload_len,
            now_ms,
            || Ok::<(), ()>(()),
        );
    }
    #[cfg(not(feature = "conntrack"))]
    let _ = (
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        payload_len,
        now_ms,
    );
    rx_ingress_net_stats().inc_rx_packets();
}

/// Read-only firewall/conntrack policy check for direct IPv4 UDP loopback delivery.
pub(crate) fn loopback_udp_direct_policy_check(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
) -> bool {
    #[cfg(feature = "conntrack")]
    let ct_decision = egress_ct_decision(
        net_ns_id,
        Ipv4Proto::Udp,
        src_ip,
        dst_ip,
        Some(src_port),
        Some(dst_port),
        PreparedEgressClass::DeferredOutbound,
    );
    #[cfg(not(feature = "conntrack"))]
    let ct_decision: Option<crate::conntrack::CtDecision> = None;

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip,
        dst_ip,
        proto: Ipv4Proto::Udp,
        src_port: Some(src_port),
        dst_port: Some(dst_port),
        ct_state: ct_decision,
        is_loopback: true,
    };
    // When nf_tables base chains are active in this namespace, route loopback UDP
    // through the full `transmit_loopback` -> `process_ipv4_loopback_direct` path
    // so real payload bytes, exact packet length, and single-pass hook counters apply.
    if nft_has_active_hooks_for_ns(net_ns_id) {
        return false;
    }
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return false;
    };
    matches!(fw_table.evaluate(&fw_pkt).action, FirewallAction::Accept)
}

/// Admit and commit egress conntrack before direct IPv4 UDP loopback delivery.
///
/// Mirrors `transmit_loopback`'s UDP conntrack admission so table exhaustion or
/// state rejection aborts delivery and surfaces the same `TxError` as the wire
/// path instead of delivering an untracked datagram.
pub(crate) fn loopback_udp_direct_admit(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    payload_len: usize,
    now_ms: u64,
) -> Result<(), TxError> {
    #[cfg(feature = "conntrack")]
    {
        use crate::conntrack::CtEgressResult;
        let outcome = crate::conntrack::ct_egress_udp(
            net_ns_id,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            payload_len,
            now_ms,
            || Ok::<(), TxError>(()),
        );
        match outcome {
            CtEgressResult::Committed(_) => {}
            CtEgressResult::Rejected(res) if res.resource_exhausted => {
                return Err(TxError::NoBuffers)
            }
            CtEgressResult::Rejected(_) => return Err(TxError::InvalidBuffer),
            CtEgressResult::Contended => return Err(TxError::QueueFull),
            CtEgressResult::QueueFailed(error) => return Err(error),
            CtEgressResult::QueuedOwnerStale(_) => return Err(TxError::InvalidBuffer),
            CtEgressResult::StateLost { .. } => return Err(TxError::IoError),
        }
    }
    #[cfg(not(feature = "conntrack"))]
    let _ = (
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        payload_len,
        now_ms,
    );
    rx_ingress_net_stats().inc_rx_packets();
    Ok(())
}

/// Loopback (`NextHop::Local`) transmit leg.
///
/// Evaluates the per-namespace egress firewall (`is_loopback = true`), commits
/// egress conntrack and any active-open TCP reply binding BEFORE delivering,
/// releases all locks, and then runs the iterative loopback RX chain in process
/// context.
#[allow(clippy::too_many_arguments)]
fn transmit_loopback(
    proto: Ipv4Proto,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    transport: ValidatedTransport,
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
) -> Result<(), TxError> {
    if payload.is_empty() || payload.len() > LOOPBACK_MAX_L4_PAYLOAD {
        return Err(TxError::InvalidBuffer);
    }

    let (src_port, dst_port) = transport.ports();

    #[cfg(feature = "conntrack")]
    let ct_decision = egress_ct_decision(
        net_ns_id,
        proto,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        PreparedEgressClass::DeferredOutbound,
    );
    #[cfg(not(feature = "conntrack"))]
    let ct_decision: Option<crate::conntrack::CtDecision> = None;

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip,
        dst_ip,
        proto,
        src_port,
        dst_port,
        ct_state: ct_decision,
        is_loopback: true,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return Err(TxError::FirewallDenied);
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    if matches!(
        fw_verdict.action,
        FirewallAction::Drop | FirewallAction::Reject { .. }
    ) {
        return Err(TxError::FirewallDenied);
    }
    if !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_LOCAL_OUT,
            src_ip,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            crate::route::IFINDEX_LO,
            ct_decision,
        ),
        NftVerdict::Accept
    ) || !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_POST_ROUTING,
            src_ip,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            crate::route::IFINDEX_LO,
            ct_decision,
        ),
        NftVerdict::Accept
    ) {
        return Err(TxError::FirewallDenied);
    }

    let eff_ttl = ttl.max(1);
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    let (sport, dport) = if matches!(proto, Ipv4Proto::Tcp | Ipv4Proto::Udp) && payload.len() >= 4 {
        (
            u16::from_be_bytes([payload[0], payload[1]]),
            u16::from_be_bytes([payload[2], payload[3]]),
        )
    } else {
        (0, 0)
    };
    let flow_hash = compute_l3_flow_hash_v4(src_ip, dst_ip, proto as u8, sport, dport);
    let (cpu, cpu_directed) = rps_select_cpu_with_provenance(flow_hash, current_softnet_cpu());
    let pending_item = prepare_loopback_direct_item(
        src_ip, dst_ip, proto, eff_ttl, dscp_ecn, payload, net_ns_id, now_ms,
    )?;
    #[cfg_attr(not(feature = "conntrack"), allow(unused_mut))]
    let mut slot: Option<SoftnetSlotReservation> = None;

    #[cfg(feature = "conntrack")]
    {
        use crate::conntrack::{
            ct_egress_tcp, ct_egress_tcp_with_hooks, ct_egress_udp, CtEgressResult,
        };

        let outcome = match proto {
            Ipv4Proto::Tcp => {
                let ValidatedTransport::Tcp(tcp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                let header_len = tcp.header_len();
                if header_len < TCP_HEADER_MIN_LEN || header_len > payload.len() {
                    return Err(TxError::InvalidBuffer);
                }
                if let Some(binding) = tcp_binding.as_ref() {
                    let mut operation = socket_table()
                        .lock_tcp_reply_operation(binding, &tcp)
                        .ok_or(TxError::InvalidBuffer)?;
                    let queue_marker = operation.queue_marker();
                    let outcome = ct_egress_tcp_with_hooks(
                        net_ns_id,
                        src_ip,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        now_ms,
                        None,
                        || {
                            slot = Some(reserve_softnet_slot(cpu)?);
                            Ok(())
                        },
                        || queue_marker.mark_queued(now_ms),
                        || operation.commit(&tcp, now_ms),
                    );
                    drop(operation);
                    outcome
                } else {
                    ct_egress_tcp(
                        net_ns_id,
                        src_ip,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        now_ms,
                        || {
                            slot = Some(reserve_softnet_slot(cpu)?);
                            Ok(())
                        },
                    )
                }
            }
            Ipv4Proto::Udp => {
                let ValidatedTransport::Udp(udp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                if udp.length as usize != payload.len() || payload.len() < UDP_HEADER_LEN {
                    return Err(TxError::InvalidBuffer);
                }
                ct_egress_udp(
                    net_ns_id,
                    src_ip,
                    dst_ip,
                    udp.src_port,
                    udp.dst_port,
                    payload.len() - UDP_HEADER_LEN,
                    now_ms,
                    || {
                        slot = Some(reserve_softnet_slot(cpu)?);
                        Ok(())
                    },
                )
            }
            _ => {
                let reservation = reserve_softnet_slot(cpu)?;
                reservation.publish_directed(pending_item, cpu_directed);
                kick_net_rx_softirq(cpu, cpu_directed);
                return Ok(());
            }
        };

        match outcome {
            CtEgressResult::Committed(_) => {
                // Conntrack finalization and TCP owner commit have completed
                // and all outer locks are dropped; publish visibly now.
                if let Some(reservation) = slot.take() {
                    reservation.publish_directed(pending_item, cpu_directed);
                } else if !enqueue_loopback_item_directed(cpu, pending_item, cpu_directed) {
                    return Err(TxError::QueueFull);
                }
                kick_net_rx_softirq(cpu, cpu_directed);
                return Ok(());
            }
            CtEgressResult::Rejected(res) if res.resource_exhausted => {
                return Err(TxError::NoBuffers)
            }
            CtEgressResult::Rejected(_) => return Err(TxError::InvalidBuffer),
            CtEgressResult::Contended => return Err(TxError::QueueFull),
            CtEgressResult::QueueFailed(error) => return Err(error),
            CtEgressResult::QueuedOwnerStale(_) => return Err(TxError::InvalidBuffer),
            CtEgressResult::StateLost { .. } => return Err(TxError::IoError),
        }
    }

    #[cfg(not(feature = "conntrack"))]
    {
        if let Some(binding) = tcp_binding.as_ref() {
            if proto != Ipv4Proto::Tcp {
                return Err(TxError::InvalidBuffer);
            }
            let ValidatedTransport::Tcp(tcp) = transport else {
                return Err(TxError::InvalidBuffer);
            };
            let mut operation = socket_table()
                .lock_tcp_reply_operation(binding, &tcp)
                .ok_or(TxError::InvalidBuffer)?;
            let reservation = reserve_softnet_slot(cpu)?;
            let committed = operation.commit(&tcp, now_ms);
            drop(operation);
            if !committed {
                drop(reservation);
                drop(pending_item);
                return Err(TxError::InvalidBuffer);
            }
            reservation.publish_directed(pending_item, cpu_directed);
        } else {
            let reservation = reserve_softnet_slot(cpu)?;
            reservation.publish_directed(pending_item, cpu_directed);
        }
        kick_net_rx_softirq(cpu, cpu_directed);
        Ok(())
    }
}

/// Build complete Ethernet frame and transmit via network device (or deliver locally via `lo`).
/// Added net_ns_id for per-namespace egress firewall evaluation.
fn build_frame_and_transmit(
    proto: Ipv4Proto,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
) -> Result<(), TxError> {
    build_frame_and_transmit_opts(
        proto,
        None,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        crate::socket::DEFAULT_IP_TTL,
    )
}

/// Compute the uncomplemented IPv4 pseudo-header 1's-complement checksum for
/// VirtIO 1.2 §5.1.6.2 `VIRTIO_NET_HDR_F_NEEDS_CSUM` TX offload.
///
/// For ordinary checksum offload (`gso == false`), `l4_len` is included.
/// For TSO/GSO (`gso == true`), `l4_len` MUST be 0 per VirtIO 1.2 §5.1.6.2.
#[inline]
fn compute_ipv4_partial_pseudo_csum(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    proto: u8,
    l4_len: u16,
) -> u16 {
    let mut sum: u32 = 0;
    sum += u32::from(u16::from_be_bytes([src_ip.0[0], src_ip.0[1]]));
    sum += u32::from(u16::from_be_bytes([src_ip.0[2], src_ip.0[3]]));
    sum += u32::from(u16::from_be_bytes([dst_ip.0[0], dst_ip.0[1]]));
    sum += u32::from(u16::from_be_bytes([dst_ip.0[2], dst_ip.0[3]]));
    sum += u32::from(proto);
    sum += u32::from(l4_len);
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum as u16
}

fn compute_ipv6_partial_pseudo_csum(
    src_ip: Ipv6Addr,
    dst_ip: Ipv6Addr,
    next_hdr: u8,
    l4_len: u32,
) -> u16 {
    let mut sum: u32 = 0;
    let mut i = 0usize;
    while i < 16 {
        sum += u32::from(u16::from_be_bytes([src_ip.0[i], src_ip.0[i + 1]]));
        sum += u32::from(u16::from_be_bytes([dst_ip.0[i], dst_ip.0[i + 1]]));
        i += 2;
    }
    sum += (l4_len >> 16) & 0xffff;
    sum += l4_len & 0xffff;
    sum += u32::from(next_hdr);
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum as u16
}

/// Prepare hardware TX offload metadata (`TxOffload::Tso4` or `TxOffload::Csum`) or
/// run the software GSO segmenter (`segment_tcp_v4_gso` / `segment_udp_v4_gso`) when
/// hardware segmentation is unavailable, invoking `emit(frame_bytes, tx_offload)` for
/// each outgoing wire frame.
fn dispatch_eth0_tx_offload_with_tap<F, T>(
    caps: crate::DeviceCaps,
    frame: &mut [u8],
    proto: Ipv4Proto,
    gso_mss: Option<u16>,
    mut on_sw_segment_tap: T,
    mut emit: F,
) -> Result<(), TxError>
where
    F: FnMut(&[u8], crate::TxOffload) -> Result<(), TxError>,
    T: FnMut(&[u8]),
{
    if let Some(mss) = gso_mss {
        if proto == Ipv4Proto::Udp {
            // Software UDPv4 GSO (`UDP_SEGMENT`) with optional TX checksum offload.
            let mut tx_err: Option<TxError> = None;
            let seg_res = crate::gso_gro::segment_udp_v4_gso(frame, mss, &mut |seg_frame| {
                if tx_err.is_some() {
                    return;
                }
                on_sw_segment_tap(seg_frame);
                if caps.tx_checksum
                    && seg_frame.len()
                        >= ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + crate::udp::UDP_HEADER_LEN
                {
                    let mut patched = [0u8; DEFAULT_MTU + ETH_HEADER_SIZE + 64];
                    if seg_frame.len() <= patched.len() {
                        patched[..seg_frame.len()].copy_from_slice(seg_frame);
                        let udp_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
                        let src_ip = Ipv4Addr([
                            patched[ETH_HEADER_SIZE + 12],
                            patched[ETH_HEADER_SIZE + 13],
                            patched[ETH_HEADER_SIZE + 14],
                            patched[ETH_HEADER_SIZE + 15],
                        ]);
                        let dst_ip = Ipv4Addr([
                            patched[ETH_HEADER_SIZE + 16],
                            patched[ETH_HEADER_SIZE + 17],
                            patched[ETH_HEADER_SIZE + 18],
                            patched[ETH_HEADER_SIZE + 19],
                        ]);
                        let l4_len = (seg_frame.len() - udp_off) as u16;
                        let partial = compute_ipv4_partial_pseudo_csum(
                            src_ip,
                            dst_ip,
                            crate::udp::UDP_PROTO,
                            l4_len,
                        );
                        patched[udp_off + 6..udp_off + 8].copy_from_slice(&partial.to_be_bytes());
                        if let Err(e) = emit(
                            &patched[..seg_frame.len()],
                            crate::TxOffload::Csum {
                                csum_start: udp_off as u16,
                                csum_offset: 6,
                            },
                        ) {
                            tx_err = Some(e);
                        }
                        return;
                    }
                }
                if let Err(e) = emit(seg_frame, crate::TxOffload::None) {
                    tx_err = Some(e);
                }
            });
            if let Err(e) = seg_res {
                return Err(e);
            }
            return match tx_err {
                Some(e) => Err(e),
                None => Ok(()),
            };
        }
        if caps.tso4
            && caps.tx_checksum
            && frame.len() >= ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN
        {
            let tcp_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
            let tcp_hdr_len = usize::from((frame[tcp_off + 12] >> 4) & 0x0f) * 4;
            if tcp_hdr_len >= TCP_HEADER_MIN_LEN && frame.len() > tcp_off + tcp_hdr_len {
                let src_ip = Ipv4Addr([
                    frame[ETH_HEADER_SIZE + 12],
                    frame[ETH_HEADER_SIZE + 13],
                    frame[ETH_HEADER_SIZE + 14],
                    frame[ETH_HEADER_SIZE + 15],
                ]);
                let dst_ip = Ipv4Addr([
                    frame[ETH_HEADER_SIZE + 16],
                    frame[ETH_HEADER_SIZE + 17],
                    frame[ETH_HEADER_SIZE + 18],
                    frame[ETH_HEADER_SIZE + 19],
                ]);
                // Include the aggregate TCP length (header + payload) in the pseudo-header
                // seed per VirtIO 1.2 / Linux tcp_v4_gso_segment so host software TSO
                // adjusts it accurately by (aggregate_len - segment_len).
                let l4_len = (frame.len() - tcp_off) as u16;
                let partial =
                    compute_ipv4_partial_pseudo_csum(src_ip, dst_ip, crate::tcp::TCP_PROTO, l4_len);
                frame[tcp_off + 16..tcp_off + 18].copy_from_slice(&partial.to_be_bytes());
                return emit(
                    frame,
                    crate::TxOffload::Tso4 {
                        hdr_len: (tcp_off + tcp_hdr_len) as u16,
                        gso_size: mss,
                        csum_start: tcp_off as u16,
                        csum_offset: 16,
                    },
                );
            }
        }
        // Hardware TSO unavailable: segment in software using the shared TSOv4 GSO splitter.
        let mut tx_err: Option<TxError> = None;
        let seg_res = crate::virtio_net::segment_tcp_v4_gso(frame, mss, &mut |seg_frame| {
            if tx_err.is_some() {
                return;
            }
            // Tap each fully-checksummed software-segmented frame BEFORE replacing
            // its TCP checksum with a partial offload seed for AF_PACKET captures.
            on_sw_segment_tap(seg_frame);
            if caps.tx_checksum
                && seg_frame.len() >= ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN
            {
                let mut patched = [0u8; DEFAULT_MTU + ETH_HEADER_SIZE + 64];
                if seg_frame.len() <= patched.len() {
                    patched[..seg_frame.len()].copy_from_slice(seg_frame);
                    let tcp_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
                    let src_ip = Ipv4Addr([
                        patched[ETH_HEADER_SIZE + 12],
                        patched[ETH_HEADER_SIZE + 13],
                        patched[ETH_HEADER_SIZE + 14],
                        patched[ETH_HEADER_SIZE + 15],
                    ]);
                    let dst_ip = Ipv4Addr([
                        patched[ETH_HEADER_SIZE + 16],
                        patched[ETH_HEADER_SIZE + 17],
                        patched[ETH_HEADER_SIZE + 18],
                        patched[ETH_HEADER_SIZE + 19],
                    ]);
                    let l4_len = (seg_frame.len() - tcp_off) as u16;
                    let partial = compute_ipv4_partial_pseudo_csum(
                        src_ip,
                        dst_ip,
                        crate::tcp::TCP_PROTO,
                        l4_len,
                    );
                    patched[tcp_off + 16..tcp_off + 18].copy_from_slice(&partial.to_be_bytes());
                    if let Err(e) = emit(
                        &patched[..seg_frame.len()],
                        crate::TxOffload::Csum {
                            csum_start: tcp_off as u16,
                            csum_offset: 16,
                        },
                    ) {
                        tx_err = Some(e);
                    }
                    return;
                }
            }
            if let Err(e) = emit(seg_frame, crate::TxOffload::None) {
                tx_err = Some(e);
            }
        });
        if let Err(e) = seg_res {
            return Err(e);
        }
        return match tx_err {
            Some(e) => Err(e),
            None => Ok(()),
        };
    }

    // Ordinary single-segment frame: use hardware TX checksum offload when advertised.
    if caps.tx_checksum && matches!(proto, Ipv4Proto::Tcp | Ipv4Proto::Udp) {
        let l4_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
        let csum_offset: u16 = if proto == Ipv4Proto::Tcp { 16 } else { 6 };
        if frame.len() >= l4_off + usize::from(csum_offset) + 2 {
            let src_ip = Ipv4Addr([
                frame[ETH_HEADER_SIZE + 12],
                frame[ETH_HEADER_SIZE + 13],
                frame[ETH_HEADER_SIZE + 14],
                frame[ETH_HEADER_SIZE + 15],
            ]);
            let dst_ip = Ipv4Addr([
                frame[ETH_HEADER_SIZE + 16],
                frame[ETH_HEADER_SIZE + 17],
                frame[ETH_HEADER_SIZE + 18],
                frame[ETH_HEADER_SIZE + 19],
            ]);
            let l4_len = (frame.len() - l4_off) as u16;
            let proto_u8 = if proto == Ipv4Proto::Tcp {
                crate::tcp::TCP_PROTO
            } else {
                crate::udp::UDP_PROTO
            };
            let partial = compute_ipv4_partial_pseudo_csum(src_ip, dst_ip, proto_u8, l4_len);
            let csum_pos = l4_off + usize::from(csum_offset);
            frame[csum_pos..csum_pos + 2].copy_from_slice(&partial.to_be_bytes());
            return emit(
                frame,
                crate::TxOffload::Csum {
                    csum_start: l4_off as u16,
                    csum_offset,
                },
            );
        }
    }
    emit(frame, crate::TxOffload::None)
}

/// Apply VirtIO/NIC TX checksum or TSOv4 offload metadata to an outgoing Ethernet+IPv4
/// frame on `eth0`, or perform software TSOv4 GSO segmentation when the device does not
/// advertise hardware TSO4.
#[cfg(test)]
fn dispatch_eth0_tx_offload<F>(
    caps: crate::DeviceCaps,
    frame: &mut [u8],
    proto: Ipv4Proto,
    gso_mss: Option<u16>,
    emit: F,
) -> Result<(), TxError>
where
    F: FnMut(&[u8], crate::TxOffload) -> Result<(), TxError>,
{
    dispatch_eth0_tx_offload_with_tap(caps, frame, proto, gso_mss, |_| {}, emit)
}

/// Per-segment software GSO transmission with independent conntrack settlement
/// per physical MSS segment (R5-A2 / B5-1 / R5-A3 / B5-2):
/// - DMA buffer allocation runs BEFORE entering conntrack so `NoBuffers` rolls
///   back zero state.
/// - Each segment settles conntrack using ONLY its own wire flags (e.g. FIN is
///   present strictly on the final segment) and exact payload length, right
///   inside `tx_seg` before releasing `dev.lock()`.
/// - Partial failure on segment k > 1 never commits an unsent FIN or unsent
///   payload bytes and never violates `QueueFailed` / deferred-drain invariants.
/// Apply optional hardware TX checksum offload to a fully checksummed single
/// Ethernet+IPv4+TCP/UDP segment AFTER POSTROUTING NAT and outgoing packet
/// tapping so NAT always validates a complete checksum and the partial
/// pseudo-header seed reflects the translated addresses (R6-A2 / B6-1 / C-MAJOR 2).
#[cfg(feature = "conntrack")]
fn apply_post_nat_tx_csum_offload(caps: crate::DeviceCaps, buf: &mut NetBuf, proto: Ipv4Proto) {
    if !caps.tx_checksum || !matches!(proto, Ipv4Proto::Tcp | Ipv4Proto::Udp) {
        return;
    }
    let data = buf.data_mut();
    if data.len() < ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN {
        return;
    }
    let ihl = usize::from(data[ETH_HEADER_SIZE] & 0x0f) * 4;
    if ihl < IPV4_HEADER_MIN_LEN || data.len() < ETH_HEADER_SIZE + ihl {
        return;
    }
    let l4_off = ETH_HEADER_SIZE + ihl;
    let (l4_proto, csum_offset): (u8, u16) = match proto {
        Ipv4Proto::Tcp => (crate::tcp::TCP_PROTO, 16),
        Ipv4Proto::Udp => (crate::udp::UDP_PROTO, 6),
        _ => return,
    };
    if data.len() < l4_off + usize::from(csum_offset) + 2 {
        return;
    }
    let src_ip = Ipv4Addr([
        data[ETH_HEADER_SIZE + 12],
        data[ETH_HEADER_SIZE + 13],
        data[ETH_HEADER_SIZE + 14],
        data[ETH_HEADER_SIZE + 15],
    ]);
    let dst_ip = Ipv4Addr([
        data[ETH_HEADER_SIZE + 16],
        data[ETH_HEADER_SIZE + 17],
        data[ETH_HEADER_SIZE + 18],
        data[ETH_HEADER_SIZE + 19],
    ]);
    let l4_len = (data.len() - l4_off) as u16;
    let partial = compute_ipv4_partial_pseudo_csum(src_ip, dst_ip, l4_proto, l4_len);
    let csum_pos = l4_off + usize::from(csum_offset);
    data[csum_pos..csum_pos + 2].copy_from_slice(&partial.to_be_bytes());
    buf.set_tx_offload(crate::TxOffload::Csum {
        csum_start: l4_off as u16,
        csum_offset,
    });
}

#[cfg(feature = "conntrack")]
#[allow(clippy::too_many_arguments)]
fn transmit_sw_gso_segments_with_conntrack<AllocSeg, TxSeg>(
    caps: crate::DeviceCaps,
    net_ns_id: u64,
    eth0_ip_for_nat: Ipv4Addr,
    frame_bytes: &mut [u8],
    proto: Ipv4Proto,
    gso_mss: u16,
    ct_now_ms: u64,
    mut alloc_seg_buf: AllocSeg,
    mut tx_seg: TxSeg,
) -> Result<(), TxError>
where
    AllocSeg: FnMut() -> Result<NetBuf, TxError>,
    TxSeg: FnMut(NetBuf, &mut dyn FnMut()) -> Result<(), (TxError, NetBuf)>,
{
    use crate::conntrack::{ct_egress_tcp_on_accept, ct_egress_udp_on_accept, CtEgressResult};

    let mut accepted_segments: usize = 0;
    let mut tx_err: Option<TxError> = None;

    let mut emit_segment = |seg_bytes: &[u8]| {
        if tx_err.is_some() {
            return;
        }
        let step_res: Result<(), TxError> = (|| {
            if seg_bytes.len() <= ETH_HEADER_SIZE {
                return Err(TxError::InvalidBuffer);
            }
            let (ip_hdr, _opts, l4_bytes) =
                parse_ipv4(&seg_bytes[ETH_HEADER_SIZE..]).map_err(|_| TxError::InvalidBuffer)?;
            // Allocate segment buffer strictly BEFORE entering conntrack so
            // `NoBuffers` never creates or mutates a conntrack entry (R5-A2 / B5-1).
            let mut seg_buf = alloc_seg_buf()?;
            let dst = seg_buf
                .push_tail(seg_bytes.len())
                .ok_or(TxError::InvalidBuffer)?;
            dst.copy_from_slice(seg_bytes);

            let mut run_seg_tx =
                |mut buf: NetBuf, on_accept: &mut dyn FnMut()| -> Result<(), TxError> {
                    // Apply POSTROUTING NAT to the fully checksummed segment FIRST
                    // so NAT checksum validation succeeds even when `caps.tx_checksum`
                    // is enabled (R6-A2 / B6-1 / C-MAJOR 2).
                    if crate::nat::has_nat_or_forward(net_ns_id) && buf.len() > ETH_HEADER_SIZE {
                        let nat_now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
                        if crate::nat::apply_postrouting_nat(
                            net_ns_id,
                            crate::route::IFINDEX_ETH0,
                            Some(eth0_ip_for_nat),
                            &mut buf.data_mut()[ETH_HEADER_SIZE..],
                            nat_now_ms,
                        ) == crate::nat::NatPostroutingOutcome::Drop
                        {
                            return Err(TxError::FirewallDenied);
                        }
                    }
                    // Tap the post-NAT fully checksummed packet before replacing
                    // its L4 checksum with any hardware offload partial seed.
                    crate::packet_sock::tap_packet_frame(
                        net_ns_id,
                        crate::route::IFINDEX_ETH0,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        buf.data(),
                    );
                    apply_post_nat_tx_csum_offload(caps, &mut buf, proto);
                    let mut accepted_here = false;
                    let res = tx_seg(buf, &mut || {
                        accepted_here = true;
                        on_accept();
                    })
                    .map_err(|(error, _returned)| error);
                    if accepted_here {
                        accepted_segments = accepted_segments.saturating_add(1);
                    }
                    res
                };

            let outcome = match proto {
                Ipv4Proto::Tcp => {
                    let tcp = parse_tcp_header(l4_bytes).map_err(|_| TxError::InvalidBuffer)?;
                    let header_len = tcp.header_len();
                    if header_len < TCP_HEADER_MIN_LEN || header_len > l4_bytes.len() {
                        return Err(TxError::InvalidBuffer);
                    }
                    ct_egress_tcp_on_accept(
                        net_ns_id,
                        ip_hdr.src,
                        ip_hdr.dst,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        l4_bytes.len() - header_len,
                        ct_now_ms,
                        move |on_accept| run_seg_tx(seg_buf, on_accept),
                    )
                }
                Ipv4Proto::Udp => {
                    let udp = parse_udp_header(l4_bytes).map_err(|_| TxError::InvalidBuffer)?;
                    if udp.length as usize != l4_bytes.len() || l4_bytes.len() < UDP_HEADER_LEN {
                        return Err(TxError::InvalidBuffer);
                    }
                    ct_egress_udp_on_accept(
                        net_ns_id,
                        ip_hdr.src,
                        ip_hdr.dst,
                        udp.src_port,
                        udp.dst_port,
                        l4_bytes.len() - UDP_HEADER_LEN,
                        ct_now_ms,
                        move |on_accept| run_seg_tx(seg_buf, on_accept),
                    )
                }
                _ => return run_seg_tx(seg_buf, &mut || {}),
            };
            match outcome {
                CtEgressResult::Committed(_) => Ok(()),
                // Preserve resource-exhaustion semantics (`NoBuffers` / `ENOBUFS`)
                // instead of misreporting `EPERM` (B7-3), and never return
                // `TxError::InvalidBuffer` so outer GSO callers never replay
                // already-accepted segments (R6-A3 / B6-2).
                CtEgressResult::Rejected(res) => Err(if res.resource_exhausted {
                    TxError::NoBuffers
                } else if accepted_segments > 0 {
                    TxError::IoError
                } else {
                    TxError::FirewallDenied
                }),
                CtEgressResult::Contended => {
                    Err(if proto == Ipv4Proto::Udp && accepted_segments > 0 {
                        TxError::NoBuffers
                    } else {
                        TxError::QueueFull
                    })
                }
                CtEgressResult::QueueFailed(error) => Err(error),
                CtEgressResult::QueuedOwnerStale(_) => Err(TxError::IoError),
                CtEgressResult::StateLost { .. } => Err(TxError::IoError),
            }
        })();
        if let Err(err) = step_res {
            tx_err = Some(err);
        }
    };

    let seg_res = match proto {
        Ipv4Proto::Udp => {
            crate::gso_gro::segment_udp_v4_gso(frame_bytes, gso_mss, &mut emit_segment)
        }
        Ipv4Proto::Tcp => {
            crate::virtio_net::segment_tcp_v4_gso(frame_bytes, gso_mss, &mut emit_segment)
        }
        _ => Err(TxError::InvalidBuffer),
    };
    let final_res = match (seg_res, tx_err) {
        (_, Some(err)) => Err(err),
        (Err(err), None) => Err(err),
        (Ok(_), None) => Ok(()),
    };
    match final_res {
        Err(TxError::InvalidBuffer) if accepted_segments > 0 => Err(TxError::IoError),
        // Prevent a partially transmitted UDP GSO batch from surfacing as
        // retryable `QueueFull` / `EAGAIN` (which would cause userspace to
        // resend segment 1 from offset 0) (R7-A3).
        Err(TxError::QueueFull) if proto == Ipv4Proto::Udp && accepted_segments > 0 => {
            Err(TxError::NoBuffers)
        }
        other => other,
    }
}

fn transmit_eth0_with_offload_on_accept(
    dev: &tx_auth::AuthorizedTxDevice,
    net_ns_id: u64,
    mut buf: NetBuf,
    proto: Ipv4Proto,
    gso_mss: Option<u16>,
    on_accept: &mut dyn FnMut(),
) -> Result<(), TxError> {
    let caps = dev.capabilities();
    // Single-buffer fast path: reuse `buf` in place without an extra DMA allocation
    // for non-GSO frames and for hardware-TSO4 frames.
    if gso_mss.is_none() || (proto == Ipv4Proto::Tcp && caps.tso4 && caps.tx_checksum) {
        crate::packet_sock::tap_packet_frame(
            net_ns_id,
            crate::route::IFINDEX_ETH0,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            buf.data(),
        );
        let mut selected_offload = crate::TxOffload::None;
        dispatch_eth0_tx_offload_with_tap(
            caps,
            buf.data_mut(),
            proto,
            gso_mss,
            |_| {},
            |_bytes, offload| {
                selected_offload = offload;
                Ok(())
            },
        )?;
        buf.set_tx_offload(selected_offload);
        return dev
            .transmit_ref_on_accept(buf, on_accept)
            .map_err(|(error, _returned)| error);
    }
    // Software GSO fallback path: tap each checksummed MSS segment (not the
    // checksum-zeroed aggregate) and transmit in individual DMA buffers.
    let mut accepted_once = false;
    let res = dispatch_eth0_tx_offload_with_tap(
        caps,
        buf.data_mut(),
        proto,
        gso_mss,
        |checksummed_seg| {
            crate::packet_sock::tap_packet_frame(
                net_ns_id,
                crate::route::IFINDEX_ETH0,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                checksummed_seg,
            );
        },
        |seg_bytes, offload| {
            let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
            let mut seg_buf = NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?;
            let dst = seg_buf
                .push_tail(seg_bytes.len())
                .ok_or(TxError::InvalidBuffer)?;
            dst.copy_from_slice(seg_bytes);
            seg_buf.set_tx_offload(offload);
            dev.transmit_ref_on_accept(seg_buf, || {
                if !accepted_once {
                    accepted_once = true;
                    on_accept();
                }
            })
            .map_err(|(error, _returned)| error)
        },
    );
    match res {
        Err(TxError::InvalidBuffer) if accepted_once => Err(TxError::IoError),
        Err(TxError::QueueFull) if proto == Ipv4Proto::Udp && accepted_once => {
            Err(TxError::NoBuffers)
        }
        other => other,
    }
}

fn build_frame_and_transmit_opts(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos(
        proto,
        src_ip_hint,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        ttl,
        0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_frame_and_transmit_with_gso(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    gso_mss: Option<u16>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos(
        proto,
        src_ip_hint,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        ttl,
        0,
        gso_mss,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_frame_and_transmit_with_gso_tos(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
    gso_mss: Option<u16>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos_if(
        proto,
        src_ip_hint,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        ttl,
        dscp_ecn,
        gso_mss,
        None,
    )
}

/// Resolve the exact IPv4 source address that will be placed into both the UDP
/// pseudo-header checksum and the transmitted IPv4 header for a given optional
/// `IP_PKTINFO` source (`src_override`) and egress interface (`out_ifindex_override`).
/// Rejects unsatisfiable `(out_ifindex_override, dst_ip)` or mismatched `eth0` source pairs.
pub fn resolve_ipv4_udp_egress_src(
    net_ns_id: u64,
    local_ip: Option<[u8; 4]>,
    dst_ip: Ipv4Addr,
    src_override: Option<Ipv4Addr>,
    out_ifindex_override: Option<u32>,
) -> Result<Ipv4Addr, TxError> {
    let explicit_src = src_override.filter(|ip| !ip.is_unspecified());
    if dst_ip.is_multicast() {
        if let Some(ifidx) = out_ifindex_override.filter(|&i| i != 0) {
            if ifidx == crate::route::IFINDEX_LO {
                if let Some(s) = explicit_src {
                    if !s.is_loopback() {
                        return Err(TxError::Unreachable);
                    }
                    return Ok(s);
                }
                return Ok(Ipv4Addr::LOCALHOST);
            }
            if ifidx == crate::route::IFINDEX_ETH0 {
                let cfg = tx_net_config(net_ns_id)?;
                if let Some(s) = explicit_src {
                    if s != cfg.our_ip {
                        return Err(TxError::Unreachable);
                    }
                }
                return Ok(cfg.our_ip);
            }
            if crate::is_virtual_ifindex(ifidx) {
                let (_mtu, primary_ip, _mac) =
                    resolve_virtual_egress_meta(net_ns_id, ifidx).ok_or(TxError::LinkDown)?;
                return explicit_src.or(primary_ip).ok_or(TxError::LinkDown);
            }
            return Err(TxError::Unreachable);
        }
        return Ok(explicit_src.unwrap_or_else(|| select_source_ip(local_ip, dst_ip, net_ns_id)));
    }

    if let Some(ifidx) = out_ifindex_override.filter(|&i| i != 0) {
        if dst_ip.is_loopback() {
            if ifidx != crate::route::IFINDEX_LO {
                return Err(TxError::Unreachable);
            }
            if let Some(s) = explicit_src {
                if !s.is_valid_loopback_source() {
                    return Err(TxError::Unreachable);
                }
                return Ok(s);
            }
            return Ok(Ipv4Addr::LOCALHOST);
        }
        if ifidx == crate::route::IFINDEX_LO {
            let local_eth0 = tx_net_config(net_ns_id)
                .ok()
                .is_some_and(|cfg| cfg.our_ip == dst_ip);
            if !is_local_virtual_ip(net_ns_id, dst_ip) && !local_eth0 {
                return Err(TxError::Unreachable);
            }
            if let Some(s) = explicit_src {
                if local_eth0 && !s.is_valid_loopback_source() {
                    return Err(TxError::Unreachable);
                }
                return Ok(s);
            }
            return Ok(dst_ip);
        }
        if ifidx == crate::route::IFINDEX_ETH0 {
            let cfg = tx_net_config(net_ns_id)?;
            if let Some(s) = explicit_src {
                if s != cfg.our_ip {
                    return Err(TxError::Unreachable);
                }
            }
            return Ok(cfg.our_ip);
        }
        if crate::is_virtual_ifindex(ifidx) {
            let (_mtu, primary_ip, _mac) =
                resolve_virtual_egress_meta(net_ns_id, ifidx).ok_or(TxError::LinkDown)?;
            return explicit_src.or(primary_ip).ok_or(TxError::LinkDown);
        }
        return Err(TxError::Unreachable);
    }

    // No explicit egress ifindex: check whether the packet routes via loopback, virtual, or eth0.
    if dst_ip.is_multicast() {
        return Ok(explicit_src.unwrap_or_else(|| select_source_ip(local_ip, dst_ip, net_ns_id)));
    }
    if dst_ip.is_loopback() {
        return Ok(explicit_src
            .filter(|ip| ip.is_valid_loopback_source())
            .unwrap_or_else(|| select_source_ip(local_ip, dst_ip, net_ns_id)));
    }
    if is_local_virtual_ip(net_ns_id, dst_ip) {
        return Ok(explicit_src.unwrap_or(dst_ip));
    }
    let eth0_cfg = tx_net_config(net_ns_id).ok();
    if let Some(
        crate::route::RouteLookupV4::OnLink { ifindex }
        | crate::route::RouteLookupV4::Gateway { ifindex, .. },
    ) = route_lookup_v4_for_ns(net_ns_id, dst_ip, eth0_cfg.as_ref().map(|c| c.our_ip))
    {
        if crate::is_virtual_ifindex(ifindex) {
            let (_mtu, primary_ip, _mac) =
                resolve_virtual_egress_meta(net_ns_id, ifindex).ok_or(TxError::LinkDown)?;
            return explicit_src.or(primary_ip).ok_or(TxError::LinkDown);
        }
    }
    if let Some(cfg) = eth0_cfg {
        if next_hop(dst_ip, &cfg) == NextHop::Local {
            return Ok(explicit_src
                .filter(|ip| ip.is_valid_loopback_source())
                .unwrap_or(cfg.our_ip));
        }
        if let Some(s) = explicit_src {
            if s.is_loopback() || (s != cfg.our_ip && !is_local_virtual_ip(net_ns_id, s)) {
                return Err(TxError::Unreachable);
            }
            return Ok(s);
        }
        return Ok(cfg.our_ip);
    }
    Ok(explicit_src.unwrap_or_else(|| select_source_ip(local_ip, dst_ip, net_ns_id)))
}

#[allow(clippy::too_many_arguments)]
fn build_frame_and_transmit_with_gso_tos_if(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
    gso_mss: Option<u16>,
    out_ifindex_override: Option<u32>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos_if_pinned(
        proto,
        src_ip_hint,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        ttl,
        dscp_ecn,
        gso_mss,
        out_ifindex_override,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_frame_and_transmit_with_gso_tos_if_pinned(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
    gso_mss: Option<u16>,
    out_ifindex_override: Option<u32>,
    tx_device_pin: Option<(u32, u64)>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos_if_pinned_inner(
        proto,
        src_ip_hint,
        dst_ip,
        payload,
        net_ns_id,
        tcp_binding,
        ttl,
        dscp_ecn,
        gso_mss,
        out_ifindex_override,
        tx_device_pin,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_frame_and_transmit_with_gso_tos_if_pinned_inner(
    proto: Ipv4Proto,
    src_ip_hint: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    payload: &[u8],
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    ttl: u8,
    dscp_ecn: u8,
    gso_mss: Option<u16>,
    out_ifindex_override: Option<u32>,
    tx_device_pin: Option<(u32, u64)>,
    allow_sw_gso: bool,
) -> Result<(), TxError> {
    if payload.is_empty() || payload.len() > LOOPBACK_MAX_L4_PAYLOAD {
        return Err(TxError::InvalidBuffer);
    }

    // Validate the complete transport header before consulting
    // policy. Otherwise a malformed non-empty packet can be misclassified as a
    // firewall denial, hiding InvalidBuffer behind EPERM and polluting policy
    // statistics with input that never formed a valid packet.
    let transport =
        validate_transport_payload(proto, payload).map_err(|_| TxError::InvalidBuffer)?;

    // Physically pinned segments (e.g., queued in the TCP pacing qdisc on a
    // specific physical NIC and ownership generation) must fail closed before
    // route dispatch if their pinned device/generation moved, and must never
    // fall back to virtual-interface or loopback delivery.
    if let Some((pin_idx, pin_gen)) = tx_device_pin {
        if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id, pin_gen) {
            return Err(TxError::FirewallDenied);
        }
    }

    // Honor explicit IP_PKTINFO `ipi_ifindex` egress override before default route selection.
    // Separate an explicit `IFINDEX_ETH0` override (which restricts the source
    // IP to `cfg_pre.our_ip`) from a physical `tx_device_pin` (e.g., paced TCP
    // segments whose socket is legitimately bound to a local virtual interface
    // address routed over `eth0`).
    let explicit_eth0_override = if tx_device_pin.is_some() {
        if dst_ip.is_loopback() {
            return Err(TxError::FirewallDenied);
        }
        out_ifindex_override == Some(crate::route::IFINDEX_ETH0)
    } else {
        match out_ifindex_override.filter(|&i| i != 0) {
            Some(ifidx) if dst_ip.is_loopback() => {
                if ifidx != crate::route::IFINDEX_LO {
                    return Err(TxError::Unreachable);
                }
                false
            }
            Some(ifidx) if ifidx == crate::route::IFINDEX_LO => {
                if !netns_has_live_loopback(net_ns_id) {
                    return Err(TxError::LinkDown);
                }
                let local_eth0 = tx_net_config(net_ns_id)
                    .ok()
                    .is_some_and(|cfg| cfg.our_ip == dst_ip);
                if !is_local_virtual_ip(net_ns_id, dst_ip) && !local_eth0 {
                    return Err(TxError::Unreachable);
                }
                let effective_src = src_ip_hint
                    .filter(|ip| !ip.is_unspecified())
                    .unwrap_or(dst_ip);
                return transmit_loopback(
                    proto,
                    effective_src,
                    dst_ip,
                    payload,
                    transport,
                    net_ns_id,
                    tcp_binding,
                    ttl,
                    dscp_ecn,
                );
            }
            Some(ifidx) if ifidx == crate::route::IFINDEX_ETH0 => true,
            Some(ifidx) if crate::is_virtual_ifindex(ifidx) => {
                return transmit_veth(
                    proto,
                    src_ip_hint,
                    dst_ip,
                    payload,
                    transport,
                    net_ns_id,
                    ifidx,
                    tcp_binding,
                    ttl,
                    dscp_ecn,
                );
            }
            Some(_) => return Err(TxError::Unreachable),
            None => false,
        }
    };
    let force_physical_egress = explicit_eth0_override || tx_device_pin.is_some();

    // Per-namespace loopback (`lo`) delivery for 127.0.0.0/8.
    // Every live namespace owns its own loopback interface even without `eth0`
    // or a configured `NetConfigSnapshot`.
    if dst_ip.is_loopback() {
        if !netns_has_live_loopback(net_ns_id) {
            return Err(TxError::LinkDown);
        }
        let effective_src = src_ip_hint
            .filter(|ip| !ip.is_unspecified() && ip.is_valid_loopback_source())
            .unwrap_or(Ipv4Addr::LOCALHOST);
        return transmit_loopback(
            proto,
            effective_src,
            dst_ip,
            payload,
            transport,
            net_ns_id,
            tcp_binding,
            ttl,
            dscp_ecn,
        );
    }

    // Self-addressed traffic to any local virtual interface IP loops back within the same namespace
    // unless caller explicitly pinned egress to `eth0` or a physical device token.
    if !force_physical_egress && is_local_virtual_ip(net_ns_id, dst_ip) {
        if !netns_has_live_loopback(net_ns_id) {
            return Err(TxError::LinkDown);
        }
        let effective_src = src_ip_hint
            .filter(|ip| !ip.is_unspecified())
            .unwrap_or(dst_ip);
        return transmit_loopback(
            proto,
            effective_src,
            dst_ip,
            payload,
            transport,
            net_ns_id,
            tcp_binding,
            ttl,
            dscp_ecn,
        );
    }

    // Check per-namespace routing table for a virtual egress route (`veth`, `bridge`,
    // or `tuntap`) BEFORE requiring `eth0` config, so child namespaces without `eth0`
    // can communicate (skipped when caller explicitly requested `eth0` or pinned a
    // physical device token).
    let eth0_ip_opt = tx_net_config(net_ns_id).ok().map(|c| c.our_ip);
    if !force_physical_egress {
        if let Some(
            crate::route::RouteLookupV4::OnLink { ifindex }
            | crate::route::RouteLookupV4::Gateway { ifindex, .. },
        ) = route_lookup_v4_for_ns(net_ns_id, dst_ip, eth0_ip_opt)
        {
            if crate::is_virtual_ifindex(ifindex) {
                return transmit_veth(
                    proto,
                    src_ip_hint,
                    dst_ip,
                    payload,
                    transport,
                    net_ns_id,
                    ifindex,
                    tcp_binding,
                    ttl,
                    dscp_ecn,
                );
            }
        }
    }

    // Evaluate egress firewall for ALL builds, not only conntrack.
    // The stateless firewall (src/dst IP, ports, protocol) is evaluated
    // unconditionally. Conntrack-aware ct_state is only available when the
    // conntrack feature is enabled; without it, ct_state is None and
    // stateful rules won't match, but stateless DROP/REJECT rules still fire.
    let (src_port, dst_port) = transport.ports();
    // D3 NETNS-CONFIG: acquire the sending namespace's OWN addressing —
    // fail-closed LinkDown before ANY policy runs if it has none.
    // Previously this read the global (root) config for every namespace,
    // so a child's packet was firewall/conntrack-evaluated against the
    // ROOT's source IP. One acquisition; the snapshot rules every
    // downstream consumer.
    let cfg_pre = tx_net_config(net_ns_id)?;

    // Self-addressed traffic (`dst_ip == cfg_pre.our_ip`) also routes via
    // this namespace's loopback interface (`NextHop::Local`). Never hand a
    // checksum-zeroed coalesced GSO super-segment to loopback; fall back to
    // individual checksummed MSS segments instead.
    if next_hop(dst_ip, &cfg_pre) == NextHop::Local {
        if tx_device_pin.is_some() {
            return Err(TxError::FirewallDenied);
        }
        if gso_mss.is_some() {
            return Err(TxError::InvalidBuffer);
        }
        let effective_src = src_ip_hint
            .filter(|ip| !ip.is_unspecified() && ip.is_valid_loopback_source())
            .unwrap_or(cfg_pre.our_ip);
        return transmit_loopback(
            proto,
            effective_src,
            dst_ip,
            payload,
            transport,
            net_ns_id,
            tcp_binding,
            ttl,
            dscp_ecn,
        );
    }

    // External Ethernet MTU limit (relaxed up to single-page GSO super-frame leaving
    // DEFAULT_HEADROOM bytes so `NetBuf::new(dma, frame.len(), DEFAULT_HEADROOM, 0)` fits).
    // For TCP GSO, clamp `gso_mss` to the namespace `eth0` MTU minus IPv4 and full TCP
    // header (including options) so neither hardware TSO nor software GSO emits an
    // oversized wire frame.
    let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
    let effective_gso_mss = match gso_mss {
        Some(mss) if proto == Ipv4Proto::Tcp => {
            let tcp_hdr_len = usize::from((payload[12] >> 4) & 0x0f) * 4;
            let clamped = clamp_tcp_gso_mss_for_mtu(eth0_mtu, tcp_hdr_len, mss)
                .ok_or(TxError::InvalidBuffer)?;
            Some(clamped)
        }
        other => other,
    };
    let max_eth_l4 = if effective_gso_mss.is_some() {
        DMA_PAGE_SIZE
            .saturating_sub(crate::DEFAULT_HEADROOM + ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN)
    } else {
        eth0_mtu.saturating_sub(IPV4_HEADER_MIN_LEN)
    };
    if payload.len() > max_eth_l4 {
        return Err(TxError::InvalidBuffer);
    }

    // Resolve and mint the device-ownership token before any
    // namespace-specific policy, ARP probing, frame construction, or DMA
    // allocation.  A namespace that cannot transmit must consume no
    // allocator/cache resources on a denied path.  The token is retained for
    // the complete send and is the same device object used by the final
    // transmit closure, eliminating a check/use gap.
    if let Some((pin_idx, pin_gen)) = tx_device_pin {
        if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id, pin_gen) {
            return Err(TxError::FirewallDenied);
        }
    }
    let dev = resolve_authorized_tx_device_for_src_mac(
        net_ns_id,
        (cfg_pre.our_mac != EthAddr::ZERO).then_some(cfg_pre.our_mac.0),
    )?;
    if let Some((pin_idx, pin_gen)) = tx_device_pin {
        if !dev.matches_pin(pin_idx, pin_gen) {
            return Err(TxError::FirewallDenied);
        }
    }
    // Re-verify the addressing/gateway snapshot after minting `dev` (whose TX
    // rebind gate was observed open with Acquire ordering) so a send that
    // snapshotted `cfg_pre` before a primary-NIC switch cannot pair the old
    // LAN's gateway MAC with the newly promoted NIC.
    if tx_net_config(net_ns_id)? != cfg_pre {
        return Err(TxError::FirewallDenied);
    }
    if !crate::socket::netns_eth0_is_up(net_ns_id) {
        return Err(TxError::LinkDown);
    }

    let eth_src = match src_ip_hint.filter(|ip| !ip.is_unspecified()) {
        Some(s) => {
            if s.is_loopback() || (explicit_eth0_override && s != cfg_pre.our_ip) {
                return Err(TxError::Unreachable);
            }
            if s != cfg_pre.our_ip && !is_local_virtual_ip(net_ns_id, s) {
                return Err(TxError::Unreachable);
            }
            s
        }
        None => cfg_pre.our_ip,
    };

    // Conntrack-aware ct_state lookup (only with conntrack feature). Keep this
    // coupled to prepared-frame rechecks through one classifier.
    #[cfg(feature = "conntrack")]
    let ct_decision = egress_ct_decision(
        net_ns_id,
        proto,
        eth_src,
        dst_ip,
        src_port,
        dst_port,
        PreparedEgressClass::DeferredOutbound,
    );
    #[cfg(not(feature = "conntrack"))]
    let ct_decision: Option<crate::conntrack::CtDecision> = None;

    let fw_pkt = FirewallPacket {
        net_ns_id,
        src_ip: eth_src,
        dst_ip,
        proto,
        src_port,
        dst_port,
        ct_state: ct_decision,
        is_loopback: false,
    };
    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return Err(TxError::FirewallDenied);
    };
    let fw_verdict = fw_table.evaluate(&fw_pkt);
    if matches!(
        fw_verdict.action,
        FirewallAction::Drop | FirewallAction::Reject { .. }
    ) {
        // Policy denial is not malformed packet data. Preserve
        // default-deny while giving syscall callers a distinct fail-closed
        // result after their L4 header has parsed successfully.
        return Err(TxError::FirewallDenied);
    }
    let nft_gen_before = nft_current_generation();
    if !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_LOCAL_OUT,
            eth_src,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            crate::route::IFINDEX_ETH0,
            ct_decision,
        ),
        NftVerdict::Accept
    ) || !matches!(
        nft_check_ipv4_parts_tos(
            net_ns_id,
            NF_INET_POST_ROUTING,
            eth_src,
            dst_ip,
            proto,
            ttl.max(1),
            dscp_ecn,
            payload,
            &[],
            0,
            crate::route::IFINDEX_ETH0,
            ct_decision,
        ),
        NftVerdict::Accept
    ) {
        return Err(TxError::FirewallDenied);
    }

    // REVIEW FIX: one immutable snapshot binds firewall metadata,
    // conntrack metadata, source addressing, and L2 encapsulation. A second
    // snapshot here could otherwise queue a frame for a different local IP/MAC
    // than the tuple whose policy and conntrack transition were authorized.
    let cfg = cfg_pre;
    if cfg.our_mac == EthAddr::ZERO {
        // No network device available
        return Err(TxError::LinkDown);
    }

    // Pass net_ns_id to use per-namespace ARP cache.
    // D3 NETNS-ROUTING: fallible — Local/Unroutable destinations fail
    // closed (Unreachable) instead of egressing as gateway-unicast.
    // D3 PENDING-FRAME v2: an on-link miss DIVERTS to the park-and-probe
    // path (ownership pre-gate → park → post-gate probe admission) —
    // gateway-fallback delivery is retired. Everything below the divert is
    // the resolved HIT path.
    let dst_mac = match resolve_dst_mac_inner(dst_ip, &cfg, net_ns_id)? {
        ResolvedDst::Mac(mac) => mac,
        ResolvedDst::OnLinkMiss(arp_target) => {
            if gso_mss.is_some() {
                // Never park a checksum-zeroed coalesced GSO super-segment across
                // ARP resolution because `transmit_prepared_reply` transmits parked
                // frames without GSO/checksum offload metadata. Returning
                // `InvalidBuffer` lets `transmit_tcp_batch_opts` fall back to
                // parking the original checksummed MSS segments individually.
                return Err(TxError::InvalidBuffer);
            }
            return park_on_link_miss(
                dev,
                proto,
                eth_src,
                dst_ip,
                arp_target,
                payload,
                transport,
                net_ns_id,
                tcp_binding,
                &cfg,
                nft_gen_before,
                ttl,
                dscp_ecn,
            );
        }
    };

    // Build IPv4 header
    let ip_hdr = build_ipv4_header_with_tos(
        eth_src,
        dst_ip,
        proto,
        payload.len() as u16,
        ttl.max(1),
        dscp_ecn,
    );

    // Build the complete wire frame with one admitted allocation.
    let frame = try_build_ethernet_frame_from_parts(
        dst_mac,
        cfg.our_mac,
        ETHERTYPE_IPV4,
        &[&ip_hdr, payload],
    )
    .map_err(|_| TxError::NoMemory)?;

    // Allocate NetBuf via DMA buffer (IOMMU-mapped); size explicitly for coalesced GSO frames
    // because `NetBuf::with_defaults` caps `push_tail` at 1,564 bytes.
    let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
    let mut buf = if gso_mss.is_some() && frame.len() > DEFAULT_MTU + ETH_HEADER_SIZE {
        NetBuf::new(dma, frame.len(), crate::DEFAULT_HEADROOM, 0).ok_or(TxError::InvalidBuffer)?
    } else {
        NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?
    };

    let data = match buf.push_tail(frame.len()) {
        Some(d) => d,
        None => {
            return Err(TxError::InvalidBuffer);
        }
    };
    data.copy_from_slice(&frame);

    // Apply POSTROUTING NAT (e.g. reverse-DNAT / local SNAT) inside the transmit
    // closure strictly AFTER conntrack validation so rejected packets never
    // allocate a NAT binding and NAT Drop rolls back conntrack cleanly.
    let eth0_ip_for_nat = cfg.our_ip;

    #[cfg(feature = "conntrack")]
    if let (Some(gso_mss), true) = (effective_gso_mss, tcp_binding.is_none()) {
        let dev_caps = dev.capabilities();
        // Route TCP GSO through the per-segment software GSO path whenever
        // hardware TSO4 is unavailable OR POSTROUTING NAT/forwarding is active
        // on this namespace so NAT always validates complete per-segment
        // checksums instead of a zeroed aggregate TSO checksum (B8-2).
        let sw_gso = !(proto == Ipv4Proto::Tcp
            && dev_caps.tso4
            && dev_caps.tx_checksum
            && !crate::nat::has_nat_or_forward(net_ns_id));
        if sw_gso {
            if !allow_sw_gso {
                // Paced FQ drain disallows partial software-GSO segmentation so
                // `QueueFull` can never duplicate already-sent MSS segments;
                // return `InvalidBuffer` before touching conntrack or NIC rings
                // so the caller cleanly falls back to individual segment sends.
                return Err(TxError::InvalidBuffer);
            }
            let ct_now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
            return transmit_sw_gso_segments_with_conntrack(
                dev_caps,
                net_ns_id,
                eth0_ip_for_nat,
                buf.data_mut(),
                proto,
                gso_mss,
                ct_now_ms,
                || {
                    let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
                    NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)
                },
                |seg_buf, on_accept| dev.transmit_ref_on_accept(seg_buf, on_accept),
            );
        }
    }

    let transmit_eth0 =
        move |mut buf: NetBuf, on_accept: &mut dyn FnMut()| -> Result<(), TxError> {
            if crate::nat::has_nat_or_forward(net_ns_id) && buf.len() > ETH_HEADER_SIZE {
                // Never submit an unsegmented, zero-checksum TCP GSO aggregate
                // to POSTROUTING NAT (either on `--no-default-features` or if
                // NAT activated concurrently after the software-GSO check).
                // Returning `InvalidBuffer` strictly BEFORE device acceptance
                // rolls back conntrack cleanly and triggers the outer caller's
                // individual-segment fallback with valid checksums (R9-A1 / B9-1).
                if proto == Ipv4Proto::Tcp && effective_gso_mss.is_some() {
                    return Err(TxError::InvalidBuffer);
                }
                let nat_now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
                if crate::nat::apply_postrouting_nat(
                    net_ns_id,
                    crate::route::IFINDEX_ETH0,
                    Some(eth0_ip_for_nat),
                    &mut buf.data_mut()[ETH_HEADER_SIZE..],
                    nat_now_ms,
                ) == crate::nat::NatPostroutingOutcome::Drop
                {
                    return Err(TxError::FirewallDenied);
                }
            }
            if effective_gso_mss.is_some()
                && !allow_sw_gso
                && !(proto == Ipv4Proto::Tcp
                    && dev.capabilities().tso4
                    && dev.capabilities().tx_checksum)
            {
                return Err(TxError::InvalidBuffer);
            }
            transmit_eth0_with_offload_on_accept(
                &dev,
                net_ns_id,
                buf,
                proto,
                effective_gso_mss,
                on_accept,
            )
        };

    #[cfg(feature = "conntrack")]
    {
        use crate::conntrack::{
            ct_egress_tcp_on_accept, ct_egress_tcp_with_accept_hooks, ct_egress_udp_on_accept,
            CtEgressResult,
        };

        let ct_now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);

        let outcome = match proto {
            Ipv4Proto::Tcp => {
                let ValidatedTransport::Tcp(tcp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                let header_len = tcp.header_len();
                if header_len < TCP_HEADER_MIN_LEN || header_len > payload.len() {
                    return Err(TxError::InvalidBuffer);
                }
                if let Some(binding) = tcp_binding.as_ref() {
                    let mut operation = socket_table()
                        .lock_tcp_reply_operation(binding, &tcp)
                        .ok_or(TxError::InvalidBuffer)?;
                    let queue_marker = operation.queue_marker();
                    let outcome = ct_egress_tcp_with_accept_hooks(
                        net_ns_id,
                        eth_src,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        ct_now_ms,
                        None,
                        move |on_accept| transmit_eth0(buf, on_accept),
                        || queue_marker.mark_queued(ct_now_ms),
                        || operation.commit(&tcp, ct_now_ms),
                    );
                    drop(operation);
                    outcome
                } else {
                    ct_egress_tcp_on_accept(
                        net_ns_id,
                        eth_src,
                        dst_ip,
                        tcp.src_port,
                        tcp.dst_port,
                        tcp.flags,
                        payload.len() - header_len,
                        ct_now_ms,
                        move |on_accept| transmit_eth0(buf, on_accept),
                    )
                }
            }
            Ipv4Proto::Udp => {
                let ValidatedTransport::Udp(udp) = transport else {
                    return Err(TxError::InvalidBuffer);
                };
                if udp.length as usize != payload.len() || payload.len() < UDP_HEADER_LEN {
                    return Err(TxError::InvalidBuffer);
                }
                ct_egress_udp_on_accept(
                    net_ns_id,
                    eth_src,
                    dst_ip,
                    udp.src_port,
                    udp.dst_port,
                    payload.len() - UDP_HEADER_LEN,
                    ct_now_ms,
                    move |on_accept| transmit_eth0(buf, on_accept),
                )
            }
            _ => {
                return transmit_eth0(buf, &mut || {});
            }
        };

        return match outcome {
            CtEgressResult::Committed(_) => Ok(()),
            CtEgressResult::Rejected(res) if res.resource_exhausted => Err(TxError::NoBuffers),
            CtEgressResult::Rejected(_) => Err(if effective_gso_mss.is_some() {
                TxError::FirewallDenied
            } else {
                TxError::InvalidBuffer
            }),
            CtEgressResult::Contended => Err(TxError::QueueFull),
            CtEgressResult::QueueFailed(error) => Err(error),
            CtEgressResult::QueuedOwnerStale(_) => Err(TxError::IoError),
            CtEgressResult::StateLost { .. } => Err(TxError::IoError),
        };
    }

    #[cfg(not(feature = "conntrack"))]
    {
        if let Some(binding) = tcp_binding.as_ref() {
            if proto != Ipv4Proto::Tcp {
                return Err(TxError::InvalidBuffer);
            }
            let ValidatedTransport::Tcp(tcp) = transport else {
                return Err(TxError::InvalidBuffer);
            };
            let mut operation = socket_table()
                .lock_tcp_reply_operation(binding, &tcp)
                .ok_or(TxError::InvalidBuffer)?;
            let queue_marker = operation.queue_marker();
            let result = transmit_eth0(buf, &mut || queue_marker.mark_queued(0));
            let result = match result {
                Ok(()) if operation.commit(&tcp, 0) => Ok(()),
                Ok(()) => Err(TxError::InvalidBuffer),
                Err(error) => Err(error),
            };
            drop(operation);
            return result;
        }
        transmit_eth0(buf, &mut || {})
    }
}

/// Queue a prepared frame and commit all state that depends on that queue
/// acceptance.
///
/// REVIEW FIX: `process_frame` performs an initial egress-policy check
/// but does not claim that the returned frame was sent. This consuming API
/// rechecks policy to close caller-delay TOCTOU, prepares DMA, and couples the
/// final device operation to allocation-free conntrack publication. On error it
/// returns the original admitted owner for retry and commits no socket state.
fn preflight_prepared_reply(reply: &PreparedReply, now_ms: u64) -> Result<u64, TxError> {
    let Some(net_ns_id) = reply.tx_context else {
        return Err(TxError::InvalidBuffer);
    };
    if now_ms < reply.retry_not_before_ms {
        return Err(TxError::QueueFull);
    }
    if reply.is_empty() || reply.len() > DMA_PAGE_SIZE {
        return Err(TxError::InvalidBuffer);
    }
    // Recheck the live namespace `eth0` MTU for prepared IPv4/IPv6 frames
    // (accounting for Ethernet and any 802.1Q VLAN tag) so frames parked
    // before an MTU decrease are rejected prior to queue submission.
    if reply.frame.len() >= ETH_HEADER_SIZE {
        let ethertype = u16::from_be_bytes([reply.frame[12], reply.frame[13]]);
        let ip_payload_len = if ethertype == ETHERTYPE_IPV4 || ethertype == ETHERTYPE_IPV6 {
            Some(reply.frame.len() - ETH_HEADER_SIZE)
        } else if ethertype == crate::ethernet::ETHERTYPE_VLAN
            && reply.frame.len() >= ETH_HEADER_SIZE + crate::ethernet::ETH_VLAN_TAG_LEN
        {
            let inner = u16::from_be_bytes([reply.frame[16], reply.frame[17]]);
            if inner == ETHERTYPE_IPV4 || inner == ETHERTYPE_IPV6 {
                Some(reply.frame.len() - (ETH_HEADER_SIZE + crate::ethernet::ETH_VLAN_TAG_LEN))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(ip_len) = ip_payload_len {
            let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
            if ip_len > eth0_mtu {
                return Err(TxError::InvalidBuffer);
            }
            if reply.out_ifindex != 0 && crate::vlan::is_vlan_ifindex(reply.out_ifindex) {
                if let Some((vlan_mtu, _, _)) =
                    resolve_virtual_egress_meta(net_ns_id, reply.out_ifindex)
                {
                    if ip_len > vlan_mtu as usize {
                        return Err(TxError::InvalidBuffer);
                    }
                }
            }
        }
    }
    match egress_firewall_allows_prepared(
        reply,
        net_ns_id,
        now_ms,
        reply.egress_class,
        false,
        reply.out_ifindex,
        reply.nft_gen,
    ) {
        EgressFirewallDecision::Allow => {}
        EgressFirewallDecision::Deny => return Err(TxError::FirewallDenied),
        EgressFirewallDecision::Malformed => return Err(TxError::InvalidBuffer),
    }
    Ok(net_ns_id)
}

/// Queue a prepared frame and commit conntrack/socket state only after the
/// device accepts that exact admitted owner.
///
/// On any policy, preparation, or queue error, returns the original owner so
/// the caller may retry without reconstructing or duplicating the frame.
pub fn transmit_prepared_reply(
    reply: PreparedReply,
    now_ms: u64,
    stats: &NetStats,
) -> Result<(), PreparedReplyTxError> {
    let net_ns_id = match preflight_prepared_reply(&reply, now_ms) {
        Ok(net_ns_id) => net_ns_id,
        Err(error) => return Err(PreparedReplyTxError::Retryable(error, reply)),
    };
    // Prepared replies egress through the same
    // namespace-gated resolver as direct TX. `Retryable` here follows the
    // existing preflight convention (egress-firewall Deny is also returned as
    // Retryable(FirewallDenied, reply)): it hands the admitted owner back so
    // the caller decides to drop; callers must treat FirewallDenied as a
    // terminal policy verdict, not a transient queue state.
    let frame_src_mac = if reply.frame.len() >= ETH_HEADER_SIZE {
        let mut m = [0u8; 6];
        m.copy_from_slice(&reply.frame[6..12]);
        Some(m)
    } else {
        None
    };
    if let Some((pin_idx, pin_gen)) = reply.tx_device_pin {
        if !crate::socket::netns_device_ownership_matches(pin_idx, net_ns_id, pin_gen) {
            return Err(PreparedReplyTxError::Retryable(
                TxError::FirewallDenied,
                reply,
            ));
        }
    }
    let dev = match resolve_authorized_tx_device_for_src_mac(net_ns_id, frame_src_mac) {
        Ok(dev) => dev,
        Err(error) => {
            return Err(PreparedReplyTxError::Retryable(error, reply));
        }
    };
    if let Some((pin_idx, pin_gen)) = reply.tx_device_pin {
        if !dev.matches_pin(pin_idx, pin_gen) {
            return Err(PreparedReplyTxError::Retryable(
                TxError::FirewallDenied,
                reply,
            ));
        }
    }
    if !crate::socket::netns_eth0_is_up(net_ns_id) {
        return Err(PreparedReplyTxError::Retryable(TxError::LinkDown, reply));
    }
    // Reject frames whose stamped Ethernet source MAC no longer matches the
    // namespace's active primary NIC (e.g. a batch popped from `drain_pending`
    // right before `move_device` promoted a different NIC on another LAN).
    if let Some(src_mac) = frame_src_mac {
        let live_cfg = match tx_net_config(net_ns_id) {
            Ok(cfg) if cfg.our_mac.0 != [0u8; 6] => cfg,
            _ => {
                return Err(PreparedReplyTxError::Retryable(TxError::LinkDown, reply));
            }
        };
        if src_mac != live_cfg.our_mac.0 {
            return Err(PreparedReplyTxError::Retryable(
                TxError::FirewallDenied,
                reply,
            ));
        }
    }
    transmit_prepared_reply_with_queue_on_accept(
        reply,
        now_ms,
        net_ns_id,
        stats,
        move |buf, on_accept| dev.transmit_ref_on_accept(buf, on_accept),
    )
}

/// ARP-PROBE SEAM (Codex round-22 R6): build ONE ARP
/// request for an ON-LINK target as a [`PreparedReply`] bound to
/// `net_ns_id`'s OWN identity, for egress through
/// [`transmit_prepared_reply`] — the same ownership-gated path every
/// prepared frame takes. Deliberately the BARE builder: no suppression
/// ring, no probe rate bucket, no pending-frame queue. The production
/// request-TX leg does NOT wrap this seam — it binds a [`ProbeIntent`] to
/// the data packet's ORIGINAL snapshot instead (this seam re-acquires
/// configuration, which is exactly right for external/test callers naming
/// a namespace, and exactly wrong for a probe chasing a specific frame).
///
/// Authority shape: the caller names a namespace, never an identity. The
/// snapshot is acquired internally (fail-closed), so the probe's sender
/// MAC/IP are always the namespace's own — there is no spoofed-identity
/// surface — and transmit authority is still enforced downstream at the TX
/// resolver. ARP bypasses the IPv4 firewall: this seam is OWNERSHIP-gated,
/// not firewall-authorized.
///
/// # Errors
///
/// * `LinkDown` — unknown/destroyed/unconfigured namespace, and ALSO a root
///   identity whose MAC autodetect is still pending: a prepared probe must
///   never retain the zero MAC and transmit it later (round-22).
/// * `Unreachable` — `next_hop` did not classify the target ON-LINK
///   (off-link destinations resolve THROUGH the gateway; probing them is
///   never meaningful, and specials must never egress as ARP targets).
/// * `NoMemory` — frame admission failed.
pub fn prepare_arp_probe(net_ns_id: u64, target_ip: Ipv4Addr) -> Result<PreparedReply, TxError> {
    let cfg = tx_net_config(net_ns_id)?;
    if cfg.our_mac.0 == [0u8; 6] {
        return Err(TxError::LinkDown);
    }
    if next_hop(target_ip, &cfg) != NextHop::OnLink {
        return Err(TxError::Unreachable);
    }
    let frame = crate::arp::build_arp_request(cfg.our_mac, cfg.our_ip, target_ip);
    if frame.is_empty() {
        return Err(TxError::NoMemory);
    }
    // D3 ARP-PROBE: accounting only, still no throttle machinery — a
    // queue-accepted commit ticks `probes_sent` so the counter is truthful
    // for seam users and the production path alike.
    let mut probe = PreparedReply::new(frame).with_stat(PreparedReplyStat::ArpProbe);
    probe.authorize(net_ns_id, 0);
    Ok(probe)
}

/// D3 PENDING-FRAME v2: collapse a prepared-transaction error to the
/// direct-TX result shape. The frame owner is DROPPED — direct sends have
/// no retry queue (the caller retries at its own layer, exactly as after a
/// failed device enqueue), and a late-hit/popped frame is never re-parked.
fn prepared_reply_error(error: PreparedReplyTxError) -> TxError {
    match error {
        PreparedReplyTxError::Retryable(error, reply) => {
            drop(reply);
            error
        }
        PreparedReplyTxError::Consumed(error) => error,
    }
}

/// D3 PENDING-FRAME v2: the on-link-miss TX arm — park the data frame and
/// probe; gateway-fallback DELIVERY is retired.
///
/// Order (each placement is load-bearing):
///
/// 1. OWNERSHIP PRE-GATE: the same namespace-gated resolver every direct
///    send uses, minted and dropped unconsumed (documented-safe). Probe
///    admission and queue occupancy sit strictly BEHIND it — the v1
///    round-27 F3 residual is closed: an ownership-denied namespace draws
///    NO ring claim, NO bucket token, NO queue slot, and gets the same
///    `FirewallDenied` as a direct send. This check is ADMISSION control;
///    delivery re-resolves ownership afresh inside
///    [`transmit_prepared_reply`], which remains the authoritative gate.
/// 2. Build the full wire frame with the ZERO destination placeholder —
///    patched under the cache lock at pop/late-hit; expiry, eviction and
///    the reconfiguration flush DROP frames, so no unpatched bytes can
///    reach a device.
/// 3. Bound active-open SYN (`transmit_tcp_connect`): a cache HIT here
///    behaves as a direct send — the binding rides the prepared
///    transaction and SYN-SENT publishes at queue-accept, preserving that
///    contract exactly. On a CONFIRMED miss, ARP-queue acceptance IS the
///    SYN's lower-layer TX acceptance: SYN-SENT publishes NOW through the
///    normal binding commit (socket locks — taken with NO cache lock
///    held), the binding is consumed, and the frame parks bindingless. A
///    parked SYN that later expires/evicts is loss-after-acceptance —
///    recovered by TCP-level retransmission/timeout like any post-queue
///    drop. Residual (bounded to the µs between the two lock holds,
///    documented): a learn racing the commit delivers immediately, and a
///    delivery failure THERE surfaces as `Err` after SYN-SENT published.
/// 4. Park-or-late-hit under ONE cache lock ([`park_or_resolve_late`]),
///    probe admission post-gate, emission post-lock.
///
/// Parking returns `Ok(())`: the datagram is ACCEPTED for delivery (Linux
/// unresolved-neighbor queue semantics) — it retransmits on learn and
/// drops on expiry ([`crate::arp::PENDING_FRAME_TTL_MS`]).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn park_on_link_miss(
    dev_auth: tx_auth::AuthorizedTxDevice,
    proto: Ipv4Proto,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    arp_target: Ipv4Addr,
    payload: &[u8],
    transport: ValidatedTransport,
    net_ns_id: u64,
    tcp_binding: Option<TcpReplyBinding>,
    cfg: &NetConfigSnapshot,
    nft_gen_before: u64,
    ttl: u8,
    dscp_ecn: u8,
) -> Result<(), TxError> {
    // (1) Retain the caller's original authorization token from
    // `build_frame_and_transmit_opts` (never re-resolve a fresh NIC) so a
    // mid-send `move_device` that moved NIC 0 out and rebound the namespace to
    // NIC 1 rejects this stale-MAC frame under the cache lock instead of
    // parking or delivering it on the new NIC.
    if !dev_auth.ownership_still_valid() {
        return Err(TxError::FirewallDenied);
    }

    // The namespace died between resolution and here (sliver): fail closed
    // with tx_net_config's unknown/destroyed convention.
    let cache = crate::socket::netns_arp_cache(net_ns_id).ok_or(TxError::LinkDown)?;

    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);

    // (2) Full wire frame, ZERO dst placeholder (RF180-41: one admitted
    // allocation; the DMA copy happens at delivery in the prepared path).
    let ip_hdr = build_ipv4_header_with_tos(
        src_ip,
        dst_ip,
        proto,
        payload.len() as u16,
        ttl.max(1),
        dscp_ecn,
    );
    let frame = try_build_ethernet_frame_from_parts(
        EthAddr::ZERO,
        cfg.our_mac,
        ETHERTYPE_IPV4,
        &[&ip_hdr, payload],
    )
    .map_err(|_| TxError::NoMemory)?;

    let mut reply = PreparedReply::new(frame)
        .with_deferred_outbound()
        .with_tx_device_pin(dev_auth.device_pin());
    reply.mark_nft_checked(nft_gen_before);
    reply.authorize(net_ns_id, now_ms);
    if proto == Ipv4Proto::Udp {
        // Defer the direct path's ct_egress_udp coupling to queue-accept.
        reply = reply.with_deferred_udp_ct();
    }

    // (3) Bound active-open SYN.
    if let Some(binding) = tcp_binding {
        let ValidatedTransport::Tcp(tcp) = transport else {
            return Err(TxError::InvalidBuffer);
        };
        let header_len = tcp.header_len();
        if header_len < TCP_HEADER_MIN_LEN || header_len > payload.len() {
            return Err(TxError::InvalidBuffer);
        }
        {
            let guard = cache.lock();
            if !dev_auth.ownership_still_valid() || !guard.allows_identity(cfg.our_ip, cfg.our_mac)
            {
                drop(guard);
                return Err(TxError::FirewallDenied);
            }
            if let Some(mac) = guard.lookup(arp_target, now_ms) {
                drop(guard);
                if !reply.patch_dst_mac(mac) {
                    return Err(TxError::InvalidBuffer);
                }
                reply.bind_tcp(Some(binding));
                return transmit_prepared_reply(reply, now_ms, &RX_INGRESS_NET_STATS)
                    .map_err(prepared_reply_error);
            }
        }
        if binding.is_active_open_initial() {
            // Confirmed miss on initial active-open SYN: publish SYN-SENT now
            // (ARP-queue acceptance is the SYN's TX acceptance) — socket locks
            // with no cache lock held.
            let mut operation = socket_table()
                .lock_tcp_reply_operation(&binding, &tcp)
                .ok_or(TxError::InvalidBuffer)?;
            let committed = operation.commit(&tcp, now_ms);
            drop(operation);
            drop(binding);
            if !committed {
                return Err(TxError::InvalidBuffer);
            }
        } else {
            // Non-initial bound TCP control packet (e.g., TFO fallback plain SYN
            // already in `SynSent`): keep the binding attached through ARP
            // resolution so `transmit_prepared_reply` commits strictly on device
            // queue acceptance and auto-cancels if the socket closes/advances first.
            reply.bind_tcp(Some(binding));
        }
    }

    // (4) Park or late-hit; probe admission strictly post-gate.
    park_or_resolve_late(&cache, &dev_auth, reply, arp_target, net_ns_id, cfg, now_ms)
}

/// D3 PENDING-FRAME v2: under ONE cache-lock hold, either the neighbor was
/// learned since resolution (LATE HIT — patch and deliver synchronously
/// through the ownership-gated prepared path; no pending counters, no
/// probe claims) or the frame parks and probe admission runs. Admission is
/// post-gate BY CONSTRUCTION (every caller passed the ownership pre-gate and
/// re-verifies the device ownership generation under the cache lock before
/// parking so a concurrent `move_device` cannot leave an unpolled parked frame
/// behind); denial counters keep their v1 TX-path semantics on the dataplane
/// ledger. The displaced frame of a full queue drops strictly AFTER the
/// lock (its drop releases heap admissions).
fn park_or_resolve_late(
    cache: &alloc::sync::Arc<Mutex<crate::arp::ArpCache>>,
    dev_auth: &tx_auth::AuthorizedTxDevice,
    mut reply: PreparedReply,
    target_ip: Ipv4Addr,
    net_ns_id: u64,
    cfg: &NetConfigSnapshot,
    now_ms: u64,
) -> Result<(), TxError> {
    let stats = &RX_INGRESS_NET_STATS;
    let mut guard = cache.lock();
    if !dev_auth.ownership_still_valid() || !guard.allows_identity(cfg.our_ip, cfg.our_mac) {
        drop(guard);
        return Err(TxError::FirewallDenied);
    }
    if let Some(mac) = guard.lookup(target_ip, now_ms) {
        drop(guard);
        if !reply.patch_dst_mac(mac) {
            return Err(TxError::InvalidBuffer);
        }
        return transmit_prepared_reply(reply, now_ms, stats).map_err(prepared_reply_error);
    }
    let evicted = guard.park_pending(reply, target_ip, cfg.our_mac, cfg.our_ip, now_ms);
    let probe = match guard.admit_probe(target_ip, now_ms) {
        crate::arp::ProbeAdmission::Admitted => Some(ProbeIntent {
            our_mac: cfg.our_mac,
            our_ip: cfg.our_ip,
            target_ip,
            net_ns_id,
            tx_device_pin: Some(dev_auth.device_pin()),
        }),
        crate::arp::ProbeAdmission::DuplicateSuppressed => {
            stats.arp_stats.inc_probe_duplicate_suppressed();
            None
        }
        crate::arp::ProbeAdmission::RateLimited => {
            stats.arp_stats.inc_probe_rate_limited();
            None
        }
    };
    drop(guard);
    // Heap-releasing drop strictly outside the cache mutex.
    drop(evicted);
    if let Some(intent) = probe {
        emit_arp_probe(intent);
    }
    Ok(())
}

/// D3 PENDING-FRAME v2: service `net_ns_id`'s pending-frame queue — the
/// retransmit-on-learn / expiry / interval-re-probe choke point.
///
/// Shape (lock discipline is the point):
/// 1. Snapshot the pending keys under one short cache-lock hold; empty
///    queue = one integer-cheap early exit.
/// 2. ONE fresh ownership check for the namespace, with NO cache lock held
///    (mint-and-drop through the canonical TX resolver). Denied sweeps
///    still expire (reclamation must not depend on authorization) but pop
///    nothing and admit no probes; live frames wait for the TTL — no
///    revocation path exists today (`move_device` ENOSYS, no device
///    unregister), so denial here means the namespace never re-qualified.
/// 3. Drain under the cache lock: expiry-first, FIFO ready pop (dst MAC
///    patched under the lock), per-key interval re-probe admission scoped
///    to the step-1 snapshot.
/// 4. AFTER the lock: retired frames drop; ready frames deliver through
///    [`transmit_prepared_reply`] (fresh authoritative ownership gate +
///    egress-firewall re-check + the deferred conntrack/TCP transaction at
///    queue-accept); outcomes fold back in ONE re-lock; admitted re-probes
///    emit through the global bucket ([`emit_arp_probe`]).
///
/// Failures drop the frame fail-closed (`retx_failures`) — never re-park.
/// Concurrent calls are safe: the cache mutex serializes, and each frame
/// is MOVED OUT exactly once, so duplicate delivery is structural nonsense.
///
/// Callers: the RX ingress poll services ROOT every pass (a learn ingested
/// in poll N retransmits in poll N; the same call is the idle expiry
/// sweep) — root-only by the same v1 attribution as RX itself, since
/// production children own no devices and cannot park (pre-gate). Runtime
/// tests service their own child namespaces through this same pub seam.
/// Capability-safe: every transmit re-derives its own authority.
///
/// Returns the number of frames the device queue accepted.
pub fn drain_parked_ready(net_ns_id: u64, now_ms: u64) -> usize {
    let Some(cache) = crate::socket::netns_arp_cache(net_ns_id) else {
        return 0;
    };
    let snapshot = cache.lock().pending_key_snapshot(now_ms);
    if !snapshot.occupied() {
        return 0;
    }
    drain_parked_snapshot(&cache, net_ns_id, now_ms, &snapshot)
}

// The bounded frame batches need several KiB of stack even when empty. Keep
// them out of the routine empty-queue poll, which also runs on 16 KiB AP
// stacks. LTO must preserve the small wrapper's early return.
#[inline(never)]
fn drain_parked_snapshot(
    cache: &alloc::sync::Arc<Mutex<crate::arp::ArpCache>>,
    net_ns_id: u64,
    now_ms: u64,
    snapshot: &crate::arp::PendingKeySnapshot,
) -> usize {
    let authorized = snapshot.has_live_keys() && resolve_authorized_tx_device(net_ns_id).is_ok();

    let drain = cache.lock().drain_pending(now_ms, authorized, snapshot);

    // Everything below runs with NO cache lock held.
    drop(drain.retired);

    let stats = &RX_INGRESS_NET_STATS;
    let mut accepted = 0u64;
    let mut failed = 0u64;
    for frame in drain.ready.into_frames() {
        match transmit_prepared_reply(frame.reply, now_ms, stats) {
            Ok(()) => accepted += 1,
            Err(PreparedReplyTxError::Retryable(_, owner)) => {
                drop(owner);
                failed += 1;
            }
            Err(PreparedReplyTxError::Consumed(_)) => failed += 1,
        }
    }
    if accepted != 0 || failed != 0 {
        cache.lock().record_pending_tx_outcomes(accepted, failed);
    }
    for probe in drain.probes.into_probes() {
        emit_arp_probe(ProbeIntent {
            our_mac: probe.our_mac,
            our_ip: probe.our_ip,
            target_ip: probe.target_ip,
            net_ns_id,
            tx_device_pin: probe.tx_device_pin,
        });
    }
    accepted as usize
}

/// D3 ARP-PROBE: best-effort emission of one ADMITTED probe intent. D3
/// PENDING-FRAME v2: intents originate at the park site (after the TX
/// ownership pre-gate) and from the pending sweep's interval re-probes —
/// admission is post-gate everywhere, so the F3 starvation shape (an
/// ownership-denied namespace draining shared probe budget) cannot arise.
///
/// - The GLOBAL probe bucket ([`crate::arp::ARP_PROBE_RATE_LIMITER`]) is
///   drawn here — the aggregate backstop behind every per-cache bucket.
///   Its denial is one `probe_rate_limited`.
/// - Identity comes from the intent — the parked frame's own snapshot,
///   never re-acquired (see [`ProbeIntent`]).
/// - Ownership is re-verified downstream: [`transmit_prepared_reply`]
///   resolves the authorized device afresh, so a namespace torn down
///   between admission and probe-TX fail-closes into one
///   `probe_tx_failures` (Codex round-26 Q3 — bounded completion).
/// - No recursion: the ARP request embeds the broadcast destination, so
///   its egress never re-enters [`resolve_dst_mac_inner`].
/// - A failed probe is dropped and counted; the ring claim already
///   throttles re-attempts to the interval, and the pending sweep re-admits
///   while the frame stays parked. A reply learned between claim and
///   emission costs at most one redundant, bucket-bounded probe.
/// - Lock context: every caller emits AFTER dropping the ARP cache lock —
///   the fresh device resolve here never overlaps a held cache or device
///   lock.
/// - Ledger: counters land on the dataplane stats
///   ([`rx_ingress_net_stats`]) — the same instance where `ArpReply` TX
///   commits and reply/learn observability already live.
fn emit_arp_probe(intent: ProbeIntent) {
    let stats = &RX_INGRESS_NET_STATS;
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    // The GLOBAL aggregate backstop — drawn at emission only, and every
    // admission (park site or sweep) sits behind the TX ownership gate
    // (v2 closed the round-27 F3 residual at its root: a denied namespace
    // cannot reach admission at all, let alone this shared bucket).
    if !crate::arp::ARP_PROBE_RATE_LIMITER.allow(now_ms) {
        stats.arp_stats.inc_probe_rate_limited();
        return;
    }
    let frame = crate::arp::build_arp_request(intent.our_mac, intent.our_ip, intent.target_ip);
    if frame.is_empty() {
        stats.arp_stats.inc_probe_tx_failures();
        return;
    }
    let mut probe = PreparedReply::new(frame).with_stat(PreparedReplyStat::ArpProbe);
    if let Some(pin) = intent.tx_device_pin {
        probe = probe.with_tx_device_pin(pin);
    }
    probe.authorize(intent.net_ns_id, now_ms);
    match transmit_prepared_reply(probe, now_ms, stats) {
        Ok(()) => {}
        Err(PreparedReplyTxError::Retryable(_, owner)) => {
            drop(owner);
            stats.arp_stats.inc_probe_tx_failures();
        }
        Err(PreparedReplyTxError::Consumed(_)) => {
            stats.arp_stats.inc_probe_tx_failures();
        }
    }
}

#[cfg(test)]
fn transmit_prepared_reply_with_queue<F>(
    reply: PreparedReply,
    now_ms: u64,
    net_ns_id: u64,
    stats: &NetStats,
    queue: F,
) -> Result<(), PreparedReplyTxError>
where
    F: FnOnce(NetBuf) -> Result<(), (TxError, NetBuf)>,
{
    transmit_prepared_reply_with_queue_on_accept(
        reply,
        now_ms,
        net_ns_id,
        stats,
        move |buf, on_accept| {
            let res = queue(buf);
            if res.is_ok() {
                on_accept();
            }
            res
        },
    )
}

fn transmit_prepared_reply_with_queue_on_accept<F>(
    reply: PreparedReply,
    now_ms: u64,
    net_ns_id: u64,
    stats: &NetStats,
    queue: F,
) -> Result<(), PreparedReplyTxError>
where
    F: FnOnce(NetBuf, &mut dyn FnMut()) -> Result<(), (TxError, NetBuf)>,
{
    let dma = match alloc_dma_buffer(DMA_PAGE_SIZE) {
        Ok(dma) => dma,
        Err(_) => {
            return Err(PreparedReplyTxError::Retryable(TxError::NoBuffers, reply));
        }
    };
    let mut buf = match NetBuf::with_defaults(dma) {
        Some(buf) => buf,
        None => {
            return Err(PreparedReplyTxError::Retryable(TxError::NoBuffers, reply));
        }
    };
    let Some(data) = buf.push_tail(reply.len()) else {
        return Err(PreparedReplyTxError::Retryable(
            TxError::InvalidBuffer,
            reply,
        ));
    };
    data.copy_from_slice(&reply);

    complete_prepared_reply_transaction_on_accept(
        reply,
        now_ms,
        net_ns_id,
        stats,
        false,
        move |on_accept| {
            // Apply POSTROUTING NAT (e.g. reverse-DNAT for local DNAT TCP SYN-ACKs)
            // inside the queue closure strictly AFTER conntrack validation.
            if crate::nat::has_nat_or_forward(net_ns_id) && buf.len() > ETH_HEADER_SIZE {
                let is_ipv4 = {
                    let d = buf.data();
                    u16::from_be_bytes([d[12], d[13]]) == ETHERTYPE_IPV4
                };
                if is_ipv4 {
                    let eth0_ip = tx_net_config(net_ns_id).ok().map(|c| c.our_ip);
                    if crate::nat::apply_postrouting_nat(
                        net_ns_id,
                        crate::route::IFINDEX_ETH0,
                        eth0_ip,
                        &mut buf.data_mut()[ETH_HEADER_SIZE..],
                        now_ms,
                    ) == crate::nat::NatPostroutingOutcome::Drop
                    {
                        return Err(TxError::FirewallDenied);
                    }
                }
            }
            queue(buf, on_accept).map_err(|(error, _returned)| error)
        },
    )
}

fn complete_prepared_reply_transaction<F>(
    reply: PreparedReply,
    now_ms: u64,
    net_ns_id: u64,
    stats: &NetStats,
    is_loopback: bool,
    queue: F,
) -> Result<(), PreparedReplyTxError>
where
    F: FnOnce() -> Result<(), TxError>,
{
    complete_prepared_reply_transaction_on_accept(
        reply,
        now_ms,
        net_ns_id,
        stats,
        is_loopback,
        move |on_accept| {
            let res = queue();
            if res.is_ok() {
                on_accept();
            }
            res
        },
    )
}

fn complete_prepared_reply_transaction_on_accept<F>(
    reply: PreparedReply,
    now_ms: u64,
    net_ns_id: u64,
    stats: &NetStats,
    is_loopback: bool,
    queue: F,
) -> Result<(), PreparedReplyTxError>
where
    F: FnOnce(&mut dyn FnMut()) -> Result<(), TxError>,
{
    let (eth, _vlan_tag, ip_bytes) = match crate::ethernet::parse_ethernet_vlan(&reply) {
        Ok(parsed) => parsed,
        Err(_) => {
            return Err(PreparedReplyTxError::Retryable(
                TxError::InvalidBuffer,
                reply,
            ));
        }
    };

    #[cfg(feature = "conntrack")]
    if eth.ethertype == ETHERTYPE_IPV4 {
        use crate::conntrack::{
            conntrack_table, ct_egress_tcp_with_accept_hooks, ct_egress_udp_on_accept,
            CtEgressResult, FlowKey, IPPROTO_TCP,
        };

        let (ip, _options, l4_bytes) = if is_loopback {
            match parse_ipv4_loopback(ip_bytes) {
                Ok(parsed) => parsed,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            }
        } else {
            match parse_ipv4(ip_bytes) {
                Ok(parsed) => parsed,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            }
        };

        // D3 PENDING-FRAME v2: a parked UDP data frame deferred its
        // ct_egress_udp coupling to THIS queue-accept — run the direct
        // path's exact transaction (same validation, conntrack state only
        // if the queue invocation succeeds). Consulted EXPLICITLY via the
        // deferred-CT marker, never inferred from the protocol alone: a
        // future prepared UDP reply that committed conntrack elsewhere
        // stays on the plain path by default.
        if reply.deferred_ct == DeferredCt::Udp && ip.proto() == Some(Ipv4Proto::Udp) {
            let udp = match crate::udp::parse_udp_header(l4_bytes) {
                Ok(udp) => udp,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            };
            // Mirror the direct path's length coupling (RF180-51 family):
            // the UDP header's own length must cover exactly the L4 bytes.
            if udp.length as usize != l4_bytes.len() || l4_bytes.len() < UDP_HEADER_LEN {
                return Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                ));
            }
            let outcome = ct_egress_udp_on_accept(
                net_ns_id,
                ip.src,
                ip.dst,
                udp.src_port,
                udp.dst_port,
                l4_bytes.len() - UDP_HEADER_LEN,
                now_ms,
                queue,
            );
            return match outcome {
                CtEgressResult::Committed(_) => {
                    reply.commit_stat(stats);
                    Ok(())
                }
                CtEgressResult::Rejected(res) if res.resource_exhausted => {
                    Err(PreparedReplyTxError::Retryable(TxError::NoBuffers, reply))
                }
                CtEgressResult::Rejected(_) => Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                )),
                CtEgressResult::Contended => {
                    Err(PreparedReplyTxError::Retryable(TxError::QueueFull, reply))
                }
                CtEgressResult::QueueFailed(error) => {
                    let mut reply = reply;
                    if error == TxError::QueueFull {
                        reply.note_queue_rejection(now_ms);
                    }
                    Err(PreparedReplyTxError::Retryable(error, reply))
                }
                CtEgressResult::QueuedOwnerStale(_) => {
                    reply.commit_stat(stats);
                    Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
                }
                CtEgressResult::StateLost { queued } => {
                    if queued {
                        reply.commit_stat(stats);
                    }
                    Err(PreparedReplyTxError::Consumed(TxError::IoError))
                }
            };
        }
        if ip.proto() == Some(Ipv4Proto::Tcp) {
            let tcp = match parse_tcp_header(l4_bytes) {
                Ok(tcp) => tcp,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            };
            let header_len = tcp.header_len();
            if header_len < TCP_HEADER_MIN_LEN || header_len > l4_bytes.len() {
                return Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                ));
            }

            let tcp_payload_len = l4_bytes.len() - header_len;
            let (key, _) = FlowKey::from_packet(
                net_ns_id,
                IPPROTO_TCP,
                ip.src,
                ip.dst,
                tcp.src_port,
                tcp.dst_port,
            );
            // Enforce explicit incarnation isolation for TCP replies:
            // - `StatelessUntrackedRst`: originally untracked firewall/socket
            //   RST; fail closed (`Consumed`) if a replacement flow now occupies
            //   the 5-tuple, otherwise transmit statelessly while preserving
            //   `StatelessUntrackedRst` on retry (B4-2).
            // - `Unconstrained` + RST (e.g. unit-test-constructed RST): classify
            //   once on first attempt into either `PinnedIncarnation(inc)` (incl.
            //   creating reservation hidden from `lookup()`) or
            //   `StatelessUntrackedRst` (B3-4 / B4-2).
            // - `PinnedIncarnation(inc)`: pass `Some(inc)` to conntrack so any
            //   evicted/replaced flow fails closed (`Consumed`) for BOTH RSTs
            //   and socket-bound handshake replies (R4-A4 / B4-4).
            let mut reply = reply;
            if reply.tcp_ct_policy == PreparedReplyCtPolicy::Unconstrained
                && (tcp.flags & TCP_FLAG_RST) != 0
            {
                if let Some(incarnation) =
                    conntrack_table().flow_incarnation_including_pending(&key)
                {
                    reply.pin_tcp_incarnation(incarnation);
                } else {
                    reply.mark_stateless_untracked_rst();
                }
            }
            if reply.tcp_ct_policy == PreparedReplyCtPolicy::StatelessUntrackedRst {
                if conntrack_table().contains_flow(&key) {
                    return Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer));
                }
                let queued = queue(&mut || {});
                return match queued {
                    Ok(()) => {
                        reply.commit_stat(stats);
                        Ok(())
                    }
                    Err(error) => {
                        if error == TxError::QueueFull {
                            reply.note_queue_rejection(now_ms);
                        }
                        Err(PreparedReplyTxError::Retryable(error, reply))
                    }
                };
            }
            let expected_incarnation = match reply.tcp_ct_policy {
                PreparedReplyCtPolicy::PinnedIncarnation(incarnation) => Some(incarnation),
                PreparedReplyCtPolicy::Unconstrained
                | PreparedReplyCtPolicy::StatelessUntrackedRst => None,
            };

            let operation_result = reply
                .tcp_binding
                .as_ref()
                .map(|binding| socket_table().lock_tcp_reply_operation(binding, &tcp));
            if matches!(operation_result, Some(None)) {
                // End the binding borrow before returning the retry owner.
                drop(operation_result);
                return Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                ));
            }
            let mut operation = operation_result.flatten();
            let queue_marker = operation.as_ref().map(|op| op.queue_marker());

            let outcome = ct_egress_tcp_with_accept_hooks(
                net_ns_id,
                ip.src,
                ip.dst,
                tcp.src_port,
                tcp.dst_port,
                tcp.flags,
                tcp_payload_len,
                now_ms,
                expected_incarnation,
                queue,
                || {
                    if let Some(marker) = &queue_marker {
                        marker.mark_queued(now_ms);
                    }
                },
                || {
                    operation
                        .as_mut()
                        .map(|operation| operation.commit(&tcp, now_ms))
                        .unwrap_or(true)
                },
            );
            drop(operation);
            return match outcome {
                CtEgressResult::Committed(_) => {
                    if let Some(token) = reply.tcp_close {
                        conntrack_table().commit_tcp_close(&key, token);
                    }
                    reply.commit_stat(stats);
                    Ok(())
                }
                CtEgressResult::Rejected(res) if res.resource_exhausted => {
                    Err(PreparedReplyTxError::Retryable(TxError::NoBuffers, reply))
                }
                CtEgressResult::Rejected(_) => {
                    if expected_incarnation.is_some() {
                        Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
                    } else {
                        Err(PreparedReplyTxError::Retryable(
                            TxError::InvalidBuffer,
                            reply,
                        ))
                    }
                }
                CtEgressResult::Contended => {
                    Err(PreparedReplyTxError::Retryable(TxError::QueueFull, reply))
                }
                CtEgressResult::QueueFailed(error) => {
                    let mut reply = reply;
                    if error == TxError::QueueFull {
                        reply.note_queue_rejection(now_ms);
                    }
                    Err(PreparedReplyTxError::Retryable(error, reply))
                }
                CtEgressResult::QueuedOwnerStale(_) => {
                    reply.commit_stat(stats);
                    Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
                }
                CtEgressResult::StateLost { queued } => {
                    if queued {
                        reply.commit_stat(stats);
                    }
                    Err(PreparedReplyTxError::Consumed(TxError::IoError))
                }
            };
        }
    }

    #[cfg(not(feature = "conntrack"))]
    if eth.ethertype == ETHERTYPE_IPV4 {
        let (ip, _options, l4_bytes) = if is_loopback {
            match parse_ipv4_loopback(ip_bytes) {
                Ok(parsed) => parsed,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            }
        } else {
            match parse_ipv4(ip_bytes) {
                Ok(parsed) => parsed,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            }
        };
        if ip.proto() == Some(Ipv4Proto::Tcp) {
            let tcp = match parse_tcp_header(l4_bytes) {
                Ok(tcp) => tcp,
                Err(_) => {
                    return Err(PreparedReplyTxError::Retryable(
                        TxError::InvalidBuffer,
                        reply,
                    ));
                }
            };
            if tcp.header_len() < TCP_HEADER_MIN_LEN || tcp.header_len() > l4_bytes.len() {
                return Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                ));
            }
            let operation_result = reply
                .tcp_binding
                .as_ref()
                .map(|binding| socket_table().lock_tcp_reply_operation(binding, &tcp));
            if matches!(operation_result, Some(None)) {
                drop(operation_result);
                return Err(PreparedReplyTxError::Retryable(
                    TxError::InvalidBuffer,
                    reply,
                ));
            }
            let mut operation = operation_result.flatten();
            let queue_marker = operation.as_ref().map(|op| op.queue_marker());
            let queued = queue(&mut || {
                if let Some(marker) = &queue_marker {
                    marker.mark_queued(now_ms);
                }
            });
            return match queued {
                Ok(()) => {
                    reply.commit_stat(stats);
                    let committed = operation
                        .as_mut()
                        .map(|operation| operation.commit(&tcp, now_ms))
                        .unwrap_or(true);
                    drop(operation);
                    if committed {
                        Ok(())
                    } else {
                        Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
                    }
                }
                Err(error) => {
                    drop(operation);
                    let mut reply = reply;
                    if error == TxError::QueueFull {
                        reply.note_queue_rejection(now_ms);
                    }
                    Err(PreparedReplyTxError::Retryable(error, reply))
                }
            };
        }
    }

    let queued = queue(&mut || {});
    match queued {
        Ok(()) => {
            if reply.stat == PreparedReplyStat::ArpProbe && eth.ethertype == ETHERTYPE_ARP {
                if let Ok(arp_pkt) = crate::arp::parse_arp(ip_bytes) {
                    if let Some(cache) = crate::socket::netns_arp_cache(net_ns_id) {
                        cache
                            .lock()
                            .record_solicited_request(arp_pkt.target_ip, now_ms);
                    }
                }
            }
            reply.commit_stat(stats);
            Ok(())
        }
        Err(error) => {
            let mut reply = reply;
            if error == TxError::QueueFull {
                reply.note_queue_rejection(now_ms);
            }
            Err(PreparedReplyTxError::Retryable(error, reply))
        }
    }
}

/// Transmit a serialized TCP segment (without IP/Ethernet headers).
///
/// The segment should be a complete TCP header + payload as built by
/// the socket layer's tcp_send() or connect().
///
/// # Arguments
/// * `dst_ip` - Destination IP address
/// * `segment` - Complete TCP segment (header + payload)
///
/// # Returns
/// * `Ok(())` on successful transmission
/// * `Err(TxError)` on failure
pub fn transmit_tcp_segment(
    dst_ip: Ipv4Addr,
    segment: &[u8],
    net_ns_id: u64,
) -> Result<(), TxError> {
    build_frame_and_transmit(Ipv4Proto::Tcp, dst_ip, segment, net_ns_id, None)
}

/// Transmit a batch of contiguous TCPv4 segments, coalescing adjacent `eth0`-bound
/// data segments into a TSOv4/GSO super-frame so hardware TSO (`TxOffload::Tso4`) or
/// software GSO (`segment_tcp_v4_gso`) + TX checksum offload (`TxOffload::Csum`) is
/// exercised directly on multi-MSS writes.
pub fn transmit_tcp_batch_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segments: &[WirePacket],
    mss: u16,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    transmit_tcp_batch_opts_pinned(src_ip, dst_ip, segments, mss, net_ns_id, ttl, None, None)
}

fn transmit_tcp_segment_opts_pinned(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segment: &[u8],
    net_ns_id: u64,
    ttl: u8,
    tx_device_pin: Option<(u32, u64)>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos_if_pinned(
        Ipv4Proto::Tcp,
        src_ip,
        dst_ip,
        segment,
        net_ns_id,
        None,
        ttl,
        0,
        None,
        None,
        tx_device_pin,
    )
}

/// Extract `(src_port, dst_port)` from a serialized TCP header prefix and compute
/// its namespace-qualified `sch_fq` flow hash.
#[inline]
fn tcp_v4_flow_hash(net_ns_id: u64, effective_src: Ipv4Addr, dst_ip: Ipv4Addr, seg: &[u8]) -> u64 {
    let (src_port, dst_port) = if seg.len() >= 4 {
        (
            u16::from_be_bytes([seg[0], seg[1]]),
            u16::from_be_bytes([seg[2], seg[3]]),
        )
    } else {
        (0, 0)
    };
    crate::qdisc::fq_flow_hash_v4(net_ns_id, effective_src, dst_ip, src_port, dst_port)
}

type PacedOwnerGen = Option<(u64, u64)>;

#[inline]
fn paced_owner_is_live(owner: PacedOwnerGen) -> bool {
    match owner {
        Some((sid, conn_gen)) if conn_gen != 0 => {
            crate::socket::socket_table().tcp_conn_gen_is_live(sid, conn_gen)
        }
        _ => true,
    }
}

/// Outcome of a pinned TCP batch transmission pass so the FQ drainer can
/// distinguish retryable TX ring backpressure (`TxError::QueueFull`) from
/// terminal dispatch failures and requeue unsent segments in exact order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchTxOutcome {
    backpressured_from: Option<usize>,
    /// Set when `owner` became stale/closed before all segments in the batch
    /// could be transmitted.
    owner_aborted: bool,
    /// First transmission error observed when `stop_on_first_err` is enabled.
    first_err: Option<TxError>,
    /// Per-segment outcome for `0..settled_len` (when `backpressured_from` is
    /// `Some(idx)`, entries `0..idx` record `true` for accepted TX and `false`
    /// for terminal drop).
    settled_ok: [bool; crate::qdisc::FQ_MAX_COALESCE_BATCH],
    settled_len: usize,
}

impl Default for BatchTxOutcome {
    fn default() -> Self {
        Self {
            backpressured_from: None,
            owner_aborted: false,
            first_err: None,
            settled_ok: [false; crate::qdisc::FQ_MAX_COALESCE_BATCH],
            settled_len: 0,
        }
    }
}

impl BatchTxOutcome {
    #[inline]
    fn record_one(&mut self, ok: bool) {
        if self.settled_len < crate::qdisc::FQ_MAX_COALESCE_BATCH {
            self.settled_ok[self.settled_len] = ok;
            self.settled_len += 1;
        }
    }

    #[inline]
    fn record_range(&mut self, count: usize, ok: bool) {
        for _ in 0..count {
            self.record_one(ok);
        }
    }

    #[inline]
    fn abort_stale_owner(&mut self, remaining: usize) {
        self.owner_aborted = true;
        self.first_err.get_or_insert(TxError::LinkDown);
        self.record_range(remaining, false);
    }
}

#[allow(clippy::too_many_arguments)]
fn transmit_tcp_batch_opts_pinned_tracked<'a, F>(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    seg_count: usize,
    seg_at: F,
    mss: u16,
    net_ns_id: u64,
    ttl: u8,
    tx_device_pin: Option<(u32, u64)>,
    stop_on_queue_full: bool,
    stop_on_first_err: bool,
    allow_sw_gso: bool,
    owner: PacedOwnerGen,
) -> BatchTxOutcome
where
    F: Fn(usize) -> &'a [u8],
{
    let mut outcome = BatchTxOutcome::default();
    if seg_count == 0 {
        return outcome;
    }
    let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
    let effective_mss = clamp_tcp_gso_mss_for_mtu(eth0_mtu, TCP_HEADER_MIN_LEN, mss).unwrap_or(0);
    // On the paced FQ drain path (`allow_sw_gso == false`), only coalesce into
    // a GSO super-segment when the target NIC supports atomic hardware TSO4
    // (`caps.tso4 && caps.tx_checksum`) so `TxError::QueueFull` can never leave
    // a partially transmitted software-GSO suffix duplicated on retry.
    let gso_device_ok = allow_sw_gso
        || (!crate::nat::has_nat_or_forward(net_ns_id)
            && tx_net_config(net_ns_id).ok().is_some_and(|cfg| {
                resolve_authorized_tx_device_for_src_mac(
                    net_ns_id,
                    (cfg.our_mac != EthAddr::ZERO).then_some(cfg.our_mac.0),
                )
                .ok()
                .is_some_and(|dev| {
                    let pin_ok = tx_device_pin.is_none_or(|p| dev.device_pin() == p);
                    let caps = dev.capabilities();
                    pin_ok && caps.tso4 && caps.tx_checksum
                })
            }));
    let can_gso_route = seg_count >= 2
        && effective_mss >= 64
        && gso_device_ok
        && !dst_ip.is_loopback()
        && !is_local_virtual_ip(net_ns_id, dst_ip)
        && tx_net_config(net_ns_id)
            .ok()
            .is_some_and(|cfg| next_hop(dst_ip, &cfg) != NextHop::Local)
        && !matches!(
            route_lookup_v4_for_ns(
                net_ns_id,
                dst_ip,
                tx_net_config(net_ns_id).ok().map(|c| c.our_ip),
            ),
            Some(
                crate::route::RouteLookupV4::OnLink { ifindex }
                    | crate::route::RouteLookupV4::Gateway { ifindex, .. },
            ) if crate::is_virtual_ifindex(ifindex)
        );
    if !can_gso_route {
        for idx in 0..seg_count {
            if !paced_owner_is_live(owner) {
                outcome.abort_stale_owner(seg_count - idx);
                return outcome;
            }
            match transmit_tcp_segment_opts_pinned(
                src_ip,
                dst_ip,
                seg_at(idx),
                net_ns_id,
                ttl,
                tx_device_pin,
            ) {
                Ok(()) => outcome.record_one(true),
                Err(TxError::QueueFull) if stop_on_queue_full => {
                    outcome.backpressured_from = Some(idx);
                    return outcome;
                }
                Err(e) if stop_on_first_err => {
                    outcome.first_err.get_or_insert(e);
                    outcome.record_one(false);
                    return outcome;
                }
                Err(_) => outcome.record_one(false),
            }
        }
        return outcome;
    }

    let max_gso_l4 = DMA_PAGE_SIZE
        .saturating_sub(crate::DEFAULT_HEADROOM + ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN);
    let mut idx = 0usize;
    while idx < seg_count {
        if !paced_owner_is_live(owner) {
            outcome.abort_stale_owner(seg_count - idx);
            return outcome;
        }
        let first = seg_at(idx);
        let Ok(h0) = parse_tcp_header(first) else {
            match transmit_tcp_segment_opts_pinned(
                src_ip,
                dst_ip,
                first,
                net_ns_id,
                ttl,
                tx_device_pin,
            ) {
                Ok(()) => outcome.record_one(true),
                Err(TxError::QueueFull) if stop_on_queue_full => {
                    outcome.backpressured_from = Some(idx);
                    return outcome;
                }
                Err(e) if stop_on_first_err => {
                    outcome.first_err.get_or_insert(e);
                    outcome.record_one(false);
                    return outcome;
                }
                Err(_) => outcome.record_one(false),
            }
            idx += 1;
            continue;
        };
        let hdr_len = h0.header_len();
        let first_payload_len = first.len().saturating_sub(hdr_len);
        // Only coalesce pure in-order data segments with no SYN/RST and a standard 20B header.
        let coalesceable_first = hdr_len == TCP_HEADER_MIN_LEN
            && first_payload_len > 0
            && (h0.flags & (TCP_FLAG_SYN | TCP_FLAG_RST | TCP_FLAG_FIN)) == 0;
        if !coalesceable_first || idx + 1 >= seg_count {
            match transmit_tcp_segment_opts_pinned(
                src_ip,
                dst_ip,
                first,
                net_ns_id,
                ttl,
                tx_device_pin,
            ) {
                Ok(()) => outcome.record_one(true),
                Err(TxError::QueueFull) if stop_on_queue_full => {
                    outcome.backpressured_from = Some(idx);
                    return outcome;
                }
                Err(e) if stop_on_first_err => {
                    outcome.first_err.get_or_insert(e);
                    outcome.record_one(false);
                    return outcome;
                }
                Err(_) => outcome.record_one(false),
            }
            idx += 1;
            continue;
        }

        let mut end = idx + 1;
        let mut combined_l4_len = first.len();
        let mut expected_seq = h0.seq_num.wrapping_add(first_payload_len as u32);
        let mut final_flags = h0.flags;
        while end < seg_count {
            let seg = seg_at(end);
            let Ok(hi) = parse_tcp_header(seg) else {
                break;
            };
            let hi_hdr_len = hi.header_len();
            let hi_pay_len = seg.len().saturating_sub(hi_hdr_len);
            if hi_hdr_len != TCP_HEADER_MIN_LEN
                || hi_pay_len == 0
                || hi.src_port != h0.src_port
                || hi.dst_port != h0.dst_port
                || hi.ack_num != h0.ack_num
                || hi.window != h0.window
                || hi.seq_num != expected_seq
                || (hi.flags & (TCP_FLAG_SYN | TCP_FLAG_RST)) != 0
                || combined_l4_len + hi_pay_len > max_gso_l4
            {
                break;
            }
            combined_l4_len += hi_pay_len;
            expected_seq = expected_seq.wrapping_add(hi_pay_len as u32);
            final_flags |= hi.flags & (crate::tcp::TCP_FLAG_PSH | TCP_FLAG_FIN);
            end += 1;
            if (hi.flags & TCP_FLAG_FIN) != 0 {
                break;
            }
        }

        if end == idx + 1 {
            match transmit_tcp_segment_opts_pinned(
                src_ip,
                dst_ip,
                first,
                net_ns_id,
                ttl,
                tx_device_pin,
            ) {
                Ok(()) => outcome.record_one(true),
                Err(TxError::QueueFull) if stop_on_queue_full => {
                    outcome.backpressured_from = Some(idx);
                    return outcome;
                }
                Err(e) if stop_on_first_err => {
                    outcome.first_err.get_or_insert(e);
                    outcome.record_one(false);
                    return outcome;
                }
                Err(_) => outcome.record_one(false),
            }
            idx += 1;
            continue;
        }

        // Build one admitted GSO super-segment containing `idx..end`.
        let Ok(mut super_seg) = WirePacket::try_zeroed(combined_l4_len) else {
            for k in idx..end {
                if !paced_owner_is_live(owner) {
                    outcome.abort_stale_owner(seg_count - k);
                    return outcome;
                }
                match transmit_tcp_segment_opts_pinned(
                    src_ip,
                    dst_ip,
                    seg_at(k),
                    net_ns_id,
                    ttl,
                    tx_device_pin,
                ) {
                    Ok(()) => outcome.record_one(true),
                    Err(TxError::QueueFull) if stop_on_queue_full => {
                        outcome.backpressured_from = Some(k);
                        return outcome;
                    }
                    Err(e) if stop_on_first_err => {
                        outcome.first_err.get_or_insert(e);
                        outcome.record_one(false);
                        return outcome;
                    }
                    Err(_) => outcome.record_one(false),
                }
            }
            idx = end;
            continue;
        };
        {
            let dst_buf = super_seg.as_mut_slice();
            dst_buf[..TCP_HEADER_MIN_LEN].copy_from_slice(&first[..TCP_HEADER_MIN_LEN]);
            dst_buf[13] = final_flags;
            dst_buf[16] = 0;
            dst_buf[17] = 0;
            let mut off = TCP_HEADER_MIN_LEN;
            for k in idx..end {
                let p = &seg_at(k)[TCP_HEADER_MIN_LEN..];
                dst_buf[off..off + p.len()].copy_from_slice(p);
                off += p.len();
            }
        }
        if !paced_owner_is_live(owner) {
            outcome.abort_stale_owner(seg_count - idx);
            return outcome;
        }
        match build_frame_and_transmit_with_gso_tos_if_pinned_inner(
            Ipv4Proto::Tcp,
            src_ip,
            dst_ip,
            super_seg.as_slice(),
            net_ns_id,
            None,
            ttl,
            0,
            Some(effective_mss),
            None,
            tx_device_pin,
            allow_sw_gso,
        ) {
            Ok(()) => outcome.record_range(end - idx, true),
            Err(TxError::QueueFull) if stop_on_queue_full => {
                outcome.backpressured_from = Some(idx);
                return outcome;
            }
            Err(TxError::InvalidBuffer) => {
                // Fall back to transmitting the individual MSS segments if the coalesced
                // frame cannot fit in the outgoing buffer or link MTU.
                for k in idx..end {
                    if !paced_owner_is_live(owner) {
                        outcome.abort_stale_owner(seg_count - k);
                        return outcome;
                    }
                    match transmit_tcp_segment_opts_pinned(
                        src_ip,
                        dst_ip,
                        seg_at(k),
                        net_ns_id,
                        ttl,
                        tx_device_pin,
                    ) {
                        Ok(()) => outcome.record_one(true),
                        Err(TxError::QueueFull) if stop_on_queue_full => {
                            outcome.backpressured_from = Some(k);
                            return outcome;
                        }
                        Err(e) if stop_on_first_err => {
                            outcome.first_err.get_or_insert(e);
                            outcome.record_one(false);
                            return outcome;
                        }
                        Err(_) => outcome.record_one(false),
                    }
                }
            }
            Err(e) if stop_on_first_err => {
                outcome.first_err.get_or_insert(e);
                outcome.record_range(end - idx, false);
                return outcome;
            }
            Err(_) => outcome.record_range(end - idx, false),
        }
        idx = end;
    }
    outcome
}

#[allow(clippy::too_many_arguments)]
fn transmit_tcp_batch_opts_pinned(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segments: &[WirePacket],
    mss: u16,
    net_ns_id: u64,
    ttl: u8,
    tx_device_pin: Option<(u32, u64)>,
    owner: PacedOwnerGen,
) -> Result<(), TxError> {
    let outcome = transmit_tcp_batch_opts_pinned_tracked(
        src_ip,
        dst_ip,
        segments.len(),
        |i| segments[i].as_slice(),
        mss,
        net_ns_id,
        ttl,
        tx_device_pin,
        false,
        owner.is_some(),
        true,
        owner,
    );
    if outcome.owner_aborted {
        return Err(TxError::LinkDown);
    }
    if let Some(err) = outcome.first_err {
        return Err(err);
    }
    Ok(())
}

/// Check whether an IPv4 TCP segment to `dst_ip` in `net_ns_id` with
/// `pacing_rate_bps` routes through the off-box `sch_fq` pacing qdisc.
pub(crate) fn is_paced_offbox_v4(net_ns_id: u64, dst_ip: Ipv4Addr, pacing_rate_bps: u64) -> bool {
    if pacing_rate_bps == 0
        || dst_ip.is_loopback()
        || is_local_virtual_ip(net_ns_id, dst_ip)
        || tx_net_config(net_ns_id)
            .ok()
            .is_some_and(|cfg| next_hop(dst_ip, &cfg) == NextHop::Local)
        || matches!(
            route_lookup_v4_for_ns(
                net_ns_id,
                dst_ip,
                tx_net_config(net_ns_id).ok().map(|c| c.our_ip),
            ),
            Some(
                crate::route::RouteLookupV4::OnLink { ifindex }
                    | crate::route::RouteLookupV4::Gateway { ifindex, .. },
            ) if crate::is_virtual_ifindex(ifindex)
        )
    {
        return false;
    }
    true
}

/// Pre-resolved off-box pacing source address and authorized TX device pin
/// acquired BEFORE `sock.tcp` so `tcp_send_paced` can enqueue into the leaf
/// `FQ_TX_QDISC` lock without lock inversion.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PacedTxPrep {
    pub effective_src: Ipv4Addr,
    pub tx_device_pin: Option<(u32, u64)>,
}

/// Prepare off-box pacing TX metadata and authorized device pin prior to
/// acquiring `sock.tcp`.
pub(crate) fn prepare_paced_tx_v4(
    net_ns_id: u64,
    src_ip: Option<Ipv4Addr>,
    _dst_ip: Ipv4Addr,
) -> Result<PacedTxPrep, TxError> {
    let cfg = tx_net_config(net_ns_id)?;
    let dev_auth = resolve_authorized_tx_device_for_src_mac(
        net_ns_id,
        (cfg.our_mac != EthAddr::ZERO).then_some(cfg.our_mac.0),
    )?;
    let tx_device_pin = Some(dev_auth.device_pin());
    drop(dev_auth);
    let effective_src = src_ip.unwrap_or(cfg.our_ip);
    Ok(PacedTxPrep {
        effective_src,
        tx_device_pin,
    })
}

/// Compute the effective GSO MSS for a coalesced FQ batch, honoring the
/// connection's requested `seg_mss` while clamping to the current interface MTU
/// and `TCP_ETHERNET_MSS`.
#[inline]
fn effective_fq_batch_mss(seg_mss: u16, eth0_mtu: usize) -> u16 {
    let mtu_mss = eth0_mtu
        .saturating_sub(IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN)
        .min(usize::from(crate::tcp::TCP_ETHERNET_MSS)) as u16;
    if seg_mss > 0 {
        seg_mss.min(mtu_mss)
    } else {
        mtu_mss
    }
}

/// Pure decision predicate for whether an admission failure on `FQ_TX_QDISC`
/// may safely fall back to direct unpaced TX without overtaking queued or
/// actively flushing segments of the same flow.
#[inline]
fn should_fallback_direct_tx(
    err: crate::qdisc::FqEnqueueError,
    has_live_or_inflight: bool,
) -> bool {
    matches!(
        err,
        crate::qdisc::FqEnqueueError::FlowTableFull
            | crate::qdisc::FqEnqueueError::GlobalLimit
            | crate::qdisc::FqEnqueueError::NoMemory
    ) && !has_live_or_inflight
}

/// Batch key for paced TCP TX coalescing. Includes `slot_idx` (per-flow identity)
/// so distinct TCP flows sharing identical IP/TTL/MSS/device-pin never share a
/// batch and per-flow conntrack `QueueFull` contention cannot defer sibling flows.
type FqBatchKey = (
    u32,
    Option<Ipv4Addr>,
    Ipv4Addr,
    u64,
    u8,
    u16,
    Option<(u32, u64)>,
);

/// Production decision predicate for whether an incoming `FqInflightItem` should
/// receive backpressure deferral when a preceding batch flush returned `QueueFull`.
/// Only segments belonging to the same backpressured flow (`slot_idx`) are deferred;
/// unrelated sibling flows (even on the same device) roll back with zero delay.
#[inline]
fn should_defer_fq_single_requeue(
    requeued_batch: &[crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>],
    incoming: &crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>,
) -> bool {
    requeued_batch
        .iter()
        .any(|r| r.slot_idx == incoming.slot_idx)
}

/// Flush accumulated FQ in-flight batch items through `send_batch` (multi-packet)
/// or `send_single` (single-packet), populating inline stack `settled` tokens
/// and moving any backpressured suffix by ownership with zero extra allocation.
fn flush_fq_batch_with_sender<FB, FS>(
    key: &mut Option<FqBatchKey>,
    items: &mut mm::AdmittedVec<crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>>,
    send_batch: FB,
    send_single: FS,
) -> crate::qdisc::FqDrainStepOutcome
where
    FB: FnOnce(
        FqBatchKey,
        &[crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>],
    ) -> BatchTxOutcome,
    FS: FnOnce(
        FqBatchKey,
        &crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>,
    ) -> Result<(), TxError>,
{
    let mut step = crate::qdisc::FqDrainStepOutcome::ok();
    let Some(batch_key) = key.take() else {
        return step;
    };
    if items.len() >= 2 {
        let outcome = send_batch(batch_key, items.as_slice());
        let settled_count = outcome
            .backpressured_from
            .unwrap_or(items.len())
            .min(items.len());
        for i in 0..settled_count {
            let tok = &items.as_slice()[i];
            let ok = i < outcome.settled_len && outcome.settled_ok[i];
            step.push_settled(
                tok.slot_idx,
                tok.net_ns_id,
                ok,
                tok.next_pkt_time_ns,
                crate::qdisc::fq_segment_wake_info(&tok.item.payload),
            );
        }
        if let Some(first_unsent) = outcome.backpressured_from {
            step.backpressured = true;
            for _ in 0..first_unsent.min(items.len()) {
                let _ = items.remove(0);
            }
            core::mem::swap(&mut step.requeue, items);
        } else {
            items.clear();
        }
    } else if items.len() == 1 {
        let first = &items.as_slice()[0];
        let slot_idx = first.slot_idx;
        let net_ns_id = first.net_ns_id;
        let next_pkt_time_ns = first.next_pkt_time_ns;
        let wake_info = crate::qdisc::fq_segment_wake_info(&first.item.payload);
        match send_single(batch_key, first) {
            Ok(()) => {
                step.push_settled(slot_idx, net_ns_id, true, next_pkt_time_ns, wake_info);
                items.clear();
            }
            Err(TxError::QueueFull) => {
                step.backpressured = true;
                core::mem::swap(&mut step.requeue, items);
            }
            Err(_) => {
                step.push_settled(slot_idx, net_ns_id, false, 0, wake_info);
                items.clear();
            }
        }
    }
    step
}

/// Drain up to `budget` ready paced TCP segments from the global `sch_fq` qdisc
/// whose EDT (`edt_ns <= now_ns`) has matured, batching contiguous same-destination
/// ready segments through `transmit_tcp_batch_opts_pinned_tracked` so atomic
/// hardware TSO4 remains active for ready bursts while honoring per-segment
/// EDT, effective connection MSS, device-pin ownership boundaries, retryable
/// TX ring backpressure (`TxError::QueueFull`), live connection-generation
/// revalidation, and writer/horizon-waiter wakeups outside the qdisc lock.
pub fn drain_paced_tx_queue(now_ns: u64, budget: usize) -> usize {
    let mut batch_key: Option<FqBatchKey> = None;
    let mut batch_items: mm::AdmittedVec<
        crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>,
    > = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
    let flush_batch = |key: &mut Option<FqBatchKey>,
                       items: &mut mm::AdmittedVec<
        crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>,
    >|
     -> crate::qdisc::FqDrainStepOutcome {
        flush_fq_batch_with_sender(
            key,
            items,
            |(_slot_idx, src_ip, dst_ip, net_ns_id, ttl, seg_mss, tx_device_pin), slice| {
                let owner: PacedOwnerGen = slice[0]
                    .item
                    .payload
                    .sock_id
                    .map(|sid| (sid, slice[0].item.payload.conn_gen));
                let batch_mss = effective_fq_batch_mss(
                    seg_mss,
                    crate::socket::netns_eth0_mtu(net_ns_id) as usize,
                );
                transmit_tcp_batch_opts_pinned_tracked(
                    src_ip,
                    dst_ip,
                    slice.len(),
                    |i| slice[i].item.payload.segment.as_slice(),
                    batch_mss,
                    net_ns_id,
                    ttl,
                    tx_device_pin,
                    true,
                    false,
                    false,
                    owner,
                )
            },
            |(_slot_idx, src_ip, dst_ip, net_ns_id, ttl, _seg_mss, tx_device_pin), first| {
                let owner: PacedOwnerGen = first
                    .item
                    .payload
                    .sock_id
                    .map(|sid| (sid, first.item.payload.conn_gen));
                if !paced_owner_is_live(owner) {
                    return Err(TxError::LinkDown);
                }
                transmit_tcp_segment_opts_pinned(
                    src_ip,
                    dst_ip,
                    first.item.payload.segment.as_slice(),
                    net_ns_id,
                    ttl,
                    tx_device_pin,
                )
            },
        )
    };

    // Drain in chunks of at most 32 packets. `fq_drain_ready_tcp_v4_with_backpressure_wakes`
    // records `sock_id` strictly for actually settled tokens (each permanently
    // consuming 1 unit of `chunk`), so the 32-slot wakeup array can never
    // overflow even across zero-delay speculative rollbacks, and rolled-back
    // sockets receive no spurious wakeups.
    let mut remaining = budget;
    let mut total_drained = 0usize;
    let settle_now_ms = now_ns / 1_000_000;
    while remaining > 0 {
        let chunk = remaining.min(32);
        let mut wake_socks: [crate::qdisc::FqSettledWake; 32] = [(0, 0, None); 32];
        let mut wake_count = 0usize;
        let chunk_drained = crate::qdisc::fq_drain_ready_tcp_v4_with_backpressure_wakes(
            now_ns,
            chunk,
            &mut wake_socks,
            &mut wake_count,
            |ev| match ev {
                Some(item) => {
                    // Reject packets belonging to a connection generation that was
                    // terminally aborted / reset before this drain submitted them.
                    let owner: PacedOwnerGen = item
                        .item
                        .payload
                        .sock_id
                        .map(|sid| (sid, item.item.payload.conn_gen));
                    if !paced_owner_is_live(owner) {
                        return crate::qdisc::FqDrainStepOutcome::settled_drop(&item);
                    }
                    let key = (
                        item.slot_idx,
                        item.item.payload.src_ip,
                        item.item.payload.dst_ip,
                        item.item.payload.net_ns_id,
                        item.item.payload.ttl,
                        item.item.payload.mss,
                        item.item.payload.tx_device_pin,
                    );
                    let mut step = crate::qdisc::FqDrainStepOutcome::ok();
                    if batch_key != Some(key) {
                        step = flush_batch(&mut batch_key, &mut batch_items);
                        if step.backpressured {
                            let defer =
                                should_defer_fq_single_requeue(step.requeue.as_slice(), &item);
                            step.single_requeue = Some((item, defer));
                            return step;
                        }
                        batch_key = Some(key);
                    }
                    if batch_items.try_reserve(1).is_ok() {
                        let _ = batch_items.try_push(item);
                        if batch_items.len() >= crate::qdisc::FQ_MAX_COALESCE_BATCH {
                            return flush_batch(&mut batch_key, &mut batch_items);
                        }
                        return step;
                    }
                    // Memory pressure on scratch batch: flush any accumulated same-key
                    // segments then transmit directly after revalidating live owner gen.
                    if !batch_items.is_empty() {
                        let mut flush_step = flush_batch(&mut batch_key, &mut batch_items);
                        if flush_step.backpressured {
                            let defer = should_defer_fq_single_requeue(
                                flush_step.requeue.as_slice(),
                                &item,
                            );
                            flush_step.single_requeue = Some((item, defer));
                            return flush_step;
                        }
                        for &(slot_idx, net_ns_id, ok_sent, next_pkt_time_ns, wake_info) in
                            &flush_step.settled[..flush_step.settled_len]
                        {
                            step.push_settled(
                                slot_idx,
                                net_ns_id,
                                ok_sent,
                                next_pkt_time_ns,
                                wake_info,
                            );
                        }
                    }
                    let item_wake = crate::qdisc::fq_segment_wake_info(&item.item.payload);
                    if !paced_owner_is_live(owner) {
                        step.push_settled(item.slot_idx, item.net_ns_id, false, 0, item_wake);
                        return step;
                    }
                    match transmit_tcp_segment_opts_pinned(
                        item.item.payload.src_ip,
                        item.item.payload.dst_ip,
                        item.item.payload.segment.as_slice(),
                        item.item.payload.net_ns_id,
                        item.item.payload.ttl,
                        item.item.payload.tx_device_pin,
                    ) {
                        Ok(()) => step.push_settled(
                            item.slot_idx,
                            item.net_ns_id,
                            true,
                            item.next_pkt_time_ns,
                            item_wake,
                        ),
                        Err(TxError::QueueFull) => {
                            step.backpressured = true;
                            step.single_requeue = Some((item, true));
                        }
                        Err(_) => {
                            step.push_settled(item.slot_idx, item.net_ns_id, false, 0, item_wake)
                        }
                    }
                    step
                }
                None => flush_batch(&mut batch_key, &mut batch_items),
            },
        );
        // Clear `paced_pending` per settled segment and deduplicate writer wakeups
        // strictly outside `FQ_TX_QDISC.lock()`.
        let sock_tbl = crate::socket::socket_table();
        for &(sid, conn_gen, seq) in &wake_socks[..wake_count] {
            sock_tbl.mark_tcp_paced_dispatched_by_id(sid, conn_gen, seq, settle_now_ms);
        }
        for i in 0..wake_count {
            let sid = wake_socks[i].0;
            if !wake_socks[..i].iter().any(|&(prev, _, _)| prev == sid) {
                sock_tbl.wake_tcp_writable_by_id(sid);
            }
        }
        total_drained = total_drained.saturating_add(chunk_drained);
        if chunk_drained < chunk {
            break;
        }
        remaining -= chunk_drained;
    }

    // Wake any sockets blocked on `horizon_ns` admission deadlines that have now
    // matured (even when `total_packets == 0` and no packet was dequeued).
    loop {
        let mut wake_socks = [0u64; 32];
        let (count, has_more) =
            crate::qdisc::fq_drain_due_horizon_waiters_v4(now_ns, &mut wake_socks);
        for i in 0..count {
            let sid = wake_socks[i];
            if !wake_socks[..i].contains(&sid) {
                crate::socket::socket_table().wake_tcp_writable_by_id(sid);
            }
        }
        if !has_more || count == 0 {
            break;
        }
    }

    total_drained
}

/// Transmit a batch of serialized TCP segments with BBR/CUBIC `sch_fq` EDT pacing
/// on off-box `eth0` routes. Loopback, local, and virtual-interface routes transmit
/// directly; unpaced (`pacing_rate_bps == 0`) off-box batches transmit directly
/// unless any segment's flow currently has queued/cooling or actively flushing FQ
/// state (preserving per-flow ordering and pacing debt across rate transitions).
///
/// `owner` binds socket-owned segments to `(sock_id, conn_gen)` (with nonzero
/// `conn_gen`) so connection-generation purge and drain revalidation protect
/// every enqueued segment; `None` is reserved for unowned compatibility calls
/// (`conn_gen == 0`). When a segment falls back to direct unpaced TX or is
/// rejected by the qdisc, already-accepted prefix segments remain transmitted/
/// queued and the first error is propagated.
#[allow(clippy::too_many_arguments)]
pub fn transmit_tcp_batch_paced_for_socket(
    owner: Option<(u64, u64)>,
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segments: mm::AdmittedVec<WirePacket>,
    mss: u16,
    pacing_rate_bps: u64,
    now_ns: u64,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    if segments.is_empty() {
        return Ok(());
    }
    let (sock_id, conn_gen) = match owner {
        Some((_, 0)) => return Err(TxError::InvalidBuffer),
        Some((sid, gen)) => {
            if !paced_owner_is_live(Some((sid, gen))) {
                return Err(TxError::LinkDown);
            }
            (Some(sid), gen)
        }
        None => (None, 0),
    };
    let is_local_or_virtual_route = !is_paced_offbox_v4(net_ns_id, dst_ip, 1);
    if is_local_or_virtual_route
        || (pacing_rate_bps == 0 && !crate::qdisc::fq_needs_zero_rate_check())
    {
        return transmit_tcp_batch_opts_pinned(
            src_ip,
            dst_ip,
            segments.as_slice(),
            mss,
            net_ns_id,
            ttl,
            None,
            owner,
        );
    }
    let cfg = tx_net_config(net_ns_id)?;
    let effective_src = src_ip.unwrap_or(cfg.our_ip);
    if pacing_rate_bps == 0 {
        let mut any_live_or_inflight = false;
        for seg in segments.as_slice() {
            let flow_hash = tcp_v4_flow_hash(net_ns_id, effective_src, dst_ip, seg.as_slice());
            if crate::qdisc::fq_has_live_or_inflight_flow_v4_gen(net_ns_id, flow_hash, conn_gen) {
                any_live_or_inflight = true;
                break;
            }
        }
        if !any_live_or_inflight {
            return transmit_tcp_batch_opts_pinned(
                src_ip,
                dst_ip,
                segments.as_slice(),
                mss,
                net_ns_id,
                ttl,
                None,
                owner,
            );
        }
    }
    let dev_auth = resolve_authorized_tx_device_for_src_mac(
        net_ns_id,
        (cfg.our_mac != EthAddr::ZERO).then_some(cfg.our_mac.0),
    )?;
    let tx_device_pin = Some(dev_auth.device_pin());
    drop(dev_auth);
    let mut accepted = 0usize;
    let mut first_err: Option<TxError> = None;
    for seg in segments {
        if !paced_owner_is_live(owner) {
            first_err = Some(TxError::LinkDown);
            break;
        }
        let flow_hash = tcp_v4_flow_hash(net_ns_id, effective_src, dst_ip, seg.as_slice());
        let item = crate::qdisc::FqTxTcpSegment {
            sock_id,
            conn_gen,
            src_ip,
            dst_ip,
            net_ns_id,
            ttl,
            mss,
            tx_device_pin,
            segment: seg,
        };
        match crate::qdisc::fq_enqueue_tcp_v4(flow_hash, item, pacing_rate_bps, now_ns) {
            Ok(_) => {
                accepted = accepted.saturating_add(1);
            }
            Err((err, rejected)) => {
                // Fall back to direct unpaced TX when the shared qdisc flow table or
                // global packet pool is saturated / under memory pressure AND this
                // flow has no queued/flushing packets that direct TX would overtake.
                if should_fallback_direct_tx(
                    err,
                    crate::qdisc::fq_has_live_or_inflight_flow_v4_gen(
                        net_ns_id, flow_hash, conn_gen,
                    ),
                ) {
                    if !paced_owner_is_live(owner) {
                        first_err = Some(TxError::LinkDown);
                        break;
                    }
                    if let Err(fb_err) = transmit_tcp_segment_opts_pinned(
                        rejected.src_ip,
                        rejected.dst_ip,
                        rejected.segment.as_slice(),
                        rejected.net_ns_id,
                        rejected.ttl,
                        rejected.tx_device_pin,
                    ) {
                        first_err = Some(fb_err);
                        break;
                    }
                } else {
                    first_err = Some(match err {
                        crate::qdisc::FqEnqueueError::DeviceStale => TxError::FirewallDenied,
                        crate::qdisc::FqEnqueueError::ConnectionPurged => TxError::LinkDown,
                        _ => TxError::QueueFull,
                    });
                    break;
                }
            }
        }
    }
    if accepted > 0 {
        let _ = drain_paced_tx_queue(now_ns, accepted.max(16));
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Transmit a batch of serialized TCP segments with BBR/CUBIC `sch_fq` EDT pacing
/// on off-box `eth0` routes, falling back to `transmit_tcp_batch_opts` for loopback,
/// local, virtual-interface, or unpaced (`pacing_rate_bps == 0`) traffic.
#[allow(clippy::too_many_arguments)]
pub fn transmit_tcp_batch_paced_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segments: mm::AdmittedVec<WirePacket>,
    mss: u16,
    pacing_rate_bps: u64,
    now_ns: u64,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    transmit_tcp_batch_paced_for_socket(
        None,
        src_ip,
        dst_ip,
        segments,
        mss,
        pacing_rate_bps,
        now_ns,
        net_ns_id,
        ttl,
    )
}

/// Transmit a serialized TCP segment paced through the `sch_fq` Fair Queueing
/// EDT pacing qdisc using `pacing_rate_bps` (computed from BBR or CUBIC).
///
/// Loopback, local, and virtual-interface routes transmit immediately; unpaced
/// (`pacing_rate_bps == 0`) off-box segments transmit immediately unless the
/// flow currently holds queued/cooling or actively flushing FQ state (in which
/// case they pass through FQ to preserve per-flow ordering and pacing debt).
/// Paced off-box segments are stamped with an EDT and ready packets are drained.
pub fn transmit_tcp_paced_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segment: WirePacket,
    pacing_rate_bps: u64,
    now_ns: u64,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    let is_local_or_virtual_route = !is_paced_offbox_v4(net_ns_id, dst_ip, 1);
    if is_local_or_virtual_route
        || (pacing_rate_bps == 0 && !crate::qdisc::fq_needs_zero_rate_check())
    {
        return transmit_tcp_segment_opts(src_ip, dst_ip, segment.as_slice(), net_ns_id, ttl);
    }
    let cfg = tx_net_config(net_ns_id)?;
    let effective_src = src_ip.unwrap_or(cfg.our_ip);
    let flow_hash = tcp_v4_flow_hash(net_ns_id, effective_src, dst_ip, segment.as_slice());
    if pacing_rate_bps == 0 && !crate::qdisc::fq_has_live_or_inflight_flow_v4(net_ns_id, flow_hash)
    {
        return transmit_tcp_segment_opts(src_ip, dst_ip, segment.as_slice(), net_ns_id, ttl);
    }
    let dev_auth = resolve_authorized_tx_device_for_src_mac(
        net_ns_id,
        (cfg.our_mac != EthAddr::ZERO).then_some(cfg.our_mac.0),
    )?;
    let tx_device_pin = Some(dev_auth.device_pin());
    drop(dev_auth);
    let item = crate::qdisc::FqTxTcpSegment {
        sock_id: None,
        conn_gen: 0,
        src_ip,
        dst_ip,
        net_ns_id,
        ttl,
        mss: 0,
        tx_device_pin,
        segment,
    };
    match crate::qdisc::fq_enqueue_tcp_v4(flow_hash, item, pacing_rate_bps, now_ns) {
        Ok(_) => {
            let _ = drain_paced_tx_queue(now_ns, 16);
            Ok(())
        }
        Err((err, rejected)) => {
            // Preserve forward progress under qdisc flow-table/global/memory pressure
            // by falling back to direct unpaced transmission when this flow has no
            // queued/flushing packets, while honoring per-flow limit / horizon drops.
            if should_fallback_direct_tx(
                err,
                crate::qdisc::fq_has_live_or_inflight_flow_v4(net_ns_id, flow_hash),
            ) {
                transmit_tcp_segment_opts_pinned(
                    rejected.src_ip,
                    rejected.dst_ip,
                    rejected.segment.as_slice(),
                    rejected.net_ns_id,
                    rejected.ttl,
                    rejected.tx_device_pin,
                )
            } else if err == crate::qdisc::FqEnqueueError::DeviceStale {
                Err(TxError::FirewallDenied)
            } else if err == crate::qdisc::FqEnqueueError::ConnectionPurged {
                Err(TxError::LinkDown)
            } else {
                Err(TxError::QueueFull)
            }
        }
    }
}

/// Transmit a serialized TCP segment with explicit source IP hint and IPv4 TTL.
pub fn transmit_tcp_segment_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segment: &[u8],
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    build_frame_and_transmit_opts(
        Ipv4Proto::Tcp,
        src_ip,
        dst_ip,
        segment,
        net_ns_id,
        None,
        ttl,
    )
}

/// Transmit the exact initial active-open SYN and publish SYN-SENT only after
/// the device accepts it. The private binding keeps a close/stale socket from
/// queueing a control packet whose TCB can no longer commit.
pub fn transmit_tcp_connect(result: TcpConnectResult, net_ns_id: u64) -> Result<(), TxError> {
    transmit_tcp_connect_opts(result, net_ns_id, crate::socket::DEFAULT_IP_TTL)
}

/// Transmit the initial active-open SYN with an explicit IPv4 TTL.
pub fn transmit_tcp_connect_opts(
    result: TcpConnectResult,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    let src_ip = (!result.src_ip.is_unspecified()).then_some(result.src_ip);
    let dst_ip = result.dst_ip;
    let segment = result.segment;
    let binding = result.egress_binding;
    build_frame_and_transmit_opts(
        Ipv4Proto::Tcp,
        src_ip,
        dst_ip,
        &segment,
        net_ns_id,
        Some(binding),
        ttl,
    )
}

/// Transmit a serialized TCP segment bound to a `TcpReplyBinding` so its commit
/// callback fires strictly when the frame reaches the device queue (including
/// after ARP resolution) and auto-cancels if the socket closes or changes state.
pub(crate) fn transmit_tcp_segment_bound(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    segment: &[u8],
    net_ns_id: u64,
    binding: TcpReplyBinding,
    ttl: u8,
) -> Result<(), TxError> {
    build_frame_and_transmit_opts(
        Ipv4Proto::Tcp,
        src_ip,
        dst_ip,
        segment,
        net_ns_id,
        Some(binding),
        ttl,
    )
}

/// Transmit a serialized UDP datagram (without IP/Ethernet headers).
///
/// The datagram should be a complete UDP header + payload as built by
/// the socket layer's send_to_udp().
///
/// # Arguments
/// * `dst_ip` - Destination IP address
/// * `datagram` - Complete UDP datagram (header + payload)
///
/// # Returns
/// * `Ok(())` on successful transmission
/// * `Err(TxError)` on failure
pub fn transmit_udp_datagram(
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
) -> Result<(), TxError> {
    build_frame_and_transmit(Ipv4Proto::Udp, dst_ip, datagram, net_ns_id, None)
}

/// Transmit a serialized UDP datagram with explicit source IP hint and IPv4 TTL.
pub fn transmit_udp_datagram_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    transmit_udp_datagram_tos_opts(src_ip, dst_ip, datagram, net_ns_id, ttl, 0)
}

/// Transmit a serialized UDP datagram with explicit source IP hint, IPv4 TTL, and DSCP/ECN (`IP_TOS`).
pub fn transmit_udp_datagram_tos_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
) -> Result<(), TxError> {
    transmit_udp_datagram_tos_opts_if(src_ip, dst_ip, datagram, net_ns_id, ttl, dscp_ecn, None)
}

/// Transmit a serialized UDP datagram with explicit source IP hint, IPv4 TTL, DSCP/ECN (`IP_TOS`),
/// and optional `IP_PKTINFO` egress interface override (`out_ifindex`).
#[allow(clippy::too_many_arguments)]
pub fn transmit_udp_datagram_tos_opts_if(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
    out_ifindex: Option<u32>,
) -> Result<(), TxError> {
    build_frame_and_transmit_with_gso_tos_if(
        Ipv4Proto::Udp,
        src_ip,
        dst_ip,
        datagram,
        net_ns_id,
        None,
        ttl,
        dscp_ecn,
        None,
        out_ifindex,
    )
}

/// Split a serialized UDPv4 datagram (`header + payload`) into separate datagrams
/// of at most `gso_size` payload bytes each and send each through standard
/// `transmit_udp_datagram_tos_opts_if` (preserving datagram boundaries on loopback,
/// virtual links, and cold-ARP neighbor resolution).
#[allow(clippy::too_many_arguments)]
fn segment_and_transmit_udp_v4_datagrams(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    gso_size: u16,
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
    out_ifindex: Option<u32>,
) -> Result<(), TxError> {
    if datagram.len() < crate::udp::UDP_HEADER_LEN {
        return Err(TxError::InvalidBuffer);
    }
    let src_port = u16::from_be_bytes([datagram[0], datagram[1]]);
    let dst_port = u16::from_be_bytes([datagram[2], datagram[3]]);
    let payload = &datagram[crate::udp::UDP_HEADER_LEN..];
    let mss = usize::from(gso_size);
    if payload.len() <= mss {
        return transmit_udp_datagram_tos_opts_if(
            src_ip,
            dst_ip,
            datagram,
            net_ns_id,
            ttl,
            dscp_ecn,
            out_ifindex,
        );
    }
    if payload.len().div_ceil(mss) > crate::gso_gro::UDP_GSO_MAX_SEGS {
        return Err(TxError::InvalidBuffer);
    }
    let eff_src = src_ip.unwrap_or_else(|| {
        if dst_ip.is_loopback() {
            Ipv4Addr::LOCALHOST
        } else {
            tx_net_config(net_ns_id)
                .map(|c| c.our_ip)
                .unwrap_or(Ipv4Addr::UNSPECIFIED)
        }
    });
    let mut offset = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let seg_len = crate::udp::UDP_HEADER_LEN + chunk_len;
        let mut seg = WirePacket::try_zeroed(seg_len).map_err(|_| TxError::NoMemory)?;
        let buf = seg.as_mut_slice();
        buf[0..2].copy_from_slice(&src_port.to_be_bytes());
        buf[2..4].copy_from_slice(&dst_port.to_be_bytes());
        buf[4..6].copy_from_slice(&(seg_len as u16).to_be_bytes());
        buf[6] = 0;
        buf[7] = 0;
        buf[crate::udp::UDP_HEADER_LEN..].copy_from_slice(&payload[offset..offset + chunk_len]);
        let raw_csum = crate::udp::compute_udp_checksum(eff_src, dst_ip, buf);
        let csum = if raw_csum == 0 { 0xffff } else { raw_csum };
        buf[6..8].copy_from_slice(&csum.to_be_bytes());
        match transmit_udp_datagram_tos_opts_if(
            src_ip,
            dst_ip,
            buf,
            net_ns_id,
            ttl,
            dscp_ecn,
            out_ifindex,
        ) {
            Ok(()) => {}
            Err(TxError::QueueFull) if offset > 0 => return Err(TxError::NoBuffers),
            Err(err) => return Err(err),
        }
        offset += chunk_len;
    }
    Ok(())
}

/// Transmit a serialized UDP datagram segmented with software UDPv4 GSO (`UDP_SEGMENT`)
/// into datagrams of at most `gso_size` payload bytes each.
///
/// Preserves per-segment UDP datagram boundaries across loopback, virtual-link
/// (`veth`/`bridge`/`tap`), and cold-ARP neighbor-resolution paths as well as
/// `eth0` TX offload dispatch.
pub fn transmit_udp_datagram_gso_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    gso_size: u16,
    net_ns_id: u64,
    ttl: u8,
) -> Result<(), TxError> {
    transmit_udp_datagram_gso_tos_opts_if(
        src_ip, dst_ip, datagram, gso_size, net_ns_id, ttl, 0, None,
    )
}

/// Transmit a serialized UDP datagram with GSO segmentation, explicit TTL, and DSCP/ECN (`IP_TOS`).
pub fn transmit_udp_datagram_gso_tos_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    gso_size: u16,
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
) -> Result<(), TxError> {
    transmit_udp_datagram_gso_tos_opts_if(
        src_ip, dst_ip, datagram, gso_size, net_ns_id, ttl, dscp_ecn, None,
    )
}

/// Transmit a serialized UDP datagram with GSO segmentation, explicit TTL, DSCP/ECN (`IP_TOS`),
/// and optional `IP_PKTINFO` egress interface override (`out_ifindex`).
#[allow(clippy::too_many_arguments)]
pub fn transmit_udp_datagram_gso_tos_opts_if(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    gso_size: u16,
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
    out_ifindex: Option<u32>,
) -> Result<(), TxError> {
    if gso_size == 0
        || datagram.len() <= crate::udp::UDP_HEADER_LEN.saturating_add(usize::from(gso_size))
    {
        return transmit_udp_datagram_tos_opts_if(
            src_ip,
            dst_ip,
            datagram,
            net_ns_id,
            ttl,
            dscp_ecn,
            out_ifindex,
        );
    }
    let forced_non_eth0 = out_ifindex.is_some_and(|i| i != 0 && i != crate::route::IFINDEX_ETH0);
    let forced_eth0 = out_ifindex == Some(crate::route::IFINDEX_ETH0);
    let bypasses_eth0_gso = forced_non_eth0
        || nft_has_active_hooks()
        || dst_ip.is_loopback()
        || (!forced_eth0 && is_local_virtual_ip(net_ns_id, dst_ip))
        || tx_net_config(net_ns_id)
            .ok()
            .is_some_and(|cfg| next_hop(dst_ip, &cfg) == NextHop::Local)
        || (!forced_eth0
            && matches!(
                route_lookup_v4_for_ns(
                    net_ns_id,
                    dst_ip,
                    tx_net_config(net_ns_id).ok().map(|c| c.our_ip),
                ),
                Some(
                    crate::route::RouteLookupV4::OnLink { ifindex }
                        | crate::route::RouteLookupV4::Gateway { ifindex, .. },
                ) if crate::is_virtual_ifindex(ifindex)
            ));
    if bypasses_eth0_gso {
        return segment_and_transmit_udp_v4_datagrams(
            src_ip,
            dst_ip,
            datagram,
            gso_size,
            net_ns_id,
            ttl,
            dscp_ecn,
            out_ifindex,
        );
    }
    let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
    if IPV4_HEADER_MIN_LEN + crate::udp::UDP_HEADER_LEN + usize::from(gso_size) > eth0_mtu {
        return Err(TxError::InvalidBuffer);
    }
    match build_frame_and_transmit_with_gso_tos_if(
        Ipv4Proto::Udp,
        src_ip,
        dst_ip,
        datagram,
        net_ns_id,
        None,
        ttl,
        dscp_ecn,
        Some(gso_size),
        out_ifindex,
    ) {
        Err(TxError::InvalidBuffer) => {
            // Cold-ARP on-link miss or oversized DMA frame: segment into ordinary
            // UDP datagrams so neighbor resolution parks and delivers each segment.
            segment_and_transmit_udp_v4_datagrams(
                src_ip,
                dst_ip,
                datagram,
                gso_size,
                net_ns_id,
                ttl,
                dscp_ecn,
                out_ifindex,
            )
        }
        other => other,
    }
}

/// Transmit a serialized UDP datagram to an IPv4 multicast group (`224.0.0.0/4`).
///
/// Honors `IP_MULTICAST_LOOP` (fanning out locally to every socket in `net_ns_id`
/// that joined `dst_ip`) and `IP_MULTICAST_TTL` (emitting on-wire via RFC 1112
/// multicast MAC `01:00:5e:xx:xx:xx` when `ttl > 0` and an interface is up).
pub fn transmit_udp_multicast_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
    mcast_loop: bool,
) -> Result<(), TxError> {
    transmit_udp_multicast_tos_opts(src_ip, dst_ip, datagram, net_ns_id, ttl, 0, mcast_loop)
}

/// Transmit a serialized UDP multicast datagram with explicit IPv4 TTL and DSCP/ECN (`IP_TOS`).
pub fn transmit_udp_multicast_tos_opts(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
    mcast_loop: bool,
) -> Result<(), TxError> {
    transmit_udp_multicast_tos_opts_if(
        src_ip, dst_ip, datagram, net_ns_id, ttl, dscp_ecn, mcast_loop, None,
    )
}

/// Transmit an IPv4 multicast UDP datagram with explicit DSCP/ECN and optional
/// egress interface index override (`IP_PKTINFO` `ipi_ifindex`).
#[allow(clippy::too_many_arguments)]
pub fn transmit_udp_multicast_tos_opts_if(
    src_ip: Option<Ipv4Addr>,
    dst_ip: Ipv4Addr,
    datagram: &[u8],
    net_ns_id: u64,
    ttl: u8,
    dscp_ecn: u8,
    mcast_loop: bool,
    out_ifindex_override: Option<u32>,
) -> Result<(), TxError> {
    if !dst_ip.is_multicast() {
        return Err(TxError::Unreachable);
    }
    let (udp_hdr, udp_payload) = parse_udp_header(datagram)
        .map(|h| (h, &datagram[UDP_HEADER_LEN..]))
        .map_err(|_| TxError::InvalidBuffer)?;
    if udp_hdr.length as usize != datagram.len() {
        return Err(TxError::InvalidBuffer);
    }
    let explicit_loopback_if = out_ifindex_override == Some(crate::route::IFINDEX_LO)
        || (out_ifindex_override.is_none() && src_ip.is_some_and(|ip| ip.is_loopback()));
    // Re-validate caller-supplied source IP against live local interface IPs in
    // `net_ns_id` to prevent unprivileged IPv4 source spoofing (and TOCTOU across
    // interface reconfiguration).
    if let Some(ip) = src_ip.filter(|ip| !ip.is_unspecified()) {
        let valid_local = ip.is_loopback()
            || tx_net_config(net_ns_id).is_ok_and(|cfg| cfg.our_ip == ip)
            || is_local_virtual_ip(net_ns_id, ip);
        if !valid_local {
            return Err(TxError::Unreachable);
        }
    }
    let resolved_src = src_ip.filter(|ip| !ip.is_unspecified()).unwrap_or_else(|| {
        let s = select_source_ip(None, dst_ip, net_ns_id);
        if s.is_unspecified() {
            Ipv4Addr::LOCALHOST
        } else {
            s
        }
    });
    // Validate any explicit interface selection up front.
    if let Some(ifidx) = out_ifindex_override.filter(|&i| i != 0) {
        if ifidx != crate::route::IFINDEX_LO && ifidx != crate::route::IFINDEX_ETH0 {
            if !crate::is_virtual_ifindex(ifidx)
                || resolve_virtual_egress_meta(net_ns_id, ifidx).is_none()
            {
                return Err(TxError::Unreachable);
            }
        }
    }
    // Resolve one authoritative outgoing multicast interface purely from
    // interface selection (`IP_PKTINFO.ipi_ifindex` / `IP_MULTICAST_IF`) or
    // default route, independent of `IP_MULTICAST_LOOP` and `ipi_spec_dst`.
    let mcast_out_ifindex = if explicit_loopback_if {
        crate::route::IFINDEX_LO
    } else if let Some(ifidx) = out_ifindex_override.filter(|&i| i != 0) {
        ifidx
    } else if crate::socket::netns_eth0_is_up(net_ns_id) {
        crate::route::IFINDEX_ETH0
    } else {
        crate::route::IFINDEX_LO
    };
    // For positive TTL, validate wire egress independently of `IP_MULTICAST_LOOP`:
    // - Wire multicast is supported only on `eth0` (virtual interfaces still allow
    //   TTL == 0 local loopback delivery with their `rx_ifindex` preserved).
    // - A loopback source (`127.0.0.0/8`) cannot egress onto `eth0`.
    if ttl > 0 && mcast_out_ifindex != crate::route::IFINDEX_LO {
        if mcast_out_ifindex != crate::route::IFINDEX_ETH0 || resolved_src.is_loopback() {
            return Err(TxError::Unreachable);
        }
    }

    let Some(fw_table) = try_firewall_table_for_ns(net_ns_id) else {
        return Err(TxError::FirewallDenied);
    };
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);

    // Split firewall evaluation: loopback delivery evaluates with `is_loopback: true`,
    // while wire egress (`eth0`) evaluates with `is_loopback: false` and uses
    // `DeferredOutbound` + `DeferredCt::Udp` so multicast TX never bypasses
    // default-DROP firewall policy or conntrack onto the physical wire.
    let mut loopback_allowed = false;
    let mut lo_denied = false;
    if mcast_loop {
        let lo_fw_pkt = FirewallPacket {
            net_ns_id,
            src_ip: resolved_src,
            dst_ip,
            proto: Ipv4Proto::Udp,
            src_port: Some(udp_hdr.src_port),
            dst_port: Some(udp_hdr.dst_port),
            ct_state: None,
            is_loopback: true,
        };
        let verdict = fw_table.evaluate(&lo_fw_pkt);
        crate::firewall::log_match(&verdict, &lo_fw_pkt, now_ms);
        let nft_mcast_lo_ok = if matches!(verdict.action, FirewallAction::Accept) {
            let lo = crate::route::IFINDEX_LO;
            matches!(
                nft_check_ipv4_parts_tos(
                    net_ns_id,
                    NF_INET_LOCAL_OUT,
                    resolved_src,
                    dst_ip,
                    Ipv4Proto::Udp,
                    ttl,
                    dscp_ecn,
                    datagram,
                    &[],
                    0,
                    lo,
                    None,
                ),
                NftVerdict::Accept
            ) && matches!(
                nft_check_ipv4_parts_tos(
                    net_ns_id,
                    NF_INET_POST_ROUTING,
                    resolved_src,
                    dst_ip,
                    Ipv4Proto::Udp,
                    ttl,
                    dscp_ecn,
                    datagram,
                    &[],
                    0,
                    lo,
                    None,
                ),
                NftVerdict::Accept
            ) && matches!(
                nft_check_ipv4_parts_tos(
                    net_ns_id,
                    NF_INET_PRE_ROUTING,
                    resolved_src,
                    dst_ip,
                    Ipv4Proto::Udp,
                    ttl,
                    dscp_ecn,
                    datagram,
                    &[],
                    lo,
                    0,
                    None,
                ),
                NftVerdict::Accept
            ) && matches!(
                nft_check_ipv4_parts_tos(
                    net_ns_id,
                    NF_INET_LOCAL_IN,
                    resolved_src,
                    dst_ip,
                    Ipv4Proto::Udp,
                    ttl,
                    dscp_ecn,
                    datagram,
                    &[],
                    lo,
                    0,
                    None,
                ),
                NftVerdict::Accept
            )
        } else {
            false
        };
        if nft_mcast_lo_ok {
            loopback_allowed = true;
            let rx_meta = crate::socket::UdpRxMeta {
                dst_ip,
                rx_ifindex: mcast_out_ifindex,
                ttl,
                tos: dscp_ecn,
                realtime_ns: crate::socket::socket_wait_hooks_realtime_ns(),
            };
            let _ = socket_table().deliver_udp_multicast_with_meta(
                NamespaceId(net_ns_id),
                dst_ip,
                udp_hdr.dst_port,
                resolved_src,
                udp_hdr.src_port,
                udp_payload,
                now_ms,
                rx_meta,
            );
        } else {
            lo_denied = true;
            if ttl == 0 || explicit_loopback_if {
                return Err(TxError::FirewallDenied);
            }
        }
    }

    let mut wire_allowed = false;
    let mut wire_denied = false;
    let mut wire_mtu_exceeded = false;
    if ttl > 0
        && mcast_out_ifindex == crate::route::IFINDEX_ETH0
        && !resolved_src.is_loopback()
        && crate::socket::netns_eth0_is_up(net_ns_id)
    {
        let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id);
        if datagram.len().saturating_add(IPV4_HEADER_MIN_LEN) > eth0_mtu as usize {
            wire_mtu_exceeded = true;
        } else if let Ok(cfg) = tx_net_config(net_ns_id) {
            if cfg.our_mac.0 != [0u8; 6] {
                let wire_src = if !resolved_src.is_loopback() && !resolved_src.is_unspecified() {
                    resolved_src
                } else {
                    cfg.our_ip
                };
                let wire_fw_pkt = FirewallPacket {
                    net_ns_id,
                    src_ip: wire_src,
                    dst_ip,
                    proto: Ipv4Proto::Udp,
                    src_port: Some(udp_hdr.src_port),
                    dst_port: Some(udp_hdr.dst_port),
                    ct_state: None,
                    is_loopback: false,
                };
                let verdict = fw_table.evaluate(&wire_fw_pkt);
                crate::firewall::log_match(&verdict, &wire_fw_pkt, now_ms);
                if matches!(verdict.action, FirewallAction::Accept) {
                    // Recompute UDP checksum if wire_src differs from resolved_src.
                    let rebuilt_udp;
                    let wire_dgram: &[u8] = if wire_src != resolved_src {
                        match crate::udp::build_udp_datagram(
                            wire_src,
                            dst_ip,
                            udp_hdr.src_port,
                            udp_hdr.dst_port,
                            udp_payload,
                        ) {
                            Ok(pkt) => {
                                rebuilt_udp = pkt;
                                rebuilt_udp.as_slice()
                            }
                            Err(_) => return Err(TxError::NoMemory),
                        }
                    } else {
                        datagram
                    };
                    let nft_gen_before = nft_current_generation();
                    let wire_nft_ok = matches!(
                        nft_check_ipv4_parts_tos(
                            net_ns_id,
                            NF_INET_LOCAL_OUT,
                            wire_src,
                            dst_ip,
                            Ipv4Proto::Udp,
                            ttl.max(1),
                            dscp_ecn,
                            wire_dgram,
                            &[],
                            0,
                            crate::route::IFINDEX_ETH0,
                            None,
                        ),
                        NftVerdict::Accept
                    ) && matches!(
                        nft_check_ipv4_parts_tos(
                            net_ns_id,
                            NF_INET_POST_ROUTING,
                            wire_src,
                            dst_ip,
                            Ipv4Proto::Udp,
                            ttl.max(1),
                            dscp_ecn,
                            wire_dgram,
                            &[],
                            0,
                            crate::route::IFINDEX_ETH0,
                            None,
                        ),
                        NftVerdict::Accept
                    );
                    if wire_nft_ok {
                        wire_allowed = true;
                        if let Some(frame) = build_multicast_eth_ipv4_frame_tos(
                            cfg.our_mac,
                            wire_src,
                            dst_ip,
                            Ipv4Proto::Udp,
                            wire_dgram,
                            ttl,
                            dscp_ecn,
                        ) {
                            let mut reply = PreparedReply::new(frame)
                                .with_deferred_outbound()
                                .with_deferred_udp_ct();
                            reply.mark_nft_checked(nft_gen_before);
                            reply.authorize(net_ns_id, 0);
                            if let Err(PreparedReplyTxError::Retryable(
                                TxError::FirewallDenied,
                                _,
                            )) = transmit_prepared_reply(reply, now_ms, rx_ingress_net_stats())
                            {
                                wire_allowed = false;
                                wire_denied = true;
                            }
                        }
                    } else {
                        wire_denied = true;
                    }
                } else {
                    wire_denied = true;
                }
            }
        }
    }

    if !loopback_allowed && !wire_allowed {
        if lo_denied || wire_denied {
            return Err(TxError::FirewallDenied);
        }
        if wire_mtu_exceeded {
            return Err(TxError::InvalidBuffer);
        }
    }

    Ok(())
}

/// Build an Ethernet + IPv6 (Hop-by-Hop Router Alert + Hop Limit 1) + MLD frame.
fn build_mld_eth_ipv6_frame(
    src_mac: EthAddr,
    src_ip6: Ipv6Addr,
    dst_ip6: Ipv6Addr,
    icmpv6_payload: &[u8],
) -> Option<WirePacket> {
    let hbh = crate::mld::build_ipv6_hbh_router_alert_mld(IPV6_NEXT_ICMPV6);
    let total_payload = hbh.len().checked_add(icmpv6_payload.len())?;
    if total_payload > u16::MAX as usize {
        return None;
    }
    let ip6_hdr = build_ipv6_header(
        src_ip6,
        dst_ip6,
        crate::ipv6::IPV6_NEXT_HOP_BY_HOP,
        total_payload as u16,
        1, // RFC 2710 §3: Hop Limit MUST be 1
        0,
        0,
    );
    let dst_mac = crate::mld::ipv6_multicast_mac(dst_ip6);
    try_build_ethernet_frame_from_parts(
        dst_mac,
        src_mac,
        ETHERTYPE_IPV6,
        &[&ip6_hdr, &hbh, icmpv6_payload],
    )
    .ok()
}

/// Resolve a link-local IPv6 source address (`fe80::...`) for `(net_ns_id, ifindex)`,
/// supporting `eth0`, `veth`, `vlan`, `tap`, and `bridge`.
pub fn resolve_ipv6_link_local_for_if(net_ns_id: u64, ifindex: u32) -> Option<Ipv6Addr> {
    resolve_ipv6_link_identity(net_ns_id, ifindex).map(|(_, ll6)| ll6)
}

/// Resolve the local Ethernet MAC and link-local IPv6 address for `(net_ns_id, ifindex)`.
fn resolve_ipv6_link_identity(net_ns_id: u64, ifindex: u32) -> Option<(EthAddr, Ipv6Addr)> {
    resolve_ipv6_link_identity_gen(net_ns_id, ifindex, None)
}

/// Resolve the local Ethernet MAC and link-local IPv6 address for `(net_ns_id, ifindex)`,
/// enforcing `expected_gen` under the same link registry lock.
fn resolve_ipv6_link_identity_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
) -> Option<(EthAddr, Ipv6Addr)> {
    if ifindex == crate::route::IFINDEX_ETH0 {
        if expected_gen.is_some_and(|g| g != 0) {
            return None;
        }
        if !crate::socket::netns_eth0_is_up(net_ns_id) {
            return None;
        }
        let cfg = tx_net_config(net_ns_id).ok()?;
        let ll6 = Ipv6Addr::from_eui64(cfg.our_mac)?;
        return Some((cfg.our_mac, ll6));
    }
    if crate::veth::is_veth_ifindex(ifindex) {
        let peer = crate::veth::resolve_veth_tx_peer_gen(net_ns_id, ifindex, expected_gen)?;
        let ll6 = Ipv6Addr::from_eui64(peer.src_mac)?;
        return Some((peer.src_mac, ll6));
    }
    if crate::tuntap::is_tuntap_ifindex(ifindex) {
        let (mode, _, mac, _) =
            crate::tuntap::resolve_tuntap_tx_gen(net_ns_id, ifindex, expected_gen)?;
        if mode != crate::tuntap::TunTapMode::Tap {
            return None;
        }
        let ll6 = Ipv6Addr::from_eui64(mac)?;
        return Some((mac, ll6));
    }
    if crate::bridge::is_bridge_ifindex(ifindex) {
        let mac = crate::bridge::bridge_mac_gen(net_ns_id, ifindex, expected_gen)?;
        let ll6 = Ipv6Addr::from_eui64(mac)?;
        return Some((mac, ll6));
    }
    if crate::vlan::is_vlan_ifindex(ifindex) {
        let target = crate::vlan::resolve_vlan_tx_gen(net_ns_id, ifindex, expected_gen)?;
        let (parent_mac, _) = resolve_ipv6_link_identity_gen(
            net_ns_id,
            target.parent_ifindex,
            Some(target.parent_link_gen),
        )?;
        let mac = if target.mac == EthAddr::ZERO {
            parent_mac
        } else {
            target.mac
        };
        let ll6 = Ipv6Addr::from_eui64(mac)?;
        return Some((mac, ll6));
    }
    None
}

/// Maximum per-path forwarding depth for IPv6 virtual-interface hops (prevents
/// bridge-to-bridge cycles while allowing full 32-port multicast fan-out per hop).
const MAX_IPV6_FORWARD_DEPTH: u8 = 8;

/// Maximum queued IPv6 virtual-interface hops and total drain steps per call
/// (sized above 32-port bridge fan-out across chained bridges).
const MAX_IPV6_HOP_BUDGET: usize = 128;

/// Classify `AF_PACKET` `sll_pkttype` from Ethernet destination MAC and receiving
/// interface MAC.
#[inline]
fn classify_eth_rx_pkttype(dst: EthAddr, local_mac: EthAddr) -> u8 {
    if dst.is_broadcast() {
        crate::packet_sock::PACKET_BROADCAST
    } else if dst.is_multicast() {
        crate::packet_sock::PACKET_MULTICAST
    } else if dst == local_mac {
        crate::packet_sock::PACKET_HOST
    } else {
        crate::packet_sock::PACKET_OTHERHOST
    }
}

/// One queued IPv6 virtual-interface hop for bounded iterative forwarding across
/// veth pairs, VLAN sub-interfaces, and chained bridges (mirrors IPv4 `VirtualHopQueue`).
struct Ipv6VirtualHop {
    ns_id: u64,
    ifindex: u32,
    link_gen: Option<u64>,
    /// `true`: transmit `frame` out `ifindex` (`eth0`, `tap`, `veth`, `bridge`, `vlan`).
    /// `false`: `frame` arrived on receiving veth `ifindex` (run XDP, bridge decision, local IPv6).
    egress: bool,
    vlan_id: Option<u16>,
    rx_mac: EthAddr,
    depth: u8,
    frame: WirePacket,
}

struct Ipv6VirtualHopQueue {
    hops: mm::AdmittedDeque<Ipv6VirtualHop>,
    total_enqueued: usize,
}

impl Ipv6VirtualHopQueue {
    const fn new() -> Self {
        Self {
            hops: mm::AdmittedDeque::new(mm::HeapClass::SocketPayload),
            total_enqueued: 0,
        }
    }

    fn try_reserve(&mut self, additional: usize) -> Result<(), TxError> {
        self.hops
            .try_reserve(additional)
            .map_err(|_| TxError::NoMemory)
    }

    fn push(&mut self, hop: Ipv6VirtualHop) -> Result<(), TxError> {
        if hop.depth > MAX_IPV6_FORWARD_DEPTH || self.total_enqueued >= MAX_IPV6_HOP_BUDGET {
            return Err(TxError::QueueFull);
        }
        self.hops
            .try_push_back(hop)
            .map_err(|_| TxError::NoMemory)?;
        self.total_enqueued += 1;
        Ok(())
    }

    fn try_push(&mut self, hop: Ipv6VirtualHop) -> Result<(), TxError> {
        self.push(hop)
    }

    fn pop(&mut self) -> Option<Ipv6VirtualHop> {
        self.hops.pop_front_retaining_capacity()
    }

    fn back(&self) -> Option<&Ipv6VirtualHop> {
        self.hops.back()
    }

    fn len(&self) -> usize {
        self.hops.len()
    }
}

/// Fan out an IPv6 Ethernet frame to `egress_ports` of a bridge: enqueue veth hops
/// onto `out_hops` (so downstream bridges, VLANs, and replies iterate within the
/// bounded hop queue) and deliver directly to TAP ports.
#[allow(clippy::too_many_arguments)]
fn enqueue_ipv6_bridge_ports(
    ns_id: u64,
    egress_ports: &[u32],
    egress_port_gens: &[u64],
    ip6_len: usize,
    frame_bytes: &[u8],
    vlan_id: Option<u16>,
    next_depth: u8,
    out_hops: &mut Ipv6VirtualHopQueue,
) -> Result<(), TxError> {
    let outer_ethertype = if vlan_id.is_some() {
        crate::ethernet::ETHERTYPE_VLAN
    } else {
        ETHERTYPE_IPV6
    };
    let mut attempted = 0usize;
    let mut succeeded = 0usize;
    let mut first_err: Option<TxError> = None;
    for (&port, &port_gen) in egress_ports.iter().zip(egress_port_gens.iter()) {
        attempted += 1;
        if crate::veth::is_veth_ifindex(port) {
            let Some(peer) = crate::veth::resolve_veth_tx_peer_gen(ns_id, port, Some(port_gen))
            else {
                first_err.get_or_insert(TxError::LinkDown);
                continue;
            };
            if ip6_len > peer.mtu as usize {
                crate::veth::record_veth_tx_drop(port);
                first_err.get_or_insert(TxError::MessageTooLarge);
                continue;
            }
            match WirePacket::try_copy_from_slice(frame_bytes) {
                Ok(copy) => match out_hops.push(Ipv6VirtualHop {
                    ns_id: peer.peer_ns_id,
                    ifindex: peer.peer_ifindex,
                    link_gen: Some(peer.peer_link_gen),
                    egress: false,
                    vlan_id,
                    rx_mac: peer.peer_mac,
                    depth: next_depth,
                    frame: copy,
                }) {
                    Ok(()) => {
                        crate::packet_sock::tap_packet_frame(
                            ns_id,
                            port,
                            crate::packet_sock::ARPHRD_ETHER,
                            crate::packet_sock::PACKET_OUTGOING,
                            frame_bytes,
                        );
                        crate::veth::record_veth_transfer(
                            port,
                            peer.peer_ifindex,
                            frame_bytes.len(),
                        );
                        succeeded += 1;
                    }
                    Err(err) => {
                        crate::veth::record_veth_tx_drop(port);
                        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                        first_err.get_or_insert(err);
                    }
                },
                Err(_) => {
                    crate::veth::record_veth_tx_drop(port);
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    first_err.get_or_insert(TxError::NoMemory);
                }
            }
        } else if crate::tuntap::is_tuntap_ifindex(port) {
            let Some((_, mtu, _, _)) =
                crate::tuntap::resolve_tuntap_tx_gen(ns_id, port, Some(port_gen))
            else {
                first_err.get_or_insert(TxError::LinkDown);
                continue;
            };
            if ip6_len > mtu as usize {
                first_err.get_or_insert(TxError::MessageTooLarge);
                continue;
            }
            match crate::tuntap::enqueue_kernel_to_tuntap_gen(
                ns_id,
                port,
                Some(port_gen),
                frame_bytes,
                outer_ethertype,
            ) {
                Ok(()) => {
                    crate::packet_sock::tap_packet_frame(
                        ns_id,
                        port,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        frame_bytes,
                    );
                    succeeded += 1;
                }
                Err(e) => {
                    first_err.get_or_insert(tuntap_err_to_tx_error(e));
                }
            }
        } else {
            first_err.get_or_insert(TxError::LinkDown);
        }
    }
    if attempted > 0 && succeeded == 0 {
        Err(first_err.unwrap_or(TxError::QueueFull))
    } else {
        Ok(())
    }
}

/// Forward an IPv6 Ethernet frame arriving on an enslaved bridge port out all
/// selected sibling bridge ports (into `out_hops`) as well as delivering locally
/// on the bridge master (enqueuing any generated reply back onto `out_hops`).
///
/// Returns `true` when `in_port` is enslaved to a bridge (so the caller does not
/// duplicate local delivery on the member port for untagged frames).
#[allow(clippy::too_many_arguments)]
fn forward_ipv6_via_bridge_step(
    ns_id: u64,
    in_port: u32,
    in_port_gen: Option<u64>,
    eth_hdr: &EthHeader,
    ip6_bytes: &[u8],
    frame_bytes: &[u8],
    vlan_id: Option<u16>,
    now_ms: u64,
    depth: u8,
    out_hops: &mut Ipv6VirtualHopQueue,
) -> bool {
    let Some(br_ifindex) = crate::bridge::bridge_master_of_gen(ns_id, in_port, in_port_gen) else {
        return false;
    };
    let Some(plan) = crate::bridge::bridge_forward_decision_with_gens(
        ns_id,
        br_ifindex,
        None,
        Some((in_port, in_port_gen)),
        eth_hdr.src,
        eth_hdr.dst,
        frame_bytes.len(),
        now_ms,
    ) else {
        return true;
    };
    if !plan.bridge_up || ip6_bytes.len() > plan.bridge_mtu as usize {
        return true;
    }
    let _ = enqueue_ipv6_bridge_ports(
        ns_id,
        plan.egress_slice(),
        plan.egress_gens_slice(),
        ip6_bytes.len(),
        frame_bytes,
        vlan_id,
        depth.saturating_add(1),
        out_hops,
    );
    if plan.deliver_local && vlan_id.is_none() {
        if let Some(br_mac) =
            crate::bridge::bridge_mac_gen(ns_id, br_ifindex, Some(plan.bridge_link_gen))
        {
            let res = process_ipv6_on_if_gen(
                ip6_bytes,
                eth_hdr,
                br_mac,
                rx_ingress_net_stats(),
                NamespaceId::new(ns_id),
                br_ifindex,
                Some(plan.bridge_link_gen),
                now_ms,
            );
            if let ProcessResult::Reply(reply) = res {
                // Locally generated reply begins a fresh forwarding depth while
                // remaining bounded by the shared `MAX_IPV6_HOP_BUDGET`.
                if out_hops
                    .push(Ipv6VirtualHop {
                        ns_id,
                        ifindex: br_ifindex,
                        link_gen: Some(plan.bridge_link_gen),
                        egress: true,
                        vlan_id: None,
                        rx_mac: EthAddr::ZERO,
                        depth: 0,
                        frame: reply.frame,
                    })
                    .is_err()
                {
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    true
}

/// Forward an IPv6 Ethernet frame arriving on an enslaved bridge port and drain
/// all resulting bounded virtual-interface hops (multi-bridge forwarding + replies).
#[allow(clippy::too_many_arguments)]
fn forward_ipv6_via_bridge(
    ns_id: u64,
    in_port: u32,
    in_port_gen: Option<u64>,
    eth_hdr: &EthHeader,
    ip6_bytes: &[u8],
    frame_bytes: &[u8],
    vlan_id: Option<u16>,
    now_ms: u64,
) -> bool {
    let mut queue = Ipv6VirtualHopQueue::new();
    let bridged = forward_ipv6_via_bridge_step(
        ns_id,
        in_port,
        in_port_gen,
        eth_hdr,
        ip6_bytes,
        frame_bytes,
        vlan_id,
        now_ms,
        0,
        &mut queue,
    );
    drain_ipv6_virtual_hops(&mut queue, now_ms);
    bridged
}

/// Iteratively drain queued IPv6 virtual-interface hops (veth ingress, multi-bridge
/// chaining, VLAN sub-interface demux, and generated protocol replies) with O(1)
/// stack depth, per-path cycle depth guard (`MAX_IPV6_FORWARD_DEPTH`), and full
/// 32-port bridge fan-out capacity (`MAX_IPV6_HOP_BUDGET`).
#[inline(never)]
fn drain_ipv6_virtual_hops(queue: &mut Ipv6VirtualHopQueue, now_ms: u64) {
    let mut steps = 0usize;
    while steps < MAX_IPV6_HOP_BUDGET {
        let Some(hop) = queue.pop() else {
            break;
        };
        steps += 1;
        if hop.egress {
            let _ = transmit_ipv6_eth_frame_step_gen(
                hop.ns_id,
                hop.ifindex,
                hop.link_gen,
                hop.frame,
                now_ms,
                hop.depth,
                queue,
                false,
            );
            continue;
        }

        if let Some(expected_gen) = hop.link_gen {
            if crate::ifindex_link_generation(hop.ns_id, hop.ifindex) != Some(expected_gen) {
                continue;
            }
        }

        // Ingress on a receiving veth peer (`hop.ifindex` in `hop.ns_id`).
        let Ok((eth_hdr, parsed_tag, ip6_bytes)) =
            crate::ethernet::parse_ethernet_vlan(hop.frame.as_slice())
        else {
            continue;
        };
        if eth_hdr.ethertype != ETHERTYPE_IPV6 {
            continue;
        }
        let vid_opt = hop.vlan_id.or_else(|| parsed_tag.map(|t| t.vid));
        let peer_vlan_opt = vid_opt.and_then(|vid| {
            crate::vlan::lookup_vlan_by_parent_and_vid_checked(
                hop.ns_id,
                hop.ifindex,
                hop.link_gen,
                vid,
                None,
            )
        });
        let peer_vlan_idx_opt = peer_vlan_opt.map(|(idx, _)| idx);

        // Enforce ingress XDP on the receiving veth (and matching VLAN if present)
        // strictly BEFORE tapping, bridge-flooding, or local IPv6 delivery.
        if let Some(hooks) = crate::socket::bpf_net_hooks() {
            if hooks.has_active_xdp() {
                let parent_verdict =
                    hooks.run_xdp_verdict(hop.ns_id, hop.ifindex, hop.frame.as_slice());
                if handle_xdp_eth_verdict_gen(
                    NamespaceId(hop.ns_id),
                    hop.ifindex,
                    hop.link_gen,
                    hop.rx_mac,
                    Ipv4Addr::UNSPECIFIED,
                    hop.frame.as_slice(),
                    now_ms,
                    parent_verdict,
                ) {
                    continue;
                }
                if let Some((pvi, pvg)) = peer_vlan_opt {
                    let vlan_verdict = hooks.run_xdp_verdict(hop.ns_id, pvi, hop.frame.as_slice());
                    if handle_xdp_eth_verdict_gen(
                        NamespaceId(hop.ns_id),
                        pvi,
                        Some(pvg),
                        hop.rx_mac,
                        Ipv4Addr::UNSPECIFIED,
                        hop.frame.as_slice(),
                        now_ms,
                        vlan_verdict,
                    ) {
                        continue;
                    }
                }
            }
        }

        if vid_opt.is_none() {
            let pkttype = classify_eth_rx_pkttype(eth_hdr.dst, hop.rx_mac);
            crate::packet_sock::tap_packet_frame(
                hop.ns_id,
                hop.ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                pkttype,
                hop.frame.as_slice(),
            );
        }

        // If the receiving veth is enslaved to a bridge, consult that bridge so
        // listeners behind chained bridges receive the frame and the bridge master
        // handles untagged local delivery without duplication.
        let bridged = forward_ipv6_via_bridge_step(
            hop.ns_id,
            hop.ifindex,
            hop.link_gen,
            &eth_hdr,
            ip6_bytes,
            hop.frame.as_slice(),
            vid_opt,
            now_ms,
            hop.depth,
            queue,
        );

        if let Some((peer_vlan_idx, peer_vlan_gen)) = peer_vlan_opt {
            let Some(vlan_tx) =
                crate::vlan::resolve_vlan_tx_gen(hop.ns_id, peer_vlan_idx, Some(peer_vlan_gen))
            else {
                continue;
            };
            let peer_mac = if vlan_tx.mac != EthAddr::ZERO {
                vlan_tx.mac
            } else {
                hop.rx_mac
            };
            let vlan_pkttype = classify_eth_rx_pkttype(eth_hdr.dst, peer_mac);
            crate::vlan::record_vlan_rx(hop.ns_id, peer_vlan_idx, hop.frame.len());
            if crate::packet_sock::has_active_packet_sockets() {
                if let Ok(untagged) = try_build_ethernet_frame_from_parts(
                    eth_hdr.dst,
                    eth_hdr.src,
                    ETHERTYPE_IPV6,
                    &[ip6_bytes],
                ) {
                    crate::packet_sock::tap_packet_frame(
                        hop.ns_id,
                        peer_vlan_idx,
                        crate::packet_sock::ARPHRD_ETHER,
                        vlan_pkttype,
                        untagged.as_slice(),
                    );
                }
            }
            let res = process_ipv6_on_if_gen(
                ip6_bytes,
                &eth_hdr,
                peer_mac,
                rx_ingress_net_stats(),
                NamespaceId::new(hop.ns_id),
                peer_vlan_idx,
                Some(peer_vlan_gen),
                now_ms,
            );
            if let ProcessResult::Reply(reply) = res {
                // Locally generated reply begins a fresh forwarding depth while
                // remaining bounded by the shared `MAX_IPV6_HOP_BUDGET`.
                if queue
                    .push(Ipv6VirtualHop {
                        ns_id: hop.ns_id,
                        ifindex: peer_vlan_idx,
                        link_gen: Some(peer_vlan_gen),
                        egress: true,
                        vlan_id: None,
                        rx_mac: EthAddr::ZERO,
                        depth: 0,
                        frame: reply.frame,
                    })
                    .is_err()
                {
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else if vid_opt.is_none() && !bridged {
            let res = process_ipv6_on_if_gen(
                ip6_bytes,
                &eth_hdr,
                hop.rx_mac,
                rx_ingress_net_stats(),
                NamespaceId::new(hop.ns_id),
                hop.ifindex,
                hop.link_gen,
                now_ms,
            );
            if let ProcessResult::Reply(reply) = res {
                if queue
                    .push(Ipv6VirtualHop {
                        ns_id: hop.ns_id,
                        ifindex: hop.ifindex,
                        link_gen: hop.link_gen,
                        egress: true,
                        vlan_id: None,
                        rx_mac: EthAddr::ZERO,
                        depth: 0,
                        frame: reply.frame,
                    })
                    .is_err()
                {
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    debug_assert_eq!(queue.len(), 0);
    if queue.len() > 0 {
        NET_RX_SOFTIRQ_STATS
            .dropped
            .fetch_add(queue.len() as u64, Ordering::Relaxed);
    }
}

/// Transmit one pre-built Ethernet+IPv6 frame out `ifindex` (`eth0`, `veth`, `tap`,
/// `vlan`, or `bridge`), pushing any virtual-link hops onto `out_hops`.
fn transmit_ipv6_eth_frame_step(
    net_ns_id: u64,
    ifindex: u32,
    frame: WirePacket,
    now_ms: u64,
    depth: u8,
    out_hops: &mut Ipv6VirtualHopQueue,
    nft_checked: bool,
) -> Result<(), TxError> {
    transmit_ipv6_eth_frame_step_gen(
        net_ns_id,
        ifindex,
        None,
        frame,
        now_ms,
        depth,
        out_hops,
        nft_checked,
    )
}

#[allow(clippy::too_many_arguments)]
fn transmit_ipv6_eth_frame_step_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    frame: WirePacket,
    now_ms: u64,
    depth: u8,
    out_hops: &mut Ipv6VirtualHopQueue,
    nft_checked: bool,
) -> Result<(), TxError> {
    if !nft_checked && nft_has_active_hooks() {
        let (eth, _vlan_tag, ip6_bytes) = crate::ethernet::parse_ethernet_vlan(frame.as_slice())
            .map_err(|_| TxError::InvalidBuffer)?;
        let (l3_exact, l4_off, upper_next) =
            unwrap_ipv6_for_nft(ip6_bytes).ok_or(TxError::InvalidBuffer)?;
        let eth_bytes = eth_header_bytes(&eth);
        if !matches!(
            nft_check_ipv6_slice(
                net_ns_id,
                NF_INET_LOCAL_OUT,
                l3_exact,
                l4_off,
                &eth_bytes,
                upper_next,
                0,
                ifindex,
            ),
            NftVerdict::Accept
        ) || !matches!(
            nft_check_ipv6_slice(
                net_ns_id,
                NF_INET_POST_ROUTING,
                l3_exact,
                l4_off,
                &eth_bytes,
                upper_next,
                0,
                ifindex,
            ),
            NftVerdict::Accept
        ) {
            return Err(TxError::FirewallDenied);
        }
    }
    if ifindex == crate::route::IFINDEX_ETH0 {
        if expected_gen.is_some_and(|g| g != 0) {
            return Err(TxError::LinkDown);
        }
        if !crate::socket::netns_eth0_is_up(net_ns_id) {
            return Err(TxError::LinkDown);
        }
        let frame_src_mac = if frame.len() >= ETH_HEADER_SIZE {
            let mut m = [0u8; 6];
            m.copy_from_slice(&frame.as_slice()[6..12]);
            Some(m)
        } else {
            None
        };
        let dev = resolve_authorized_tx_device_for_src_mac(net_ns_id, frame_src_mac)?;
        let caps = dev.capabilities();
        let raw = frame.as_slice();
        let tcp_off = ETH_HEADER_SIZE + crate::ipv6::IPV6_HEADER_LEN;
        let eth0_mtu = crate::socket::netns_eth0_mtu(net_ns_id) as usize;
        let is_oversized_tcp6 = raw.len() > ETH_HEADER_SIZE + eth0_mtu
            && raw.len() > tcp_off + TCP_HEADER_MIN_LEN
            && u16::from_be_bytes([raw[12], raw[13]]) == ETHERTYPE_IPV6
            && raw[ETH_HEADER_SIZE + 6] == crate::tcp::TCP_PROTO;
        if is_oversized_tcp6 {
            let tcp_hdr_len = usize::from((raw[tcp_off + 12] >> 4) & 0x0f) * 4;
            if tcp_hdr_len >= TCP_HEADER_MIN_LEN
                && raw.len() > tcp_off + tcp_hdr_len
                && eth0_mtu > crate::ipv6::IPV6_HEADER_LEN + tcp_hdr_len
            {
                let mss = (eth0_mtu - crate::ipv6::IPV6_HEADER_LEN - tcp_hdr_len) as u16;
                if caps.tso6
                    && caps.tx_checksum
                    && raw.len() <= DMA_PAGE_SIZE - crate::DEFAULT_HEADROOM
                {
                    let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
                    let mut buf = NetBuf::new(dma, raw.len(), crate::DEFAULT_HEADROOM, 0)
                        .ok_or(TxError::InvalidBuffer)?;
                    let data = buf.push_tail(raw.len()).ok_or(TxError::InvalidBuffer)?;
                    data.copy_from_slice(raw);
                    crate::packet_sock::tap_packet_frame(
                        net_ns_id,
                        crate::route::IFINDEX_ETH0,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        data,
                    );
                    let mut src_bytes = [0u8; 16];
                    let mut dst_bytes = [0u8; 16];
                    src_bytes.copy_from_slice(&data[ETH_HEADER_SIZE + 8..ETH_HEADER_SIZE + 24]);
                    dst_bytes.copy_from_slice(&data[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40]);
                    let l4_len = (raw.len() - tcp_off) as u32;
                    let partial = compute_ipv6_partial_pseudo_csum(
                        Ipv6Addr(src_bytes),
                        Ipv6Addr(dst_bytes),
                        crate::tcp::TCP_PROTO,
                        l4_len,
                    );
                    data[tcp_off + 16..tcp_off + 18].copy_from_slice(&partial.to_be_bytes());
                    buf.set_tx_offload(crate::TxOffload::Tso6 {
                        hdr_len: (tcp_off + tcp_hdr_len) as u16,
                        gso_size: mss,
                        csum_start: tcp_off as u16,
                        csum_offset: 16,
                    });
                    return dev.transmit(buf).map_err(|(error, _returned)| error);
                }
                // Software TCPv6 GSO fallback when hardware TSO6 is unavailable.
                let mut tx_err: Option<TxError> = None;
                let seg_res = crate::gso_gro::segment_tcp_v6_gso(raw, mss, &mut |seg_frame| {
                    if tx_err.is_some() {
                        return;
                    }
                    crate::packet_sock::tap_packet_frame(
                        net_ns_id,
                        crate::route::IFINDEX_ETH0,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        seg_frame,
                    );
                    let dma = match alloc_dma_buffer(DMA_PAGE_SIZE) {
                        Ok(d) => d,
                        Err(_) => {
                            tx_err = Some(TxError::NoBuffers);
                            return;
                        }
                    };
                    let Some(mut buf) = NetBuf::with_defaults(dma) else {
                        tx_err = Some(TxError::NoBuffers);
                        return;
                    };
                    let Some(data) = buf.push_tail(seg_frame.len()) else {
                        tx_err = Some(TxError::InvalidBuffer);
                        return;
                    };
                    data.copy_from_slice(seg_frame);
                    if let Err((error, _returned)) = dev.transmit_ref(buf) {
                        tx_err = Some(error);
                    }
                });
                if let Err(e) = seg_res {
                    return Err(e);
                }
                return match tx_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                };
            }
        }
        let (_, _, l3_payload) =
            crate::ethernet::parse_ethernet_vlan(raw).map_err(|_| TxError::InvalidBuffer)?;
        if l3_payload.len() > eth0_mtu {
            return Err(TxError::InvalidBuffer);
        }
        let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
        let mut buf = NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?;
        let data = buf.push_tail(raw.len()).ok_or(TxError::InvalidBuffer)?;
        data.copy_from_slice(raw);
        crate::packet_sock::tap_packet_frame(
            net_ns_id,
            crate::route::IFINDEX_ETH0,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            buf.data(),
        );
        return dev.transmit(buf).map_err(|(error, _returned)| error);
    }
    if crate::tuntap::is_tuntap_ifindex(ifindex) {
        let (mode, mtu, _, _) =
            crate::tuntap::resolve_tuntap_tx_gen(net_ns_id, ifindex, expected_gen)
                .ok_or(TxError::LinkDown)?;
        if mode != crate::tuntap::TunTapMode::Tap {
            return Err(TxError::LinkDown);
        }
        let (_eth_hdr, ip6_bytes) = crate::ethernet::parse_ethernet(frame.as_slice())
            .map_err(|_| TxError::InvalidBuffer)?;
        if ip6_bytes.len() > mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        crate::tuntap::enqueue_kernel_to_tuntap_gen(
            net_ns_id,
            ifindex,
            expected_gen,
            frame.as_slice(),
            ETHERTYPE_IPV6,
        )
        .map_err(tuntap_err_to_tx_error)?;
        crate::packet_sock::tap_packet_frame(
            net_ns_id,
            ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            frame.as_slice(),
        );
        return Ok(());
    }
    if crate::veth::is_veth_ifindex(ifindex) {
        let peer = crate::veth::resolve_veth_tx_peer_gen(net_ns_id, ifindex, expected_gen)
            .ok_or(TxError::LinkDown)?;
        let (_eth_hdr, ip6_bytes) = crate::ethernet::parse_ethernet(frame.as_slice())
            .map_err(|_| TxError::InvalidBuffer)?;
        if ip6_bytes.len() > peer.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        let frame_len = frame.len();
        match out_hops.push(Ipv6VirtualHop {
            ns_id: peer.peer_ns_id,
            ifindex: peer.peer_ifindex,
            link_gen: Some(peer.peer_link_gen),
            egress: false,
            vlan_id: None,
            rx_mac: peer.peer_mac,
            depth: depth.saturating_add(1),
            frame,
        }) {
            Ok(()) => {
                if let Some(pushed) = out_hops.back() {
                    crate::packet_sock::tap_packet_frame(
                        net_ns_id,
                        ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        pushed.frame.as_slice(),
                    );
                }
                crate::veth::record_veth_transfer(ifindex, peer.peer_ifindex, frame_len);
                return Ok(());
            }
            Err(err) => {
                crate::veth::record_veth_tx_drop(ifindex);
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        }
    }
    if crate::bridge::is_bridge_ifindex(ifindex) {
        let (eth_hdr, ip6_bytes) = crate::ethernet::parse_ethernet(frame.as_slice())
            .map_err(|_| TxError::InvalidBuffer)?;
        let plan = crate::bridge::bridge_forward_decision_gen(
            net_ns_id,
            ifindex,
            expected_gen,
            None,
            eth_hdr.src,
            eth_hdr.dst,
            frame.len(),
            now_ms,
        )
        .ok_or(TxError::LinkDown)?;
        if !plan.bridge_up {
            return Err(TxError::LinkDown);
        }
        if ip6_bytes.len() > plan.bridge_mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        enqueue_ipv6_bridge_ports(
            net_ns_id,
            plan.egress_slice(),
            plan.egress_gens_slice(),
            ip6_bytes.len(),
            frame.as_slice(),
            None,
            depth.saturating_add(1),
            out_hops,
        )?;
        crate::bridge::record_bridge_tx(net_ns_id, ifindex, frame.len());
        crate::packet_sock::tap_packet_frame(
            net_ns_id,
            ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            frame.as_slice(),
        );
        return Ok(());
    }
    if crate::vlan::is_vlan_ifindex(ifindex) {
        let target = crate::vlan::resolve_vlan_tx_gen(net_ns_id, ifindex, expected_gen)
            .ok_or(TxError::LinkDown)?;
        let (eth_hdr, ip6_bytes) = crate::ethernet::parse_ethernet(frame.as_slice())
            .map_err(|_| TxError::InvalidBuffer)?;
        if ip6_bytes.len() > target.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        let tagged = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
            eth_hdr.dst,
            eth_hdr.src,
            crate::ethernet::VlanTag::new(target.vlan_id),
            ETHERTYPE_IPV6,
            &[ip6_bytes],
        )
        .map_err(|_| TxError::NoMemory)?;
        let tagged_len = tagged.len();
        if target.parent_ifindex == crate::route::IFINDEX_ETH0 {
            let tap_copy = crate::packet_sock::has_active_packet_sockets()
                .then(|| WirePacket::try_copy_from_slice(frame.as_slice()).ok())
                .flatten();
            transmit_ipv6_eth_frame_step_gen(
                net_ns_id,
                crate::route::IFINDEX_ETH0,
                Some(target.parent_link_gen),
                tagged,
                now_ms,
                depth,
                out_hops,
                true,
            )?;
            crate::vlan::record_vlan_tx(net_ns_id, target.vlan_ifindex, tagged_len);
            if let Some(tap) = tap_copy {
                crate::packet_sock::tap_packet_frame(
                    net_ns_id,
                    target.vlan_ifindex,
                    crate::packet_sock::ARPHRD_ETHER,
                    crate::packet_sock::PACKET_OUTGOING,
                    tap.as_slice(),
                );
            }
            return Ok(());
        }
        if crate::tuntap::is_tuntap_ifindex(target.parent_ifindex) {
            let (mode, parent_mtu, _, _) = crate::tuntap::resolve_tuntap_tx_gen(
                net_ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
            )
            .ok_or(TxError::LinkDown)?;
            if mode != crate::tuntap::TunTapMode::Tap {
                return Err(TxError::LinkDown);
            }
            if ip6_bytes.len() > parent_mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            crate::tuntap::enqueue_kernel_to_tuntap_gen(
                net_ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
                tagged.as_slice(),
                crate::ethernet::ETHERTYPE_VLAN,
            )
            .map_err(tuntap_err_to_tx_error)?;
            crate::vlan::record_vlan_tx(net_ns_id, target.vlan_ifindex, tagged_len);
            crate::packet_sock::tap_packet_frame(
                net_ns_id,
                target.vlan_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                frame.as_slice(),
            );
            crate::packet_sock::tap_packet_frame(
                net_ns_id,
                target.parent_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                tagged.as_slice(),
            );
            return Ok(());
        }
        if crate::veth::is_veth_ifindex(target.parent_ifindex) {
            let peer = crate::veth::resolve_veth_tx_peer_gen(
                net_ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
            )
            .ok_or(TxError::LinkDown)?;
            if ip6_bytes.len() > peer.mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            match out_hops.push(Ipv6VirtualHop {
                ns_id: peer.peer_ns_id,
                ifindex: peer.peer_ifindex,
                link_gen: Some(peer.peer_link_gen),
                egress: false,
                vlan_id: Some(target.vlan_id),
                rx_mac: peer.peer_mac,
                depth: depth.saturating_add(1),
                frame: tagged,
            }) {
                Ok(()) => {
                    crate::packet_sock::tap_packet_frame(
                        net_ns_id,
                        target.vlan_ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        frame.as_slice(),
                    );
                    crate::vlan::record_vlan_tx(net_ns_id, target.vlan_ifindex, tagged_len);
                    crate::veth::record_veth_transfer(
                        target.parent_ifindex,
                        peer.peer_ifindex,
                        tagged_len,
                    );
                    return Ok(());
                }
                Err(err) => {
                    crate::veth::record_veth_tx_drop(target.parent_ifindex);
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
    }
    Err(TxError::LinkDown)
}

/// Transmit a pre-built Ethernet+IPv6 frame out `ifindex` (`eth0`, `veth`, `tap`,
/// `vlan`, or `bridge`) and drain all resulting bounded virtual-interface hops.
fn transmit_ipv6_eth_frame_on_if(
    net_ns_id: u64,
    ifindex: u32,
    frame: WirePacket,
    now_ms: u64,
) -> Result<(), TxError> {
    transmit_ipv6_eth_frame_on_if_gen(net_ns_id, ifindex, None, frame, now_ms)
}

fn transmit_ipv6_eth_frame_on_if_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    frame: WirePacket,
    now_ms: u64,
) -> Result<(), TxError> {
    let mut queue = Ipv6VirtualHopQueue::new();
    let res = transmit_ipv6_eth_frame_step_gen(
        net_ns_id,
        ifindex,
        expected_gen,
        frame,
        now_ms,
        0,
        &mut queue,
        false,
    );
    drain_ipv6_virtual_hops(&mut queue, now_ms);
    res
}

/// Serializes unsolicited MLD state-change transmission with a live-membership
/// re-check so a drained/preempted leave cannot overtake a newer join on another CPU.
static MLD_STATE_CHANGE_EMIT_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Emit one MLD state-change report only if `(is_leave)` still matches current
/// authoritative membership state under `MLD_STATE_CHANGE_EMIT_LOCK`.
fn emit_current_mld_state_change(
    net_ns_id: u64,
    ifindex: u32,
    link_gen: u64,
    group: Ipv6Addr,
    is_leave: bool,
    now_ms: u64,
) {
    let _emit_guard = MLD_STATE_CHANGE_EMIT_LOCK.lock();
    if crate::mld::mld_state_change_still_current_gen(net_ns_id, ifindex, link_gen, group, is_leave)
    {
        emit_single_mld_state_change(net_ns_id, ifindex, Some(link_gen), group, is_leave, now_ms);
    }
}

/// Drain and emit ALL due coalesced delayed MLD Query replies (RFC 3810 §6.2/§6.3)
/// and unsolicited MLD state-change retransmissions (RFC 3810 §6.1) in bounded batches
/// so bursts larger than 16 never miss their advertised response deadlines.
pub fn poll_mld_timers(now_ms: u64) {
    let mut due_sc = [crate::mld::PendingMldStateChange {
        net_ns_id: 0,
        ifindex: 0,
        link_gen: 0,
        group: Ipv6Addr::UNSPECIFIED,
        is_leave: false,
    }; 16];
    for _ in 0..=16 {
        let n_sc = crate::mld::drain_due_mld_state_changes(now_ms, &mut due_sc);
        if n_sc == 0 {
            break;
        }
        for sc in due_sc.iter().take(n_sc) {
            emit_current_mld_state_change(
                sc.net_ns_id,
                sc.ifindex,
                sc.link_gen,
                sc.group,
                sc.is_leave,
                now_ms,
            );
        }
        if n_sc < due_sc.len() {
            break;
        }
    }

    for _ in 0..=crate::mld::MAX_PENDING_MLD_REPORTS {
        let Some(item) = crate::mld::drain_next_due_mld_report(now_ms) else {
            break;
        };
        let expected_gen = Some(item.link_gen);
        let Some((our_mac, ll6)) =
            resolve_ipv6_link_identity_gen(item.net_ns_id, item.ifindex, expected_gen)
        else {
            continue;
        };
        let mut groups = [Ipv6Addr::UNSPECIFIED; 32];
        let (mut count, mut has_more) = if item.group.is_unspecified() {
            crate::mld::joined_groups_v6_for_ns_if(item.net_ns_id, item.ifindex, 0, &mut groups)
        } else if crate::mld::is_explicit_member_v6(item.net_ns_id, item.ifindex, item.group) {
            groups[0] = item.group;
            (1, false)
        } else {
            (0, false)
        };
        if count == 0 {
            continue;
        }
        let use_v2 =
            item.is_v2 && !crate::mld::is_mld_v1_compat(item.net_ns_id, item.ifindex, now_ms);
        if use_v2 && !item.group.is_unspecified() && !item.sources.is_empty() {
            // RFC 3810 §6.3: reply `MODE_IS_INCLUDE` with the queried source list.
            if let Ok(rep) = crate::mld::build_mld_v2_source_report(
                ll6,
                item.group,
                item.sources.as_slice(),
                crate::mld::MLDV2_MODE_IS_INCLUDE,
            ) {
                if let Some(frame) = build_mld_eth_ipv6_frame(
                    our_mac,
                    ll6,
                    crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
                    rep.as_slice(),
                ) {
                    transmit_mld_frame_on_if_gen(
                        item.net_ns_id,
                        item.ifindex,
                        expected_gen,
                        frame,
                        now_ms,
                    );
                }
            }
            continue;
        }
        let mut offset = 0usize;
        loop {
            if use_v2 {
                if let Ok(rep) = crate::mld::build_mld_v2_report(
                    ll6,
                    &groups[..count],
                    crate::mld::MLDV2_MODE_IS_EXCLUDE,
                ) {
                    if let Some(frame) = build_mld_eth_ipv6_frame(
                        our_mac,
                        ll6,
                        crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
                        rep.as_slice(),
                    ) {
                        transmit_mld_frame_on_if_gen(
                            item.net_ns_id,
                            item.ifindex,
                            expected_gen,
                            frame,
                            now_ms,
                        );
                    }
                }
            } else {
                for &g in &groups[..count] {
                    let rep = crate::mld::build_mld_v1_report(ll6, g);
                    if let Some(frame) = build_mld_eth_ipv6_frame(our_mac, ll6, g, &rep) {
                        transmit_mld_frame_on_if_gen(
                            item.net_ns_id,
                            item.ifindex,
                            expected_gen,
                            frame,
                            now_ms,
                        );
                    }
                }
            }
            offset += count;
            if !has_more || offset >= crate::mld::MAX_IPV6_MULTICAST_GROUPS_PER_NS {
                break;
            }
            let (next_n, next_more) = crate::mld::joined_groups_v6_for_ns_if(
                item.net_ns_id,
                item.ifindex,
                offset,
                &mut groups,
            );
            count = next_n;
            has_more = next_more;
            if count == 0 {
                break;
            }
        }
    }
}

/// Best-effort transmit of a pre-built MLD Ethernet+IPv6 frame out `ifindex`.
fn transmit_mld_frame_on_if(net_ns_id: u64, ifindex: u32, frame: WirePacket, now_ms: u64) {
    transmit_mld_frame_on_if_gen(net_ns_id, ifindex, None, frame, now_ms);
}

fn transmit_mld_frame_on_if_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    frame: WirePacket,
    now_ms: u64,
) {
    if ifindex == crate::route::IFINDEX_LO {
        return;
    }
    let _ = transmit_ipv6_eth_frame_on_if_gen(net_ns_id, ifindex, expected_gen, frame, now_ms);
}

/// Transmit a unicast IPv6 TCP segment out `ifindex` (`eth0`, `veth`, `tap`,
/// `vlan`, or `bridge`) to `dst_mac`, enforcing IPv6 nftables egress hooks.
#[allow(clippy::too_many_arguments)]
pub fn transmit_ipv6_unicast_tcp(
    net_ns_id: u64,
    ifindex: u32,
    dst_mac: EthAddr,
    src_ip6: Ipv6Addr,
    dst_ip6: Ipv6Addr,
    hop_limit: u8,
    traffic_class: u8,
    tcp_pkt: &[u8],
) -> Result<(), TxError> {
    transmit_ipv6_unicast_tcp_gen(
        net_ns_id,
        ifindex,
        None,
        dst_mac,
        src_ip6,
        dst_ip6,
        hop_limit,
        traffic_class,
        tcp_pkt,
    )
}

/// Transmit a unicast IPv6 TCP segment out `ifindex`, verifying `expected_gen`
/// under the destination link registry lock before emitting the frame.
#[allow(clippy::too_many_arguments)]
pub fn transmit_ipv6_unicast_tcp_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    dst_mac: EthAddr,
    src_ip6: Ipv6Addr,
    dst_ip6: Ipv6Addr,
    hop_limit: u8,
    traffic_class: u8,
    tcp_pkt: &[u8],
) -> Result<(), TxError> {
    if ifindex == crate::route::IFINDEX_LO
        || dst_ip6.is_loopback()
        || src_ip6.is_loopback()
        || dst_ip6.is_multicast()
        || src_ip6.is_multicast()
        || tcp_pkt.is_empty()
        || tcp_pkt.len() > u16::MAX as usize
    {
        return Err(TxError::InvalidBuffer);
    }
    let (src_mac, _) = resolve_ipv6_link_identity_gen(net_ns_id, ifindex, expected_gen)
        .ok_or(TxError::LinkDown)?;
    let ip6_hdr = build_ipv6_header(
        src_ip6,
        dst_ip6,
        IPV6_NEXT_TCP,
        tcp_pkt.len() as u16,
        hop_limit.max(1),
        traffic_class,
        0,
    );
    let frame =
        try_build_ethernet_frame_from_parts(dst_mac, src_mac, ETHERTYPE_IPV6, &[&ip6_hdr, tcp_pkt])
            .map_err(|_| TxError::NoMemory)?;
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    transmit_ipv6_eth_frame_on_if_gen(net_ns_id, ifindex, expected_gen, frame, now_ms)
}

/// Transmit an IPv6 multicast UDP datagram on the selected outgoing link `ifindex`
/// (`eth0` or `veth`), per RFC 3493 §5.2.
#[allow(clippy::too_many_arguments)]
pub fn transmit_ipv6_multicast_udp(
    net_ns_id: u64,
    ifindex: u32,
    src_ip6: Ipv6Addr,
    dst_ip6: Ipv6Addr,
    hop_limit: u8,
    traffic_class: u8,
    udp_pkt: &[u8],
) -> Result<(), TxError> {
    if !dst_ip6.is_multicast()
        || (dst_ip6.0[1] & 0x0f) <= 1
        || hop_limit == 0
        || src_ip6.is_loopback()
        || udp_pkt.is_empty()
        || udp_pkt.len() > u16::MAX as usize
    {
        return Err(TxError::InvalidBuffer);
    }
    let (src_mac, _) = resolve_ipv6_link_identity(net_ns_id, ifindex).ok_or(TxError::LinkDown)?;
    let dst_mac = crate::mld::ipv6_multicast_mac(dst_ip6);
    let ip6_hdr = build_ipv6_header(
        src_ip6,
        dst_ip6,
        IPV6_NEXT_UDP,
        udp_pkt.len() as u16,
        hop_limit,
        traffic_class,
        0,
    );
    let frame =
        try_build_ethernet_frame_from_parts(dst_mac, src_mac, ETHERTYPE_IPV6, &[&ip6_hdr, udp_pkt])
            .map_err(|_| TxError::NoMemory)?;
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    transmit_ipv6_eth_frame_on_if(net_ns_id, ifindex, frame, now_ms)
}

/// Transmit an IPv6 multicast UDP super-datagram segmented with `UDP_SEGMENT` (IPv6 USO)
/// into individual datagrams of at most `gso_size` payload bytes each.
#[allow(clippy::too_many_arguments)]
pub fn transmit_ipv6_multicast_udp_gso(
    net_ns_id: u64,
    ifindex: u32,
    src_ip6: Ipv6Addr,
    dst_ip6: Ipv6Addr,
    hop_limit: u8,
    traffic_class: u8,
    udp_pkt: &[u8],
    gso_size: u16,
) -> Result<(), TxError> {
    if gso_size == 0
        || udp_pkt.len() <= crate::udp::UDP_HEADER_LEN.saturating_add(usize::from(gso_size))
    {
        return transmit_ipv6_multicast_udp(
            net_ns_id,
            ifindex,
            src_ip6,
            dst_ip6,
            hop_limit,
            traffic_class,
            udp_pkt,
        );
    }
    if udp_pkt.len() < crate::udp::UDP_HEADER_LEN
        || !dst_ip6.is_multicast()
        || (dst_ip6.0[1] & 0x0f) <= 1
        || hop_limit == 0
        || src_ip6.is_loopback()
    {
        return Err(TxError::InvalidBuffer);
    }
    let payload = &udp_pkt[crate::udp::UDP_HEADER_LEN..];
    let mss = usize::from(gso_size);
    let link_mtu = if ifindex == crate::route::IFINDEX_ETH0 {
        crate::socket::netns_eth0_mtu(net_ns_id) as usize
    } else {
        usize::from(u16::MAX)
    };
    if payload.len().div_ceil(mss) > crate::gso_gro::UDP_GSO_MAX_SEGS
        || crate::udp::UDP_HEADER_LEN + mss > usize::from(u16::MAX)
        || crate::ipv6::IPV6_HEADER_LEN + crate::udp::UDP_HEADER_LEN + mss > link_mtu
    {
        return Err(TxError::InvalidBuffer);
    }
    let src_port = u16::from_be_bytes([udp_pkt[0], udp_pkt[1]]);
    let dst_port = u16::from_be_bytes([udp_pkt[2], udp_pkt[3]]);
    let mut offset = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let seg = crate::udp::build_udp_datagram_v6(
            src_ip6,
            dst_ip6,
            src_port,
            dst_port,
            &payload[offset..offset + chunk_len],
        )
        .map_err(|_| TxError::InvalidBuffer)?;
        transmit_ipv6_multicast_udp(
            net_ns_id,
            ifindex,
            src_ip6,
            dst_ip6,
            hop_limit,
            traffic_class,
            seg.as_slice(),
        )?;
        offset += chunk_len;
    }
    Ok(())
}

/// Emit a single unsolicited MLDv2/MLDv1 state-change frame on `(net_ns_id, ifindex)`.
fn emit_single_mld_state_change(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    group: Ipv6Addr,
    is_leave: bool,
    now_ms: u64,
) {
    if ifindex == crate::route::IFINDEX_LO
        || !group.is_multicast()
        || group == Ipv6Addr::ALL_NODES_LINK_LOCAL
        || (group.0[1] & 0x0f) <= 1
    {
        return;
    }
    let Some((our_mac, src_ll6)) = resolve_ipv6_link_identity_gen(net_ns_id, ifindex, expected_gen)
    else {
        return;
    };
    let frame = if crate::mld::is_mld_v1_compat(net_ns_id, ifindex, now_ms) {
        let (mld_bytes, dst_ip6) = if is_leave {
            (
                crate::mld::build_mld_v1_done(src_ll6, group),
                Ipv6Addr::ALL_ROUTERS_LINK_LOCAL,
            )
        } else {
            (crate::mld::build_mld_v1_report(src_ll6, group), group)
        };
        build_mld_eth_ipv6_frame(our_mac, src_ll6, dst_ip6, &mld_bytes)
    } else {
        let record_type = if is_leave {
            crate::mld::MLDV2_CHANGE_TO_INCLUDE
        } else {
            crate::mld::MLDV2_CHANGE_TO_EXCLUDE
        };
        let Ok(v2_report) = crate::mld::build_mld_v2_report(src_ll6, &[group], record_type) else {
            return;
        };
        build_mld_eth_ipv6_frame(
            our_mac,
            src_ll6,
            crate::mld::IPV6_ALL_MLD_V2_ROUTERS,
            v2_report.as_slice(),
        )
    };
    if let Some(frame) = frame {
        transmit_mld_frame_on_if_gen(net_ns_id, ifindex, expected_gen, frame, now_ms);
    }
}

/// Best-effort transmit of an unsolicited MLD state-change report on
/// `(net_ns_id, ifindex)` bound to the exact link instance `link_gen`, plus
/// scheduling the remaining RFC 3810 §6.1 Robustness Variable retransmissions.
pub fn transmit_mld_report_gen(
    net_ns_id: u64,
    ifindex: u32,
    link_gen: u64,
    group: Ipv6Addr,
    is_leave: bool,
) {
    if ifindex == crate::route::IFINDEX_LO
        || !group.is_multicast()
        || group == Ipv6Addr::ALL_NODES_LINK_LOCAL
        || (group.0[1] & 0x0f) <= 1
    {
        return;
    }
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    // Atomically verify this state-change announcement still matches both the
    // original link instance and current membership state, and arm its RFC 3810
    // §6.1 retransmission under the membership lock before transmitting.
    if !crate::mld::begin_mld_state_change_announce_gen(
        net_ns_id, ifindex, link_gen, group, is_leave, now_ms,
    ) {
        return;
    }
    emit_current_mld_state_change(net_ns_id, ifindex, link_gen, group, is_leave, now_ms);
}

/// Best-effort transmit of an unsolicited MLD state-change report on `(net_ns_id, ifindex)`
/// plus scheduling the remaining RFC 3810 §6.1 Robustness Variable retransmissions.
pub fn transmit_mld_report(net_ns_id: u64, ifindex: u32, group: Ipv6Addr, is_leave: bool) {
    let Some(link_gen) = crate::ifindex_link_generation(net_ns_id, ifindex) else {
        return;
    };
    transmit_mld_report_gen(net_ns_id, ifindex, link_gen, group, is_leave);
}

/// Compatibility wrapper forwarding to [`transmit_mld_report`] on `eth0`.
pub fn transmit_mld_v1(net_ns_id: u64, group: Ipv6Addr, is_done: bool) {
    transmit_mld_report(net_ns_id, crate::route::IFINDEX_ETH0, group, is_done);
}

/// Best-effort transmit of an unsolicited IGMPv2 Membership Report or Leave Group.
pub fn transmit_igmp_v2(net_ns_id: u64, group: Ipv4Addr, is_leave: bool) {
    if !group.is_multicast() || !crate::socket::netns_eth0_is_up(net_ns_id) {
        return;
    }
    let Ok(cfg) = tx_net_config(net_ns_id) else {
        return;
    };
    if cfg.our_mac.0 == [0u8; 6] {
        return;
    }
    let (igmp_bytes, dst_ip) = if is_leave {
        (
            crate::igmp::build_igmp_v2_leave(group),
            Ipv4Addr::ALL_ROUTERS_MULTICAST,
        )
    } else {
        (crate::igmp::build_igmp_v2_report(group), group)
    };
    if let Some(frame) = build_multicast_eth_ipv4_frame(
        cfg.our_mac,
        cfg.our_ip,
        dst_ip,
        Ipv4Proto::Igmp,
        &igmp_bytes,
        crate::igmp::DEFAULT_IP_MULTICAST_TTL,
    ) {
        let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
        let mut reply = PreparedReply::new(frame).with_deferred_outbound();
        reply.authorize(net_ns_id, 0);
        let _ = transmit_prepared_reply(reply, now_ms, rx_ingress_net_stats());
    }
}

/// Inject a Layer-3 IPv4 packet written by userspace to a TUN device into `ns_id`.
pub fn inject_tuntap_ipv4(ns_id: u64, in_ifindex: u32, ip_bytes: &[u8]) -> Result<(), TxError> {
    if parse_ipv4(ip_bytes).is_err() {
        return Err(TxError::InvalidBuffer);
    }
    let ip_pkt = WirePacket::try_copy_from_slice(ip_bytes).map_err(|_| TxError::NoMemory)?;
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    deliver_veth_chain(
        VethHop {
            dst_ns_id: ns_id,
            in_ifindex,
            link_gen: crate::ifindex_link_generation(ns_id, in_ifindex),
            src_mac: EthAddr::ZERO,
            dst_mac: EthAddr::ZERO,
            vlan_id: None,
            depth: 0,
            ip_pkt,
        },
        now_ms,
    )
}

/// Inject a Layer-2 Ethernet frame written by userspace to a TAP device into `ns_id`.
///
/// If the TAP device is enslaved to a Layer-2 bridge, non-IPv4 frames are also
/// forwarded/flooded across bridge peer ports and tapped by `AF_PACKET` sockets.
pub fn inject_tuntap_ethernet(ns_id: u64, in_ifindex: u32, frame: &[u8]) -> Result<(), TxError> {
    let (eth_hdr, vlan_tag, eth_payload) =
        crate::ethernet::parse_ethernet_vlan(frame).map_err(|_| TxError::InvalidBuffer)?;
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);

    if eth_hdr.ethertype == ETHERTYPE_IPV4 {
        if parse_ipv4(eth_payload).is_err() {
            return Err(TxError::InvalidBuffer);
        }
        let ip_pkt = WirePacket::try_copy_from_slice(eth_payload).map_err(|_| TxError::NoMemory)?;
        return deliver_veth_chain(
            VethHop {
                dst_ns_id: ns_id,
                in_ifindex,
                link_gen: crate::ifindex_link_generation(ns_id, in_ifindex),
                src_mac: eth_hdr.src,
                dst_mac: eth_hdr.dst,
                vlan_id: vlan_tag.map(|t| t.vid),
                depth: 0,
                ip_pkt,
            },
            now_ms,
        );
    }

    if eth_hdr.ethertype == ETHERTYPE_IPV6 {
        let Ok((ip6_hdr, _)) = parse_ipv6(eth_payload) else {
            return Err(TxError::InvalidBuffer);
        };
        // RFC 4291 §2.5.3: reject IPv6 loopback (`::1`) source or destination on external TAP ingress.
        if ip6_hdr.src.is_loopback() || ip6_hdr.dst.is_loopback() {
            return Ok(());
        }
        let in_port_gen = crate::ifindex_link_generation(ns_id, in_ifindex);
        let br_master = crate::bridge::bridge_master_of_gen(ns_id, in_ifindex, in_port_gen);
        let (rx_ifindex, rx_link_gen, matched_vlan) = if let Some(tag) = vlan_tag {
            if let Some((vlan_idx, vlan_gen)) = crate::vlan::lookup_vlan_by_parent_and_vid_checked(
                ns_id,
                in_ifindex,
                in_port_gen,
                tag.vid,
                None,
            ) {
                (vlan_idx, Some(vlan_gen), true)
            } else if br_master.is_some() {
                (in_ifindex, in_port_gen, false)
            } else {
                return Ok(());
            }
        } else {
            (in_ifindex, in_port_gen, false)
        };
        if let Some(hooks) = crate::socket::bpf_net_hooks() {
            if hooks.has_active_xdp() {
                let tap_mac = resolve_ipv6_link_identity_gen(ns_id, rx_ifindex, rx_link_gen)
                    .map(|(m, _)| m)
                    .unwrap_or(eth_hdr.dst);
                let parent_verdict = hooks.run_xdp_verdict(ns_id, in_ifindex, frame);
                if handle_xdp_eth_verdict_gen(
                    NamespaceId::new(ns_id),
                    in_ifindex,
                    in_port_gen,
                    tap_mac,
                    Ipv4Addr::UNSPECIFIED,
                    frame,
                    now_ms,
                    parent_verdict,
                ) {
                    return Ok(());
                }
                if matched_vlan {
                    let vlan_verdict = hooks.run_xdp_verdict(ns_id, rx_ifindex, frame);
                    if handle_xdp_eth_verdict_gen(
                        NamespaceId::new(ns_id),
                        rx_ifindex,
                        rx_link_gen,
                        tap_mac,
                        Ipv4Addr::UNSPECIFIED,
                        frame,
                        now_ms,
                        vlan_verdict,
                    ) {
                        return Ok(());
                    }
                }
            }
        }
        if matched_vlan {
            crate::vlan::record_vlan_rx(ns_id, rx_ifindex, frame.len());
        }
        let pkttype = if eth_hdr.dst.is_broadcast() {
            crate::packet_sock::PACKET_BROADCAST
        } else if eth_hdr.dst.is_multicast() {
            crate::packet_sock::PACKET_MULTICAST
        } else {
            crate::packet_sock::PACKET_HOST
        };
        tap_packet_frame_logical(ns_id, rx_ifindex, pkttype, &eth_hdr, eth_payload, frame);
        let bridged = forward_ipv6_via_bridge(
            ns_id,
            in_ifindex,
            in_port_gen,
            &eth_hdr,
            eth_payload,
            frame,
            vlan_tag.map(|t| t.vid),
            now_ms,
        );
        // Deliver locally on the TAP only for untagged non-bridged frames, or for
        // tagged frames that explicitly matched a local VLAN sub-interface (never
        // deliver unmatched tagged transit traffic onto the untagged TAP).
        let deliver_local = if vlan_tag.is_some() {
            matched_vlan
        } else {
            !bridged
        };
        if deliver_local {
            if let Some((our_mac, _)) =
                resolve_ipv6_link_identity_gen(ns_id, rx_ifindex, rx_link_gen)
            {
                let res = process_ipv6_on_if_gen(
                    eth_payload,
                    &eth_hdr,
                    our_mac,
                    rx_ingress_net_stats(),
                    NamespaceId::new(ns_id),
                    rx_ifindex,
                    rx_link_gen,
                    now_ms,
                );
                if let ProcessResult::Reply(reply) = res {
                    let _ = transmit_ipv6_eth_frame_on_if_gen(
                        ns_id,
                        rx_ifindex,
                        rx_link_gen,
                        reply.frame,
                        now_ms,
                    );
                }
            }
        }
        return Ok(());
    }

    // Non-IPv4 L2 frame on TAP: tap AF_PACKET (enforcing VLAN VID demux when not
    // bridge-enslaved) and run L2 bridge switching if enslaved, preserving outer EtherType.
    let vlan_overhead = if vlan_tag.is_some() {
        crate::ethernet::ETH_VLAN_TAG_LEN
    } else {
        0
    };
    let outer_ethertype = if vlan_tag.is_some() {
        crate::ethernet::ETHERTYPE_VLAN
    } else {
        eth_hdr.ethertype
    };
    let pkttype = if eth_hdr.dst.is_broadcast() {
        crate::packet_sock::PACKET_BROADCAST
    } else if eth_hdr.dst.is_multicast() {
        crate::packet_sock::PACKET_MULTICAST
    } else {
        crate::packet_sock::PACKET_HOST
    };
    let br_master = crate::bridge::bridge_master_of(ns_id, in_ifindex);
    let tap_ifindex = if let Some(tag) = vlan_tag {
        if let Some(vlan_idx) =
            crate::vlan::lookup_vlan_by_parent_and_vid(ns_id, in_ifindex, tag.vid)
        {
            crate::vlan::record_vlan_rx(ns_id, vlan_idx, frame.len());
            vlan_idx
        } else if br_master.is_some() {
            in_ifindex
        } else {
            return Ok(());
        }
    } else {
        in_ifindex
    };
    tap_packet_frame_logical(ns_id, tap_ifindex, pkttype, &eth_hdr, eth_payload, frame);
    if let Some(br_ifindex) = br_master {
        if let Some(plan) = crate::bridge::bridge_forward_decision(
            ns_id,
            br_ifindex,
            Some(in_ifindex),
            eth_hdr.src,
            eth_hdr.dst,
            frame.len(),
            now_ms,
        ) {
            if plan.bridge_up
                && frame.len() <= ETH_HEADER_SIZE + vlan_overhead + plan.bridge_mtu as usize
            {
                for (&port, &port_gen) in plan
                    .egress_slice()
                    .iter()
                    .zip(plan.egress_gens_slice().iter())
                {
                    let _ = deliver_raw_l2_out_port(
                        ns_id,
                        port,
                        Some(port_gen),
                        frame,
                        outer_ethertype,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Forward a raw L2 Ethernet frame (any EtherType) out one virtual port (`veth` or `TAP`).
fn deliver_raw_l2_out_port(
    ns_id: u64,
    port_ifindex: u32,
    port_gen: Option<u64>,
    frame: &[u8],
    ethertype: u16,
) -> Result<(), TxError> {
    let vlan_overhead = if ethertype == crate::ethernet::ETHERTYPE_VLAN
        || (frame.len() >= ETH_HEADER_SIZE
            && u16::from_be_bytes([frame[12], frame[13]]) == crate::ethernet::ETHERTYPE_VLAN)
    {
        crate::ethernet::ETH_VLAN_TAG_LEN
    } else {
        0
    };
    if crate::veth::is_veth_ifindex(port_ifindex) {
        let peer = crate::veth::resolve_veth_tx_peer_gen(ns_id, port_ifindex, port_gen)
            .ok_or(TxError::LinkDown)?;
        if frame.len() > ETH_HEADER_SIZE + vlan_overhead + peer.mtu as usize {
            crate::veth::record_veth_tx_drop(peer.src_ifindex);
            return Err(TxError::MessageTooLarge);
        }
        crate::packet_sock::tap_packet_frame(
            ns_id,
            port_ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            frame,
        );
        crate::veth::record_veth_transfer(peer.src_ifindex, peer.peer_ifindex, frame.len());
        let pkttype = if frame.len() >= 6 && frame[0..6] == EthAddr::BROADCAST.0 {
            crate::packet_sock::PACKET_BROADCAST
        } else {
            crate::packet_sock::PACKET_HOST
        };
        crate::packet_sock::tap_packet_frame(
            peer.peer_ns_id,
            peer.peer_ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            pkttype,
            frame,
        );
        Ok(())
    } else if crate::tuntap::is_tuntap_ifindex(port_ifindex) {
        let (mode, mtu, _, _) = crate::tuntap::resolve_tuntap_tx_gen(ns_id, port_ifindex, port_gen)
            .ok_or(TxError::LinkDown)?;
        if mode != crate::tuntap::TunTapMode::Tap {
            return Err(TxError::LinkDown);
        }
        let vlan_overhead = if ethertype == crate::ethernet::ETHERTYPE_VLAN {
            crate::ethernet::ETH_VLAN_TAG_LEN
        } else {
            0
        };
        if frame.len() > ETH_HEADER_SIZE + vlan_overhead + mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        crate::tuntap::enqueue_kernel_to_tuntap_gen(
            ns_id,
            port_ifindex,
            port_gen,
            frame,
            ethertype,
        )
        .map_err(tuntap_err_to_tx_error)?;
        crate::packet_sock::tap_packet_frame(
            ns_id,
            port_ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            frame,
        );
        Ok(())
    } else {
        Err(TxError::LinkDown)
    }
}

/// Shared IPv4 egress firewall (`FirewallTable` + `NF_INET_LOCAL_OUT` + `NF_INET_POST_ROUTING`)
/// and POSTROUTING NAT gate for `AF_PACKET` frame injection across all interface types.
fn filter_and_nat_packet_ipv4(
    ns_id: u64,
    out_ifindex: u32,
    out_ip: Option<Ipv4Addr>,
    raw_ipv4: &[u8],
    is_loopback: bool,
    now_ms: u64,
) -> Result<WirePacket, TxError> {
    let (ip_hdr, _, payload) = if is_loopback {
        parse_ipv4_loopback(raw_ipv4).map_err(|_| TxError::InvalidBuffer)?
    } else {
        parse_ipv4(raw_ipv4).map_err(|_| TxError::InvalidBuffer)?
    };
    let l3_hdr_bytes = &raw_ipv4[..ip_hdr.header_len().min(raw_ipv4.len())];
    egress_firewall_allows_raw_ipv4(
        ns_id,
        &ip_hdr,
        l3_hdr_bytes,
        payload,
        is_loopback,
        out_ifindex,
    )?;
    let mut ip_pkt = WirePacket::try_copy_from_slice(raw_ipv4).map_err(|_| TxError::NoMemory)?;
    if !is_loopback
        && crate::nat::has_nat_or_forward(ns_id)
        && crate::nat::apply_postrouting_nat(
            ns_id,
            out_ifindex,
            out_ip,
            ip_pkt.as_mut_slice(),
            now_ms,
        ) == crate::nat::NatPostroutingOutcome::Drop
    {
        return Err(TxError::FirewallDenied);
    }
    Ok(ip_pkt)
}

/// Transmit a raw frame injected by an `AF_PACKET` socket out `ifindex` in `ns_id`.
///
/// For `ARPHRD_NONE` L3 TUN devices, `frame` is a raw Layer-3 packet (no 14-byte
/// Ethernet header). For all Ethernet-like devices (`lo`, `veth`, `bridge`, `TAP`,
/// `eth0`), `frame` carries an L2 Ethernet header.
pub fn transmit_packet_frame(ns_id: u64, ifindex: u32, frame: &[u8]) -> Result<(), TxError> {
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);

    // Handle L3 TUN (`ARPHRD_NONE`) before parsing an Ethernet header so raw L3
    // packets sent on `AF_PACKET` `SOCK_RAW` are not stripped by 14 bytes.
    if crate::tuntap::is_tuntap_ifindex(ifindex) {
        let (mode, mtu, _, primary_ip) =
            crate::tuntap::resolve_tuntap_tx(ns_id, ifindex).ok_or(TxError::LinkDown)?;
        match mode {
            crate::tuntap::TunTapMode::Tun => {
                if frame.is_empty() {
                    return Err(TxError::InvalidBuffer);
                }
                if frame.len() > mtu as usize {
                    return Err(TxError::MessageTooLarge);
                }
                let ethertype = match frame[0] >> 4 {
                    4 => ETHERTYPE_IPV4,
                    6 => crate::ethernet::ETHERTYPE_IPV6,
                    _ => return Err(TxError::InvalidBuffer),
                };
                if ethertype == ETHERTYPE_IPV4 {
                    let ip_pkt = filter_and_nat_packet_ipv4(
                        ns_id, ifindex, primary_ip, frame, false, now_ms,
                    )?;
                    crate::tuntap::enqueue_kernel_to_tuntap(
                        ns_id,
                        ifindex,
                        ip_pkt.as_slice(),
                        ethertype,
                    )
                    .map_err(tuntap_err_to_tx_error)?;
                    crate::packet_sock::tap_packet_ipv4(
                        ns_id,
                        ifindex,
                        crate::packet_sock::ARPHRD_NONE,
                        crate::packet_sock::PACKET_OUTGOING,
                        EthAddr::ZERO,
                        EthAddr::ZERO,
                        ip_pkt.as_slice(),
                    );
                } else {
                    crate::tuntap::enqueue_kernel_to_tuntap(ns_id, ifindex, frame, ethertype)
                        .map_err(tuntap_err_to_tx_error)?;
                }
                return Ok(());
            }
            crate::tuntap::TunTapMode::Tap => {
                let (eth_hdr, vlan_tag, eth_payload) = crate::ethernet::parse_ethernet_vlan(frame)
                    .map_err(|_| TxError::InvalidBuffer)?;
                let vlan_overhead = if vlan_tag.is_some() {
                    crate::ethernet::ETH_VLAN_TAG_LEN
                } else {
                    0
                };
                if frame.len() > ETH_HEADER_SIZE + vlan_overhead + mtu as usize {
                    return Err(TxError::MessageTooLarge);
                }
                let outer_et = if vlan_tag.is_some() {
                    crate::ethernet::ETHERTYPE_VLAN
                } else {
                    eth_hdr.ethertype
                };
                if eth_hdr.ethertype == ETHERTYPE_IPV4 {
                    let ip_pkt = filter_and_nat_packet_ipv4(
                        ns_id,
                        ifindex,
                        primary_ip,
                        eth_payload,
                        false,
                        now_ms,
                    )?;
                    let l2_prefix = &frame[..ETH_HEADER_SIZE + vlan_overhead];
                    let out_frame = WirePacket::try_from_slices(&[l2_prefix, ip_pkt.as_slice()])
                        .map_err(|_| TxError::NoMemory)?;
                    crate::tuntap::enqueue_kernel_to_tuntap(
                        ns_id,
                        ifindex,
                        out_frame.as_slice(),
                        outer_et,
                    )
                    .map_err(tuntap_err_to_tx_error)?;
                    crate::packet_sock::tap_packet_frame(
                        ns_id,
                        ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        out_frame.as_slice(),
                    );
                } else {
                    crate::tuntap::enqueue_kernel_to_tuntap(ns_id, ifindex, frame, outer_et)
                        .map_err(tuntap_err_to_tx_error)?;
                    crate::packet_sock::tap_packet_frame(
                        ns_id,
                        ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        frame,
                    );
                }
                return Ok(());
            }
        }
    }

    let (eth_hdr, vlan_tag, eth_payload) =
        crate::ethernet::parse_ethernet_vlan(frame).map_err(|_| TxError::InvalidBuffer)?;
    let vlan_overhead = if vlan_tag.is_some() {
        crate::ethernet::ETH_VLAN_TAG_LEN
    } else {
        0
    };
    let outer_ethertype = if vlan_tag.is_some() {
        crate::ethernet::ETHERTYPE_VLAN
    } else {
        eth_hdr.ethertype
    };

    if ifindex == crate::route::IFINDEX_LO {
        if !netns_has_live_loopback(ns_id) {
            return Err(TxError::LinkDown);
        }
        if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            let ip_pkt = filter_and_nat_packet_ipv4(
                ns_id,
                crate::route::IFINDEX_LO,
                None,
                eth_payload,
                true,
                now_ms,
            )?;
            let mut queue = VirtualHopQueue::new();
            match queue.push(VethHop {
                dst_ns_id: ns_id,
                in_ifindex: crate::route::IFINDEX_LO,
                link_gen: None,
                src_mac: eth_hdr.src,
                dst_mac: eth_hdr.dst,
                vlan_id: None,
                depth: 0,
                ip_pkt,
            }) {
                Ok(()) => {
                    crate::packet_sock::tap_packet_frame(
                        ns_id,
                        crate::route::IFINDEX_LO,
                        crate::packet_sock::ARPHRD_LOOPBACK,
                        crate::packet_sock::PACKET_OUTGOING,
                        frame,
                    );
                    deliver_veth_chain_queue(&mut queue, now_ms);
                }
                Err(err) => {
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        } else {
            crate::packet_sock::tap_packet_frame(
                ns_id,
                crate::route::IFINDEX_LO,
                crate::packet_sock::ARPHRD_LOOPBACK,
                crate::packet_sock::PACKET_OUTGOING,
                frame,
            );
            crate::packet_sock::tap_packet_frame(
                ns_id,
                crate::route::IFINDEX_LO,
                crate::packet_sock::ARPHRD_LOOPBACK,
                crate::packet_sock::PACKET_HOST,
                frame,
            );
        }
        return Ok(());
    }

    if crate::veth::is_veth_ifindex(ifindex) {
        let peer = crate::veth::resolve_veth_tx_peer(ns_id, ifindex).ok_or(TxError::LinkDown)?;
        if frame.len() > ETH_HEADER_SIZE + vlan_overhead + peer.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            let ip_pkt = filter_and_nat_packet_ipv4(
                ns_id,
                ifindex,
                peer.src_ip,
                eth_payload,
                false,
                now_ms,
            )?;
            let l2_prefix = &frame[..ETH_HEADER_SIZE + vlan_overhead];
            let mut queue = VirtualHopQueue::new();
            match queue.push(VethHop {
                dst_ns_id: peer.peer_ns_id,
                in_ifindex: peer.peer_ifindex,
                link_gen: Some(peer.peer_link_gen),
                src_mac: eth_hdr.src,
                dst_mac: eth_hdr.dst,
                vlan_id: vlan_tag.map(|t| t.vid),
                depth: 0,
                ip_pkt,
            }) {
                Ok(()) => {
                    if let Some(pushed) = queue.back() {
                        if let Ok(out_frame) =
                            WirePacket::try_from_slices(&[l2_prefix, pushed.ip_pkt.as_slice()])
                        {
                            crate::packet_sock::tap_packet_frame(
                                ns_id,
                                ifindex,
                                crate::packet_sock::ARPHRD_ETHER,
                                crate::packet_sock::PACKET_OUTGOING,
                                out_frame.as_slice(),
                            );
                        }
                    }
                    crate::veth::record_veth_transfer(
                        peer.src_ifindex,
                        peer.peer_ifindex,
                        frame.len(),
                    );
                    deliver_veth_chain_queue(&mut queue, now_ms);
                }
                Err(err) => {
                    crate::veth::record_veth_tx_drop(peer.src_ifindex);
                    NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        } else {
            crate::packet_sock::tap_packet_frame(
                ns_id,
                ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                frame,
            );
            crate::veth::record_veth_transfer(peer.src_ifindex, peer.peer_ifindex, frame.len());
            // Non-IPv4 raw frame across veth: tap peer AF_PACKET AND bridge-switch if peer is enslaved.
            let pkttype = if eth_hdr.dst.is_broadcast() {
                crate::packet_sock::PACKET_BROADCAST
            } else {
                crate::packet_sock::PACKET_HOST
            };
            crate::packet_sock::tap_packet_frame(
                peer.peer_ns_id,
                peer.peer_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                pkttype,
                frame,
            );
            if let Some(br_ifindex) = crate::bridge::bridge_master_of_gen(
                peer.peer_ns_id,
                peer.peer_ifindex,
                Some(peer.peer_link_gen),
            ) {
                if let Some(plan) = crate::bridge::bridge_forward_decision_with_gens(
                    peer.peer_ns_id,
                    br_ifindex,
                    None,
                    Some((peer.peer_ifindex, Some(peer.peer_link_gen))),
                    eth_hdr.src,
                    eth_hdr.dst,
                    frame.len(),
                    now_ms,
                ) {
                    if plan.bridge_up
                        && frame.len() <= ETH_HEADER_SIZE + vlan_overhead + plan.bridge_mtu as usize
                    {
                        for (&port, &port_gen) in plan
                            .egress_slice()
                            .iter()
                            .zip(plan.egress_gens_slice().iter())
                        {
                            let _ = deliver_raw_l2_out_port(
                                peer.peer_ns_id,
                                port,
                                Some(port_gen),
                                frame,
                                outer_ethertype,
                            );
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    if crate::bridge::is_bridge_ifindex(ifindex) {
        let plan = crate::bridge::bridge_forward_decision(
            ns_id,
            ifindex,
            None,
            eth_hdr.src,
            eth_hdr.dst,
            frame.len(),
            now_ms,
        )
        .ok_or(TxError::LinkDown)?;
        if !plan.bridge_up {
            return Err(TxError::LinkDown);
        }
        if frame.len() > ETH_HEADER_SIZE + vlan_overhead + plan.bridge_mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        let br_ip = crate::bridge::bridge_primary_ip(ns_id, ifindex);
        let filtered_ipv4 = if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            Some(filter_and_nat_packet_ipv4(
                ns_id,
                ifindex,
                br_ip,
                eth_payload,
                false,
                now_ms,
            )?)
        } else {
            None
        };
        let l2_prefix = &frame[..ETH_HEADER_SIZE + vlan_overhead];
        let nat_frame = match &filtered_ipv4 {
            Some(ip_pkt) => Some(
                WirePacket::try_from_slices(&[l2_prefix, ip_pkt.as_slice()])
                    .map_err(|_| TxError::NoMemory)?,
            ),
            None => None,
        };
        let eff_frame = nat_frame.as_ref().map(|p| p.as_slice()).unwrap_or(frame);
        let eff_payload = filtered_ipv4
            .as_ref()
            .map(|p| p.as_slice())
            .unwrap_or(eth_payload);
        let is_valid_ipv4 = filtered_ipv4.is_some();
        let mut queue = VirtualHopQueue::new();
        let mut attempted = 0usize;
        let mut succeeded = 0usize;
        let mut first_err: Option<TxError> = None;
        for (&port, &port_gen) in plan
            .egress_slice()
            .iter()
            .zip(plan.egress_gens_slice().iter())
        {
            attempted += 1;
            if is_valid_ipv4 && crate::veth::is_veth_ifindex(port) {
                let Some(peer) = crate::veth::resolve_veth_tx_peer_gen(ns_id, port, Some(port_gen))
                else {
                    first_err.get_or_insert(TxError::LinkDown);
                    continue;
                };
                if eff_payload.len() > peer.mtu as usize {
                    crate::veth::record_veth_tx_drop(peer.src_ifindex);
                    first_err.get_or_insert(TxError::MessageTooLarge);
                    continue;
                }
                match WirePacket::try_copy_from_slice(eff_payload) {
                    Ok(ip_pkt) => match queue.push(VethHop {
                        dst_ns_id: peer.peer_ns_id,
                        in_ifindex: peer.peer_ifindex,
                        link_gen: Some(peer.peer_link_gen),
                        src_mac: eth_hdr.src,
                        dst_mac: eth_hdr.dst,
                        vlan_id: vlan_tag.map(|t| t.vid),
                        depth: 0,
                        ip_pkt,
                    }) {
                        Ok(()) => {
                            crate::packet_sock::tap_packet_frame(
                                ns_id,
                                port,
                                crate::packet_sock::ARPHRD_ETHER,
                                crate::packet_sock::PACKET_OUTGOING,
                                eff_frame,
                            );
                            crate::veth::record_veth_transfer(
                                peer.src_ifindex,
                                peer.peer_ifindex,
                                eff_frame.len(),
                            );
                            succeeded += 1;
                        }
                        Err(err) => {
                            crate::veth::record_veth_tx_drop(peer.src_ifindex);
                            NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                            first_err.get_or_insert(err);
                        }
                    },
                    Err(_) => {
                        crate::veth::record_veth_tx_drop(peer.src_ifindex);
                        NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                        first_err.get_or_insert(TxError::NoMemory);
                    }
                }
            } else {
                match deliver_raw_l2_out_port(
                    ns_id,
                    port,
                    Some(port_gen),
                    eff_frame,
                    outer_ethertype,
                ) {
                    Ok(()) => succeeded += 1,
                    Err(err) => {
                        first_err.get_or_insert(err);
                    }
                }
            }
        }
        if attempted > 0 && succeeded == 0 {
            return Err(first_err.unwrap_or(TxError::QueueFull));
        }
        crate::bridge::record_bridge_tx(ns_id, ifindex, eff_frame.len());
        crate::packet_sock::tap_packet_frame(
            ns_id,
            ifindex,
            crate::packet_sock::ARPHRD_ETHER,
            crate::packet_sock::PACKET_OUTGOING,
            eff_frame,
        );
        if !queue.is_empty() {
            deliver_veth_chain_queue(&mut queue, now_ms);
        }
        return Ok(());
    }

    if crate::vlan::is_vlan_ifindex(ifindex) {
        let target = crate::vlan::resolve_vlan_tx(ns_id, ifindex).ok_or(TxError::LinkDown)?;
        if eth_payload.len() > target.mtu as usize {
            return Err(TxError::MessageTooLarge);
        }
        let filtered_v4 = if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            Some(filter_and_nat_packet_ipv4(
                ns_id,
                ifindex,
                target.src_ip,
                eth_payload,
                false,
                now_ms,
            )?)
        } else {
            None
        };
        let l3_payload = filtered_v4.as_deref().unwrap_or(eth_payload);
        let tagged = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
            eth_hdr.dst,
            eth_hdr.src,
            crate::ethernet::VlanTag::new(target.vlan_id),
            eth_hdr.ethertype,
            &[l3_payload],
        )
        .map_err(|_| TxError::NoMemory)?;
        let tagged_len = tagged.len();
        let res = if target.parent_ifindex == crate::route::IFINDEX_ETH0 {
            if !crate::socket::netns_eth0_is_up(ns_id) {
                return Err(TxError::LinkDown);
            }
            if l3_payload.len() > crate::socket::netns_eth0_mtu(ns_id) as usize {
                return Err(TxError::MessageTooLarge);
            }
            let dev = resolve_authorized_tx_device(ns_id)?;
            let dma = alloc_dma_buffer(DMA_PAGE_SIZE).map_err(|_| TxError::NoBuffers)?;
            let mut buf = NetBuf::with_defaults(dma).ok_or(TxError::NoBuffers)?;
            let data = buf.push_tail(tagged_len).ok_or(TxError::InvalidBuffer)?;
            data.copy_from_slice(tagged.as_slice());
            tap_packet_frame_logical(
                ns_id,
                target.vlan_ifindex,
                crate::packet_sock::PACKET_OUTGOING,
                &eth_hdr,
                l3_payload,
                tagged.as_slice(),
            );
            crate::packet_sock::tap_packet_frame(
                ns_id,
                crate::route::IFINDEX_ETH0,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                buf.data(),
            );
            dev.transmit(buf).map_err(|(err, _)| err)
        } else if crate::veth::is_veth_ifindex(target.parent_ifindex) {
            let peer = crate::veth::resolve_veth_tx_peer_gen(
                ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
            )
            .ok_or(TxError::LinkDown)?;
            if l3_payload.len() > peer.mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            if let Some(ip_pkt) = filtered_v4 {
                let mut queue = VirtualHopQueue::new();
                match queue.push(VethHop {
                    dst_ns_id: peer.peer_ns_id,
                    in_ifindex: peer.peer_ifindex,
                    link_gen: Some(peer.peer_link_gen),
                    src_mac: eth_hdr.src,
                    dst_mac: eth_hdr.dst,
                    vlan_id: Some(target.vlan_id),
                    depth: 0,
                    ip_pkt,
                }) {
                    Ok(()) => {
                        if crate::packet_sock::has_active_packet_sockets() {
                            if let Some(pushed) = queue.back() {
                                if let Ok(untagged) = try_build_ethernet_frame_from_parts(
                                    eth_hdr.dst,
                                    eth_hdr.src,
                                    ETHERTYPE_IPV4,
                                    &[pushed.ip_pkt.as_slice()],
                                ) {
                                    crate::packet_sock::tap_packet_frame(
                                        ns_id,
                                        target.vlan_ifindex,
                                        crate::packet_sock::ARPHRD_ETHER,
                                        crate::packet_sock::PACKET_OUTGOING,
                                        untagged.as_slice(),
                                    );
                                }
                            }
                        }
                        crate::packet_sock::tap_packet_frame(
                            ns_id,
                            target.parent_ifindex,
                            crate::packet_sock::ARPHRD_ETHER,
                            crate::packet_sock::PACKET_OUTGOING,
                            tagged.as_slice(),
                        );
                        crate::veth::record_veth_transfer(
                            target.parent_ifindex,
                            peer.peer_ifindex,
                            tagged_len,
                        );
                        deliver_veth_chain_queue(&mut queue, now_ms);
                    }
                    Err(err) => {
                        record_veth_hop_drop(target.parent_ifindex, true);
                        return Err(err);
                    }
                }
            } else if eth_hdr.ethertype == ETHERTYPE_IPV6 {
                let mut queue = Ipv6VirtualHopQueue::new();
                match queue.push(Ipv6VirtualHop {
                    ns_id: peer.peer_ns_id,
                    ifindex: peer.peer_ifindex,
                    link_gen: Some(peer.peer_link_gen),
                    egress: false,
                    vlan_id: Some(target.vlan_id),
                    rx_mac: peer.peer_mac,
                    depth: 1,
                    frame: tagged,
                }) {
                    Ok(()) => {
                        if crate::packet_sock::has_active_packet_sockets() {
                            if let Ok(untagged) = try_build_ethernet_frame_from_parts(
                                eth_hdr.dst,
                                eth_hdr.src,
                                ETHERTYPE_IPV6,
                                &[l3_payload],
                            ) {
                                crate::packet_sock::tap_packet_frame(
                                    ns_id,
                                    target.vlan_ifindex,
                                    crate::packet_sock::ARPHRD_ETHER,
                                    crate::packet_sock::PACKET_OUTGOING,
                                    untagged.as_slice(),
                                );
                            }
                        }
                        if let Some(pushed) = queue.back() {
                            crate::packet_sock::tap_packet_frame(
                                ns_id,
                                target.parent_ifindex,
                                crate::packet_sock::ARPHRD_ETHER,
                                crate::packet_sock::PACKET_OUTGOING,
                                pushed.frame.as_slice(),
                            );
                        }
                        crate::veth::record_veth_transfer(
                            target.parent_ifindex,
                            peer.peer_ifindex,
                            tagged_len,
                        );
                        drain_ipv6_virtual_hops(&mut queue, now_ms);
                    }
                    Err(err) => {
                        record_veth_hop_drop(target.parent_ifindex, true);
                        return Err(err);
                    }
                }
            } else {
                let untagged_opt = if crate::packet_sock::has_active_packet_sockets() {
                    try_build_ethernet_frame_from_parts(
                        eth_hdr.dst,
                        eth_hdr.src,
                        eth_hdr.ethertype,
                        &[l3_payload],
                    )
                    .ok()
                } else {
                    None
                };
                if let Some(ref untagged) = untagged_opt {
                    crate::packet_sock::tap_packet_frame(
                        ns_id,
                        target.vlan_ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        crate::packet_sock::PACKET_OUTGOING,
                        untagged.as_slice(),
                    );
                }
                crate::packet_sock::tap_packet_frame(
                    ns_id,
                    target.parent_ifindex,
                    crate::packet_sock::ARPHRD_ETHER,
                    crate::packet_sock::PACKET_OUTGOING,
                    tagged.as_slice(),
                );
                crate::veth::record_veth_transfer(
                    target.parent_ifindex,
                    peer.peer_ifindex,
                    tagged_len,
                );
                // VLAN-aware non-IP L2 peer ingress: demux to matching peer VLAN
                // (delivering the logical untagged Ethernet frame) and/or bridge-switch
                // the 802.1Q tagged frame when the peer veth is enslaved.
                let peer_br = crate::bridge::bridge_master_of_gen(
                    peer.peer_ns_id,
                    peer.peer_ifindex,
                    Some(peer.peer_link_gen),
                );
                let peer_vlan = crate::vlan::lookup_vlan_by_parent_and_vid_checked(
                    peer.peer_ns_id,
                    peer.peer_ifindex,
                    Some(peer.peer_link_gen),
                    target.vlan_id,
                    None,
                );
                if let Some((peer_vlan_idx, peer_vlan_gen)) = peer_vlan {
                    if let Some(vlan_tx) = crate::vlan::resolve_vlan_tx_gen(
                        peer.peer_ns_id,
                        peer_vlan_idx,
                        Some(peer_vlan_gen),
                    ) {
                        let peer_mac = if vlan_tx.mac != EthAddr::ZERO {
                            vlan_tx.mac
                        } else {
                            peer.peer_mac
                        };
                        let pkttype = classify_eth_rx_pkttype(eth_hdr.dst, peer_mac);
                        crate::vlan::record_vlan_rx(peer.peer_ns_id, peer_vlan_idx, tagged_len);
                        if let Some(ref untagged) = untagged_opt {
                            crate::packet_sock::tap_packet_frame(
                                peer.peer_ns_id,
                                peer_vlan_idx,
                                crate::packet_sock::ARPHRD_ETHER,
                                pkttype,
                                untagged.as_slice(),
                            );
                        }
                    }
                } else if peer_br.is_some() {
                    let pkttype = classify_eth_rx_pkttype(eth_hdr.dst, peer.peer_mac);
                    crate::packet_sock::tap_packet_frame(
                        peer.peer_ns_id,
                        peer.peer_ifindex,
                        crate::packet_sock::ARPHRD_ETHER,
                        pkttype,
                        tagged.as_slice(),
                    );
                }
                if let Some(br_ifindex) = peer_br {
                    if let Some(plan) = crate::bridge::bridge_forward_decision_with_gens(
                        peer.peer_ns_id,
                        br_ifindex,
                        None,
                        Some((peer.peer_ifindex, Some(peer.peer_link_gen))),
                        eth_hdr.src,
                        eth_hdr.dst,
                        tagged_len,
                        now_ms,
                    ) {
                        if plan.bridge_up
                            && tagged_len
                                <= ETH_HEADER_SIZE
                                    + crate::ethernet::ETH_VLAN_TAG_LEN
                                    + plan.bridge_mtu as usize
                        {
                            for (&port, &port_gen) in plan
                                .egress_slice()
                                .iter()
                                .zip(plan.egress_gens_slice().iter())
                            {
                                let _ = deliver_raw_l2_out_port(
                                    peer.peer_ns_id,
                                    port,
                                    Some(port_gen),
                                    tagged.as_slice(),
                                    crate::ethernet::ETHERTYPE_VLAN,
                                );
                            }
                        }
                    }
                }
            }
            Ok(())
        } else if crate::tuntap::is_tuntap_ifindex(target.parent_ifindex) {
            let (mode, parent_mtu, _, _) = crate::tuntap::resolve_tuntap_tx_gen(
                ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
            )
            .ok_or(TxError::LinkDown)?;
            if mode != crate::tuntap::TunTapMode::Tap {
                return Err(TxError::LinkDown);
            }
            if l3_payload.len() > parent_mtu as usize {
                return Err(TxError::MessageTooLarge);
            }
            crate::tuntap::enqueue_kernel_to_tuntap_gen(
                ns_id,
                target.parent_ifindex,
                Some(target.parent_link_gen),
                tagged.as_slice(),
                crate::ethernet::ETHERTYPE_VLAN,
            )
            .map_err(tuntap_err_to_tx_error)?;
            tap_packet_frame_logical(
                ns_id,
                target.vlan_ifindex,
                crate::packet_sock::PACKET_OUTGOING,
                &eth_hdr,
                l3_payload,
                tagged.as_slice(),
            );
            crate::packet_sock::tap_packet_frame(
                ns_id,
                target.parent_ifindex,
                crate::packet_sock::ARPHRD_ETHER,
                crate::packet_sock::PACKET_OUTGOING,
                tagged.as_slice(),
            );
            Ok(())
        } else {
            Err(TxError::LinkDown)
        };
        if res.is_ok() {
            crate::vlan::record_vlan_tx(ns_id, target.vlan_ifindex, tagged_len);
        }
        return res;
    }

    if ifindex == crate::route::IFINDEX_ETH0 {
        if eth_hdr.ethertype == ETHERTYPE_IPV4 {
            let eth0_ip = tx_net_config(ns_id).ok().map(|c| c.our_ip);
            let ip_pkt = filter_and_nat_packet_ipv4(
                ns_id,
                crate::route::IFINDEX_ETH0,
                eth0_ip,
                eth_payload,
                false,
                now_ms,
            )?;
            return forward_ipv4_out_eth0(ns_id, ip_pkt.as_slice());
        }
        return Err(TxError::InvalidBuffer);
    }

    Err(TxError::LinkDown)
}

/// Transmit a complete IPv4 packet built by an `AF_INET` `SOCK_RAW` socket in `ns_id`.
pub fn transmit_raw_ipv4(ns_id: u64, ip_bytes: &[u8]) -> Result<(), TxError> {
    let (ip_hdr, _, payload) = parse_ipv4_loopback(ip_bytes).map_err(|_| TxError::InvalidBuffer)?;
    let l3_hdr_bytes = &ip_bytes[..ip_hdr.header_len().min(ip_bytes.len())];
    let now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(0);
    let eth0_ip = tx_net_config(ns_id).ok().map(|c| c.our_ip);

    // Local delivery (127.0.0.0/8, local virtual IP, or local eth0 IP).
    let is_local_dst = ip_hdr.dst.is_loopback()
        || is_local_virtual_ip(ns_id, ip_hdr.dst)
        || eth0_ip == Some(ip_hdr.dst);

    if is_local_dst {
        egress_firewall_allows_raw_ipv4(
            ns_id,
            &ip_hdr,
            l3_hdr_bytes,
            payload,
            true,
            crate::route::IFINDEX_LO,
        )?;
        let ip_pkt = WirePacket::try_copy_from_slice(ip_bytes).map_err(|_| TxError::NoMemory)?;
        if !netns_has_live_loopback(ns_id) {
            return Err(TxError::LinkDown);
        }
        let mut queue = VirtualHopQueue::new();
        match queue.push(VethHop {
            dst_ns_id: ns_id,
            in_ifindex: crate::route::IFINDEX_LO,
            link_gen: None,
            src_mac: EthAddr::ZERO,
            dst_mac: EthAddr::ZERO,
            vlan_id: None,
            depth: 0,
            ip_pkt,
        }) {
            Ok(()) => {
                if let Some(pushed) = queue.back() {
                    crate::packet_sock::tap_packet_ipv4(
                        ns_id,
                        crate::route::IFINDEX_LO,
                        crate::packet_sock::ARPHRD_LOOPBACK,
                        crate::packet_sock::PACKET_OUTGOING,
                        EthAddr::ZERO,
                        EthAddr::ZERO,
                        pushed.ip_pkt.as_slice(),
                    );
                }
                deliver_veth_chain_queue(&mut queue, now_ms);
                return Ok(());
            }
            Err(err) => {
                NET_RX_SOFTIRQ_STATS.dropped.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        }
    }

    // Refuse loopback source addresses on non-loopback egress (anti-spoofing).
    if ip_hdr.src.is_loopback() {
        return Err(TxError::InvalidBuffer);
    }

    let out_ifindex = match route_lookup_v4_for_ns(ns_id, ip_hdr.dst, eth0_ip) {
        Some(
            crate::route::RouteLookupV4::OnLink { ifindex }
            | crate::route::RouteLookupV4::Gateway { ifindex, .. },
        ) => ifindex,
        _ => return Err(TxError::LinkDown),
    };

    let nft_gen_before = nft_current_generation();
    egress_firewall_allows_raw_ipv4(ns_id, &ip_hdr, l3_hdr_bytes, payload, false, out_ifindex)?;

    let mut ip_pkt = WirePacket::try_copy_from_slice(ip_bytes).map_err(|_| TxError::NoMemory)?;

    if crate::is_virtual_ifindex(out_ifindex) {
        let mut queue = VirtualHopQueue::new();
        dispatch_ipv4_out_virtual(
            ns_id,
            out_ifindex,
            ip_pkt,
            now_ms,
            &mut queue,
            false,
            Some(nft_gen_before),
            0,
        )?;
        if !queue.is_empty() {
            deliver_veth_chain_queue(&mut queue, now_ms);
        }
        return Ok(());
    }

    if out_ifindex == crate::route::IFINDEX_ETH0 {
        if crate::nat::has_nat_or_forward(ns_id)
            && crate::nat::apply_postrouting_nat(
                ns_id,
                crate::route::IFINDEX_ETH0,
                eth0_ip,
                ip_pkt.as_mut_slice(),
                now_ms,
            ) == crate::nat::NatPostroutingOutcome::Drop
        {
            return Err(TxError::FirewallDenied);
        }
        return forward_ipv4_out_eth0(ns_id, ip_pkt.as_slice());
    }

    Err(TxError::LinkDown)
}

// ============================================================================
// Firewall Helpers
// ============================================================================

/// Build original IP header snapshot for ICMP reject response.
///
/// Per RFC 792, ICMP error messages include the original IP header + first 8 bytes
/// of the original payload (L4 header).
///
/// # R64-3 NOTE: Current implementation reconstructs the IP header from parsed fields
/// rather than copying the original bytes. This means:
/// - IP options are not included (assumes IHL=5)
/// - Checksum is recalculated
///
/// A more RFC-compliant implementation would pass through the original packet slice.
/// This is acceptable for most cases but may cause issues with packets containing
/// IP options. Future improvement: pass original IP header bytes through the call chain.
fn build_original_ip_for_reject(ip_hdr: &Ipv4Header, l4_bytes: &[u8]) -> WirePacket {
    let quoted_len = cmp::min(l4_bytes.len(), 8);
    let mut hdr = [0u8; IPV4_HEADER_MIN_LEN];

    // Build minimal header snapshot from the parsed fields
    hdr[0] = 0x45; // Version + IHL (no options)
    hdr[1] = ip_hdr.dscp_ecn;
    let total_len = (IPV4_HEADER_MIN_LEN + quoted_len) as u16;
    hdr[2..4].copy_from_slice(&total_len.to_be_bytes());
    hdr[4..6].copy_from_slice(&ip_hdr.identification.to_be_bytes());
    hdr[6..8].copy_from_slice(&ip_hdr.flags_fragment.to_be_bytes());
    hdr[8] = ip_hdr.ttl;
    hdr[9] = ip_hdr.protocol;
    hdr[12..16].copy_from_slice(&ip_hdr.src.0);
    hdr[16..20].copy_from_slice(&ip_hdr.dst.0);
    let checksum = compute_checksum(&hdr, IPV4_HEADER_MIN_LEN);
    hdr[10..12].copy_from_slice(&checksum.to_be_bytes());

    // The firewall quote is an admitted wire owner and cannot
    // escape the global heap proof while a reject is being assembled.
    WirePacket::try_from_slices(&[&hdr, &l4_bytes[..quoted_len]]).unwrap_or_default()
}

/// Apply firewall verdict, generating response if needed.
///
/// Returns `Some(ProcessResult)` if the packet should be dropped/rejected,
/// or `None` if the packet should be accepted and processing should continue.
fn apply_firewall_verdict(
    verdict: &FirewallVerdict,
    packet: &FirewallPacket,
    ip_hdr: &Ipv4Header,
    eth_hdr: &EthHeader,
    l4_bytes: &[u8],
    now_ms: u64,
) -> Option<ProcessResult> {
    crate::firewall::log_match(verdict, packet, now_ms);

    match verdict.action {
        FirewallAction::Accept => None,
        FirewallAction::Drop => Some(ProcessResult::Dropped(DropReason::Firewall {
            rule_id: verdict.rule_id,
            rejected: false,
        })),
        FirewallAction::Reject { icmp_code } => {
            // Don't send ICMP errors to broadcast/multicast
            if ip_hdr.dst.is_broadcast() || ip_hdr.dst.is_multicast() {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: verdict.rule_id,
                    rejected: true,
                }));
            }

            // For TCP rejections, send a TCP RST per RFC 793 instead of ICMP
            // This is more appropriate for TCP as RST immediately terminates the connection
            // and is the standard response for rejected TCP traffic.
            if packet.proto == Ipv4Proto::Tcp {
                if let Ok(tcp_hdr) = parse_tcp_header(l4_bytes) {
                    let hdr_len = tcp_hdr.header_len();
                    if l4_bytes.len() >= hdr_len && hdr_len >= TCP_HEADER_MIN_LEN {
                        let tcp_payload = &l4_bytes[hdr_len..];

                        let is_ack = tcp_hdr.flags & TCP_FLAG_ACK != 0;
                        let is_syn = tcp_hdr.flags & TCP_FLAG_SYN != 0;
                        let is_fin = tcp_hdr.flags & TCP_FLAG_FIN != 0;

                        // RFC 793: If ACK was set, RST seq = incoming ACK number, no ACK flag
                        // If ACK was not set, RST seq = 0, ACK = incoming SEQ + segment length
                        let (seq_num, ack_num, flags) = if is_ack {
                            (tcp_hdr.ack_num, 0, TCP_FLAG_RST)
                        } else {
                            let mut seg_len = tcp_payload.len() as u32;
                            if is_syn {
                                seg_len = seg_len.wrapping_add(1);
                            }
                            if is_fin {
                                seg_len = seg_len.wrapping_add(1);
                            }
                            let computed_ack = tcp_hdr.seq_num.wrapping_add(seg_len);
                            (0, computed_ack, TCP_FLAG_RST | TCP_FLAG_ACK)
                        };

                        let rst_segment = build_tcp_segment(
                            ip_hdr.dst, // Our IP as source
                            ip_hdr.src, // Original source as destination
                            tcp_hdr.dst_port,
                            tcp_hdr.src_port,
                            seq_num,
                            ack_num,
                            flags,
                            0,   // Window size
                            &[], // No payload
                        );
                        if rst_segment.is_empty() {
                            return Some(ProcessResult::Dropped(DropReason::Firewall {
                                rule_id: verdict.rule_id,
                                rejected: true,
                            }));
                        }

                        let ip_reply = build_ipv4_header(
                            ip_hdr.dst,
                            ip_hdr.src,
                            Ipv4Proto::Tcp,
                            rst_segment.len() as u16,
                            64,
                        );

                        let frame = build_ethernet_frame_from_parts(
                            eth_hdr.src,
                            eth_hdr.dst,
                            ETHERTYPE_IPV4,
                            &[&ip_reply, &rst_segment],
                        );
                        // Drop on empty-OOM frame instead of emitting
                        // a runt RST frame or accepting.
                        if frame.is_empty() {
                            return Some(ProcessResult::Dropped(DropReason::Firewall {
                                rule_id: verdict.rule_id,
                                rejected: true,
                            }));
                        }

                        return Some(ProcessResult::Reply(
                            PreparedReply::new(frame).with_firewall_reject(),
                        ));
                    }
                }
                // If TCP header parsing fails, fall through to ICMP response
            }

            // Build ICMP destination unreachable for non-TCP protocols
            let quoted = build_original_ip_for_reject(ip_hdr, l4_bytes);
            if quoted.is_empty() {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: verdict.rule_id,
                    rejected: true,
                }));
            }
            let icmp = match build_dest_unreachable_limited(icmp_code, &quoted, now_ms) {
                Ok(packet) => packet,
                Err(_) => {
                    return Some(ProcessResult::Dropped(DropReason::Firewall {
                        rule_id: verdict.rule_id,
                        rejected: true,
                    }));
                }
            };
            // Mediated after the ICMP rate limiter (inside the builder), so a
            // denying policy cannot be driven into unthrottled audit records.
            if !icmp_control_allowed(
                lsm::NetControlOp::IcmpError,
                ip_hdr.dst,
                ip_hdr.src,
                ICMP_TYPE_DEST_UNREACHABLE,
                icmp_code,
            ) {
                return Some(ProcessResult::Dropped(DropReason::PolicyDenied));
            }
            let ip_reply = build_ipv4_header(
                ip_hdr.dst,
                ip_hdr.src,
                Ipv4Proto::Icmp,
                icmp.len() as u16,
                64,
            );

            let frame = build_ethernet_frame_from_parts(
                eth_hdr.src,
                eth_hdr.dst,
                ETHERTYPE_IPV4,
                &[&ip_reply, &icmp],
            );
            // Drop on empty-OOM frame instead of emitting a runt
            // ICMP-reject frame or accepting.
            if frame.is_empty() {
                return Some(ProcessResult::Dropped(DropReason::Firewall {
                    rule_id: verdict.rule_id,
                    rejected: true,
                }));
            }

            Some(ProcessResult::Reply(
                PreparedReply::new(frame).with_firewall_reject(),
            ))
        }
    }
}

// ============================================================================
// RX-INGRESS: bounded process-context polling (bring-up)
// ============================================================================

/// Frames drained per throttled background poll. Bounds the work one
/// deferred-work pass can absorb (Safety > Speed: a flood cannot monopolize a
/// syscall-return / reschedule path — excess frames wait for the next pass).
pub const RX_INGRESS_POLL_BUDGET: usize = crate::napi::NAPI_POLL_WEIGHT;

// Round-18 invariant: the stateless per-device fair quantum only guarantees
// every device a slot when the budget covers the device count; with a smaller
// budget the first productive devices win every poll. The production entry
// must never be in that regime.
const _: () = assert!(
    RX_INGRESS_POLL_BUDGET >= crate::MAX_NET_DEVICES,
    "background RX budget must cover every registrable device (fairness invariant)"
);

/// RX-COMPLETION: buffers in the shared production RX
/// pool. Fixed at construction (`BufPool` never re-grows), so this constant
/// IS the hard DMA bound for external-device RX: 256 x 4 KiB pages = 1 MiB
/// of physical memory — deliberately OUTSIDE heap admission (DMA pages are
/// not heap-arena bytes; charging them into a `HeapClass` would falsify the
/// coexistence ledger, Codex round-21/22). Visibility instead via
/// [`rx_ingress_pool_stats`].
pub const RX_BUF_POOL_SIZE: usize = 256;

/// The most pool buffers one device may OWN at a time — posted descriptors
/// plus completed-but-undelivered plus recycle-pending (the
/// `NetDevice::rx_owned_rx_buffers` invariant). Bounds how much of the
/// shared pool a single device can pin while giving external NICs enough
/// hardware RX ring depth (~192 KiB) to absorb modern TCP bursts without
/// overflowing the VirtIO RX ring. Preserves POOL_SIZE / CAP = 2 devices.
pub const RX_DEVICE_OUTSTANDING_CAP: usize = 128;

const _: () = assert!(RX_DEVICE_OUTSTANDING_CAP >= 1);
const _: () = assert!(RX_BUF_POOL_SIZE >= RX_DEVICE_OUTSTANDING_CAP);

/// Compute the per-device RX buffer cap from the shared pool so every
/// registered RX-replenishment-capable device (up to `MAX_NET_DEVICES`) is
/// guaranteed a fair share of `RX_BUF_POOL_SIZE` from initial stocking:
/// - 1..=2 devices: `RX_DEVICE_OUTSTANDING_CAP` (128 each)
/// - 3..=8 devices: `RX_BUF_POOL_SIZE / rx_replenishing_devices` (85 for 3,
///   64 for 4, ..., 32 for 8), preventing the first two NICs from pinning all
///   256 pool buffers and starving a third NIC moved into a child namespace.
#[inline]
fn effective_rx_device_cap(rx_replenishing_devices: usize) -> usize {
    let share = RX_BUF_POOL_SIZE / rx_replenishing_devices.max(1);
    RX_DEVICE_OUTSTANDING_CAP.min(share.max(1))
}

/// Minimum spacing between throttled background polls when no MSI/NAPI
/// reschedule hint is pending. Kept at 1 ms so fallback polling never adds
/// 10 ms stalls per RTT while IRQ-driven RX bypasses this interval immediately.
const RX_INGRESS_MIN_INTERVAL_MS: u64 = 1;

/// Loop-level RX ingress telemetry, distinct from the per-frame `NetStats`
/// that `process_frame` maintains (those count protocol outcomes; these count
/// drain-loop outcomes the protocol layer never sees).
struct RxIngressStats {
    /// Device `receive()` errors (bounded to one per device per poll).
    rx_errors: AtomicU64,
    /// Polls skipped fail-closed because the attributed owner context was
    /// unavailable/unusable (no root config, or zero-MAC autodetect pending).
    /// Deliberately a SKIP counter, not a drop counter (round-17): nothing is
    /// dequeued on this path — frames stay on their device queues and are
    /// retried next pass. Becomes a per-frame drop counter only when
    /// per-device attribution lands (a frame from a destroyed owner must then
    /// be consumed and dropped, not left queued forever).
    owner_unavailable_skips: AtomicU64,
    /// Ingress-generated replies that failed `transmit_prepared_reply` and
    /// were dropped (bring-up policy: count + drop, never stall the drain).
    reply_tx_failures: AtomicU64,
    /// Polls that consumed their entire frame budget (work may remain).
    budget_exhausted: AtomicU64,
    /// Shared-pool construction attempts rolled back for falling short of
    /// `RX_BUF_POOL_SIZE` (full-or-retry policy — an under-provisioned
    /// candidate is dropped whole and the next poll retries) or failing
    /// fallible metadata allocation.
    pool_init_failures: AtomicU64,
    /// Replenish passes where a PARTICIPATING device posted fewer buffers
    /// than requested (descriptor/headroom shortfalls; round-23 finding 3).
    /// Non-participating devices (synthetics that refuse pool stocking) are
    /// excluded — their permanent shortfall is noise, and pool-empty draws
    /// are counted separately by `BufPool::pool_empty_allocs`, which a
    /// refusing stub never touches.
    replenish_shortfalls: AtomicU64,
}

static RX_INGRESS_STATS: RxIngressStats = RxIngressStats {
    rx_errors: AtomicU64::new(0),
    owner_unavailable_skips: AtomicU64::new(0),
    reply_tx_failures: AtomicU64::new(0),
    budget_exhausted: AtomicU64::new(0),
    pool_init_failures: AtomicU64::new(0),
    replenish_shortfalls: AtomicU64::new(0),
};

/// Protocol-layer stats instance fed to `process_frame` by the ingress loop
/// (there is no other production RX caller, so this is the loop's own ledger).
static RX_INGRESS_NET_STATS: NetStats = NetStats::new();

/// Count of active RX ingress polls across all devices/CPUs. Used by
/// [`quiesce_rx_ingress_background`] as a wait-for-idle barrier while per-device
/// `RX_INGRESS_SCRATCH[reg_idx]` locks provide non-reentrant per-NIC exclusion
/// without serializing independent NICs globally.
static RX_INGRESS_ACTIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Timestamp (ms) of the last throttled background poll, updated monotonically via CAS.
static RX_INGRESS_LAST_POLL_MS: AtomicU64 = AtomicU64::new(0);

/// Count of live [`RxIngressQuiesceGuard`]s. Non-zero => the THROTTLED
/// background entry is a no-op. A depth counter (not a bool) so overlapping
/// test scopes compose and cannot unbalance each other.
static RX_INGRESS_BG_QUIESCE_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Copy-out snapshot of the loop-level RX ingress counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RxIngressCounters {
    pub rx_errors: u64,
    pub owner_unavailable_skips: u64,
    pub reply_tx_failures: u64,
    pub budget_exhausted: u64,
    pub pool_init_failures: u64,
    pub replenish_shortfalls: u64,
}

/// Snapshot the loop-level RX ingress counters (test/diagnostic observability).
pub fn rx_ingress_counters() -> RxIngressCounters {
    RxIngressCounters {
        rx_errors: RX_INGRESS_STATS.rx_errors.load(Ordering::Relaxed),
        owner_unavailable_skips: RX_INGRESS_STATS
            .owner_unavailable_skips
            .load(Ordering::Relaxed),
        reply_tx_failures: RX_INGRESS_STATS.reply_tx_failures.load(Ordering::Relaxed),
        budget_exhausted: RX_INGRESS_STATS.budget_exhausted.load(Ordering::Relaxed),
        pool_init_failures: RX_INGRESS_STATS.pool_init_failures.load(Ordering::Relaxed),
        replenish_shortfalls: RX_INGRESS_STATS
            .replenish_shortfalls
            .load(Ordering::Relaxed),
    }
}

/// The protocol-layer stats ledger the ingress loop feeds to `process_frame`
/// (test/diagnostic observability — e.g. ARP reply/learn counters for frames
/// that entered through a registered device rather than a direct test call).
pub fn rx_ingress_net_stats() -> &'static NetStats {
    &RX_INGRESS_NET_STATS
}

/// Scoped quiescence of the THROTTLED background RX poll (deterministic-test
/// aid). While at least one guard is live, `rx_ingress_poll_throttled` is a
/// no-op; explicit `rx_ingress_poll` calls are unaffected. Dropping the guard
/// re-enables background polling (depth-counted, so scopes compose).
///
/// Why tests need this: idle-loop `schedule()` on any CPU drives the
/// background poll, and a background steal of a planted frame would process
/// it at the REAL clock against fake-clock ARP token buckets/TTLs (entries
/// learned at real uptime then look expired to the test's fake-clock
/// lookups). Production never constructs one; the only effect while held is
/// that background frames wait on their device queues.
pub struct RxIngressQuiesceGuard(());

/// Quiesce the throttled background RX poll for the guard's lifetime.
///
/// Round-17: this is a BARRIER, not just a flag — when this returns, no
/// in-flight background poll remains and none can start. A poll that read a
/// zero depth before our increment became visible necessarily holds
/// `RX_INGRESS_ACTIVE` (the authoritative depth check happens INSIDE the
/// guard), so waiting for the guard to clear waits that poll out; polls are
/// budget-bounded, so the wait is microsecond-scale. SeqCst on the depth
/// pairs with the SeqCst re-check in the throttled entry.
///
/// Caller contract (round-18): never construct one from inside RX frame
/// processing, and never while holding a lock the active poll may need
/// (device mutex, registry, ARP cache, socket/conntrack) — the wait-for-idle
/// spin would deadlock against the poll it is waiting out.
pub fn quiesce_rx_ingress_background() -> RxIngressQuiesceGuard {
    RX_INGRESS_BG_QUIESCE_DEPTH.fetch_add(1, Ordering::SeqCst);
    while RX_INGRESS_ACTIVE_COUNT.load(Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }
    RxIngressQuiesceGuard(())
}

impl Drop for RxIngressQuiesceGuard {
    fn drop(&mut self) {
        RX_INGRESS_BG_QUIESCE_DEPTH.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The shared production RX buffer pool (bound: [`RX_BUF_POOL_SIZE`]).
/// Installed FULL-OR-NEVER by [`ensure_rx_ingress_pool`]; absent until the
/// first successful construction.
static RX_INGRESS_POOL: Once<BufPool> = Once::new();

/// One coherent snapshot of the shared RX pool (test/diagnostic
/// observability). `dma_bytes` reports ACTUAL mapped bytes — which the
/// full-or-retry install policy keeps equal to the configured bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RxPoolStats {
    pub total: usize,
    pub available: usize,
    pub in_use: usize,
    pub dma_bytes: usize,
    pub pool_empty_allocs: u64,
}

/// Snapshot the shared RX pool, or `None` while no pool is installed
/// (construction not yet attempted, or every attempt so far fell short and
/// rolled back — `pool_init_failures` counts those).
pub fn rx_ingress_pool_stats() -> Option<RxPoolStats> {
    let pool = RX_INGRESS_POOL.get()?;
    // ONE `available` read keeps the (available, in_use) pair coherent
    // (`BufPool::in_use` would re-take the lock and could tear the pair).
    let available = pool.available();
    Some(RxPoolStats {
        total: pool.total(),
        available,
        in_use: pool.total() - available,
        dma_bytes: pool.total() * DMA_PAGE_SIZE,
        pool_empty_allocs: pool.pool_empty_allocs(),
    })
}

/// Get-or-construct the shared RX pool, FULL-OR-RETRY (Codex round-22 R1):
/// a construction attempt that cannot allocate every buffer is dropped whole
/// (its pages free immediately), counted in `pool_init_failures`, and the
/// next poll retries — the 10 ms background throttle is the natural bounded
/// backoff, so no extra retry state exists. Only an exact-size pool is ever
/// installed: sizing, tests, and the starvation bound all reason about ONE
/// capacity, and an empty or partial pool is unrepresentable.
///
/// Caller MUST hold `RX_INGRESS_ACTIVE` — the non-reentrant drain guard
/// doubles as the construction lock, so concurrent double-construction
/// (and a racing double `call_once`) is structurally impossible.
/// Serializes first-time construction of [`RX_INGRESS_POOL`] so concurrent
/// multi-CPU polls cannot double-allocate 256 DMA pages on cold start.
static RX_INGRESS_POOL_INIT: Mutex<()> = Mutex::new(());

fn ensure_rx_ingress_pool() -> Option<&'static BufPool> {
    if let Some(pool) = RX_INGRESS_POOL.get() {
        return Some(pool);
    }
    let _init_guard = RX_INGRESS_POOL_INIT.lock();
    if let Some(pool) = RX_INGRESS_POOL.get() {
        return Some(pool);
    }
    // `with_layout` directly, NOT `BufPool::new`: metadata allocation is
    // fallible and `new()` would panic the drain site on heap pressure
    // (round-23 finding 2). None (metadata OOM) and a DMA-page shortfall are
    // the same outcome here: count, drop the candidate, retry next poll.
    let candidate = BufPool::with_layout(
        RX_BUF_POOL_SIZE,
        crate::DEFAULT_MTU,
        crate::DEFAULT_HEADROOM,
        crate::DEFAULT_TAILROOM,
    );
    match candidate {
        Some(candidate) if candidate.total() == RX_BUF_POOL_SIZE => {
            Some(RX_INGRESS_POOL.call_once(|| candidate))
        }
        _ => {
            RX_INGRESS_STATS
                .pool_init_failures
                .fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// RX-INGRESS: `rx_auth` owns the ONLY path to the driver
/// `receive`, mirroring `tx_auth` for the ingress direction: no raw
/// `NetDeviceHandle` egresses the registry except into these two audited
/// resolvers (contract pinned at `rx_device_handles` in lib.rs).
///
/// Granularity is deliberately DIFFERENT from `tx_auth`: TX tokens are
/// single-use because each egress is an authority-bearing act (namespace
/// ownership is checked per mint). An RX capability is poll-scoped — it
/// authorizes bounded frame INGESTION during one drain pass, because ingress
/// attribution is not an authority check on the poller: the frames are
/// namespace-gated INSIDE `process_frame` (per-ns ARP cache / config hooks,
/// fail-closed `NetNsUnavailable`). Re-resolving the registry per frame would
/// buy no isolation and add lock churn (Efficiency).
///
/// Phase I.3 ATTRIBUTION CONTRACT: each registered device carries an inverse
/// atomic `(owner_ns_id, ownership_generation)` slot in `net_namespace`.
/// `rx_ingress_poll_locked` resolves each device's owning namespace and
/// generation per device, re-verifies ownership generation after every
/// `receive_one()` and before GRO flush so a mid-poll `move_device` can never
/// attribute a frame to a stale owner, and captures per-frame addressing for
/// non-root namespaces (whose `set_net_config` may mutate concurrently).
mod rx_auth {
    use crate::device::RxError;
    use crate::{BufPool, NetBuf, NetDeviceHandle, MAX_NET_DEVICES};

    /// Poll-scoped capability authorizing bounded frame ingestion from one
    /// registered device. Deliberately NOT Clone/Copy and exposes no accessor
    /// returning the raw handle — receive-capable handles can be neither
    /// forged nor duplicated outside this module.
    pub(super) struct AuthorizedRxDevice {
        dev: NetDeviceHandle,
        registry_index: usize,
    }

    impl AuthorizedRxDevice {
        #[cfg(test)]
        pub(super) fn from_handle_for_test(dev: NetDeviceHandle, registry_index: usize) -> Self {
            Self {
                dev,
                registry_index,
            }
        }

        #[inline]
        pub(super) fn registry_index(&self) -> usize {
            self.registry_index
        }
        /// Pop at most one received frame IFF `self.registry_index` is still
        /// stably owned by `(expected_ns_id, expected_gen)` under the per-device
        /// mutex. Re-checking inside `self.dev.lock()` closes the race where a
        /// paused pre-move poll resumes after `move_device` + drain complete and
        /// pops/discards the new owner's first arriving packet.
        pub(super) fn receive_one_if_owned(
            &self,
            expected_ns_id: u64,
            expected_gen: u64,
        ) -> Result<Option<NetBuf>, RxError> {
            let mut device = self.dev.lock();
            let Ok(idx_u32) = u32::try_from(self.registry_index) else {
                return Err(RxError::LinkDown);
            };
            if !crate::socket::netns_device_ownership_matches(idx_u32, expected_ns_id, expected_gen)
            {
                return Err(RxError::LinkDown);
            }
            device.receive()
        }

        /// Service driver completions under the per-device mutex only:
        /// used-ring reaping into the driver's bounded ready queue plus TX
        /// descriptor reclaim, both bounded by the device ring size. Runs
        /// BEFORE the drain so `receive_one` pops freshly reaped frames.
        /// Its TX reclaim is the FIRST production reclaim path — device
        /// tx_packets now advance on background polls; the enq_delta test
        /// invariant is signed exactly so completions may land between
        /// snapshots.
        pub(super) fn mac_address(&self) -> [u8; 6] {
            self.dev.lock().mac_address()
        }

        pub(super) fn flush_rx_boundary_if_needed(
            &self,
            expected_ns_id: u64,
            expected_gen: u64,
            pool: Option<&BufPool>,
        ) -> bool {
            let mut device = self.dev.lock();
            super::flush_rx_boundary_under_device_lock(
                &mut **device,
                self.registry_index,
                expected_ns_id,
                expected_gen,
                pool,
            )
        }

        pub(super) fn service_completions(&self) {
            let mut device = self.dev.lock();
            let _ = device.poll();
        }

        /// Top the device up from the shared pool, in ONE device-lock section
        /// so the owned/recycle reads and the posting are atomic against
        /// every other stocker. The request is
        /// `recycle_pending + (CAP - owned)`: reposting recycle-pending
        /// buffers is OWNERSHIP-NEUTRAL (they merely move recycle -> posted),
        /// so the cap still holds — owned' <= owned + (CAP - owned) = CAP —
        /// while a capped device with a recycle backlog is still ASKED to
        /// repost (round-23 finding 1: without that term it strands its
        /// buffers until zero descriptors remain and RX goes inert). LOCK
        /// ORDER: device mutex -> pool mutex (`replenish_rx` takes pool
        /// locks under the device lock); the reverse order is forbidden
        /// everywhere in the kernel.
        pub(super) fn replenish_to_cap(&self, pool: &BufPool) -> ReplenishOutcome {
            let mut device = self.dev.lock();
            super::replenish_device_to_cap_locked(&mut **device, pool)
        }
    }

    /// Outcome of one replenish pass (rounds 23-24: a supporting device's
    /// shortfall must be COUNTED unambiguously — including the otherwise
    /// silent first-stock failure where a descriptor-starved device posts
    /// nothing, draws nothing from the pool, and reads `Ok(None)` on
    /// receive. The explicit capability replaces the behavioral
    /// participation heuristic, which hid exactly that case).
    pub(super) enum ReplenishOutcome {
        /// Device declared `supports_rx_replenishment() == false` — a
        /// permanently-refusing test synthetic; no shortfall accounting.
        Unsupported,
        /// A supporting device was asked for `requested` postings and
        /// delivered `posted`; `posted < requested` is a counted shortfall.
        Attempted { requested: usize, posted: usize },
    }

    /// Resolve registered devices as poll-scoped RX capabilities from ONE
    /// registry read section (released before any device mutex is taken).
    ///
    /// `filter: None` (production) enumerates ALL devices in registration
    /// order — iterating every device rather than hardcoding "eth0" is what
    /// lets synthetic devices gate the ingress tests, and is required anyway
    /// once multiple devices exist. `filter: Some(names)` NARROWS the
    /// capability set to the named devices, in the CALLER'S name order
    /// (which therefore pins fairness quotas) — the deterministic-test aid
    /// behind `rx_ingress_poll_filtered`; each name match takes one brief
    /// per-device lock with no other lock held. Names should be distinct
    /// (a duplicate would mint two capabilities to the same device and
    /// double its quota); resolution is capped at `MAX_NET_DEVICES`.
    pub(super) fn resolve_rx_devices(
        filter: Option<&[&str]>,
    ) -> ([Option<AuthorizedRxDevice>; MAX_NET_DEVICES], usize) {
        let (handles, count) = crate::rx_device_handles();
        let mut out: [Option<AuthorizedRxDevice>; MAX_NET_DEVICES] =
            [const { None }; MAX_NET_DEVICES];
        let mut resolved = 0;
        match filter {
            None => {
                for (reg_idx, slot) in handles.into_iter().enumerate() {
                    if let Some(handle) = slot {
                        out[resolved] = Some(AuthorizedRxDevice {
                            dev: handle,
                            registry_index: reg_idx,
                        });
                        resolved += 1;
                    }
                }
                debug_assert_eq!(resolved, count);
            }
            Some(names) => {
                for name in names {
                    if resolved == MAX_NET_DEVICES {
                        break;
                    }
                    for (reg_idx, slot) in handles.iter().enumerate() {
                        let Some(handle) = slot else {
                            continue;
                        };
                        let matches = handle.lock().name() == *name;
                        if matches {
                            out[resolved] = Some(AuthorizedRxDevice {
                                dev: handle.clone(),
                                registry_index: reg_idx,
                            });
                            resolved += 1;
                            break;
                        }
                    }
                }
            }
        }
        (out, resolved)
    }
}

/// RAII release for active RX poll accounting (covers every early return).
struct RxIngressGuard;

impl RxIngressGuard {
    #[inline]
    fn enter() -> Self {
        RX_INGRESS_ACTIVE_COUNT.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for RxIngressGuard {
    fn drop(&mut self) {
        RX_INGRESS_ACTIVE_COUNT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RX-INGRESS: bounded, non-reentrant RX drain over every
/// registered device (bring-up path; production RX needs a recurring wake
/// source once device IRQ vectors are wired).
///
/// Per poll: captures the attributed owner context ONCE (v1 = root, see
/// `rx_auth`), then for each device pops frames under the per-device mutex
/// only and processes each frame with NO lock held (`process_frame` re-enters
/// per-ns hooks; root `network_config()` re-enters the device registry; reply
/// TX takes the egress device mutex). Ingress-generated replies egress through
/// `transmit_prepared_reply` — the same namespace-gated, firewall-checked path
/// as every other prepared reply — with failures counted and dropped.
///
/// Captured-context coherence: the config is captured before the first frame
/// and reused for the whole pass. For ns 0 this cannot go stale mid-poll:
/// root addressing is immutable (`set_net_config` rejects level 0 and the
/// global config has no post-boot mutation surface; the one-shot lazy MAC
/// autodetect only fills a zero MAC, and a zero-MAC capture skips the poll
/// fail-closed below), so no frame can be processed under one generation and
/// learned into another generation's ARP cache. Per-namespace attribution
/// (future) must capture config+cache together PER FRAME instead.
///
/// Buffer lifecycle (round-22 R3): every received `NetBuf` takes ONE return
/// path after `process_frame` — `BufPool::try_free` sends pool-origin
/// buffers home (provenance verified against the pool's immutable phys-addr
/// set, so the fixed pool can never drain OR absorb a foreign buffer) and
/// hands foreign buffers (self-stocking synthetic devices) back for a normal
/// drop. Either way the RX buffer is released BEFORE reply TX allocates its
/// own, keeping the loop's peak DMA footprint at one frame. Completion
/// servicing and replenish-to-cap run for EVERY device on EVERY poll —
/// including empty, error, and budget-exhausted exits (round-20 step 4) —
/// so external devices stay stocked: per device, service completions first
/// (used-ring reap + TX reclaim, bounded by ring size), then the fair drain,
/// then top back up to `RX_DEVICE_OUTSTANDING_CAP` from the shared pool
/// (installed full-or-retry by `ensure_rx_ingress_pool`; a pool-less poll
/// still drains self-stocking devices, only stocking is pool-gated).
///
/// Work bound and fairness (round-17): at most `budget` frames total across
/// ALL devices — malformed frames consume budget too (`process_frame` counts
/// and drops them) — plus one empty/error probe per device. Each device's
/// share of the remaining budget is `remaining.div_ceil(devices_left)`: every
/// device still ahead is guaranteed a slot, quota a device leaves unused
/// flows to the devices after it, so a single productive device can use the
/// whole budget but can no longer starve the ones behind it. A `receive()`
/// error moves to the next device (one error per device per poll), so a
/// wedged driver cannot spin the loop. Frames left by an exhausted budget
/// wait for the next pass (`budget_exhausted` counts those polls,
/// conservatively: consuming the entire budget ticks it even if the queues
/// happen to be exactly empty).
///
/// Returns the number of frames processed. Concurrent calls bail out with 0
/// (non-reentrant guard); a zero `budget` is a degenerate no-op. A `budget`
/// smaller than the registered device count accepts first-productive-device
/// bias (the fair quantum needs budget >= devices to guarantee every device a
/// slot) — acceptable for explicit test polls; the production background
/// entry enforces `RX_INGRESS_POLL_BUDGET >= MAX_NET_DEVICES` at compile
/// time. This explicit entry deliberately does NOT touch the background
/// throttle's last-poll timestamp: tests drive it with large fake clocks, and
/// advancing the throttle clock to a fake future would stall real-clock
/// background polling for the difference.
pub fn rx_ingress_poll(now_ms: u64, budget: usize) -> usize {
    if budget == 0 {
        return 0;
    }
    let _guard = RxIngressGuard::enter();
    rx_ingress_poll_locked(now_ms, budget, None)
}

/// Deterministic-test entry (Codex round-21 finding 6): same non-reentrant
/// guard, same start-gate assert, same captured-root-context drain body as
/// [`rx_ingress_poll`], but the drained capability set is NARROWED to the
/// named devices — iteration (and therefore fairness quota) order is the
/// caller's name order. Exact-count assertions are impossible against the
/// full device set once eth0 RX is live: the host side emits unsolicited
/// frames (e.g. SLIRP IPv6 router advertisements) at arbitrary times, so a
/// test that must count frames polls ONLY its own synthetic devices through
/// this entry. Production paths use the unfiltered entries; narrowing grants
/// nothing (a subset of the same poll-scoped capabilities).
pub fn rx_ingress_poll_filtered(now_ms: u64, budget: usize, names: &[&str]) -> usize {
    if budget == 0 || names.is_empty() {
        return 0;
    }
    let _guard = RxIngressGuard::enter();
    rx_ingress_poll_locked(now_ms, budget, Some(names))
}

/// Off-stack scratch space for [`rx_ingress_poll_locked`].
///
/// `GroTable` (~2 KiB) plus the deferred `PreparedReply` batch (~3.9 KiB)
/// previously lived on the calling thread's 32 KiB kernel stack when `NET_RX`
/// softirq drained inline from a deep syscall. Because `rx_ingress_poll_locked`
/// is already globally serialized by `RX_INGRESS_ACTIVE`, keeping this scratch
/// in BSS behind a `Mutex` removes ~6 KiB from the deepest hot-path stack with
/// zero heap allocation and zero contention.
struct RxIngressScratch {
    gro: crate::gso_gro::GroTable,
    pending_replies: [Option<PreparedReply>; crate::gso_gro::GRO_MAX_FLOWS + 1],
}

impl RxIngressScratch {
    const fn new() -> Self {
        Self {
            gro: crate::gso_gro::GroTable::new(),
            pending_replies: [const { None }; crate::gso_gro::GRO_MAX_FLOWS + 1],
        }
    }

    fn reset(&mut self) {
        self.gro.reset();
        for slot in &mut self.pending_replies {
            let _ = slot.take();
        }
    }
}

/// Per-device last RX-polled ownership generation.
///
/// Initialized to `1` to match `DeviceOwnershipSlot::new_root()`'s initial
/// committed generation (preserving pre-queued synthetic frames on initial
/// root polls). Any ownership transition (`move_device`, `add_device`,
/// `remove_device`, or `NetNamespace::Drop` re-homing) bumps the slot's
/// generation (`1 -> 3 -> 5 ...`), causing the first RX poll under the new
/// owner to flush/recycle any hardware completions and ready-queue frames that
/// arrived under a prior owner (including frames that completed while an
/// unconfigured child skipped polling).
static LAST_RX_OWNER_GEN: [AtomicU64; crate::MAX_NET_DEVICES] =
    [const { AtomicU64::new(1) }; crate::MAX_NET_DEVICES];

/// Return the shared RX ingress `BufPool` if already initialized (never allocates).
#[inline]
pub(crate) fn rx_ingress_pool_if_ready() -> Option<&'static BufPool> {
    RX_INGRESS_POOL.get()
}

/// Restock a single device's RX ring up to the fair per-device cap while the
/// caller already holds the per-device mutex.
fn replenish_device_to_cap_locked(
    device: &mut dyn crate::NetDevice,
    pool: &BufPool,
) -> rx_auth::ReplenishOutcome {
    if !device.supports_rx_replenishment() {
        return rx_auth::ReplenishOutcome::Unsupported;
    }
    let owned = device.rx_owned_rx_buffers();
    let repost = device.rx_recycle_pending();
    let cap = effective_rx_device_cap(crate::rx_replenishing_device_count());
    let requested = repost + cap.saturating_sub(owned);
    if requested == 0 {
        return rx_auth::ReplenishOutcome::Attempted {
            requested: 0,
            posted: 0,
        };
    }
    let posted = device.replenish_rx(pool, requested);
    rx_auth::ReplenishOutcome::Attempted { requested, posted }
}

/// Generation-checked RX ownership-boundary flush running strictly under the
/// per-device mutex `device`.
///
/// Shared between `quiesce_device_tx`, `AuthorizedTxDevice::transmit_ref`, and
/// `rx_ingress_poll_locked` so each ownership transition drains **at most once**,
/// immediately restocks RX buffers under the device lock when `pool` is ready
/// (so the first new-owner TX reply is never dropped on an empty RX ring), and
/// never discards fresh frames that arrive for the new owner after the move.
pub(crate) fn flush_rx_boundary_under_device_lock(
    device: &mut dyn crate::NetDevice,
    device_idx: usize,
    expected_ns_id: u64,
    expected_gen: u64,
    pool: Option<&BufPool>,
) -> bool {
    let Some(slot) = LAST_RX_OWNER_GEN.get(device_idx) else {
        return false;
    };
    if slot.load(Ordering::Acquire) == expected_gen {
        return true;
    }
    let Ok(idx_u32) = u32::try_from(device_idx) else {
        return false;
    };
    if !crate::socket::netns_device_ownership_matches(idx_u32, expected_ns_id, expected_gen) {
        return false;
    }
    let drained = device.flush_rx_for_ownership_change(pool);
    if drained
        && crate::socket::netns_device_ownership_matches(idx_u32, expected_ns_id, expected_gen)
    {
        if let Some(pool) = pool {
            if let rx_auth::ReplenishOutcome::Attempted { requested, posted } =
                replenish_device_to_cap_locked(device, pool)
            {
                if posted < requested {
                    RX_INGRESS_STATS
                        .replenish_shortfalls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        slot.store(expected_gen, Ordering::Release);
        true
    } else {
        false
    }
}

/// Per-device off-stack scratch slots (`[Mutex<RxIngressScratch>; MAX_NET_DEVICES]`)
/// so distinct NIC devices can poll concurrently on different CPUs while each
/// individual device remains strictly non-reentrant via `try_lock()`.
static RX_INGRESS_SCRATCH: [Mutex<RxIngressScratch>; crate::MAX_NET_DEVICES] =
    [const { Mutex::new(RxIngressScratch::new()) }; crate::MAX_NET_DEVICES];

struct RxIngressScratchGuard<'a>(spin::MutexGuard<'a, RxIngressScratch>);

impl Drop for RxIngressScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.reset();
    }
}

/// The drain body. Caller MUST hold `RX_INGRESS_ACTIVE` (see the three entry
/// points); everything else about lock discipline is documented on
/// [`rx_ingress_poll`].
fn rx_ingress_poll_locked(now_ms: u64, budget: usize, filter: Option<&[&str]>) -> usize {
    // RX-WIRING CONTRACT start-gate (lib.rs): the per-ns ARP path must never
    // run before kernel_core registers the namespace hooks. Safe to assert
    // unconditionally at the production drain site: the deferred-work ready
    // gate is armed (main.rs) strictly AFTER kernel_core::init registered the
    // hooks, so reaching this poll pre-registration is a boot-order
    // regression worth failing loudly. Descriptor stocking happens strictly
    // after this assert (round-20 contract).
    crate::assert_netns_hooks_for_rx();

    // Captured owner context, v1 attribution = root (see rx_auth). Acquired
    // BEFORE any device mutex: the root arm re-enters the device registry
    // (lazy MAC autodetect). Fail-closed on absence; nothing is dequeued and
    // nothing is stocked on the skip paths (stocking waits for a poll that
    // can also process — see the counter doc).
    // D3 v2 FIX: Install the pool BEFORE zero-MAC check. Pool installation
    // is MAC-independent (just DMA allocation); the zero-MAC check prevents
    // packet PROCESSING, not pool setup. This fixes netns_rx_pool_lifecycle
    // which filters to synthetic devices and expects pool installation even
    // when eth0 MAC autodetect hasn't run yet.
    let pool = ensure_rx_ingress_pool();

    let (devices, device_count) = rx_auth::resolve_rx_devices(filter);
    if device_count == 0 {
        let root_ready = tx_net_config(0).is_ok_and(|cfg| cfg.our_mac.0 != [0u8; 6]);
        if !root_ready {
            RX_INGRESS_STATS
                .owner_unavailable_skips
                .fetch_add(1, Ordering::Relaxed);
        }
        return 0;
    }

    let stats = &RX_INGRESS_NET_STATS;
    let mut remaining = budget;
    let mut processed = 0usize;
    let mut polled_child_ns: [u64; crate::MAX_NET_DEVICES] = [0; crate::MAX_NET_DEVICES];
    let mut polled_child_ns_count = 0usize;

    for (index, slot) in devices.iter().enumerate().take(device_count) {
        let Some(dev) = slot.as_ref() else {
            continue;
        };
        let dev_idx = dev.registry_index();
        let Ok(dev_idx_u32) = u32::try_from(dev_idx) else {
            RX_INGRESS_STATS
                .owner_unavailable_skips
                .fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let Some((owner_ns_id, owner_gen)) = crate::socket::netns_device_ownership(dev_idx_u32)
        else {
            RX_INGRESS_STATS
                .owner_unavailable_skips
                .fetch_add(1, Ordering::Relaxed);
            continue;
        };
        // Acquire owner addressing BEFORE taking per-device scratch or device
        // locks (root's `network_config()` re-enters the device registry for
        // lazy MAC autodetect). Even when a newly moved NIC's owner has no
        // address yet (`cfg = None`), keep driver completion servicing,
        // bounded RX discard/recycling (with ownership checked under the
        // device lock), and RX ring replenishment active so previous-owner TX
        // DMA buffers are reclaimed and pre-configuration RX frames cannot sit
        // in the ring until address assignment.
        let cfg = match tx_net_config(owner_ns_id) {
            Ok(cfg) if cfg.our_mac.0 != [0u8; 6] => Some(cfg),
            _ => None,
        };
        // Each namespace (root on unfiltered production polls, and every child
        // namespace) exposes one active physical `eth0` identity bound to its
        // lowest-index owned physical NIC. Re-evaluate after each dequeue so a
        // concurrent `move_device` moving an earlier NIC in or out immediately
        // updates which NIC delivers protocol traffic, while secondary or
        // mid-rebind NICs keep their RX rings serviced and recycled without
        // cross-LAN protocol replies.
        let enforce_primary_identity = owner_ns_id != 0 || filter.is_none();
        let is_secondary_nic = || -> bool {
            enforce_primary_identity
                && (0..dev_idx).any(|earlier| {
                    u32::try_from(earlier)
                        .ok()
                        .and_then(crate::socket::netns_device_ownership)
                        .is_some_and(|(o, _)| o == owner_ns_id)
                })
        };
        if owner_ns_id != 0
            && polled_child_ns_count < polled_child_ns.len()
            && !polled_child_ns[..polled_child_ns_count].contains(&owner_ns_id)
        {
            polled_child_ns[polled_child_ns_count] = owner_ns_id;
            polled_child_ns_count += 1;
        }
        let Some(raw_scratch) = RX_INGRESS_SCRATCH.get(dev_idx).and_then(|m| m.try_lock()) else {
            // Another CPU is already polling this device; skip without spinning.
            continue;
        };
        let mut scratch_guard = RxIngressScratchGuard(raw_scratch);
        let scratch = &mut *scratch_guard.0;
        // Phase I.3 RX ownership boundary: if this device's ownership generation
        // has not yet been drained (e.g. after `NetNamespace::Drop` re-homing or
        // an incomplete prior drain), run the shared generation-checked flush
        // under the device mutex before delivering traffic to the new owner.
        // Ordinary moves already drained and advanced `LAST_RX_OWNER_GEN` inside
        // `quiesce_device_tx`, so they skip this branch without discarding the
        // new owner's first arriving packets.
        if LAST_RX_OWNER_GEN[dev_idx].load(Ordering::Acquire) != owner_gen {
            if !dev.flush_rx_boundary_if_needed(owner_ns_id, owner_gen, pool) {
                continue;
            }
        }
        // Pre-service completions even when the budget is already spent:
        // completion reaping and the replenish below must reach EVERY device
        // on EVERY poll (round-20 step 4), or a budget-exhausting flood on
        // one device would starve the others' descriptor stocking.
        dev.service_completions();
        // Fair share for this device (see fn doc); devices_left >= 1.
        let dev_quota = if remaining == 0 {
            0
        } else {
            remaining.div_ceil(device_count - index)
        };
        scratch.reset();
        let gro = &mut scratch.gro;
        let pending_replies = &mut scratch.pending_replies;
        let owner_ns = NamespaceId::new(owner_ns_id);
        let ingress_pin = enforce_primary_identity.then_some((dev_idx_u32, owner_gen));
        let process_gro_frame = |frame: &[u8], seg_count: usize| -> Option<PreparedReply> {
            let gro_cfg = cfg?;
            // Preserve accurate wire packet accounting when GRO coalesces
            // multiple segments into one super-frame (`process_frame` counts 1).
            for _ in 1..seg_count {
                stats.inc_rx_packets();
            }
            match process_frame_for_ingress(
                frame,
                gro_cfg.our_mac,
                gro_cfg.our_ip,
                stats,
                owner_ns,
                now_ms,
                ingress_pin,
            ) {
                ProcessResult::Reply(reply) => Some(if let Some(pin) = ingress_pin {
                    reply.with_tx_device_pin(pin)
                } else {
                    reply
                }),
                _ => None,
            }
        };
        let deliver_frame = |frame: &[u8], seg_count: usize| {
            if let Some(reply) = process_gro_frame(frame, seg_count) {
                if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                    RX_INGRESS_STATS
                        .reply_tx_failures
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        };
        let our_ll_v6 = cfg.and_then(|c| Ipv6Addr::from_eui64(c.our_mac));
        let mut ownership_revoked = false;
        let mut drain_dev = |pass_budget: usize| -> usize {
            let mut dev_done = 0usize;
            while dev_done < pass_budget {
                if !crate::socket::netns_device_ownership_matches(
                    dev_idx_u32,
                    owner_ns_id,
                    owner_gen,
                ) {
                    ownership_revoked = true;
                    break;
                }
                let buf = match dev.receive_one_if_owned(owner_ns_id, owner_gen) {
                    Ok(Some(buf)) => buf,
                    // Err(NoPacket) is the "empty" convention for drivers that
                    // signal it as an error; neither is a device fault.
                    Ok(None) | Err(RxError::NoPacket) => break,
                    Err(RxError::LinkDown)
                        if !crate::socket::netns_device_ownership_matches(
                            dev_idx_u32,
                            owner_ns_id,
                            owner_gen,
                        ) =>
                    {
                        ownership_revoked = true;
                        break;
                    }
                    Err(_) => {
                        RX_INGRESS_STATS.rx_errors.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                };
                // Re-verify ownership generation AFTER dequeuing so a mid-poll
                // `move_device` never attributes a freshly popped frame to a
                // stale owner.
                if !crate::socket::netns_device_ownership_matches(
                    dev_idx_u32,
                    owner_ns_id,
                    owner_gen,
                ) {
                    match pool {
                        Some(pool) => {
                            if let Err(foreign) = pool.try_free(buf) {
                                drop(foreign);
                            }
                        }
                        None => drop(buf),
                    }
                    ownership_revoked = true;
                    break;
                }
                if is_secondary_nic() || !crate::socket::netns_eth0_is_up(owner_ns_id) {
                    match pool {
                        Some(pool) => {
                            if let Err(foreign) = pool.try_free(buf) {
                                drop(foreign);
                            }
                        }
                        None => drop(buf),
                    }
                    dev_done += 1;
                    continue;
                }
                // Re-capture addressing per frame for BOTH root and child
                // namespaces so a mid-poll primary-NIC rebind or address update
                // immediately applies to arriving frames rather than filtering
                // them against a stale cached MAC. Unconfigured owners still
                // discard and recycle frames within budget so RX rings drain
                // cleanly without delivering pre-config traffic.
                let frame_cfg = match tx_net_config(owner_ns_id) {
                    Ok(c) if c.our_mac.0 != [0u8; 6] => c,
                    _ => {
                        match pool {
                            Some(pool) => {
                                if let Err(foreign) = pool.try_free(buf) {
                                    drop(foreign);
                                }
                            }
                            None => drop(buf),
                        }
                        RX_INGRESS_STATS
                            .owner_unavailable_skips
                            .fetch_add(1, Ordering::Relaxed);
                        dev_done += 1;
                        continue;
                    }
                };
                // If a concurrent `move_device` promoted or returned a different
                // physical NIC before/during rebinding (for either root or a
                // child namespace), recycle this frame rather than answering
                // with another NIC's MAC on the wrong LAN.
                let dev_hw_mac = dev.mac_address();
                if enforce_primary_identity
                    && dev_hw_mac != [0u8; 6]
                    && dev_hw_mac != frame_cfg.our_mac.0
                {
                    match pool {
                        Some(pool) => {
                            if let Err(foreign) = pool.try_free(buf) {
                                drop(foreign);
                            }
                        }
                        None => drop(buf),
                    }
                    dev_done += 1;
                    continue;
                }
                dev_done += 1;
                // Re-check XDP, capture sockets, netfilter, BPF, and NAT state on
                // every frame so a mid-poll attach/enable immediately flushes any
                // held GRO flows and switches to exact per-wire-frame delivery.
                // Also bypass GRO whenever `frame_cfg` diverged from the `(our_mac,
                // our_ip)` captured by the GRO closure so promoted-NIC frames are
                // delivered with the refreshed identity.
                let xdp_active = crate::socket::bpf_net_hooks().is_some_and(|h| h.has_active_xdp());
                let gro_allowed = owner_ns_id == 0
                    && cfg.is_some_and(|c| {
                        frame_cfg.our_mac == c.our_mac && frame_cfg.our_ip == c.our_ip
                    })
                    && !xdp_active
                    && !crate::packet_sock::has_active_capture_sockets()
                    && !nft_has_active_hooks()
                    && !crate::socket::has_active_socket_bpf_or_cgroup_hooks();
                let ipv4_gro_allowed = gro_allowed && !crate::nat::has_nat_or_forward(owner_ns_id);
                let data = buf.data();
                let gro_eligible = gro_allowed
                    && data.len() >= ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN
                    && data[0..6] == frame_cfg.our_mac.0
                    && ((ipv4_gro_allowed
                        && u16::from_be_bytes([data[12], data[13]]) == ETHERTYPE_IPV4
                        && data[ETH_HEADER_SIZE + 9] == crate::tcp::TCP_PROTO
                        && data[ETH_HEADER_SIZE + 16..ETH_HEADER_SIZE + 20] == frame_cfg.our_ip.0)
                        || (u16::from_be_bytes([data[12], data[13]]) == ETHERTYPE_IPV6
                            && data.len()
                                >= ETH_HEADER_SIZE
                                    + crate::ipv6::IPV6_HEADER_LEN
                                    + TCP_HEADER_MIN_LEN
                            && data[ETH_HEADER_SIZE + 6] == crate::tcp::TCP_PROTO
                            && our_ll_v6.is_some_and(|ll| {
                                data[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40] == ll.0
                            })));
                if gro_eligible {
                    // Defer reply TX until after RX DMA `buf` is freed back to `pool`
                    // so reply TX never competes with the in-flight RX buffer.
                    let mut pending_count = 0usize;
                    gro.receive(data, |frame, seg_count| {
                        if let Some(reply) = process_gro_frame(frame, seg_count) {
                            if pending_count < pending_replies.len() {
                                pending_replies[pending_count] = Some(reply);
                                pending_count += 1;
                            } else if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                                RX_INGRESS_STATS
                                    .reply_tx_failures
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                    match pool {
                        Some(pool) => {
                            if let Err(foreign) = pool.try_free(buf) {
                                drop(foreign);
                            }
                        }
                        None => drop(buf),
                    }
                    for slot in pending_replies.iter_mut().take(pending_count) {
                        if let Some(reply) = slot.take() {
                            if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                                RX_INGRESS_STATS
                                    .reply_tx_failures
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                } else {
                    // Always flush held GRO flows before delivering a non-GRO frame
                    // so control/RST/FIN/ICMP/VLAN frames cannot be reordered ahead
                    // of coalesced TCP segments.
                    let mut flushed_count = 0usize;
                    gro.flush_all(|frame, seg_count| {
                        if let Some(reply) = process_gro_frame(frame, seg_count) {
                            if flushed_count < pending_replies.len() {
                                pending_replies[flushed_count] = Some(reply);
                                flushed_count += 1;
                            } else if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                                RX_INGRESS_STATS
                                    .reply_tx_failures
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                    let result = process_frame_for_ingress(
                        data,
                        frame_cfg.our_mac,
                        frame_cfg.our_ip,
                        stats,
                        owner_ns,
                        now_ms,
                        ingress_pin,
                    );
                    // Release RX DMA buffer BEFORE reply TX allocates its own.
                    match pool {
                        Some(pool) => {
                            if let Err(foreign) = pool.try_free(buf) {
                                drop(foreign);
                            }
                        }
                        None => drop(buf),
                    }
                    for slot in pending_replies.iter_mut().take(flushed_count) {
                        if let Some(reply) = slot.take() {
                            if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                                RX_INGRESS_STATS
                                    .reply_tx_failures
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    if let ProcessResult::Reply(reply) = result {
                        let reply = if enforce_primary_identity {
                            reply.with_tx_device_pin((dev_idx_u32, owner_gen))
                        } else {
                            reply
                        };
                        if transmit_prepared_reply(reply, now_ms, stats).is_err() {
                            RX_INGRESS_STATS
                                .reply_tx_failures
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            if !ownership_revoked
                && crate::socket::netns_device_ownership_matches(
                    dev_idx_u32,
                    owner_ns_id,
                    owner_gen,
                )
            {
                gro.flush_all(deliver_frame);
            }
            dev_done
        };
        let mut napi_rescheduled = false;
        let dev_done = if dev_quota == 0 {
            0
        } else if let Some(napi) = crate::napi::rx_napi_scheduler().slot(dev.registry_index()) {
            let outcome = napi.poll_with(dev_quota, drain_dev);
            napi.record_gro_merged(gro.merged_segments());
            napi_rescheduled = outcome.rescheduled;
            outcome.work_done
        } else {
            drain_dev(dev_quota)
        };
        if napi_rescheduled {
            RX_NAPI_RESCHED_PENDING.store(true, Ordering::Release);
        }
        remaining = remaining.saturating_sub(dev_done);
        processed += dev_done;
        // POST-drain replenish, unconditionally — also on empty/error/
        // budget-exhausted device exits (round-20 step 4). Supporting
        // devices' shortfalls are counted (rounds 23-24: including the
        // otherwise-silent first-stock failure).
        if let Some(pool) = pool {
            if let rx_auth::ReplenishOutcome::Attempted { requested, posted } =
                dev.replenish_to_cap(pool)
            {
                if posted < requested {
                    RX_INGRESS_STATS
                        .replenish_shortfalls
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    let pending_now_ms = crate::socket::socket_wait_hooks_get_ticks().unwrap_or(now_ms);
    drain_parked_ready(0, pending_now_ms);
    for &child_ns_id in &polled_child_ns[..polled_child_ns_count] {
        drain_parked_ready(child_ns_id, pending_now_ms);
    }
    // Drain any paced TCP segments whose EDT has matured inside the `sch_fq` qdisc
    // using the same monotonic nanosecond clock domain as `tcp_send`.
    if crate::qdisc::fq_tx_next_wakeup_ns().is_some() {
        let fq_now_ns = crate::socket::socket_wait_hooks_monotonic_ns()
            .unwrap_or_else(|| pending_now_ms.saturating_mul(1_000_000));
        if crate::qdisc::fq_tx_next_wakeup_ns().is_some_and(|wake_ns| wake_ns <= fq_now_ns) {
            let _ = drain_paced_tx_queue(fq_now_ns, 16);
        }
    }
    if remaining == 0 {
        RX_INGRESS_STATS
            .budget_exhausted
            .fetch_add(1, Ordering::Relaxed);
        RX_NAPI_RESCHED_PENDING.store(true, Ordering::Release);
    }
    processed
}

/// Set when a NAPI poll pass exhausts its per-device weight or observes
/// `NAPI_STATE_MISSED`, allowing `rx_ingress_poll_throttled` to run another
/// bounded pass immediately without waiting for the 10 ms idle poll interval.
static RX_NAPI_RESCHED_PENDING: AtomicBool = AtomicBool::new(false);

/// Return `true` if a previous NAPI poll exhausted its budget or an RX IRQ
/// requested another bounded RX pass (`NET_RX` softirq reschedule hint).
#[inline]
pub fn rx_napi_resched_pending() -> bool {
    RX_NAPI_RESCHED_PENDING.load(Ordering::Acquire)
}

/// Signal from a hardware NIC IRQ handler (e.g. `virtio-net` MSI-X) that RX
/// frames are ready to be drained immediately by `SoftirqVec::NetRx`.
///
/// Lock-free and allocation-free; safe in hardware IRQ context with IF=0.
#[inline]
pub fn mark_rx_napi_resched_pending() {
    RX_NAPI_RESCHED_PENDING.store(true, Ordering::Release);
}

/// Throttled background entry for the kernel deferred-work drain site
/// (process context, beside the deferred TCP timer drain). Self-limiting so
/// an unconditional call per reschedule stays bounded: a quiesce depth check
/// and a coarse minimum interval, both re-checked AUTHORITATIVELY inside the
/// non-reentrant guard (round-17). Guard-serializing the throttle decision
/// makes background `now_ms` values strictly increasing into the drain: a
/// caller whose timestamp is stale (<= the last poll that won) fails the
/// inner interval check and skips, so two racing CPUs can never execute
/// polls in reversed timestamp order. The pre-guard checks are only a cheap
/// fast path to avoid CAS churn; the guard-held re-checks decide.
pub fn rx_ingress_poll_throttled(now_ms: u64) -> usize {
    // Fast path: check the 10 ms throttle window BEFORE the SeqCst quiesce
    // barrier so syscall-return calls within the same window incur one Relaxed
    // load instead of a cross-CPU SeqCst fence. Returning 0 early when
    // throttled is always strictly quiescent.
    let resched_hint = RX_NAPI_RESCHED_PENDING.load(Ordering::Acquire);
    let last = RX_INGRESS_LAST_POLL_MS.load(Ordering::Relaxed);
    if (!resched_hint || now_ms < last) && now_ms.saturating_sub(last) < RX_INGRESS_MIN_INTERVAL_MS
    {
        return 0;
    }
    if RX_INGRESS_BG_QUIESCE_DEPTH.load(Ordering::SeqCst) != 0 {
        return 0;
    }
    let _guard = RxIngressGuard::enter();
    // Authoritative re-check pairs with the wait-for-idle barrier in
    // `quiesce_rx_ingress_background` (active count incremented BEFORE checking).
    if RX_INGRESS_BG_QUIESCE_DEPTH.load(Ordering::SeqCst) != 0 {
        return 0;
    }
    let resched = RX_NAPI_RESCHED_PENDING.swap(false, Ordering::AcqRel);
    let claimed = RX_INGRESS_LAST_POLL_MS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |last| {
            if (!resched || now_ms < last)
                && now_ms.saturating_sub(last) < RX_INGRESS_MIN_INTERVAL_MS
            {
                None
            } else {
                Some(now_ms.max(last))
            }
        })
        .is_ok();
    if !claimed {
        if resched {
            // Preserve pending reschedule for a non-stale timestamp.
            RX_NAPI_RESCHED_PENDING.store(true, Ordering::Release);
        }
        return 0;
    }
    rx_ingress_poll_locked(now_ms, RX_INGRESS_POLL_BUDGET, None)
}

// ============================================================================
// Timer Maintenance
// ============================================================================

/// Handle periodic timer tick for network stack maintenance.
///
/// Invoked from the PROCESS-CONTEXT deferred timer drain (kernel_core
/// `drain_deferred_tcp_timers`, on syscall-return / reschedule), NOT the hard-IRQ
/// timer handler — so it may take the conntrack/fragment locks. Performs cleanup
/// of expired fragment reassembly queues and the conntrack expiry sweep.
///
/// # Arguments
/// * `now_ms` - Current time in milliseconds
///
/// # Returns
/// Total expired fragment queues, conntrack flows, NAT bindings, and idle FQ
/// flow buckets reclaimed during this tick.
pub fn handle_timer_tick(now_ms: u64) -> usize {
    // Run the conntrack expiry sweep here too. `handle_timer_tick`
    // is the already-rate-driven per-tick netns garbage-reclaim entry; previously
    // `conntrack::ct_sweep` had ZERO callers, so expired conntrack flows + dead-ns
    // rows were never proactively reclaimed and per-ns conntrack budgets could
    // self-wedge as the global table filled. Process-context (timer bottom-half),
    // so the conntrack locks are safe here — same context the fragment cleanup
    // already runs in.
    let fragments = cleanup_expired_fragments(now_ms);
    let flows = crate::conntrack::ct_sweep(now_ms);
    let nat_expired = crate::nat::nat_sweep(now_ms);
    let fq_now_ns = crate::socket::socket_wait_hooks_monotonic_ns()
        .unwrap_or_else(|| now_ms.saturating_mul(1_000_000));
    let fq_reclaimed = crate::qdisc::fq_gc_idle_flows(fq_now_ns, crate::qdisc::FQ_TIMER_GC_BUDGET);
    fragments + flows + nat_expired + fq_reclaimed
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ethernet::parse_ethernet;

    #[test]
    fn test_stats_atomic() {
        let stats = NetStats::new();
        stats.inc_rx_packets();
        stats.inc_rx_packets();
        assert_eq!(stats.rx_packets.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn malformed_transport_never_collapses_into_firewall_denial() {
        use crate::firewall::{firewall_remove_ns, firewall_table_for_ns, FirewallRule};

        // Hosted net tests intentionally register no
        // NetNsDeviceHooks. Non-root identities must therefore fail closed at
        // tx_net_config before policy, which made this stale RF180 oracle test
        // LinkDown instead of reaching the firewall. Namespace 0 is the sole
        // legitimate host-harness fallback and its table remains pristine
        // default-deny, so it proves the intended valid-header policy path
        // without weakening child-namespace identity isolation.
        const DIRECT_NS: u64 = 0;
        const REPLY_NS: u64 = 0x7e57_1805_1002;
        let local_ip = Ipv4Addr::new(192, 0, 2, 51);
        let peer_ip = Ipv4Addr::new(192, 0, 2, 52);

        let valid_zero_udp = [
            0xc0, 0x01, // source port 49153
            0x00, 0x09, // destination port 9
            0x00, 0x08, // header-only UDP length
            0x00, 0x00, // IPv4 permits a zero UDP checksum
        ];
        let mut malformed_udp = valid_zero_udp;
        malformed_udp[5] = 0x09; // claims one byte beyond the immutable payload

        // TEST-ISOLATION FIX: reaching policy evaluation requires a resolvable
        // TX device, and hosted net tests register none by default. This oracle
        // silently depended on a SIBLING test
        // (`d1iso_resolver_gates_tx_by_namespace_ownership`) having registered
        // "eth0" first; under default-parallel execution that ordering is not
        // guaranteed, so the valid-datagram transmit below intermittently failed
        // closed at the device gate with `LinkDown` instead of reaching the
        // firewall. Register it here so the test is self-sufficient — the
        // registry rejects duplicate names, so this is a no-op when a parallel
        // test registered eth0 first, and every assert below is invariant to
        // WHICH eth0 instance won.
        let _ = crate::register_device(MockEthDevice);

        // No ns-0 rule reset here on purpose: `firewall_remove_ns(0)` is a
        // documented no-op (the root table is never removable), so a call would
        // read as a reset while doing nothing. ns 0 keeps the pristine
        // default-deny set for the whole process.
        assert_eq!(
            build_frame_and_transmit(Ipv4Proto::Udp, peer_ip, &malformed_udp, DIRECT_NS, None,),
            Err(TxError::InvalidBuffer),
            "malformed UDP must fail before default-deny policy evaluation"
        );
        assert_eq!(
            build_frame_and_transmit(Ipv4Proto::Udp, peer_ip, &valid_zero_udp, DIRECT_NS, None,),
            Err(TxError::FirewallDenied),
            "a structurally valid header-only datagram must reach default-deny"
        );

        firewall_remove_ns(REPLY_NS);
        firewall_table_for_ns(REPLY_NS)
            .replace_rules(alloc::vec![FirewallRule::builder(51)
                .priority(i32::MAX)
                .proto(Ipv4Proto::Udp)
                .action(FirewallAction::Drop)
                .build(),])
            .expect("fixture rules fit MAX_FIREWALL_RULES");

        let make_reply = |udp: &[u8]| {
            let ip = build_ipv4_header(local_ip, peer_ip, Ipv4Proto::Udp, udp.len() as u16, 64);
            let frame = try_build_ethernet_frame_from_parts(
                EthAddr::new(0x02, 0, 0, 0, 0, 52),
                EthAddr::new(0x02, 0, 0, 0, 0, 51),
                ETHERTYPE_IPV4,
                &[&ip, udp],
            )
            .expect("RF180-51 reply fixture admission");
            let mut reply = PreparedReply::new(frame);
            reply.authorize(REPLY_NS, 0);
            reply
        };

        assert_eq!(
            preflight_prepared_reply(&make_reply(&malformed_udp), 0),
            Err(TxError::InvalidBuffer),
            "prepared-reply parsing failure must not be reported as policy denial"
        );
        assert_eq!(
            preflight_prepared_reply(&make_reply(&valid_zero_udp), 0),
            Err(TxError::FirewallDenied),
            "valid prepared reply must retain the explicit firewall verdict"
        );
        firewall_remove_ns(REPLY_NS);
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn reply_encapsulation_is_allocation_free_and_conntrack_is_deferred() {
        use crate::conntrack::{
            conntrack_table, ct_drain_ns, ct_process_tcp, CtProtoState, FlowKey, TcpCtState,
            IPPROTO_TCP,
        };

        const NS: u64 = 0x7e57_1804_1001;
        let peer_ip = Ipv4Addr::new(192, 0, 2, 10);
        let local_ip = Ipv4Addr::new(192, 0, 2, 20);
        let peer_port = 40_001;
        let local_port = 8080;
        let now_ms = 41_000;

        // Both RF180-41 hosted tests intentionally exercise the
        // process-wide conntrack singleton. Serialize only those test owners so
        // default-parallel execution cannot consume each other's global permit.
        let _conntrack_serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        ct_drain_ns(NS);
        let seeded = ct_process_tcp(
            NS,
            peer_ip,
            local_ip,
            peer_port,
            local_port,
            TCP_FLAG_SYN,
            0,
            now_ms,
        );
        assert_eq!(seeded.state, CtProtoState::Tcp(TcpCtState::SynSent));

        let syn_ack = build_tcp_segment(
            local_ip,
            peer_ip,
            local_port,
            peer_port,
            1,
            2,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            4096,
            &[],
        );
        assert!(!syn_ack.is_empty(), "test SYN-ACK allocation must succeed");

        WirePacket::fail_next_admission_for_test();
        let frame = try_prepare_tcp_reply_frame(
            EthAddr::new(0x02, 0, 0, 0, 0, 1),
            EthAddr::new(0x02, 0, 0, 0, 0, 2),
            peer_ip,
            local_ip,
            syn_ack,
        )
        .expect("encapsulation must consume reserved headroom without allocation");
        assert_eq!(
            parse_ethernet(&frame)
                .expect("encapsulated Ethernet frame parses")
                .0
                .ethertype,
            ETHERTYPE_IPV4
        );

        // The injected failure remains pending, proving encapsulation did not
        // issue a second allocator/admission request.
        assert!(WirePacket::try_copy_from_slice(&[0xaa]).is_err());

        let (key, _) =
            FlowKey::from_packet(NS, IPPROTO_TCP, peer_ip, local_ip, peer_port, local_port);
        let before_commit = conntrack_table()
            .lookup(&key)
            .expect("seeded conntrack entry must remain present");
        assert_eq!(
            before_commit.state,
            CtProtoState::Tcp(TcpCtState::SynSent),
            "frame preparation alone must not publish outbound conntrack"
        );
        assert_eq!(
            before_commit.packets_reply, 0,
            "reply accounting is deferred until policy acceptance"
        );

        let mut reply = PreparedReply::new(frame);
        reply.authorize(NS, now_ms);
        let stats = NetStats::new();
        let reply =
            match complete_prepared_reply_transaction(reply, now_ms + 1, NS, &stats, false, || {
                Err(TxError::QueueFull)
            }) {
                Err(PreparedReplyTxError::Retryable(TxError::QueueFull, reply)) => reply,
                _ => panic!("QueueFull must return the original prepared owner"),
            };
        let after_reject = conntrack_table()
            .lookup(&key)
            .expect("QueueFull retains the ingress-created flow");
        assert_eq!(after_reject.state, before_commit.state);
        assert_eq!(after_reject.packets_reply, before_commit.packets_reply);

        assert!(
            complete_prepared_reply_transaction(reply, now_ms + 2, NS, &stats, false, || Ok(()))
                .is_ok()
        );
        let committed = conntrack_table()
            .lookup(&key)
            .expect("committed conntrack entry remains present");
        assert_eq!(committed.state, CtProtoState::Tcp(TcpCtState::SynRecv));
        assert_eq!(committed.packets_reply, 1);

        assert_eq!(ct_drain_ns(NS), 1);
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn graceful_close_waits_for_final_ack_queue_acceptance() {
        use crate::conntrack::{
            conntrack_table, CtEgressResult, CtProtoState, FlowKey, L4Meta, TcpCtState, IPPROTO_TCP,
        };
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        const NS: u64 = 0x49_0001;
        let table = conntrack_table();
        table.drain_ns(NS);
        let local = Ipv4Addr::new(192, 0, 2, 1);
        let peer = Ipv4Addr::new(192, 0, 2, 2);
        for (flags, now) in [
            (TCP_FLAG_SYN, 1),
            (TCP_FLAG_ACK, 3),
            (TCP_FLAG_FIN | TCP_FLAG_ACK, 4),
        ] {
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    20_000,
                    443,
                    &L4Meta::new(flags, 0),
                    now,
                    || Ok::<(), TxError>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            if flags == TCP_FLAG_SYN {
                table.update_on_packet(
                    NS,
                    IPPROTO_TCP,
                    peer,
                    local,
                    443,
                    20_000,
                    &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                    2,
                );
            }
        }
        let key = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 20_000, 443).0;
        let token = table.tcp_close_token(&key).unwrap();
        table.update_on_packet(
            NS,
            IPPROTO_TCP,
            peer,
            local,
            443,
            20_000,
            &L4Meta::new(TCP_FLAG_FIN | TCP_FLAG_ACK, 0),
            5,
        );
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::FinWait2)
        );
        let ack = build_tcp_segment(local, peer, 20_000, 443, 101, 201, TCP_FLAG_ACK, 4096, &[]);
        let frame = try_prepare_tcp_reply_frame(
            EthAddr::new(2, 0, 0, 0, 0, 1),
            EthAddr::new(2, 0, 0, 0, 0, 2),
            peer,
            local,
            ack,
        )
        .unwrap();
        let mut reply = PreparedReply::new(frame);
        reply.tcp_close = Some(token);
        reply.authorize(NS, 5);
        let stats = NetStats::new();
        let retry = match complete_prepared_reply_transaction(reply, 6, NS, &stats, false, || {
            Err(TxError::QueueFull)
        }) {
            Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) => owner,
            other => panic!("final ACK must remain retryable: {other:?}"),
        };
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::FinWait2)
        );
        assert!(
            complete_prepared_reply_transaction(retry, 7, NS, &stats, false, || Ok(())).is_ok()
        );
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::TimeWait)
        );
        assert_eq!(table.drain_ns(NS), 1);
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn prepared_rst_retries_a_pending_tracked_flow() {
        use crate::conntrack::{
            conntrack_table, ct_drain_ns, CtEgressResult, CtProtoState, FlowKey, L4Meta,
            TcpCtState, IPPROTO_TCP,
        };
        use core::cell::Cell;

        const NS: u64 = 0x7e57_1923_0001;
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = conntrack_table();
        let local = Ipv4Addr::new(192, 0, 2, 192);
        let peer = Ipv4Addr::new(192, 0, 2, 193);
        let stats = NetStats::new();
        ct_drain_ns(NS);
        for outer_succeeds in [true, false] {
            let seeded = table.update_on_packet(
                NS,
                IPPROTO_TCP,
                peer,
                local,
                40_192,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                1,
            );
            assert_eq!(seeded.state, CtProtoState::Tcp(TcpCtState::SynSent));
            let syn_ack = table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                40_192,
                &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                2,
                || Ok::<(), TxError>(()),
            );
            assert!(matches!(syn_ack, CtEgressResult::Committed(_)));
            assert!(table.commit_tcp_ingress_handshake(NS, peer, local, 40_192, 8080));
            let key = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 8080, 40_192).0;
            let rst = build_tcp_segment(
                local,
                peer,
                8080,
                40_192,
                1,
                2,
                TCP_FLAG_RST | TCP_FLAG_ACK,
                0,
                &[],
            );
            let frame = try_prepare_tcp_reply_frame(
                EthAddr::new(0x02, 0, 0, 0, 0, 193),
                EthAddr::new(0x02, 0, 0, 0, 0, 192),
                peer,
                local,
                rst,
            )
            .expect("RST frame");
            let mut reply = PreparedReply::new(frame);
            reply.authorize(NS, 3);
            let rst_queued = Cell::new(false);
            let mut retry = None;
            let outer = table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                40_192,
                &L4Meta::new(TCP_FLAG_FIN | TCP_FLAG_ACK, 0),
                3,
                || {
                    // An existing flow with a pending state change still exposes
                    // its committed state to lookup(), while a racing state-changing
                    // RST sees Contended (QueueFull) and never falls back to stateless RST.
                    assert_eq!(
                        table.lookup(&key).unwrap().state,
                        CtProtoState::Tcp(TcpCtState::Established)
                    );
                    if let Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) =
                        complete_prepared_reply_transaction(reply, 4, NS, &stats, false, || {
                            rst_queued.set(true);
                            Ok(())
                        })
                    {
                        retry = Some(owner);
                    }
                    if outer_succeeds {
                        Ok(())
                    } else {
                        Err(TxError::QueueFull)
                    }
                },
            );
            if outer_succeeds {
                assert!(matches!(outer, CtEgressResult::Committed(_)));
            } else {
                assert!(matches!(
                    outer,
                    CtEgressResult::QueueFailed(TxError::QueueFull)
                ));
            }
            assert!(
                !rst_queued.get(),
                "pending tracking must not use stateless RST egress"
            );
            let expected_after_outer = if outer_succeeds {
                CtProtoState::Tcp(TcpCtState::CloseWait)
            } else {
                CtProtoState::Tcp(TcpCtState::Established)
            };
            assert_eq!(table.lookup(&key).unwrap().state, expected_after_outer);
            let reply = retry.expect("contention preserves the prepared retry owner");
            assert!(
                complete_prepared_reply_transaction(reply, 5, NS, &stats, false, || Ok(())).is_ok()
            );
            assert_eq!(
                table.lookup(&key).unwrap().state,
                CtProtoState::Tcp(TcpCtState::Close)
            );
            assert_eq!(ct_drain_ns(NS), 1);
        }

        // R2-A3: An incarnation-pinned prepared RST that encounters `Contended`
        // must fail closed (`Consumed(InvalidBuffer)`) if the original flow is
        // removed and a replacement incarnation occupies the same 5-tuple.
        let key = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_194, 8080).0;
        assert!(matches!(
            table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_194,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                10,
                || Ok::<(), TxError>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let inc_a = table.lookup(&key).unwrap().incarnation();
        let rst_a = build_tcp_segment(local, peer, 40_194, 8080, 1, 0, TCP_FLAG_RST, 0, &[]);
        let frame_a = try_prepare_tcp_reply_frame(
            EthAddr::new(0x02, 0, 0, 0, 0, 61),
            EthAddr::new(0x02, 0, 0, 0, 0, 62),
            peer,
            local,
            rst_a,
        )
        .expect("pinned RST frame");
        let mut pinned_reply = PreparedReply::new(frame_a);
        pinned_reply.pin_tcp_rst_incarnation(inc_a);
        pinned_reply.authorize(NS, 11);
        let mut retry_pinned = None;
        assert!(matches!(
            table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_194,
                8080,
                &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                11,
                || {
                    if let Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) =
                        complete_prepared_reply_transaction(
                            pinned_reply,
                            11,
                            NS,
                            &stats,
                            false,
                            || Ok(()),
                        )
                    {
                        retry_pinned = Some(owner);
                    }
                    Ok::<(), TxError>(())
                },
            ),
            CtEgressResult::Committed(_)
        ));
        let retry_pinned = retry_pinned.expect("contended pinned RST preserves retry owner");
        // Remove incarnation A and recreate incarnation B on the same 5-tuple.
        assert!(table.remove(&key));
        assert!(matches!(
            table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_194,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                12,
                || Ok::<(), TxError>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let inc_b = table.lookup(&key).unwrap().incarnation();
        assert_ne!(inc_a, inc_b);
        let mut queued_stale_rst = false;
        let stale_retry =
            complete_prepared_reply_transaction(retry_pinned, 13, NS, &stats, false, || {
                queued_stale_rst = true;
                Ok(())
            });
        assert!(matches!(
            stale_retry,
            Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
        ));
        assert!(
            !queued_stale_rst,
            "stale pinned RST must never transmit against replacement incarnation"
        );
        let live_b = table.lookup(&key).unwrap();
        assert_eq!(live_b.incarnation(), inc_b);
        assert_eq!(live_b.state, CtProtoState::Tcp(TcpCtState::SynSent));
        assert_eq!(ct_drain_ns(NS), 1);
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn prepared_rst_retries_a_creating_syn_hidden_from_lookup() {
        use crate::conntrack::{
            conntrack_table, ct_drain_ns, CtEgressResult, CtProtoState, FlowKey, L4Meta,
            TcpCtState, IPPROTO_TCP,
        };
        use core::cell::Cell;

        const NS: u64 = 0x7e57_1923_0002;
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _tcp_counters = crate::socket::lock_test_tcp_counters();
        let table = conntrack_table();
        let local = Ipv4Addr::new(192, 0, 2, 194);
        let peer = Ipv4Addr::new(192, 0, 2, 195);
        let stats = NetStats::new();
        ct_drain_ns(NS);

        for outer_succeeds in [true, false] {
            let key = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_193, 8080).0;
            let rst = build_tcp_segment(
                local,
                peer,
                40_193,
                8080,
                1,
                0,
                TCP_FLAG_RST | TCP_FLAG_ACK,
                0,
                &[],
            );
            let frame = try_prepare_tcp_reply_frame(
                EthAddr::new(0x02, 0, 0, 0, 0, 195),
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                peer,
                local,
                rst,
            )
            .expect("RST frame");
            let mut reply = PreparedReply::new(frame);
            reply.authorize(NS, 1);
            let rst_queued = Cell::new(false);
            let mut retry = None;

            let outer = table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_193,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                1,
                || {
                    // Creating SYN has no committed state yet: lookup/has_live_flow
                    // stay hidden, while contains_flow prevents stateless RST bypass.
                    assert!(table.lookup(&key).is_none());
                    assert!(table.contains_flow(&key));
                    assert!(!table.has_live_flow(&key, 1));
                    if let Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) =
                        complete_prepared_reply_transaction(reply, 2, NS, &stats, false, || {
                            rst_queued.set(true);
                            Ok(())
                        })
                    {
                        retry = Some(owner);
                    }
                    if outer_succeeds {
                        Ok(())
                    } else {
                        Err(TxError::QueueFull)
                    }
                },
            );
            assert!(
                !rst_queued.get(),
                "creating SYN reservation must block stateless RST bypass"
            );
            let reply = retry.expect("contention must preserve prepared RST owner");
            if outer_succeeds {
                assert!(matches!(outer, CtEgressResult::Committed(_)));
                assert_eq!(
                    table.lookup(&key).unwrap().state,
                    CtProtoState::Tcp(TcpCtState::SynSent)
                );
                assert!(complete_prepared_reply_transaction(
                    reply,
                    3,
                    NS,
                    &stats,
                    false,
                    || Ok(())
                )
                .is_ok());
                assert_eq!(
                    table.lookup(&key).unwrap().state,
                    CtProtoState::Tcp(TcpCtState::Close)
                );
                assert_eq!(ct_drain_ns(NS), 1);
            } else {
                assert!(matches!(
                    outer,
                    CtEgressResult::QueueFailed(TxError::QueueFull)
                ));
                assert!(!table.contains_flow(&key));
                // B3-4: `reply` was incarnation-pinned to the creating SYN
                // reservation when it contended; once that reservation rolls
                // back, retrying the stale RST must fail closed (`Consumed`)
                // instead of slipping out statelessly or clobbering a
                // replacement incarnation on the same 5-tuple!
                assert!(matches!(
                    complete_prepared_reply_transaction(reply, 3, NS, &stats, false, || Ok(())),
                    Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
                ));
                assert!(!table.contains_flow(&key));
            }
        }

        // B3-4 replacement-incarnation regression: creating SYN reservation A
        // rolls back after contending with an initially unpinned RST, then a
        // fresh SYN establishes replacement incarnation B on the exact same
        // 5-tuple. Retrying the RST pinned to A MUST be consumed and leave
        // incarnation B untouched in `SynSent`!
        let key_repl = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_194, 8080).0;
        let rst_repl = build_tcp_segment(
            local,
            peer,
            40_194,
            8080,
            1,
            0,
            TCP_FLAG_RST | TCP_FLAG_ACK,
            0,
            &[],
        );
        let frame_repl = try_prepare_tcp_reply_frame(
            EthAddr::new(0x02, 0, 0, 0, 0, 195),
            EthAddr::new(0x02, 0, 0, 0, 0, 194),
            peer,
            local,
            rst_repl,
        )
        .expect("replacement RST frame");
        let mut reply_repl = PreparedReply::new(frame_repl);
        reply_repl.authorize(NS, 10);
        let mut retry_repl = None;
        let outer_fail = table.update_on_egress_transaction(
            NS,
            IPPROTO_TCP,
            local,
            peer,
            40_194,
            8080,
            &L4Meta::new(TCP_FLAG_SYN, 0),
            10,
            || {
                if let Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) =
                    complete_prepared_reply_transaction(
                        reply_repl,
                        11,
                        NS,
                        &stats,
                        false,
                        || Ok(()),
                    )
                {
                    retry_repl = Some(owner);
                }
                Err(TxError::QueueFull)
            },
        );
        assert!(matches!(
            outer_fail,
            CtEgressResult::QueueFailed(TxError::QueueFull)
        ));
        assert!(!table.contains_flow(&key_repl));
        // Establish replacement incarnation B on the same 5-tuple.
        assert!(matches!(
            table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_194,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                12,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let inc_b = table.lookup(&key_repl).unwrap().incarnation();
        let retry_repl = retry_repl.expect("contended RST owner preserved");
        assert!(matches!(
            complete_prepared_reply_transaction(retry_repl, 13, NS, &stats, false, || Ok(())),
            Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
        ));
        let after = table.lookup(&key_repl).expect("incarnation B must survive");
        assert_eq!(after.incarnation(), inc_b);
        assert_eq!(after.state, CtProtoState::Tcp(TcpCtState::SynSent));
        assert_eq!(ct_drain_ns(NS), 1);

        // B4-2 regression: an originally untracked RST that hits `QueueFull`
        // must stay `StatelessUntrackedRst` across retries and fail closed
        // (`Consumed`) if a replacement incarnation B later occupies the tuple.
        let key_untracked = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_195, 8080).0;
        let rst_untracked = build_tcp_segment(
            local,
            peer,
            40_195,
            8080,
            1,
            0,
            TCP_FLAG_RST | TCP_FLAG_ACK,
            0,
            &[],
        );
        let frame_untracked = try_prepare_tcp_reply_frame(
            EthAddr::new(0x02, 0, 0, 0, 0, 195),
            EthAddr::new(0x02, 0, 0, 0, 0, 194),
            peer,
            local,
            rst_untracked,
        )
        .expect("untracked RST frame");
        let mut reply_untracked = PreparedReply::new(frame_untracked);
        reply_untracked.authorize(NS, 20);
        let retry_untracked = match complete_prepared_reply_transaction(
            reply_untracked,
            20,
            NS,
            &stats,
            false,
            || Err(TxError::QueueFull),
        ) {
            Err(PreparedReplyTxError::Retryable(TxError::QueueFull, owner)) => owner,
            _ => panic!("untracked RST QueueFull must preserve retry owner"),
        };
        assert_eq!(
            retry_untracked.tcp_ct_policy,
            PreparedReplyCtPolicy::StatelessUntrackedRst
        );
        // Replacement flow B arrives on the same 5-tuple before retry!
        assert!(matches!(
            table.update_on_egress_transaction(
                NS,
                IPPROTO_TCP,
                local,
                peer,
                40_195,
                8080,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                21,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let inc_b2 = table.lookup(&key_untracked).unwrap().incarnation();
        let mut untracked_queued = false;
        assert!(matches!(
            complete_prepared_reply_transaction(retry_untracked, 22, NS, &stats, false, || {
                untracked_queued = true;
                Ok(())
            }),
            Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
        ));
        assert!(!untracked_queued);
        let after_b2 = table
            .lookup(&key_untracked)
            .expect("incarnation B2 must survive stale untracked RST");
        assert_eq!(after_b2.incarnation(), inc_b2);
        assert_eq!(after_b2.state, CtProtoState::Tcp(TcpCtState::SynSent));
        assert_eq!(ct_drain_ns(NS), 1);

        // R4-A4 / B4-4 / C-MINOR 1 regression: drive REAL `process_tcp()`
        // ingress for BOTH passive SYN-ACK AND active-open final ACK so
        // `PreparedReply` automatically receives BOTH its real `tcp_binding`
        // AND `PinnedIncarnation(inc_a)` from production code (never calling
        // `pin_tcp_incarnation` manually!). Replace incarnation A with B on
        // the same 5-tuple before transmission and assert `Consumed`,
        // incarnation B untouched, AND socket uncommitted!
        {
            use crate::socket::{BindCharge, SocketLabel};
            use crate::tcp::{TcpControlBlock, TcpState};
            use cap::NamespaceId;

            let ns_id = NamespaceId(NS);
            let st = socket_table();
            let lsm_ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
            let label = SocketLabel {
                creator: lsm_ctx,
                secmark: 0,
            };
            let fw_tbl = crate::firewall::firewall_table_for_ns(NS);
            let allow_tcp = crate::firewall::FirewallRule::builder(10)
                .priority(10)
                .proto(Ipv4Proto::Tcp)
                .action(crate::firewall::FirewallAction::Accept)
                .build();
            let _ = fw_tbl.replace_rules(alloc::vec![allow_tcp]);

            // (a) Real passive SYN -> real `process_tcp()` emits bound,
            // incarnation-pinned SYN-ACK `PreparedReply`.
            let srv_port = 18_196u16;
            let cli_port = 40_196u16;
            let listener = st
                .create_tcp_socket(label, ns_id)
                .expect("create listener for C-MINOR 1");
            st.bind_tcp(
                &listener,
                &lsm_ctx,
                cap::CapId::INVALID,
                local,
                Some(srv_port),
                true,
                BindCharge::None,
            )
            .expect("bind listener");
            st.listen(&listener, &lsm_ctx, cap::CapId::INVALID, 4, true)
                .expect("listen");

            let cli_syn = build_tcp_segment(
                peer,
                local,
                cli_port,
                srv_port,
                500,
                0,
                TCP_FLAG_SYN,
                0,
                &[],
            );
            let make_ip_pkt = |tcp_seg: &[u8]| -> ([u8; IPV4_HEADER_MIN_LEN], alloc::vec::Vec<u8>) {
                let mut hdr = [0u8; IPV4_HEADER_MIN_LEN];
                hdr[0] = 0x45;
                hdr[2..4]
                    .copy_from_slice(&((IPV4_HEADER_MIN_LEN + tcp_seg.len()) as u16).to_be_bytes());
                hdr[8] = 64;
                hdr[9] = IPPROTO_TCP;
                hdr[12..16].copy_from_slice(&peer.0);
                hdr[16..20].copy_from_slice(&local.0);
                let mut sum: u32 = 0;
                for chunk in hdr.chunks_exact(2) {
                    sum += u16::from_be_bytes([chunk[0], chunk[1]]) as u32;
                }
                while (sum >> 16) != 0 {
                    sum = (sum & 0xffff) + (sum >> 16);
                }
                let csum = !(sum as u16);
                hdr[10..12].copy_from_slice(&csum.to_be_bytes());
                let mut pkt = alloc::vec::Vec::with_capacity(IPV4_HEADER_MIN_LEN + tcp_seg.len());
                pkt.extend_from_slice(&hdr);
                pkt.extend_from_slice(tcp_seg);
                (hdr, pkt)
            };
            let (ip_hdr_bytes, ip_pkt) = make_ip_pkt(&cli_syn);
            let (parsed_ip, _, _) = parse_ipv4(&ip_pkt).expect("parse ip hdr");
            let eth_in = crate::ethernet::EthHeader {
                dst: EthAddr::new(0x02, 0, 0, 0, 0, 194),
                src: EthAddr::new(0x02, 0, 0, 0, 0, 195),
                ethertype: ETHERTYPE_IPV4,
            };
            let mut syn_ack_reply = match process_tcp(
                cli_syn.as_slice(),
                &parsed_ip,
                &ip_hdr_bytes,
                &eth_in,
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                &stats,
                false,
                ns_id,
                30,
                false,
                crate::route::IFINDEX_ETH0,
            ) {
                ProcessResult::Reply(reply) => reply,
                other => panic!("real passive SYN must produce Reply, got {other:?}"),
            };
            let key_p = FlowKey::from_packet(NS, IPPROTO_TCP, peer, local, cli_port, srv_port).0;
            let inc_a = table.lookup(&key_p).unwrap().incarnation();
            assert!(syn_ack_reply.tcp_binding.is_some());
            assert_eq!(
                syn_ack_reply.tcp_ct_policy,
                PreparedReplyCtPolicy::PinnedIncarnation(inc_a)
            );
            syn_ack_reply.authorize(NS, 31);
            // Replace incarnation A with B on the same tuple before TX.
            assert!(table.remove(&key_p));
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    peer,
                    local,
                    cli_port,
                    srv_port,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    32,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let inc_b = table.lookup(&key_p).unwrap().incarnation();
            assert_ne!(inc_a, inc_b);
            let mut stale_queued = false;
            assert!(matches!(
                complete_prepared_reply_transaction(syn_ack_reply, 33, NS, &stats, false, || {
                    stale_queued = true;
                    Ok(())
                }),
                Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
            ));
            assert!(!stale_queued);
            let surviving = table.lookup(&key_p).unwrap();
            assert_eq!(surviving.incarnation(), inc_b);
            assert_eq!(surviving.state, CtProtoState::Tcp(TcpCtState::SynSent));
            assert_eq!(surviving.packets_reply, 0);
            let child = st
                .lookup_tcp_conn(ns_id, local, srv_port, peer, cli_port)
                .expect("unconfirmed passive child");
            assert!(
                !child.passive_egress_confirmed_for_test(),
                "stale passive SYN-ACK must not confirm socket egress"
            );
            st.close(child.id);
            st.close(listener.id);
            assert_eq!(ct_drain_ns(NS), 1);

            // (b) Real active-open SYN-ACK -> real `process_tcp()` emits bound,
            // incarnation-pinned final ACK `PreparedReply`.
            let act_port = 40_197u16;
            let act_sock = st
                .create_tcp_socket(label, ns_id)
                .expect("create active socket for C-MINOR 1");
            let mut act_tcb = TcpControlBlock::new_client(local, act_port, peer, 8080, 900);
            act_tcb.state = TcpState::SynSent;
            act_tcb.snd_una = 900;
            act_tcb.snd_nxt = 901;
            act_sock
                .setup_active_tcp_for_test(local, act_port, peer, 8080, act_tcb)
                .expect("attach active TCB");
            st.register_tcp_conn_for_test(ns_id, local, act_port, peer, 8080, &act_sock);
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    act_port,
                    8080,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    34,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let key_a = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, act_port, 8080).0;
            let inc_a2 = table.lookup(&key_a).unwrap().incarnation();
            let peer_sa = build_tcp_segment(
                peer,
                local,
                8080,
                act_port,
                1200,
                901,
                TCP_FLAG_SYN | TCP_FLAG_ACK,
                0,
                &[],
            );
            let (ip_hdr_bytes2, ip_pkt2) = make_ip_pkt(&peer_sa);
            let (parsed_ip2, _, _) = parse_ipv4(&ip_pkt2).expect("parse ip hdr 2");
            let mut ack_reply = match process_tcp(
                peer_sa.as_slice(),
                &parsed_ip2,
                &ip_hdr_bytes2,
                &eth_in,
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                &stats,
                false,
                ns_id,
                35,
                false,
                crate::route::IFINDEX_ETH0,
            ) {
                ProcessResult::Reply(reply) => reply,
                other => panic!("real active SYN-ACK must produce Reply, got {other:?}"),
            };
            assert!(ack_reply.tcp_binding.is_some());
            assert_eq!(
                ack_reply.tcp_ct_policy,
                PreparedReplyCtPolicy::PinnedIncarnation(inc_a2)
            );
            ack_reply.authorize(NS, 35);
            assert!(table.remove(&key_a));
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    act_port,
                    8080,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    36,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let inc_b2 = table.lookup(&key_a).unwrap().incarnation();
            assert_ne!(inc_a2, inc_b2);
            let mut stale_ack_queued = false;
            assert!(matches!(
                complete_prepared_reply_transaction(ack_reply, 37, NS, &stats, false, || {
                    stale_ack_queued = true;
                    Ok(())
                }),
                Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
            ));
            assert!(!stale_ack_queued);
            let surviving2 = table.lookup(&key_a).unwrap();
            assert_eq!(surviving2.incarnation(), inc_b2);
            assert_eq!(surviving2.state, CtProtoState::Tcp(TcpCtState::SynSent));
            assert_eq!(surviving2.packets_orig, 1);
            assert_eq!(
                act_sock.tcp_state(),
                Some(TcpState::SynSent),
                "stale active final ACK must not promote socket to Established"
            );
            st.close(act_sock.id);
            assert_eq!(ct_drain_ns(NS), 1);

            // (c) R5-A4 / B5-3 regression: real `process_tcp()` with firewall
            // REJECT on an untracked non-SYN packet immediately stamps
            // `StatelessUntrackedRst` from atomic `CtIngressObservation::Absent`
            // (no second lookup!), so even if replacement flow B is created
            // right after `process_tcp()` returns, transmitting the RST fails
            // closed (`Consumed`) and leaves B untouched in `SynSent`!
            let reject_rule = crate::firewall::FirewallRule::builder(1)
                .priority(1)
                .proto(Ipv4Proto::Tcp)
                .dst_port(8088.into())
                .action(crate::firewall::FirewallAction::Reject { icmp_code: 3 })
                .build();
            let _ = fw_tbl.replace_rules(alloc::vec![reject_rule]);
            let stray_ack =
                build_tcp_segment(peer, local, 40_199, 8088, 10, 20, TCP_FLAG_ACK, 0, &[]);
            let (ip_hdr_bytes3, ip_pkt3) = make_ip_pkt(&stray_ack);
            let (parsed_ip3, _, _) = parse_ipv4(&ip_pkt3).expect("parse ip hdr 3");
            let mut fw_rst_reply = match process_tcp(
                stray_ack.as_slice(),
                &parsed_ip3,
                &ip_hdr_bytes3,
                &eth_in,
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                &stats,
                false,
                ns_id,
                38,
                false,
                crate::route::IFINDEX_ETH0,
            ) {
                ProcessResult::Reply(reply) => reply,
                other => panic!("firewall REJECT must emit RST Reply, got {other:?}"),
            };
            assert_eq!(
                fw_rst_reply.tcp_ct_policy,
                PreparedReplyCtPolicy::StatelessUntrackedRst
            );
            fw_rst_reply.authorize(NS, 38);
            // Restore default rules for NS.
            crate::firewall::firewall_remove_ns(NS);
            // Replacement flow B created BEFORE first TX attempt!
            let key_fw = FlowKey::from_packet(NS, IPPROTO_TCP, peer, local, 40_199, 8088).0;
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    peer,
                    local,
                    40_199,
                    8088,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    39,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let inc_fw_b = table.lookup(&key_fw).unwrap().incarnation();
            let mut fw_rst_queued = false;
            assert!(matches!(
                complete_prepared_reply_transaction(fw_rst_reply, 40, NS, &stats, false, || {
                    fw_rst_queued = true;
                    Ok(())
                }),
                Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
            ));
            assert!(!fw_rst_queued);
            let surv_fw = table.lookup(&key_fw).unwrap();
            assert_eq!(surv_fw.incarnation(), inc_fw_b);
            assert_eq!(surv_fw.state, CtProtoState::Tcp(TcpCtState::SynSent));
            assert_eq!(ct_drain_ns(NS), 1);

            // (d) R6-A4 / B6-3 regression: loopback `process_tcp(..., is_loopback = true)`
            // classifies and observes the flow incarnation atomically via
            // `lookup_with_observation()` (single lock acquisition). A firewall
            // REJECT on an absent loopback tuple stamps `StatelessUntrackedRst`,
            // so even if replacement flow B is created immediately after, the
            // RST fails closed (`Consumed`) and leaves B untouched!
            let fw_tbl_lb = crate::firewall::firewall_table_for_ns(NS);
            let lb_reject_rule = crate::firewall::FirewallRule::builder(2)
                .priority(1)
                .proto(Ipv4Proto::Tcp)
                .dst_port(8089.into())
                .action(crate::firewall::FirewallAction::Reject { icmp_code: 3 })
                .build();
            fw_tbl_lb
                .replace_rules(alloc::vec![lb_reject_rule])
                .expect("install loopback firewall reject rule");
            let lb_stray_ack =
                build_tcp_segment(peer, local, 40_201, 8089, 11, 22, TCP_FLAG_ACK, 0, &[]);
            let (ip_hdr_lb, ip_pkt_lb) = make_ip_pkt(&lb_stray_ack);
            let (parsed_ip_lb, _, _) = parse_ipv4(&ip_pkt_lb).expect("parse lb ip hdr");
            let mut lb_rst_reply = match process_tcp(
                lb_stray_ack.as_slice(),
                &parsed_ip_lb,
                &ip_hdr_lb,
                &eth_in,
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                &stats,
                false,
                ns_id,
                41,
                true,
                crate::route::IFINDEX_LO,
            ) {
                ProcessResult::Reply(reply) => reply,
                other => panic!("loopback firewall REJECT must emit RST Reply, got {other:?}"),
            };
            assert!(
                lb_rst_reply.is_firewall_reject,
                "loopback reject reply must originate from the live namespace firewall rule"
            );
            assert_eq!(
                lb_rst_reply.tcp_ct_policy,
                PreparedReplyCtPolicy::StatelessUntrackedRst
            );
            lb_rst_reply.authorize(NS, 41);
            crate::firewall::firewall_remove_ns(NS);
            let key_lb = FlowKey::from_packet(NS, IPPROTO_TCP, peer, local, 40_201, 8089).0;
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    peer,
                    local,
                    40_201,
                    8089,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    42,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let inc_lb_b = table.lookup(&key_lb).unwrap().incarnation();
            let mut lb_rst_queued = false;
            assert!(matches!(
                complete_prepared_reply_transaction(lb_rst_reply, 43, NS, &stats, false, || {
                    lb_rst_queued = true;
                    Ok(())
                }),
                Err(PreparedReplyTxError::Consumed(TxError::InvalidBuffer))
            ));
            assert!(!lb_rst_queued);
            let surv_lb = table.lookup(&key_lb).unwrap();
            assert_eq!(surv_lb.incarnation(), inc_lb_b);
            assert_eq!(surv_lb.state, CtProtoState::Tcp(TcpCtState::SynSent));
            assert_eq!(ct_drain_ns(NS), 1);
        }

        // R4-A2 / R5-A5 / C-MINOR 1 regression: exercise REAL
        // `AuthorizedTxDevice::transmit_ref_on_accept` and REAL
        // `AuthorizedRxDevice::receive_one_if_owned` sharing one
        // `NetDeviceHandle` mutex across two threads using unwind-safe
        // `mpsc::sync_channel` synchronization (never hangs on panic!).
        {
            extern crate std;

            struct SyncMockDevice {
                tx_ready: alloc::sync::Arc<spin::Mutex<Option<std::sync::mpsc::SyncSender<()>>>>,
            }
            struct DropTxReady(
                alloc::sync::Arc<spin::Mutex<Option<std::sync::mpsc::SyncSender<()>>>>,
            );
            impl Drop for DropTxReady {
                fn drop(&mut self) {
                    let _ = self.0.lock().take();
                }
            }
            impl crate::NetDevice for SyncMockDevice {
                fn name(&self) -> &str {
                    "mock-sync"
                }
                fn mac_address(&self) -> crate::MacAddress {
                    [0x02, 0, 0, 0, 0, 0x99]
                }
                fn set_mac_address(
                    &mut self,
                    _mac: crate::MacAddress,
                ) -> Result<(), crate::NetError> {
                    Err(crate::NetError::NotSupported)
                }
                fn capabilities(&self) -> crate::DeviceCaps {
                    crate::DeviceCaps::default()
                }
                fn link_status(&self) -> crate::LinkStatus {
                    crate::LinkStatus::UP_UNKNOWN
                }
                fn operating_mode(&self) -> crate::OperatingMode {
                    crate::OperatingMode::Polling
                }
                fn set_operating_mode(
                    &mut self,
                    _mode: crate::OperatingMode,
                ) -> Result<(), crate::NetError> {
                    Ok(())
                }
                fn enable_interrupts(&mut self) -> Result<(), crate::NetError> {
                    Ok(())
                }
                fn disable_interrupts(&mut self) -> Result<(), crate::NetError> {
                    Ok(())
                }
                fn transmit(&mut self, _buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
                    let tx = self.tx_ready.lock().take();
                    if let Some(tx) = tx {
                        let _ = tx.send(());
                    }
                    Ok(())
                }
                fn reclaim_tx(&mut self) -> usize {
                    0
                }
                fn tx_queue_space(&self) -> usize {
                    64
                }
                fn receive(&mut self) -> Result<Option<NetBuf>, crate::RxError> {
                    Ok(None)
                }
                fn replenish_rx(&mut self, _pool: &crate::BufPool, _count: usize) -> usize {
                    0
                }
                fn rx_owned_rx_buffers(&self) -> usize {
                    0
                }
                fn supports_rx_replenishment(&self) -> bool {
                    false
                }
                fn poll(&mut self) -> bool {
                    false
                }
                fn handle_interrupt(&mut self) {}
            }

            const MOCK_DEV_IDX: u32 = (crate::MAX_NET_DEVICES - 1) as u32;
            let (dev_owner_ns, dev_owner_gen) =
                crate::socket::netns_device_ownership(MOCK_DEV_IDX).unwrap_or((0, 1));
            let key_phys = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_198, 8080).0;
            let (tx_ready_tx, tx_ready_rx) = std::sync::mpsc::sync_channel::<()>(0);
            let tx_ready_slot = alloc::sync::Arc::new(spin::Mutex::new(Some(tx_ready_tx)));
            let handle: crate::NetDeviceHandle =
                alloc::sync::Arc::new(spin::Mutex::new(alloc::boxed::Box::new(SyncMockDevice {
                    tx_ready: tx_ready_slot.clone(),
                })));
            let tx_dev = tx_auth::AuthorizedTxDevice::from_handle_for_test(
                handle.clone(),
                MOCK_DEV_IDX,
                dev_owner_ns,
                dev_owner_gen,
            );
            let rx_dev =
                rx_auth::AuthorizedRxDevice::from_handle_for_test(handle, MOCK_DEV_IDX as usize);
            let settled_live_flag = core::sync::atomic::AtomicBool::new(false);
            let settled_ref = &settled_live_flag;

            let mut tx_buf = NetBuf::new_host_for_test(0x1000_0000);
            tx_buf.push_tail(64).unwrap().fill(0);

            std::thread::scope(|s| {
                let rx_handle = s.spawn(move || {
                    // Rendezvous strictly while TX holds `dev.lock()` inside
                    // `device.transmit()`; if TX unwinds early, `DropTxReady`
                    // drops the sender independently of `rx_dev`'s `Arc`,
                    // unblocking `recv()` immediately instead of hanging!
                    if tx_ready_rx.recv().is_err() {
                        return;
                    }
                    // Attempt authorized RX on the exact same device:
                    // MUST block on `dev.lock()` until `on_accept()` finishes!
                    let _ = rx_dev.receive_one_if_owned(dev_owner_ns, dev_owner_gen);
                    // Immediately after `receive_one_if_owned` acquires+releases
                    // `dev.lock()`, BOTH `on_settled_live` AND conntrack
                    // `SynSent` MUST ALREADY BE VISIBLE!
                    assert!(
                        settled_ref.load(core::sync::atomic::Ordering::Acquire),
                        "on_settled_live must be visible before dev.lock() releases to RX"
                    );
                    assert!(
                        table.lookup(&key_phys).is_some(),
                        "conntrack flow must be visible before dev.lock() releases to RX"
                    );
                    let (resp, resp_inc) = table.update_on_packet_with_incarnation(
                        NS,
                        IPPROTO_TCP,
                        peer,
                        local,
                        8080,
                        40_198,
                        &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                        42,
                    );
                    assert_eq!(resp.decision, crate::conntrack::CtDecision::Related);
                    assert_eq!(resp.state, CtProtoState::Tcp(TcpCtState::SynRecv));
                    assert!(resp_inc.is_some());
                });

                let _cancel_tx_ready = DropTxReady(tx_ready_slot);
                let phys_res = crate::conntrack::ct_egress_tcp_with_accept_hooks(
                    NS,
                    local,
                    peer,
                    40_198,
                    8080,
                    TCP_FLAG_SYN,
                    0,
                    40,
                    None,
                    move |on_accept| {
                        // Before device acceptance: creating reservation is hidden.
                        assert!(table.lookup(&key_phys).is_none());
                        assert_eq!(
                            table
                                .update_on_packet(
                                    NS,
                                    IPPROTO_TCP,
                                    peer,
                                    local,
                                    8080,
                                    40_198,
                                    &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                                    41,
                                )
                                .decision,
                            crate::conntrack::CtDecision::Invalid
                        );
                        tx_dev
                            .transmit_ref_on_accept(tx_buf, on_accept)
                            .map_err(|(e, _)| e)
                    },
                    || {
                        settled_ref.store(true, core::sync::atomic::Ordering::Release);
                    },
                    || settled_ref.load(core::sync::atomic::Ordering::Acquire),
                );
                assert!(matches!(phys_res, CtEgressResult::Committed(_)));
                rx_handle.join().expect("RX thread panicked");
            });
            assert_eq!(ct_drain_ns(NS), 1);
        }

        // R5-A2 / B5-1 regression: Software GSO per-segment conntrack settles
        // ONLY accepted segments with their own exact flags and payload length;
        // a coalesced TCP+FIN super-frame whose second (FIN-bearing) segment
        // fails with `QueueFull` or `NoBuffers` MUST leave conntrack in
        // `Established` (NOT `FinWait`) with ONLY segment 1's payload bytes!
        {
            let key_gso = FlowKey::from_packet(NS, IPPROTO_TCP, local, peer, 40_200, 8080).0;
            // Establish flow: SYN -> SYN-ACK -> ACK.
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    40_200,
                    8080,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    50,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let _ = table.update_on_packet(
                NS,
                IPPROTO_TCP,
                peer,
                local,
                8080,
                40_200,
                &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                51,
            );
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    40_200,
                    8080,
                    &L4Meta::new(TCP_FLAG_ACK, 0),
                    52,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            assert_eq!(
                table.lookup(&key_gso).unwrap().state,
                CtProtoState::Tcp(TcpCtState::Established)
            );
            let before = table.lookup(&key_gso).unwrap();

            // Build a 2-segment GSO TCP+FIN super-frame (MSS = 100, total payload = 160 -> seg1=100 no FIN, seg2=60 with FIN).
            let mut gso_payload = alloc::vec![0x5Au8; 160];
            let tcp_seg = build_tcp_segment(
                local,
                peer,
                40_200,
                8080,
                1000,
                2000,
                TCP_FLAG_ACK | TCP_FLAG_FIN,
                0,
                &gso_payload,
            );
            let _ = &mut gso_payload;
            let mut super_frame = try_prepare_tcp_reply_frame(
                EthAddr::new(0x02, 0, 0, 0, 0, 195),
                EthAddr::new(0x02, 0, 0, 0, 0, 194),
                peer,
                local,
                tcp_seg,
            )
            .expect("GSO super-frame");

            let mut fake_phys = 0x2000_0000u64;
            for fail_err in [TxError::QueueFull, TxError::NoBuffers] {
                let mut frame_copy = super_frame.as_slice().to_vec();
                let mut alloc_idx = 0usize;
                let mut seg_idx = 0usize;
                let res = transmit_sw_gso_segments_with_conntrack(
                    crate::DeviceCaps::default(),
                    NS,
                    local,
                    &mut frame_copy,
                    Ipv4Proto::Tcp,
                    100,
                    53,
                    || {
                        alloc_idx += 1;
                        if fail_err == TxError::NoBuffers && alloc_idx == 2 {
                            return Err(TxError::NoBuffers);
                        }
                        fake_phys += DMA_PAGE_SIZE as u64;
                        Ok(NetBuf::new_host_for_test(fake_phys))
                    },
                    |seg_buf, on_accept| {
                        seg_idx += 1;
                        if seg_idx == 1 {
                            on_accept();
                            Ok(())
                        } else {
                            Err((fail_err, seg_buf))
                        }
                    },
                );
                assert_eq!(res, Err(fail_err));
                if fail_err == TxError::NoBuffers {
                    // Allocation failure happened strictly BEFORE segment 2 entered conntrack/tx.
                    assert_eq!(seg_idx, 1);
                } else {
                    assert_eq!(seg_idx, 2);
                }
                let after = table.lookup(&key_gso).unwrap();
                assert_eq!(
                    after.state,
                    CtProtoState::Tcp(TcpCtState::Established),
                    "failed FIN-bearing segment 2 must NOT transition conntrack to FinWait"
                );
            }
            let mid = table.lookup(&key_gso).unwrap();
            assert_eq!(mid.packets_orig, before.packets_orig + 2);
            assert_eq!(mid.bytes_orig, before.bytes_orig + 200);

            // Now let BOTH segments succeed -> final FIN segment transitions to `FinWait`
            // and accounts exact `100 + 60 = 160` bytes!
            let mut frame_ok = super_frame.as_slice().to_vec();
            let _ = &mut super_frame;
            let res_ok = transmit_sw_gso_segments_with_conntrack(
                crate::DeviceCaps::default(),
                NS,
                local,
                &mut frame_ok,
                Ipv4Proto::Tcp,
                100,
                54,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |_seg_buf, on_accept| {
                    on_accept();
                    Ok(())
                },
            );
            assert_eq!(res_ok, Ok(()));
            let final_ct = table.lookup(&key_gso).unwrap();
            assert_eq!(final_ct.state, CtProtoState::Tcp(TcpCtState::FinWait));
            assert_eq!(final_ct.packets_orig, mid.packets_orig + 2);
            assert_eq!(final_ct.bytes_orig, mid.bytes_orig + 160);
            assert_eq!(ct_drain_ns(NS), 1);

            // R6-A3 / B6-2 / C-MAJOR 3 regression: once segment 1 has been
            // accepted, a subsequent segment failing with `InvalidBuffer` MUST
            // remap to non-retryable `TxError::IoError` (NEVER `InvalidBuffer`),
            // so outer TCP/UDP GSO callers never replay segment 1 from offset 0!
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    40_200,
                    8080,
                    &L4Meta::new(TCP_FLAG_SYN, 0),
                    55,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let _ = table.update_on_packet(
                NS,
                IPPROTO_TCP,
                peer,
                local,
                8080,
                40_200,
                &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                56,
            );
            assert!(matches!(
                table.update_on_egress_transaction(
                    NS,
                    IPPROTO_TCP,
                    local,
                    peer,
                    40_200,
                    8080,
                    &L4Meta::new(TCP_FLAG_ACK, 0),
                    57,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let mut frame_partial_inv = super_frame.as_slice().to_vec();
            let mut partial_tx_count = 0usize;
            let partial_inv_res = transmit_sw_gso_segments_with_conntrack(
                crate::DeviceCaps::default(),
                NS,
                local,
                &mut frame_partial_inv,
                Ipv4Proto::Tcp,
                100,
                58,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |seg_buf, on_accept| {
                    partial_tx_count += 1;
                    if partial_tx_count == 1 {
                        on_accept();
                        Ok(())
                    } else {
                        Err((TxError::InvalidBuffer, seg_buf))
                    }
                },
            );
            assert_eq!(
                partial_inv_res,
                Err(TxError::IoError),
                "post-accept InvalidBuffer must remap to IoError to prevent outer GSO replay"
            );
            assert_eq!(partial_tx_count, 2);

            // R6-A2 / B6-1 / C-MAJOR 2 / C-MAJOR 1 regression: TCP AND UDP
            // software GSO with `caps.tx_checksum = true` AND active POSTROUTING
            // SNAT MUST run NAT on the fully checksummed segment BEFORE replacing
            // the L4 checksum with the post-NAT hardware offload partial seed.
            // Serialize with global NAT timeout tests (`NAT_TEST_SERIAL`)!
            let _nat_serial = crate::nat::lock_nat_test_serial();
            let nat_ip = Ipv4Addr::new(198, 51, 100, 77);
            crate::nat::nat_drain_ns(NS);
            crate::nat::nat_add_rule(
                NS,
                crate::nat::NatRule::Snat {
                    src_net: local,
                    prefix_len: 32,
                    out_ifindex: crate::route::IFINDEX_ETH0,
                    to_ip: nat_ip,
                },
            )
            .expect("install SNAT rule");
            let mut csum_caps = crate::DeviceCaps::default();
            csum_caps.tx_checksum = true;

            // (1) TCP software GSO + TX checksum offload + active SNAT
            let mut frame_tcp_nat = super_frame.as_slice().to_vec();
            let mut tcp_nat_segs = 0usize;
            let tcp_nat_res = transmit_sw_gso_segments_with_conntrack(
                csum_caps,
                NS,
                local,
                &mut frame_tcp_nat,
                Ipv4Proto::Tcp,
                100,
                59,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |seg_buf, on_accept| {
                    tcp_nat_segs += 1;
                    let data = seg_buf.data();
                    // Verify SNAT rewrote source IP and TxOffload::Csum carries
                    // the partial pseudo-header seed for the TRANSLATED tuple!
                    assert_eq!(&data[ETH_HEADER_SIZE + 12..ETH_HEADER_SIZE + 16], &nat_ip.0);
                    let l4_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
                    let expected_partial = compute_ipv4_partial_pseudo_csum(
                        nat_ip,
                        peer,
                        crate::tcp::TCP_PROTO,
                        (data.len() - l4_off) as u16,
                    );
                    assert_eq!(
                        u16::from_be_bytes([data[l4_off + 16], data[l4_off + 17]]),
                        expected_partial
                    );
                    assert_eq!(
                        seg_buf.tx_offload(),
                        crate::TxOffload::Csum {
                            csum_start: l4_off as u16,
                            csum_offset: 16,
                        }
                    );
                    on_accept();
                    Ok(())
                },
            );
            assert_eq!(tcp_nat_res, Ok(()));
            assert_eq!(tcp_nat_segs, 2);

            // (2) UDP software GSO + TX checksum offload + active SNAT +
            //     post-accept InvalidBuffer non-replay guarantee!
            let udp_payload = alloc::vec![0x3Cu8; 160];
            let udp_len = (UDP_HEADER_LEN + udp_payload.len()) as u16;
            let mut udp_dgram = alloc::vec![0u8; udp_len as usize];
            udp_dgram[0..2].copy_from_slice(&40_202u16.to_be_bytes());
            udp_dgram[2..4].copy_from_slice(&5353u16.to_be_bytes());
            udp_dgram[4..6].copy_from_slice(&udp_len.to_be_bytes());
            udp_dgram[UDP_HEADER_LEN..].copy_from_slice(&udp_payload);
            let udp_csum = crate::udp::compute_udp_checksum(local, peer, &udp_dgram);
            let udp_csum = if udp_csum == 0 { 0xffff } else { udp_csum };
            udp_dgram[6..8].copy_from_slice(&udp_csum.to_be_bytes());
            let udp_ip_hdr = build_ipv4_header(local, peer, Ipv4Proto::Udp, udp_len, 64);
            let udp_eth = crate::ethernet::EthHeader {
                dst: EthAddr::new(0x02, 0, 0, 0, 0, 195),
                src: EthAddr::new(0x02, 0, 0, 0, 0, 194),
                ethertype: ETHERTYPE_IPV4,
            };
            let mut udp_super =
                alloc::vec![0u8; ETH_HEADER_SIZE + udp_ip_hdr.len() + udp_dgram.len()];
            udp_super[..ETH_HEADER_SIZE].copy_from_slice(&udp_eth.to_bytes());
            udp_super[ETH_HEADER_SIZE..ETH_HEADER_SIZE + udp_ip_hdr.len()]
                .copy_from_slice(&udp_ip_hdr);
            udp_super[ETH_HEADER_SIZE + udp_ip_hdr.len()..].copy_from_slice(&udp_dgram);

            let mut udp_frame_nat = udp_super.clone();
            let mut udp_nat_segs = 0usize;
            let udp_nat_res = transmit_sw_gso_segments_with_conntrack(
                csum_caps,
                NS,
                local,
                &mut udp_frame_nat,
                Ipv4Proto::Udp,
                100,
                60,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |seg_buf, on_accept| {
                    udp_nat_segs += 1;
                    let data = seg_buf.data();
                    assert_eq!(&data[ETH_HEADER_SIZE + 12..ETH_HEADER_SIZE + 16], &nat_ip.0);
                    let l4_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
                    let expected_partial = compute_ipv4_partial_pseudo_csum(
                        nat_ip,
                        peer,
                        crate::udp::UDP_PROTO,
                        (data.len() - l4_off) as u16,
                    );
                    assert_eq!(
                        u16::from_be_bytes([data[l4_off + 6], data[l4_off + 7]]),
                        expected_partial
                    );
                    assert_eq!(
                        seg_buf.tx_offload(),
                        crate::TxOffload::Csum {
                            csum_start: l4_off as u16,
                            csum_offset: 6,
                        }
                    );
                    on_accept();
                    Ok(())
                },
            );
            assert_eq!(udp_nat_res, Ok(()));
            assert_eq!(udp_nat_segs, 2);

            let mut udp_frame_inv = udp_super.clone();
            let mut udp_inv_calls = 0usize;
            let udp_inv_res = transmit_sw_gso_segments_with_conntrack(
                csum_caps,
                NS,
                local,
                &mut udp_frame_inv,
                Ipv4Proto::Udp,
                100,
                61,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |seg_buf, on_accept| {
                    udp_inv_calls += 1;
                    if udp_inv_calls == 1 {
                        on_accept();
                        Ok(())
                    } else {
                        Err((TxError::InvalidBuffer, seg_buf))
                    }
                },
            );
            assert_eq!(
                udp_inv_res,
                Err(TxError::IoError),
                "UDP post-accept InvalidBuffer must remap to IoError so seg 1 is never replayed"
            );
            assert_eq!(udp_inv_calls, 2);

            // R7-A3 regression: UDP software GSO where segment 1 was already
            // accepted and segment 2 encounters `TxError::QueueFull` MUST NOT
            // surface retryable `QueueFull` (`EAGAIN`); it remaps to non-retryable
            // `TxError::NoBuffers` (`ENOBUFS`) so callers never resend segment 1!
            let mut udp_frame_qfull = udp_super;
            let mut udp_qfull_calls = 0usize;
            let udp_qfull_res = transmit_sw_gso_segments_with_conntrack(
                csum_caps,
                NS,
                local,
                &mut udp_frame_qfull,
                Ipv4Proto::Udp,
                100,
                62,
                || {
                    fake_phys += DMA_PAGE_SIZE as u64;
                    Ok(NetBuf::new_host_for_test(fake_phys))
                },
                |seg_buf, on_accept| {
                    udp_qfull_calls += 1;
                    if udp_qfull_calls == 1 {
                        on_accept();
                        Ok(())
                    } else {
                        Err((TxError::QueueFull, seg_buf))
                    }
                },
            );
            assert_eq!(
                udp_qfull_res,
                Err(TxError::NoBuffers),
                "UDP post-accept QueueFull must remap to NoBuffers (ENOBUFS), never EAGAIN"
            );
            assert_eq!(udp_qfull_calls, 2);

            crate::nat::nat_drain_ns(NS);
            drop(_nat_serial);
            assert_eq!(ct_drain_ns(NS), 2);
        }
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn egress_firewall_drop_does_not_commit_reply_conntrack() {
        use crate::conntrack::{
            conntrack_table, ct_drain_ns, CtProtoState, FlowKey, TcpCtState, IPPROTO_TCP,
        };
        use crate::firewall::{
            firewall_remove_ns, firewall_table_for_ns, FirewallRule, IpCidrMatch,
        };

        const NS: u64 = 0x7e57_1804_1002;
        let peer_ip = Ipv4Addr::new(192, 0, 2, 30);
        let local_ip = Ipv4Addr::new(192, 0, 2, 40);
        let peer_mac = EthAddr::new(0x02, 0, 0, 0, 0, 3);
        let local_mac = EthAddr::new(0x02, 0, 0, 0, 0, 4);
        let peer_port = 40_002;
        let local_port = 8081;

        let _conntrack_serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        ct_drain_ns(NS);
        firewall_remove_ns(NS);
        let firewall = firewall_table_for_ns(NS);
        firewall
            .replace_rules(alloc::vec![
                FirewallRule::builder(41)
                    .priority(200)
                    .src_ip(IpCidrMatch::host(local_ip))
                    .dst_ip(IpCidrMatch::host(peer_ip))
                    .proto(Ipv4Proto::Tcp)
                    .action(FirewallAction::Drop)
                    .build(),
                FirewallRule::builder(42)
                    .priority(100)
                    .src_ip(IpCidrMatch::host(peer_ip))
                    .dst_ip(IpCidrMatch::host(local_ip))
                    .proto(Ipv4Proto::Tcp)
                    .action(FirewallAction::Accept)
                    .build(),
            ])
            .expect("fixture rules fit MAX_FIREWALL_RULES");

        let syn = build_tcp_segment(
            peer_ip,
            local_ip,
            peer_port,
            local_port,
            1,
            0,
            TCP_FLAG_SYN,
            4096,
            &[],
        );
        let ip = build_ipv4_header(peer_ip, local_ip, Ipv4Proto::Tcp, syn.len() as u16, 64);
        let frame =
            try_build_ethernet_frame_from_parts(local_mac, peer_mac, ETHERTYPE_IPV4, &[&ip, &syn])
                .expect("test ingress frame admission");
        let stats = NetStats::new();
        assert!(matches!(
            process_frame(&frame, local_mac, local_ip, &stats, NamespaceId(NS), 42_000,),
            ProcessResult::Dropped(DropReason::Firewall { .. })
        ));

        let (key, _) =
            FlowKey::from_packet(NS, IPPROTO_TCP, peer_ip, local_ip, peer_port, local_port);
        let entry = conntrack_table()
            .lookup(&key)
            .expect("accepted ingress SYN must remain tracked");
        assert_eq!(entry.state, CtProtoState::Tcp(TcpCtState::SynSent));
        assert_eq!(entry.packets_reply, 0);

        assert_eq!(ct_drain_ns(NS), 1);
        firewall_remove_ns(NS);
    }

    /// (T1 support): minimal mock so the namespace-gated
    /// resolver can find an "eth0" on the host. The full sink path is
    /// host-infeasible (`alloc_dma_buffer` fails before any driver is reached),
    /// so driver-reach is proven by the `net_ns_tx_isolation` boot test instead.
    struct MockEthDevice;

    impl crate::NetDevice for MockEthDevice {
        fn name(&self) -> &str {
            "eth0"
        }
        fn mac_address(&self) -> crate::MacAddress {
            [0x02, 0xd1, 0x15, 0x00, 0x00, 0x01]
        }
        fn set_mac_address(&mut self, _mac: crate::MacAddress) -> Result<(), crate::NetError> {
            Err(crate::NetError::NotSupported)
        }
        fn capabilities(&self) -> crate::DeviceCaps {
            crate::DeviceCaps::default()
        }
        fn link_status(&self) -> crate::LinkStatus {
            crate::LinkStatus::UP_UNKNOWN
        }
        fn operating_mode(&self) -> crate::OperatingMode {
            crate::OperatingMode::Polling
        }
        fn set_operating_mode(
            &mut self,
            _mode: crate::OperatingMode,
        ) -> Result<(), crate::NetError> {
            Ok(())
        }
        fn enable_interrupts(&mut self) -> Result<(), crate::NetError> {
            Ok(())
        }
        fn disable_interrupts(&mut self) -> Result<(), crate::NetError> {
            Ok(())
        }
        fn transmit(&mut self, _buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
            Ok(())
        }
        fn reclaim_tx(&mut self) -> usize {
            0
        }
        fn tx_queue_space(&self) -> usize {
            64
        }
        fn receive(&mut self) -> Result<Option<NetBuf>, crate::RxError> {
            Ok(None)
        }
        fn replenish_rx(&mut self, _pool: &crate::BufPool, _count: usize) -> usize {
            0
        }
        fn rx_owned_rx_buffers(&self) -> usize {
            0
        }
        fn supports_rx_replenishment(&self) -> bool {
            false
        }
        fn poll(&mut self) -> bool {
            false
        }
        fn handle_interrupt(&mut self) {}
    }

    /// (T1, resolver-level): the resolver is the sole
    /// token mint and is fail-closed on namespace ownership. On the host no
    /// `NetNsDeviceHooks` is ever registered (registration happens only in
    /// kernel_core::init on the boot path), so the unregistered arm must admit
    /// ONLY ns 0.
    ///
    /// T2 from the original design (a sink recheck-method test) is deliberately
    /// ABSENT: under the mint-time safe-scope there is no runtime re-check to
    /// test, and the single-use / non-Clone properties are compile-time enforced.
    /// Serializes hosted tests that temporarily mutate or inspect root-ns
    /// primary network configuration (`rebind_root_primary_mac` vs
    /// `d1iso_resolver_gates_tx_by_namespace_ownership`, C-MAJOR 2).
    static GLOBAL_ROOT_NET_CONFIG_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    #[test]
    fn d1iso_resolver_gates_tx_by_namespace_ownership() {
        let _root_cfg_serial = GLOBAL_ROOT_NET_CONFIG_TEST_LOCK.lock();
        // Make "eth0" resolvable. The registry rejects duplicate names, so if a
        // parallel test already registered one this is a no-op — every assert
        // below is invariant to WHICH eth0 instance is registered.
        let _ = crate::register_device(MockEthDevice);

        // Non-root namespace owning no devices: fail-closed EPERM mapping.
        const CHILD_NS: u64 = 0x7e57_d150_0001;
        assert!(
            matches!(
                resolve_authorized_tx_device(CHILD_NS),
                Err(TxError::FirewallDenied)
            ),
            "unowned non-root ns must be denied at the resolver"
        );

        // Root namespace: admitted by the unregistered-hook arm; a token mints.
        let token = resolve_authorized_tx_device(0)
            .expect("root ns must be admitted by the unregistered-hook arm");
        let pin = token.device_pin();
        // Dropping an unconsumed token is safe (authorized-but-unsent).
        drop(token);

        // Verify a physical pacing pin does not apply the eth0-only source IP
        // restriction reserved for explicit `IP_PKTINFO` `IFINDEX_ETH0` overrides:
        // a TCP socket bound to a local veth address with a physical route to
        // its peer must pass the source check when pinned, while an explicit
        // `IFINDEX_ETH0` override still rejects that non-eth0 source as Unreachable.
        let (veth_a, _veth_b) =
            crate::veth::create_veth_pair(0, "vethpin0", 0, "vethpin1").expect("create veth pair");
        let veth_src = Ipv4Addr([10, 241, 0, 1]);
        crate::veth::add_veth_ipv4(0, veth_a, veth_src, 24).expect("set veth ipv4");
        let mut tcp_ack = [0u8; TCP_HEADER_MIN_LEN];
        tcp_ack[0..2].copy_from_slice(&41234u16.to_be_bytes());
        tcp_ack[2..4].copy_from_slice(&443u16.to_be_bytes());
        tcp_ack[12] = 5u8 << 4;
        tcp_ack[13] = crate::tcp::TCP_FLAG_ACK;
        let pinned_res = build_frame_and_transmit_with_gso_tos_if_pinned(
            Ipv4Proto::Tcp,
            Some(veth_src),
            Ipv4Addr([10, 0, 2, 2]),
            &tcp_ack,
            0,
            None,
            64,
            0,
            None,
            None,
            Some(pin),
        );
        assert_ne!(
            pinned_res,
            Err(TxError::Unreachable),
            "pinned paced TCP segment with local veth source IP must not fail eth0-only source check"
        );
        let explicit_res = build_frame_and_transmit_with_gso_tos_if_pinned(
            Ipv4Proto::Tcp,
            Some(veth_src),
            Ipv4Addr([10, 0, 2, 2]),
            &tcp_ack,
            0,
            None,
            64,
            0,
            None,
            Some(crate::route::IFINDEX_ETH0),
            None,
        );
        assert_eq!(
            explicit_res,
            Err(TxError::Unreachable),
            "explicit IP_PKTINFO IFINDEX_ETH0 override must still reject non-eth0 source IP"
        );
        let _ = crate::veth::delete_veth_link(0, veth_a);
    }

    #[test]
    fn select_source_ip_consistency() {
        // Explicit non-zero bound IP wins.
        assert_eq!(
            select_source_ip(Some([127, 0, 0, 2]), Ipv4Addr::LOCALHOST, 0),
            Ipv4Addr::new(127, 0, 0, 2)
        );
        // Unbound or 0.0.0.0 targeting 127/8 resolves to 127.0.0.1.
        assert_eq!(
            select_source_ip(None, Ipv4Addr::LOCALHOST, 0),
            Ipv4Addr::LOCALHOST
        );
        assert_eq!(
            select_source_ip(Some([0, 0, 0, 0]), Ipv4Addr::new(127, 0, 0, 9), 0),
            Ipv4Addr::LOCALHOST
        );
        // Unbound targeting external resolves to root our_ip.
        assert_eq!(
            select_source_ip(None, Ipv4Addr::new(10, 0, 2, 2), 0),
            network_config().our_ip
        );
    }

    #[test]
    fn loopback_udp_and_tcp_handshake_delivery() {
        use crate::socket::{BindCharge, SocketLabel};
        use cap::{CapId, NamespaceId};
        use lsm::ProcessCtx;

        mm::publish_heap_budgets();
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _tcp_counters = crate::socket::lock_test_tcp_counters();

        let table = socket_table();
        let proc_ctx = ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = SocketLabel {
            creator: proc_ctx,
            secmark: 0,
        };
        let ns = NamespaceId::new(0);

        // 1. UDP loopback send -> deliver -> recv
        let udp_srv = table.create_udp_socket(label, ns).expect("udp srv");
        let udp_cli = table.create_udp_socket(label, ns).expect("udp cli");
        let srv_port = table
            .bind_udp(
                &udp_srv,
                &proc_ctx,
                CapId::INVALID,
                Ipv4Addr::LOCALHOST,
                None,
                true,
                BindCharge::None,
            )
            .expect("bind udp srv");
        let dgram = table
            .send_to_udp(
                &udp_cli,
                &proc_ctx,
                CapId::INVALID,
                Ipv4Addr::LOCALHOST,
                Ipv4Addr::LOCALHOST,
                srv_port,
                b"lo-udp-ok",
            )
            .expect("build udp dgram");
        transmit_udp_datagram_opts(
            Some(Ipv4Addr::LOCALHOST),
            Ipv4Addr::LOCALHOST,
            &dgram,
            0,
            64,
        )
        .expect("loopback udp tx");
        let mut received = alloc::vec::Vec::new();
        let got_len = table
            .recv_from_udp_with_commit(&udp_srv, &proc_ctx, CapId::INVALID, Some(0), |pkt| {
                assert_eq!(pkt.src_ip, Ipv4Addr::LOCALHOST);
                received.extend_from_slice(pkt.payload());
                Ok::<usize, ()>(pkt.payload().len())
            })
            .expect("recv udp");
        assert_eq!(got_len, 9);
        assert_eq!(received.as_slice(), b"lo-udp-ok");
        table.close(udp_cli.id);
        table.close(udp_srv.id);

        // 2. TCP loopback 3-way handshake -> accept -> bidirectional data
        let tcp_srv = table.create_tcp_socket(label, ns).expect("tcp srv");
        let tcp_cli = table.create_tcp_socket(label, ns).expect("tcp cli");
        let lport = table
            .bind_tcp(
                &tcp_srv,
                &proc_ctx,
                CapId::INVALID,
                Ipv4Addr::LOCALHOST,
                None,
                true,
                BindCharge::None,
            )
            .expect("bind tcp srv");
        table
            .listen(&tcp_srv, &proc_ctx, CapId::INVALID, 4, true)
            .expect("listen");
        let syn = table
            .connect(
                &tcp_cli,
                &proc_ctx,
                CapId::INVALID,
                Ipv4Addr::LOCALHOST,
                Ipv4Addr::LOCALHOST,
                lport,
                Some(0),
            )
            .expect("connect");
        transmit_tcp_connect_opts(syn, 0, 64).expect("loopback syn tx");
        assert_eq!(tcp_cli.tcp_state(), Some(crate::TcpState::Established));
        let accepted = table
            .poll_accept_ready(&tcp_srv)
            .expect("poll accept")
            .expect("accepted child ready");
        assert_eq!(accepted.tcp_state(), Some(crate::TcpState::Established));

        let (sent, segs) = table
            .tcp_send(&tcp_cli, &proc_ctx, CapId::INVALID, b"lo-tcp-ok")
            .expect("tcp send");
        assert_eq!(sent, 9);
        for seg in segs {
            transmit_tcp_segment_opts(Some(Ipv4Addr::LOCALHOST), Ipv4Addr::LOCALHOST, &seg, 0, 64)
                .expect("loopback tcp data tx");
        }
        let mut tcp_rx = alloc::vec::Vec::new();
        let n = table
            .tcp_recv_with_commit(&accepted, &proc_ctx, CapId::INVALID, 32, Some(0), |data| {
                tcp_rx.extend_from_slice(data);
                Ok::<(), ()>(())
            })
            .expect("tcp recv");
        assert_eq!(n, 9);
        assert_eq!(tcp_rx.as_slice(), b"lo-tcp-ok");

        table.close(accepted.id);
        table.close(tcp_cli.id);
        table.close(tcp_srv.id);

        // 3. Closed loopback port returns RST -> SO_ERROR == ECONNREFUSED (111)
        let tcp_refused = table.create_tcp_socket(label, ns).expect("tcp refused");
        let syn_refused = table
            .connect(
                &tcp_refused,
                &proc_ctx,
                CapId::INVALID,
                Ipv4Addr::LOCALHOST,
                Ipv4Addr::LOCALHOST,
                19998,
                Some(0),
            )
            .expect("connect closed port");
        transmit_tcp_connect_opts(syn_refused, 0, 64).expect("loopback syn tx");
        assert_eq!(tcp_refused.take_pending_error(), 111);
        assert_eq!(tcp_refused.take_pending_error(), 0);
        table.close(tcp_refused.id);
    }

    #[test]
    fn wire_ipv6_icmpv6_ndp_and_loopback_v6_sockets() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _tcp_counters = crate::socket::lock_test_tcp_counters();
        use crate::ipv6::{
            build_ndp_neighbor_solicitation, compute_ipv6_upper_checksum, ICMPV6_TYPE_ECHO_REPLY,
            ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT,
        };
        use crate::socket::{SocketDomain, SocketLabel};
        use cap::CapId;
        use lsm::ProcessCtx;

        let our_mac = EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        let peer_mac = EthAddr([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        let our_ll6 = Ipv6Addr::from_eui64(our_mac).expect("eui64");
        let peer_ll6 = Ipv6Addr::from_eui64(peer_mac).expect("peer eui64");
        let stats = NetStats::new();
        let ns = NamespaceId::new(0);
        // Allow ICMP for this wire Echo test (default-deny drops unsolicited external Echo),
        // then restore default rules after the Echo check.
        let fw = crate::firewall::firewall_table_for_ns(ns.0);
        fw.apply_control_command("allow icmp")
            .expect("allow icmp for v6 echo test");

        // 1. Wire ICMPv6 Echo Request -> Echo Reply
        let mut echo_req = alloc::vec![ICMPV6_TYPE_ECHO_REQUEST, 0, 0, 0, 0x12, 0x34, 0x00, 0x01];
        echo_req.extend_from_slice(b"nilix-v6");
        let cksum = compute_ipv6_upper_checksum(peer_ll6, our_ll6, IPV6_NEXT_ICMPV6, &echo_req);
        echo_req[2..4].copy_from_slice(&cksum.to_be_bytes());
        let ip6 = build_ipv6_header(
            peer_ll6,
            our_ll6,
            IPV6_NEXT_ICMPV6,
            echo_req.len() as u16,
            64,
            0,
            0,
        );
        let frame = try_build_ethernet_frame_from_parts(
            our_mac,
            peer_mac,
            ETHERTYPE_IPV6,
            &[&ip6, &echo_req],
        )
        .expect("echo frame");
        let res = process_frame(
            frame.as_slice(),
            our_mac,
            Ipv4Addr([10, 0, 2, 15]),
            &stats,
            ns,
            10_000,
        );
        let ProcessResult::Reply(reply) = res else {
            fw.replace_rules(crate::firewall::firewall_default_rules());
            panic!("expected ICMPv6 echo reply");
        };
        fw.replace_rules(crate::firewall::firewall_default_rules());
        let (r_eth, r_ip6_bytes) = parse_ethernet(reply.as_slice()).expect("parse reply eth");
        assert_eq!(r_eth.ethertype, ETHERTYPE_IPV6);
        assert_eq!(r_eth.dst, peer_mac);
        let (r_ip6, r_icmp) = parse_ipv6(r_ip6_bytes).expect("parse reply ipv6");
        assert_eq!(r_ip6.src, our_ll6);
        assert_eq!(r_ip6.dst, peer_ll6);
        let (r_hdr, r_body) = parse_icmpv6(r_ip6.src, r_ip6.dst, r_icmp).expect("valid icmpv6");
        assert_eq!(r_hdr.msg_type, ICMPV6_TYPE_ECHO_REPLY);
        assert_eq!(&r_body[4..], b"nilix-v6");

        // 2. Wire NDP Neighbor Solicitation on solicited-node multicast MAC 33:33:... -> NA
        let sn_dst = our_ll6.solicited_node_multicast();
        let sn_mac = EthAddr([
            0x33,
            0x33,
            0xff,
            our_ll6.0[13],
            our_ll6.0[14],
            our_ll6.0[15],
        ]);
        let ns_msg = build_ndp_neighbor_solicitation(peer_ll6, sn_dst, our_ll6, peer_mac);
        let ns_ip6 = build_ipv6_header(
            peer_ll6,
            sn_dst,
            IPV6_NEXT_ICMPV6,
            ns_msg.len() as u16,
            255,
            0,
            0,
        );
        let ns_frame = try_build_ethernet_frame_from_parts(
            sn_mac,
            peer_mac,
            ETHERTYPE_IPV6,
            &[&ns_ip6, &ns_msg],
        )
        .expect("ns frame");
        let res = process_frame(
            ns_frame.as_slice(),
            our_mac,
            Ipv4Addr([10, 0, 2, 15]),
            &stats,
            ns,
            20_000,
        );
        let ProcessResult::Reply(na_reply) = res else {
            panic!("expected NDP NA reply");
        };
        let (_na_eth, na_ip6_bytes) = parse_ethernet(na_reply.as_slice()).expect("parse na eth");
        let (na_ip6, na_icmp) = parse_ipv6(na_ip6_bytes).expect("parse na ipv6");
        assert_eq!(na_ip6.hop_limit, 255);
        let (na_hdr, _na_body) = parse_icmpv6(na_ip6.src, na_ip6.dst, na_icmp).expect("valid na");
        assert_eq!(na_hdr.msg_type, ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT);

        // 3. IPv6 loopback UDP + TCP 3-way handshake + data + FIN
        let table = socket_table();
        let proc_ctx = ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = SocketLabel {
            creator: proc_ctx,
            secmark: 0,
        };
        let u_srv = table
            .create_udp_socket_in_domain(SocketDomain::Inet6, label, ns)
            .expect("udp6 srv");
        let u_cli = table
            .create_udp_socket_in_domain(SocketDomain::Inet6, label, ns)
            .expect("udp6 cli");
        let u_port = table
            .bind_udp_v6(
                &u_srv,
                &proc_ctx,
                CapId::INVALID,
                Ipv6Addr::LOOPBACK,
                None,
                true,
            )
            .expect("bind udp6");
        table
            .send_udp_v6_loopback(
                &u_cli,
                &proc_ctx,
                CapId::INVALID,
                Ipv6Addr::LOOPBACK,
                u_port,
                b"v6-udp",
            )
            .expect("send udp6");
        let mut got = alloc::vec::Vec::new();
        table
            .recv_from_udp_with_commit(&u_srv, &proc_ctx, CapId::INVALID, Some(0), |pkt| {
                assert_eq!(pkt.src_ip6, Some(Ipv6Addr::LOOPBACK.0));
                got.extend_from_slice(pkt.payload());
                Ok::<usize, ()>(pkt.payload().len())
            })
            .expect("recv udp6");
        assert_eq!(got.as_slice(), b"v6-udp");
        table.close(u_cli.id);
        table.close(u_srv.id);

        let t_srv = table
            .create_tcp_socket_in_domain(SocketDomain::Inet6, label, ns)
            .expect("tcp6 srv");
        let t_cli = table
            .create_tcp_socket_in_domain(SocketDomain::Inet6, label, ns)
            .expect("tcp6 cli");
        let t_port = table
            .bind_tcp_v6(
                &t_srv,
                &proc_ctx,
                CapId::INVALID,
                Ipv6Addr::LOOPBACK,
                None,
                true,
            )
            .expect("bind tcp6");
        table
            .listen(&t_srv, &proc_ctx, CapId::INVALID, 511, true)
            .expect("listen 511");
        table
            .tcp_v6_connect_loopback(
                &t_cli,
                &proc_ctx,
                CapId::INVALID,
                Ipv6Addr::LOOPBACK,
                t_port,
            )
            .expect("connect tcp6");
        assert_eq!(t_cli.tcp_state(), Some(crate::TcpState::Established));
        let child = table
            .poll_accept_ready(&t_srv)
            .expect("poll accept6")
            .expect("accepted6");
        assert_eq!(child.remote_ip6(), Some(Ipv6Addr::LOOPBACK.0));
        assert_eq!(
            table
                .tcp_v6_send_loopback(&t_cli, &proc_ctx, CapId::INVALID, b"hello-ipv6")
                .expect("send tcp6"),
            10
        );
        let mut rx = alloc::vec::Vec::new();
        let n = table
            .tcp_recv_with_commit(&child, &proc_ctx, CapId::INVALID, 32, Some(0), |b| {
                rx.extend_from_slice(b);
                Ok::<(), ()>(())
            })
            .expect("recv tcp6");
        assert_eq!(n, 10);
        assert_eq!(rx.as_slice(), b"hello-ipv6");
        table.tcp_v6_shutdown_wr(&t_cli).expect("shutdown tcp6");
        let eof = table
            .tcp_recv_with_commit(&child, &proc_ctx, CapId::INVALID, 32, Some(0), |_b| {
                Ok::<(), ()>(())
            })
            .expect("eof tcp6");
        assert_eq!(eof, 0);
        table.close(child.id);
        table.close(t_cli.id);
        table.close(t_srv.id);
    }

    #[test]
    fn vlan_8021q_tagging_demux_and_isolation() {
        mm::publish_heap_budgets();
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        // 1. 802.1Q wire build & parse roundtrip.
        let src = EthAddr([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
        let dst = EthAddr([0x02, 0x66, 0x77, 0x88, 0x99, 0xaa]);
        let tag = crate::ethernet::VlanTag {
            vid: 200,
            pcp: 3,
            dei: true,
        };
        let frame = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
            dst,
            src,
            tag,
            ETHERTYPE_IPV4,
            &[b"payload"],
        )
        .expect("build 802.1Q frame");
        let (parsed_hdr, parsed_tag, inner) =
            crate::ethernet::parse_ethernet_vlan(frame.as_slice()).expect("parse 802.1Q frame");
        assert_eq!(parsed_hdr.ethertype, ETHERTYPE_IPV4);
        assert_eq!(parsed_tag, Some(tag));
        assert_eq!(inner, b"payload");

        // 2. Live veth + VLAN tagged TX/RX delivery and VID isolation.
        let ns_a = 79_101u64;
        let ns_b = 79_102u64;
        let (va, vb) = crate::veth::create_veth_pair(ns_a, "vt0", ns_b, "vt1").expect("veth pair");
        crate::veth::set_veth_flags(ns_a, va, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("va up");
        crate::veth::set_veth_flags(ns_b, vb, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vb up");
        let va_snap = crate::veth::lookup_veth_by_index(ns_a, va).expect("va snap");
        let vb_snap = crate::veth::lookup_veth_by_index(ns_b, vb).expect("vb snap");

        let vlan_a = crate::vlan::create_vlan(ns_a, "vt0.100", va, 100, va_snap.mac, va_snap.mtu)
            .expect("vlan_a");
        let vlan_b = crate::vlan::create_vlan(ns_b, "vt1.100", vb, 100, vb_snap.mac, vb_snap.mtu)
            .expect("vlan_b");
        let vlan_wrong =
            crate::vlan::create_vlan(ns_a, "vt0.200", va, 200, va_snap.mac, va_snap.mtu)
                .expect("vlan_wrong");

        crate::vlan::set_vlan_flags(ns_a, vlan_a, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan_a up");
        crate::vlan::set_vlan_flags(ns_b, vlan_b, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan_b up");
        crate::vlan::set_vlan_flags(ns_a, vlan_wrong, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan_wrong up");

        let ip_a = Ipv4Addr::new(10, 100, 0, 1);
        let ip_b = Ipv4Addr::new(10, 100, 0, 2);
        crate::vlan::add_vlan_addr(ns_a, vlan_a, ip_a, 24).expect("addr a");
        crate::vlan::add_vlan_addr(ns_b, vlan_b, ip_b, 24).expect("addr b");
        crate::vlan::add_vlan_addr(ns_a, vlan_wrong, Ipv4Addr::new(10, 200, 0, 1), 24)
            .expect("addr wrong");
        crate::firewall::firewall_table_for_ns(ns_b)
            .apply_control_command("allow udp dport 5555")
            .expect("fw allow udp 5555");

        let table = socket_table();
        let root = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let srv = table
            .create_udp_socket(
                crate::SocketLabel {
                    creator: root,
                    secmark: 0,
                },
                NamespaceId(ns_b),
            )
            .expect("srv");
        table
            .bind_udp(
                &srv,
                &root,
                cap::CapId::INVALID,
                ip_b,
                Some(5555),
                false,
                crate::BindCharge::Explicit,
            )
            .expect("bind srv");

        // Build UDP packet on VLAN 100 from ns_a -> ns_b and dispatch via virtual egress.
        let udp = crate::udp::build_udp_datagram(ip_a, ip_b, 4444, 5555, b"vlan100-ok")
            .expect("build udp");
        let ip_hdr =
            crate::ipv4::build_ipv4_header(ip_a, ip_b, Ipv4Proto::Udp, udp.len() as u16, 64);
        let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("build ip pkt");
        let mut q = VirtualHopQueue::new();
        assert!(
            dispatch_ipv4_out_virtual(ns_a, vlan_a, ip_pkt, 100, &mut q, false, None, 0).is_ok()
        );
        deliver_veth_chain_queue(&mut q, 100);
        assert_eq!(
            srv.stats().rx_queue_len,
            1,
            "matching VLAN 100 frame must be delivered"
        );

        // Dispatch on VLAN 200 (no matching VLAN 200 on ns_b): MUST be strictly dropped.
        let udp_bad = crate::udp::build_udp_datagram(
            Ipv4Addr::new(10, 200, 0, 1),
            ip_b,
            4445,
            5555,
            b"vlan200-drop",
        )
        .expect("build bad udp");
        let ip_hdr_bad = crate::ipv4::build_ipv4_header(
            Ipv4Addr::new(10, 200, 0, 1),
            ip_b,
            Ipv4Proto::Udp,
            udp_bad.len() as u16,
            64,
        );
        let ip_pkt_bad = WirePacket::try_from_slices(&[&ip_hdr_bad, udp_bad.as_slice()])
            .expect("build bad ip pkt");
        let mut q2 = VirtualHopQueue::new();
        assert!(dispatch_ipv4_out_virtual(
            ns_a, vlan_wrong, ip_pkt_bad, 101, &mut q2, false, None, 0
        )
        .is_ok());
        deliver_veth_chain_queue(&mut q2, 101);
        assert_eq!(
            srv.stats().rx_queue_len,
            1,
            "unmatched VLAN 200 frame must be dropped"
        );

        table.close(srv.id);
        let _ = crate::veth::delete_veth_link(ns_a, va);
        crate::vlan::vlan_drain_ns(ns_a);
        crate::vlan::vlan_drain_ns(ns_b);
        crate::firewall::firewall_remove_ns(ns_a);
        crate::firewall::firewall_remove_ns(ns_b);
    }

    #[test]
    fn mld_query_reply_and_ipv6_multicast_udp_delivery() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_id = 77_301;
        let ns = NamespaceId(ns_id);
        let group = Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x42, 0x01]);
        let our_mac = EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        let router_mac = EthAddr([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        let router_ll6 = Ipv6Addr::from_eui64(router_mac).unwrap();
        let our_ll6 = Ipv6Addr::from_eui64(our_mac).unwrap();

        let table = socket_table();
        let ctx = lsm::ProcessCtx::new(23, 23, 0, 0, 0, 0);
        let lbl = crate::SocketLabel {
            creator: ctx,
            secmark: 0,
        };
        let s1 = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, ns)
            .expect("create v6 udp 1");
        let s2 = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, ns)
            .expect("create v6 udp 2");
        let s_lo = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, ns)
            .expect("create v6 udp lo");
        for sock in [&s1, &s2, &s_lo] {
            sock.set_owner_host_uid(Some(0));
            sock.set_reuseport(true);
        }
        let port = table
            .bind_udp_v6(
                &s1,
                &ctx,
                cap::CapId::INVALID,
                Ipv6Addr::UNSPECIFIED,
                None,
                false,
            )
            .expect("bind s1");
        let _ = table
            .bind_udp_v6(
                &s2,
                &ctx,
                cap::CapId::INVALID,
                Ipv6Addr::UNSPECIFIED,
                Some(port),
                false,
            )
            .expect("bind s2");
        let _ = table
            .bind_udp_v6(
                &s_lo,
                &ctx,
                cap::CapId::INVALID,
                Ipv6Addr::UNSPECIFIED,
                Some(port),
                false,
            )
            .expect("bind s_lo");

        // s1 and s2 join on eth0 (IFINDEX_ETH0); s_lo joins ONLY on lo (IFINDEX_LO).
        assert_eq!(
            s1.join_ipv6_multicast_group(group, crate::route::IFINDEX_ETH0),
            Ok((true, crate::route::IFINDEX_ETH0, 0))
        );
        assert_eq!(
            s2.join_ipv6_multicast_group(group, crate::route::IFINDEX_ETH0),
            Ok((false, crate::route::IFINDEX_ETH0, 0))
        );
        assert_eq!(
            s_lo.join_ipv6_multicast_group(group, crate::route::IFINDEX_LO),
            Ok((true, crate::route::IFINDEX_LO, 0))
        );

        // 1. Send an MLDv2 General Query wrapped in Hop-by-Hop Router Alert with Hop Limit 1 on eth0.
        let mut query = [0u8; 28];
        query[0] = crate::mld::ICMPV6_TYPE_MLD_QUERY;
        let q_csum = crate::compute_ipv6_upper_checksum(
            router_ll6,
            Ipv6Addr::ALL_NODES_LINK_LOCAL,
            IPV6_NEXT_ICMPV6,
            &query,
        );
        query[2..4].copy_from_slice(&q_csum.to_be_bytes());
        let hbh = crate::mld::build_ipv6_hbh_router_alert_mld(IPV6_NEXT_ICMPV6);
        let ip6 = build_ipv6_header(
            router_ll6,
            Ipv6Addr::ALL_NODES_LINK_LOCAL,
            crate::ipv6::IPV6_NEXT_HOP_BY_HOP,
            (hbh.len() + query.len()) as u16,
            1,
            0,
            0,
        );
        let q_pkt = WirePacket::try_from_slices(&[&ip6, &hbh, &query]).expect("query pkt");
        let eth_hdr = EthHeader {
            dst: crate::mld::ipv6_multicast_mac(Ipv6Addr::ALL_NODES_LINK_LOCAL),
            src: router_mac,
            ethertype: ETHERTYPE_IPV6,
        };
        let stats = NetStats::new();
        let res = process_ipv6(q_pkt.as_slice(), &eth_hdr, our_mac, &stats, ns, 50_000);
        let reply_frame = match res {
            ProcessResult::Reply(r) => r.frame,
            other => panic!("expected MLDv2 Report reply, got {:?}", other),
        };
        let (_, rep_ip6_bytes) = parse_ethernet(reply_frame.as_slice()).expect("reply eth");
        let (rep_hdr, rep_pay) = parse_ipv6(rep_ip6_bytes).expect("reply ip6");
        assert_eq!(rep_hdr.src, our_ll6);
        assert_eq!(rep_hdr.dst, crate::mld::IPV6_ALL_MLD_V2_ROUTERS);
        assert_eq!(rep_hdr.hop_limit, 1);
        let (upper_next, upper_pay) =
            crate::ipv6::strip_hop_by_hop_header(rep_hdr.next_header, rep_pay).expect("hbh");
        assert_eq!(upper_next, IPV6_NEXT_ICMPV6);
        assert_eq!(
            crate::mld::parse_mld(rep_hdr.src, rep_hdr.dst, upper_pay),
            Ok(crate::mld::MldMessage::V2Report {
                num_records: 1,
                first_group: Some(group),
            })
        );

        // Allow multicast UDP on `port` in `ns_id` (default-deny drops unsolicited external UDPv6).
        crate::firewall::firewall_table_for_ns(ns_id)
            .apply_control_command(&alloc::format!("allow udp dport {}", port))
            .expect("allow udp6 mcast port");

        // 2. UDPv6 multicast packet on eth0 fans out ONLY to eth0-joined sockets (s1 & s2), NOT s_lo.
        let udp_pkt = crate::udp::build_udp_datagram_v6(router_ll6, group, 44444, port, b"mcast6")
            .expect("udp6");
        let ip6_udp = build_ipv6_header(
            router_ll6,
            group,
            IPV6_NEXT_UDP,
            udp_pkt.len() as u16,
            1,
            0,
            0,
        );
        let m_pkt = WirePacket::try_from_slices(&[&ip6_udp, udp_pkt.as_slice()]).expect("m_pkt");
        let _ = process_ipv6(m_pkt.as_slice(), &eth_hdr, our_mac, &stats, ns, 50_010);
        assert_eq!(s1.stats().rx_queue_len, 1);
        assert_eq!(s2.stats().rx_queue_len, 1);
        assert_eq!(
            s_lo.stats().rx_queue_len,
            0,
            "socket joined on lo must NOT receive eth0 multicast traffic"
        );

        // 3. Cross-namespace veth IPv6 multicast transmission honors IPV6_MULTICAST_IF
        //    and IPV6_MULTICAST_LOOP independently (wire send succeeds even with loop=false).
        let ns_tx = 77_302;
        let ns_rx = 77_303;
        let (v_tx, v_rx) = crate::veth::create_veth_pair(ns_tx, "v6tx", ns_rx, "v6rx")
            .expect("create v6 veth pair");
        let _ = crate::veth::set_veth_flags(
            ns_tx,
            v_tx,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
        );
        let _ = crate::veth::set_veth_flags(
            ns_rx,
            v_rx,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
        );
        let tx_sock = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, NamespaceId(ns_tx))
            .expect("tx sock");
        let rx_local = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, NamespaceId(ns_tx))
            .expect("rx local");
        let rx_remote = table
            .create_udp_socket_in_domain(crate::SocketDomain::Inet6, lbl, NamespaceId(ns_rx))
            .expect("rx remote");
        let mport = table
            .bind_udp_v6(
                &rx_remote,
                &ctx,
                cap::CapId::INVALID,
                Ipv6Addr::UNSPECIFIED,
                None,
                false,
            )
            .expect("bind remote");
        let _ = table
            .bind_udp_v6(
                &rx_local,
                &ctx,
                cap::CapId::INVALID,
                Ipv6Addr::UNSPECIFIED,
                Some(mport),
                false,
            )
            .expect("bind local");
        assert!(matches!(
            rx_remote.join_ipv6_multicast_group(group, v_rx),
            Ok((true, idx, g)) if idx == v_rx && g > 0
        ));
        assert!(matches!(
            rx_local.join_ipv6_multicast_group(group, v_tx),
            Ok((true, idx, g)) if idx == v_tx && g > 0
        ));
        crate::firewall::firewall_table_for_ns(ns_rx)
            .apply_control_command(&alloc::format!("allow udp dport {}", mport))
            .expect("allow udp6 veth mcast port");
        tx_sock.set_ipv6_multicast_if(v_tx);
        tx_sock.set_ipv6_multicast_loop(false);
        assert_eq!(
            table.send_udp_v6_loopback(
                &tx_sock,
                &ctx,
                cap::CapId::INVALID,
                group,
                mport,
                b"wire-only"
            ),
            Ok(9)
        );
        assert_eq!(rx_remote.stats().rx_queue_len, 1);
        assert_eq!(rx_local.stats().rx_queue_len, 0);

        tx_sock.set_ipv6_multicast_loop(true);
        assert_eq!(
            table.send_udp_v6_loopback(
                &tx_sock,
                &ctx,
                cap::CapId::INVALID,
                group,
                mport,
                b"wire+loop"
            ),
            Ok(9)
        );
        assert_eq!(rx_remote.stats().rx_queue_len, 2);
        assert_eq!(rx_local.stats().rx_queue_len, 1);

        table.close(tx_sock.id);
        table.close(rx_local.id);
        table.close(rx_remote.id);
        let _ = crate::veth::delete_veth_link(ns_tx, v_tx);
        table.close(s1.id);
        table.close(s2.id);
        table.close(s_lo.id);
        assert!(!crate::mld::is_member_v6(
            ns_id,
            crate::route::IFINDEX_ETH0,
            group
        ));
        assert!(!crate::mld::is_member_v6(
            ns_id,
            crate::route::IFINDEX_LO,
            group
        ));
    }

    #[test]
    fn tx_eth0_offload_sets_tso4_csum_and_falls_back_to_software_gso() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let src_ip = Ipv4Addr::new(10, 0, 2, 15);
        let dst_ip = Ipv4Addr::new(10, 0, 2, 2);
        let make_super_frame = || {
            let mut frame = alloc::vec![0u8; 14 + 20 + 20 + 300];
            frame[12..14].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
            let ip_hdr = build_ipv4_header(src_ip, dst_ip, Ipv4Proto::Tcp, 320, 64);
            frame[14..34].copy_from_slice(&ip_hdr);
            let tcp_hdr = crate::tcp::TcpHeader::new(
                40000,
                80,
                9000,
                1,
                TCP_FLAG_ACK | crate::tcp::TCP_FLAG_PSH,
                65535,
            );
            frame[34..54].copy_from_slice(&tcp_hdr.to_bytes());
            frame
        };

        // 1. Hardware TSO4 + CSUM device receives a single super-frame with TxOffload::Tso4.
        let mut hw_caps = crate::DeviceCaps::default();
        hw_caps.tx_checksum = true;
        hw_caps.tso = true;
        hw_caps.tso4 = true;
        let mut f1 = make_super_frame();
        let mut hw_entries: alloc::vec::Vec<(usize, crate::TxOffload)> = alloc::vec::Vec::new();
        dispatch_eth0_tx_offload(hw_caps, &mut f1, Ipv4Proto::Tcp, Some(100), |bytes, off| {
            hw_entries.push((bytes.len(), off));
            Ok(())
        })
        .expect("hw TSO4");
        assert_eq!(hw_entries.len(), 1);
        assert_eq!(hw_entries[0].0, 354);
        let expected_seed = compute_ipv4_partial_pseudo_csum(
            src_ip,
            dst_ip,
            crate::tcp::TCP_PROTO,
            (f1.len() - 34) as u16,
        );
        assert_eq!(
            u16::from_be_bytes([f1[34 + 16], f1[34 + 17]]),
            expected_seed,
            "VirtIO TSO4 checksum seed must include aggregate TCP length"
        );
        assert_eq!(
            hw_entries[0].1,
            crate::TxOffload::Tso4 {
                hdr_len: 54,
                gso_size: 100,
                csum_start: 34,
                csum_offset: 16,
            }
        );

        // 2. Non-TSO device splits the 300B payload into 3x100B software-GSO frames.
        let mut f2 = make_super_frame();
        let mut sw_entries: alloc::vec::Vec<(usize, crate::TxOffload)> = alloc::vec::Vec::new();
        dispatch_eth0_tx_offload(
            crate::DeviceCaps::default(),
            &mut f2,
            Ipv4Proto::Tcp,
            Some(100),
            |bytes, off| {
                sw_entries.push((bytes.len(), off));
                Ok(())
            },
        )
        .expect("sw GSO fallback");
        assert_eq!(sw_entries.len(), 3);
        for &(len, offload) in &sw_entries {
            assert_eq!(len, 154);
            assert_eq!(offload, crate::TxOffload::None);
        }

        // 2b. Device with CSUM + TSO6 only (no TSO4) must NOT select TxOffload::Tso4 for IPv4;
        //     it must software-split into 3 MSS frames with TxOffload::Csum.
        let mut tso6_only_caps = crate::DeviceCaps::default();
        tso6_only_caps.tx_checksum = true;
        tso6_only_caps.tso = true;
        tso6_only_caps.tso6 = true;
        let mut f2b = make_super_frame();
        let mut tso6_entries: alloc::vec::Vec<(usize, crate::TxOffload)> = alloc::vec::Vec::new();
        dispatch_eth0_tx_offload(
            tso6_only_caps,
            &mut f2b,
            Ipv4Proto::Tcp,
            Some(100),
            |bytes, off| {
                tso6_entries.push((bytes.len(), off));
                Ok(())
            },
        )
        .expect("tso6-only falls back to sw GSO + CSUM");
        assert_eq!(tso6_entries.len(), 3);
        for &(len, offload) in &tso6_entries {
            assert_eq!(len, 154);
            assert_eq!(
                offload,
                crate::TxOffload::Csum {
                    csum_start: 34,
                    csum_offset: 16,
                }
            );
        }

        // 2c. Defense-in-depth: interface-local multicast, hop_limit=0, and ::1 source
        //     must be rejected by external wire transmit_ipv6_multicast_udp.
        let dummy_udp = [0u8; 8];
        let ll_src = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let iface_local = Ipv6Addr([0xff, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let link_local_grp = Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x55]);
        assert_eq!(
            transmit_ipv6_multicast_udp(
                1,
                crate::route::IFINDEX_ETH0,
                ll_src,
                iface_local,
                1,
                0,
                &dummy_udp
            ),
            Err(TxError::InvalidBuffer)
        );
        assert_eq!(
            transmit_ipv6_multicast_udp(
                1,
                crate::route::IFINDEX_ETH0,
                ll_src,
                link_local_grp,
                0,
                0,
                &dummy_udp
            ),
            Err(TxError::InvalidBuffer)
        );
        assert_eq!(
            transmit_ipv6_multicast_udp(
                1,
                crate::route::IFINDEX_ETH0,
                Ipv6Addr::LOOPBACK,
                link_local_grp,
                1,
                0,
                &dummy_udp
            ),
            Err(TxError::InvalidBuffer)
        );

        // 3. Single-segment frame on tx_checksum-capable NIC receives TxOffload::Csum.
        let mut csum_only_caps = crate::DeviceCaps::default();
        csum_only_caps.tx_checksum = true;
        let mut f3 = make_super_frame();
        let mut csum_entries: alloc::vec::Vec<crate::TxOffload> = alloc::vec::Vec::new();
        dispatch_eth0_tx_offload(
            csum_only_caps,
            &mut f3,
            Ipv4Proto::Tcp,
            None,
            |_bytes, off| {
                csum_entries.push(off);
                Ok(())
            },
        )
        .expect("hw CSUM");
        assert_eq!(
            csum_entries,
            alloc::vec![crate::TxOffload::Csum {
                csum_start: 34,
                csum_offset: 16,
            }]
        );
    }

    static SOFTNET_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn net_rx_softirq_backlog_fifo_capacity_and_budget_deferral() {
        // Hosted tests all execute on CPU 0 (`current_softnet_cpu() == 0`), so
        // `drain_softnet_cpu`/`drain_net_rx_softirq` bump `SOFTNET_DATA[0].softirq_depth`
        // even when draining a high test CPU slot. Serialize with
        // `GLOBAL_CONNTRACK_TEST_LOCK` (same outer->inner order as
        // `xdp_redirect_cpumap_and_devmap_loop_guard_and_telemetry`) so loopback
        // delivery tests are not deferred while this test drains.
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _guard = SOFTNET_TEST_LOCK.lock();
        // Use a dedicated high CPU slot to stay isolated from parallel hosted tests on CPU 0.
        let test_cpu = cpu_local::MAX_CPUS - 1;
        // Drain any leftover items first.
        while pop_loopback_item(test_cpu).is_some() {}

        let dropped_before = net_rx_softirq_stats().dropped.load(Ordering::Relaxed);
        let deferred_before = net_rx_softirq_stats().deferred.load(Ordering::Relaxed);

        // Fill backlog to exact NET_RX_BACKLOG_CAPACITY; verify (capacity + 1)th is dropped.
        for seq in 0..NET_RX_BACKLOG_CAPACITY {
            let pkt = WirePacket::try_copy_from_slice(&[seq as u8; 8]).expect("alloc");
            assert!(enqueue_loopback_item(
                test_cpu,
                LoopbackBacklogItem::Ipv4Packet {
                    net_ns_id: 0,
                    now_ms: seq as u64,
                    hop: 0,
                    pkt,
                },
            ));
        }
        let overflow_pkt = WirePacket::try_copy_from_slice(&[0xffu8; 8]).expect("alloc");
        assert!(!enqueue_loopback_item(
            test_cpu,
            LoopbackBacklogItem::Ipv4Packet {
                net_ns_id: 0,
                now_ms: 999,
                hop: 0,
                pkt: overflow_pkt,
            },
        ));
        assert!(net_rx_softirq_stats().dropped.load(Ordering::Relaxed) > dropped_before);

        // Bounded drain of 10 packets leaves the remaining 54 queued and marks deferral.
        let drained = drain_softnet_cpu(test_cpu, 10);
        assert_eq!(drained, 10);
        assert!(SOFTNET_DATA[test_cpu].pending.load(Ordering::Acquire));
        assert!(net_rx_softirq_stats().deferred.load(Ordering::Relaxed) > deferred_before);

        // Cross-CPU soft-progress drain finishes the remaining backlog cleanly.
        while SOFTNET_DATA[test_cpu].pending.load(Ordering::Acquire) {
            drain_net_rx_softirq();
        }
        assert!(!SOFTNET_DATA[test_cpu].pending.load(Ordering::Acquire));
    }

    #[test]
    fn net_rx_softirq_non_reentrant_guard_defers_nested_kick() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _guard = SOFTNET_TEST_LOCK.lock();
        let test_cpu = cpu_local::MAX_CPUS - 2;
        while pop_loopback_item(test_cpu).is_some() {}

        // Simulate active enclosing NET_RX_SOFTIRQ drain on `test_cpu`.
        assert!(!SOFTNET_DATA[test_cpu].draining.swap(true, Ordering::AcqRel));
        let nested_before = net_rx_softirq_stats()
            .nested_enqueues
            .load(Ordering::Relaxed);

        let pkt = WirePacket::try_copy_from_slice(&[0x42u8; 8]).expect("alloc");
        assert!(enqueue_loopback_item(
            test_cpu,
            LoopbackBacklogItem::Ipv4Packet {
                net_ns_id: 0,
                now_ms: 1,
                hop: 0,
                pkt,
            },
        ));
        kick_net_rx_softirq(test_cpu, false);

        // Nested kick must NOT recurse or consume the queued item.
        assert!(
            net_rx_softirq_stats()
                .nested_enqueues
                .load(Ordering::Relaxed)
                > nested_before
        );
        assert!(SOFTNET_DATA[test_cpu].pending.load(Ordering::Acquire));

        // Release enclosing drain guard and verify normal drain consumes the item.
        SOFTNET_DATA[test_cpu]
            .draining
            .store(false, Ordering::Release);
        assert_eq!(drain_softnet_cpu(test_cpu, NET_RX_SOFTIRQ_BUDGET), 1);
        assert!(!SOFTNET_DATA[test_cpu].pending.load(Ordering::Acquire));
    }

    #[test]
    fn net_rx_softirq_two_phase_slot_reservation_hides_uncommitted_and_rolls_back() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _guard = SOFTNET_TEST_LOCK.lock();
        let test_cpu = cpu_local::MAX_CPUS - 3;
        while pop_loopback_item(test_cpu).is_some() {}

        // Reserve one slot: capacity drops by 1, yet pending remains false until publish.
        let r0 = reserve_softnet_slot(test_cpu).expect("slot 0");
        assert!(!SOFTNET_DATA[test_cpu].pending.load(Ordering::SeqCst));

        // Fill the remaining capacity - 1 slots.
        for seq in 0..(NET_RX_BACKLOG_CAPACITY - 1) {
            let pkt = WirePacket::try_copy_from_slice(&[seq as u8; 8]).expect("alloc");
            assert!(enqueue_loopback_item(
                test_cpu,
                LoopbackBacklogItem::Ipv4Packet {
                    net_ns_id: 0,
                    now_ms: seq as u64,
                    hop: 0,
                    pkt,
                },
            ));
        }
        // Ring is now at capacity (len=63 + reserved=1 == 64): another reservation must fail QueueFull.
        assert!(matches!(
            reserve_softnet_slot(test_cpu),
            Err(TxError::QueueFull)
        ));

        // Dropping r0 rolls back the reservation, allowing a fresh reservation and publish.
        drop(r0);
        let r1 = reserve_softnet_slot(test_cpu).expect("slot after rollback");
        let last_pkt = WirePacket::try_copy_from_slice(&[0xeeu8; 8]).expect("alloc");
        r1.publish(LoopbackBacklogItem::Ipv4Packet {
            net_ns_id: 0,
            now_ms: 999,
            hop: 0,
            pkt: last_pkt,
        });
        assert!(matches!(
            reserve_softnet_slot(test_cpu),
            Err(TxError::QueueFull)
        ));

        // Draining partial budget releases `draining` BEFORE returning.
        assert_eq!(drain_softnet_cpu(test_cpu, 1), 1);
        assert!(!SOFTNET_DATA[test_cpu].draining.load(Ordering::SeqCst));
        assert!(SOFTNET_DATA[test_cpu].pending.load(Ordering::SeqCst));

        // Clean up remaining items.
        while pop_loopback_item(test_cpu).is_some() {}
        assert!(!SOFTNET_DATA[test_cpu].pending.load(Ordering::SeqCst));
    }

    #[test]
    fn nftables_live_ingress_and_egress_datapath_enforcement() {
        use crate::nftables::{
            remove_ns, sync_namespace, NftChainSpec, NftRuleSpec, NftTableSpec, NFPROTO_IPV4,
            NFT_CMP_EQ, NFT_PAYLOAD_TRANSPORT_HEADER, NFT_REG_1, NFT_REG_VERDICT, NF_ACCEPT,
            NF_DROP, NF_INET_LOCAL_IN, NF_INET_LOCAL_OUT,
        };
        const TEST_NS: u64 = 91_003;
        remove_ns(TEST_NS);
        // Ensure legacy firewall table exists and accepts in TEST_NS so nf_tables is tested cleanly.
        let _ = crate::firewall::firewall_table_for_ns(TEST_NS);

        fn put_nla(out: &mut Vec<u8>, ty: u16, val: &[u8]) {
            let len = (4 + val.len()) as u16;
            out.extend_from_slice(&len.to_ne_bytes());
            out.extend_from_slice(&ty.to_ne_bytes());
            out.extend_from_slice(val);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        fn wrap_expr(name: &str, data: &[u8]) -> Vec<u8> {
            let mut inner = Vec::new();
            let mut nz = Vec::from(name.as_bytes());
            nz.push(0);
            put_nla(&mut inner, 1, &nz);
            put_nla(&mut inner, 2 | 0x8000, data);
            let mut elem = Vec::new();
            put_nla(&mut elem, 1 | 0x8000, &inner);
            elem
        }
        // Drop packets with L4 dport == 9999.
        let mut exprs = Vec::new();
        let mut pl = Vec::new();
        put_nla(&mut pl, 1, &NFT_REG_1.to_be_bytes());
        put_nla(&mut pl, 2, &NFT_PAYLOAD_TRANSPORT_HEADER.to_be_bytes());
        put_nla(&mut pl, 3, &2u32.to_be_bytes());
        put_nla(&mut pl, 4, &2u32.to_be_bytes());
        exprs.extend_from_slice(&wrap_expr("payload", &pl));

        let mut cmp = Vec::new();
        put_nla(&mut cmp, 1, &NFT_REG_1.to_be_bytes());
        put_nla(&mut cmp, 2, &NFT_CMP_EQ.to_be_bytes());
        let mut dv = Vec::new();
        put_nla(&mut dv, 1, &9999u16.to_be_bytes());
        put_nla(&mut cmp, 3 | 0x8000, &dv);
        exprs.extend_from_slice(&wrap_expr("cmp", &cmp));

        let mut v = Vec::new();
        put_nla(&mut v, 1, &NF_DROP.to_be_bytes());
        let mut vd = Vec::new();
        put_nla(&mut vd, 2 | 0x8000, &v);
        let mut imm = Vec::new();
        put_nla(&mut imm, 1, &NFT_REG_VERDICT.to_be_bytes());
        put_nla(&mut imm, 2 | 0x8000, &vd);
        exprs.extend_from_slice(&wrap_expr("immediate", &imm));

        let tables = [NftTableSpec {
            family: NFPROTO_IPV4,
            name: "filter",
            flags: 0,
        }];
        let chains = [
            NftChainSpec {
                family: NFPROTO_IPV4,
                table: "filter",
                name: "input",
                hook: Some((NF_INET_LOCAL_IN, 0)),
                policy: NF_ACCEPT,
                handle: 1,
            },
            NftChainSpec {
                family: NFPROTO_IPV4,
                table: "filter",
                name: "output",
                hook: Some((NF_INET_LOCAL_OUT, 0)),
                policy: NF_ACCEPT,
                handle: 2,
            },
        ];
        let rules = [
            NftRuleSpec {
                family: NFPROTO_IPV4,
                table: "filter",
                chain: "input",
                handle: 10,
                expressions: &exprs,
            },
            NftRuleSpec {
                family: NFPROTO_IPV4,
                table: "filter",
                chain: "output",
                handle: 11,
                expressions: &exprs,
            },
        ];
        sync_namespace(TEST_NS, &tables, &chains, &rules).expect("sync nft");

        // When nf_tables hooks are active, direct loopback fast-path defers to full
        // `transmit_loopback` -> `process_ipv4_loopback_direct` (no bypass or double-fire).
        let lo_ip = Ipv4Addr::new(127, 0, 0, 1);
        assert!(!loopback_udp_direct_policy_check(
            TEST_NS, lo_ip, lo_ip, 40000, 9999,
        ));
        assert!(!loopback_udp_direct_policy_check(
            TEST_NS, lo_ip, lo_ip, 40000, 9998,
        ));

        // Full loopback delivery drops UDP dport 9999 and accepts dport 9998.
        let udp_drop =
            crate::udp::build_udp_datagram(lo_ip, lo_ip, 40000, 9999, b"ping").expect("udp drop");
        let udp_ok =
            crate::udp::build_udp_datagram(lo_ip, lo_ip, 40000, 9998, b"ping").expect("udp ok");
        let stats = NetStats::new();
        let res_drop = process_ipv4_loopback_direct(
            lo_ip,
            lo_ip,
            Ipv4Proto::Udp,
            64,
            0,
            udp_drop.as_slice(),
            &stats,
            NamespaceId(TEST_NS),
            100,
        );
        assert!(matches!(
            res_drop,
            ProcessResult::Dropped(DropReason::Firewall { .. })
        ));
        let res_ok = process_ipv4_loopback_direct(
            lo_ip,
            lo_ip,
            Ipv4Proto::Udp,
            64,
            0,
            udp_ok.as_slice(),
            &stats,
            NamespaceId(TEST_NS),
            101,
        );
        assert!(matches!(res_ok, ProcessResult::Handled));

        // Wire ingress `process_ipv4_inner` also drops UDP dport 9999 post-conntrack.
        let ip_hdr = build_ipv4_header(lo_ip, lo_ip, Ipv4Proto::Udp, udp_drop.len() as u16, 64);
        let mut ip_pkt = Vec::new();
        ip_pkt.extend_from_slice(&ip_hdr);
        ip_pkt.extend_from_slice(udp_drop.as_slice());
        let eth = EthHeader {
            dst: EthAddr::ZERO,
            src: EthAddr::ZERO,
            ethertype: ETHERTYPE_IPV4,
        };
        let res = process_ipv4_inner(
            &ip_pkt,
            &eth,
            EthAddr::ZERO,
            lo_ip,
            &stats,
            NamespaceId(TEST_NS),
            102,
            true,
            crate::route::IFINDEX_LO,
            false,
        );
        assert!(matches!(
            res,
            ProcessResult::Dropped(DropReason::Firewall { .. })
        ));

        remove_ns(TEST_NS);
        crate::firewall::firewall_remove_ns(TEST_NS);
    }

    #[test]
    fn nftables_ipv6_padding_loopback_and_reject_enforcement() {
        use crate::nftables::{
            remove_ns, sync_namespace, NftChainSpec, NftRuleSpec, NftTableSpec, NFPROTO_IPV6,
            NFT_CMP_EQ, NFT_PAYLOAD_TRANSPORT_HEADER, NFT_REG_1, NFT_REG_VERDICT, NF_ACCEPT,
            NF_DROP, NF_INET_LOCAL_IN, NF_INET_LOCAL_OUT,
        };
        const TEST_NS: u64 = 91_004;
        remove_ns(TEST_NS);

        fn put_nla(out: &mut Vec<u8>, ty: u16, val: &[u8]) {
            let len = (4 + val.len()) as u16;
            out.extend_from_slice(&len.to_ne_bytes());
            out.extend_from_slice(&ty.to_ne_bytes());
            out.extend_from_slice(val);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        fn wrap_expr(name: &str, data: &[u8]) -> Vec<u8> {
            let mut inner = Vec::new();
            let mut nz = Vec::from(name.as_bytes());
            nz.push(0);
            put_nla(&mut inner, 1, &nz);
            put_nla(&mut inner, 2 | 0x8000, data);
            let mut elem = Vec::new();
            put_nla(&mut elem, 1 | 0x8000, &inner);
            elem
        }
        // Match L4 dport == 7777 -> DROP (output) / REJECT (input).
        let mut match_7777 = Vec::new();
        let mut pl = Vec::new();
        put_nla(&mut pl, 1, &NFT_REG_1.to_be_bytes());
        put_nla(&mut pl, 2, &NFT_PAYLOAD_TRANSPORT_HEADER.to_be_bytes());
        put_nla(&mut pl, 3, &2u32.to_be_bytes());
        put_nla(&mut pl, 4, &2u32.to_be_bytes());
        match_7777.extend_from_slice(&wrap_expr("payload", &pl));
        let mut cmp = Vec::new();
        put_nla(&mut cmp, 1, &NFT_REG_1.to_be_bytes());
        put_nla(&mut cmp, 2, &NFT_CMP_EQ.to_be_bytes());
        let mut dv = Vec::new();
        put_nla(&mut dv, 1, &7777u16.to_be_bytes());
        put_nla(&mut cmp, 3 | 0x8000, &dv);
        match_7777.extend_from_slice(&wrap_expr("cmp", &cmp));

        let mut drop_exprs = match_7777.clone();
        let mut v = Vec::new();
        put_nla(&mut v, 1, &NF_DROP.to_be_bytes());
        let mut vd = Vec::new();
        put_nla(&mut vd, 2 | 0x8000, &v);
        let mut imm = Vec::new();
        put_nla(&mut imm, 1, &NFT_REG_VERDICT.to_be_bytes());
        put_nla(&mut imm, 2 | 0x8000, &vd);
        drop_exprs.extend_from_slice(&wrap_expr("immediate", &imm));

        let mut reject_exprs = match_7777;
        let mut rej = Vec::new();
        put_nla(&mut rej, 1, &0u32.to_be_bytes()); // ICMP unreachable
        put_nla(&mut rej, 2, &[4u8]); // ICMPv6 port unreachable
        reject_exprs.extend_from_slice(&wrap_expr("reject", &rej));

        let tables = [NftTableSpec {
            family: NFPROTO_IPV6,
            name: "filter6",
            flags: 0,
        }];
        let chains = [
            NftChainSpec {
                family: NFPROTO_IPV6,
                table: "filter6",
                name: "input",
                hook: Some((NF_INET_LOCAL_IN, 0)),
                policy: NF_ACCEPT,
                handle: 1,
            },
            NftChainSpec {
                family: NFPROTO_IPV6,
                table: "filter6",
                name: "output",
                hook: Some((NF_INET_LOCAL_OUT, 0)),
                policy: NF_ACCEPT,
                handle: 2,
            },
        ];
        let rules = [
            NftRuleSpec {
                family: NFPROTO_IPV6,
                table: "filter6",
                chain: "input",
                handle: 10,
                expressions: &reject_exprs,
            },
            NftRuleSpec {
                family: NFPROTO_IPV6,
                table: "filter6",
                chain: "output",
                handle: 11,
                expressions: &drop_exprs,
            },
        ];
        sync_namespace(TEST_NS, &tables, &chains, &rules).expect("sync nft6");

        // 1. IPv6 ingress with 16 bytes of trailing Ethernet padding MUST STILL match dport 7777
        //    and generate an ICMPv6 Reject reply (never bypassed by trailing padding!).
        let our_mac = EthAddr::new(0x02, 0x00, 0x00, 0x00, 0x00, 0x42);
        let peer_mac = EthAddr::new(0x02, 0x00, 0x00, 0x00, 0x00, 0x99);
        let our_ll6 = Ipv6Addr::from_eui64(our_mac).unwrap();
        let peer_ll6 = Ipv6Addr::from_eui64(peer_mac).unwrap();
        let mut udp6 = [0u8; 12];
        udp6[0..2].copy_from_slice(&50000u16.to_be_bytes());
        udp6[2..4].copy_from_slice(&7777u16.to_be_bytes());
        udp6[4..6].copy_from_slice(&12u16.to_be_bytes());
        let csum =
            crate::ipv6::compute_ipv6_upper_checksum(peer_ll6, our_ll6, IPV6_NEXT_UDP, &udp6);
        udp6[6..8].copy_from_slice(&csum.to_be_bytes());
        let ip6_hdr = build_ipv6_header(peer_ll6, our_ll6, IPV6_NEXT_UDP, 12, 64, 0, 0);
        let mut padded_pkt = Vec::new();
        padded_pkt.extend_from_slice(&ip6_hdr);
        padded_pkt.extend_from_slice(&udp6);
        padded_pkt.extend_from_slice(&[0xaa; 16]); // trailing L2 Ethernet padding!
        let eth = EthHeader {
            dst: our_mac,
            src: peer_mac,
            ethertype: ETHERTYPE_IPV6,
        };
        let stats = NetStats::new();
        let res = process_ipv6_on_if(
            &padded_pkt,
            &eth,
            our_mac,
            &stats,
            NamespaceId(TEST_NS),
            crate::route::IFINDEX_ETH0,
            1000,
        );
        // Reject either emits an ICMPv6 Reject reply (when ICMP_RATE_LIMITER has tokens)
        // or drops with `rejected: true` (when a parallel test drained the shared limiter).
        assert!(
            matches!(res, ProcessResult::Reply(ref r) if r.is_firewall_reject)
                || matches!(
                    res,
                    ProcessResult::Dropped(DropReason::Firewall { rejected: true, .. })
                )
        );

        // 2. IPv6 loopback egress to dport 7777 MUST be denied with FirewallDenied.
        let mut lo_udp = [0u8; 12];
        lo_udp[0..2].copy_from_slice(&50001u16.to_be_bytes());
        lo_udp[2..4].copy_from_slice(&7777u16.to_be_bytes());
        lo_udp[4..6].copy_from_slice(&12u16.to_be_bytes());
        assert_eq!(
            deliver_loopback_v6_chain_on_if(
                TEST_NS,
                crate::route::IFINDEX_ETH0,
                Ipv6Addr::LOOPBACK,
                Ipv6Addr::LOOPBACK,
                IPV6_NEXT_UDP,
                64,
                0,
                &lo_udp,
            ),
            Err(TxError::FirewallDenied)
        );

        remove_ns(TEST_NS);
    }

    #[test]
    fn rps_xps_symmetric_flow_hashing_and_queue_steering() {
        // 1. Symmetric IPv4/IPv6 flow hashing produces identical hashes in both directions.
        let ip_a = Ipv4Addr([10, 0, 2, 15]);
        let ip_b = Ipv4Addr([10, 0, 2, 2]);
        let h_fwd = compute_l3_flow_hash_v4(ip_a, ip_b, crate::tcp::TCP_PROTO, 50000, 443);
        let h_rev = compute_l3_flow_hash_v4(ip_b, ip_a, crate::tcp::TCP_PROTO, 443, 50000);
        assert_eq!(h_fwd, h_rev);

        let v6_a = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let v6_b = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
        let h6_fwd = compute_l3_flow_hash_v6(v6_a, v6_b, IPV6_NEXT_UDP, 6000, 7000);
        let h6_rev = compute_l3_flow_hash_v6(v6_b, v6_a, IPV6_NEXT_UDP, 7000, 6000);
        assert_eq!(h6_fwd, h6_rev);

        // 2. Ethernet + 802.1Q VLAN frame parser matches direct L3 hash.
        let mut frame = alloc::vec![0u8; ETH_HEADER_SIZE + 4 + IPV4_HEADER_MIN_LEN + 8];
        frame[12..14].copy_from_slice(&crate::ethernet::ETHERTYPE_VLAN.to_be_bytes());
        frame[14..16].copy_from_slice(&100u16.to_be_bytes());
        frame[16..18].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
        let l3 = ETH_HEADER_SIZE + 4;
        frame[l3] = 0x45;
        frame[l3 + 9] = crate::tcp::TCP_PROTO;
        frame[l3 + 12..l3 + 16].copy_from_slice(&ip_a.0);
        frame[l3 + 16..l3 + 20].copy_from_slice(&ip_b.0);
        frame[l3 + 20..l3 + 22].copy_from_slice(&50000u16.to_be_bytes());
        frame[l3 + 22..l3 + 24].copy_from_slice(&443u16.to_be_bytes());
        assert_eq!(compute_packet_flow_hash(&frame), h_fwd);

        // 3. RPS mask selects only bits set in the mask and distributes deterministically.
        let mask = (1u64 << 1) | (1u64 << 3);
        let mut saw_1 = false;
        let mut saw_3 = false;
        for sample in 0u32..16 {
            let cpu = rps_select_cpu_with_mask(sample, mask, 0);
            assert!(cpu == 1 || cpu == 3);
            if cpu == 1 {
                saw_1 = true;
            } else {
                saw_3 = true;
            }
        }
        assert!(saw_1 && saw_3);
        // Empty mask falls back to local CPU.
        assert_eq!(rps_select_cpu_with_mask(h_fwd, 0, 2), 2);

        // 4. XPS pins a CPU to a specific TX queue and falls back to flow hash when unmapped.
        assert!(xps_set_cpu_queue(2, Some(3)));
        assert_eq!(xps_select_tx_queue(2, h_fwd, 4), 3);
        assert_eq!(xps_select_tx_queue(2, h_fwd, 2), (h_fwd as usize) % 2);
        assert!(xps_set_cpu_queue(2, None));
        assert_eq!(xps_select_tx_queue(2, h_fwd, 4), (h_fwd as usize) % 4);
    }

    #[test]
    fn xdp_redirect_cpumap_and_devmap_loop_guard_and_telemetry() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let _softnet_guard = SOFTNET_TEST_LOCK.lock();
        let before_cpu = xdp_redirect_stats().cpu_ok.load(Ordering::Relaxed);
        let before_drops = xdp_redirect_stats().drops.load(Ordering::Relaxed);

        // Build a minimal valid Ethernet frame (14B header + 46B payload).
        let mut frame = [0u8; 60];
        let mac = EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        frame[0..6].copy_from_slice(&mac.0);
        frame[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        frame[12..14].copy_from_slice(&ETHERTYPE_ARP.to_be_bytes());

        // 1. CPUMAP redirect enqueues onto target CPU's SOFTNET_DATA and stays
        //    queued on that remote CPU (even with RPS disabled) until drained.
        let target_cpu = 1usize % cpu_local::MAX_CPUS;
        let saved_rps = rps_cpu_mask();
        rps_set_cpu_mask(0);
        while pop_loopback_item(target_cpu).is_some() {}
        assert!(xdp_execute_redirect(
            crate::socket::XdpRedirectTarget::Cpu(target_cpu),
            NamespaceId::new(1),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
        ));
        assert!(xdp_redirect_stats().cpu_ok.load(Ordering::Relaxed) > before_cpu);
        if target_cpu != current_softnet_cpu() {
            assert!(
                SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire),
                "remote XDP CPUMAP redirect must remain queued on target CPU when RPS is disabled"
            );
            // A migrated unsteered loopback sender kicking `target_cpu` or
            // running `drain_net_rx_softirq()` on CPU 0 must NOT drain the
            // remote CPU's explicitly directed XDP CPUMAP frame.
            assert!(enqueue_loopback_item(
                target_cpu,
                LoopbackBacklogItem::Ipv4Packet {
                    net_ns_id: 1,
                    now_ms: 100,
                    hop: 0,
                    pkt: WirePacket::try_copy_from_slice(&[0u8; 20]).unwrap(),
                },
            ));
            kick_net_rx_softirq(target_cpu, false);
            drain_net_rx_softirq();
            assert!(
                SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire)
                    && SOFTNET_DATA[target_cpu]
                        .directed_pending
                        .load(Ordering::Acquire)
                        == 1,
                "migrated loopback kick/fallback drain must not steal remote CPUMAP frames"
            );
            // A migrated caller that already entered `drain_softnet_cpu_inner`
            // with `allow_directed = true` after moving off `target_cpu`
            // must still refuse to dequeue the directed frame under the backlog lock.
            assert_eq!(
                drain_softnet_cpu_inner(target_cpu, 8, true, false, false),
                0
            );
            assert_eq!(
                SOFTNET_DATA[target_cpu]
                    .directed_pending
                    .load(Ordering::Acquire),
                1,
                "migration between local check and dequeue must not steal directed frames"
            );
            let preempt_before = cpu_local::current_cpu()
                .preempt_count
                .load(Ordering::Relaxed);
            assert_eq!(drain_softnet_cpu(target_cpu, 8), 2);
            assert_eq!(
                cpu_local::current_cpu()
                    .preempt_count
                    .load(Ordering::Relaxed),
                preempt_before,
                "drain_softnet_cpu_inner must restore preemption count cleanly"
            );
            assert_eq!(
                SOFTNET_DATA[target_cpu]
                    .directed_pending
                    .load(Ordering::Acquire),
                0
            );
            // Deterministic offline teardown regressions:
            // 1. Reservation -> offline -> full local fallback -> publish: must
            //    retain guaranteed capacity on retiring queue and drain via
            //    `drain_net_rx_softirq()` with ZERO drops even when `local` is full.
            // 2. Contended `draining` during `drain_offline_cpu_net_rx_backlog`
            //    must resume and drain via `drain_net_rx_softirq()` once released.
            // 3. Valid reply-generating IPv4 ICMP echo request drained during
            //    offline teardown must route its reply onto online `local` CPU
            //    rather than dropping on closed `target_cpu`.
            if !cpu_local::is_cpu_online(target_cpu) {
                let local = current_softnet_cpu();
                let resv = reserve_softnet_slot(target_cpu).expect("reserve before offline");
                mark_cpu_net_rx_offline(target_cpu);
                assert!(
                    reserve_softnet_slot(target_cpu).is_err(),
                    "offline backlog must reject new reservations"
                );
                assert_eq!(drain_offline_cpu_net_rx_backlog(target_cpu), 0);
                // Completely fill `local` backlog so any redirect-to-local fallback would fail!
                let mut local_fill = alloc::vec::Vec::new();
                while let Ok(r) = reserve_softnet_slot(local) {
                    local_fill.push(r);
                }
                let drops_before = NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed);
                resv.publish_directed(
                    LoopbackBacklogItem::Ipv4Packet {
                        net_ns_id: 1,
                        now_ms: 100,
                        hop: 0,
                        pkt: WirePacket::try_copy_from_slice(&[0u8; 20]).unwrap(),
                    },
                    true,
                );
                assert_eq!(
                    NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed),
                    drops_before,
                    "committed reserved packet must NEVER be dropped even when fallback backlog is full"
                );
                assert!(SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire));
                drop(local_fill);
                // Simulate prolonged draining contention during direct teardown,
                // then release contention and verify `drain_net_rx_softirq()` resumes it.
                SOFTNET_DATA[target_cpu]
                    .draining
                    .store(true, Ordering::SeqCst);
                assert_eq!(drain_offline_cpu_net_rx_backlog(target_cpu), 0);
                assert!(SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire));
                SOFTNET_DATA[target_cpu]
                    .draining
                    .store(false, Ordering::SeqCst);
                drain_net_rx_softirq();
                assert!(
                    !SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire),
                    "drain_net_rx_softirq must service OFFLINE_TEARDOWN_MASK after contention clears"
                );
                mark_cpu_net_rx_online(target_cpu);

                // Reply-generating TCP SYN to an unbound loopback port
                // (127.0.0.1:45678 -> 127.0.0.1:59999) queued on `target_cpu`
                // before offline teardown must emit its stateless TCP RST reply
                // onto online `local` (NOT drop on closed `target_cpu`), and
                // avoids `ICMP_RATE_LIMITER` cross-test races.
                let tcp_syn = build_tcp_segment(
                    Ipv4Addr::LOCALHOST,
                    Ipv4Addr::LOCALHOST,
                    45_678,
                    59_999,
                    1,
                    0,
                    TCP_FLAG_SYN,
                    4096,
                    &[],
                );
                let ip_hdr = build_ipv4_header(
                    Ipv4Addr::LOCALHOST,
                    Ipv4Addr::LOCALHOST,
                    Ipv4Proto::Tcp,
                    tcp_syn.len() as u16,
                    64,
                );
                let syn_pkt = WirePacket::try_from_slices(&[&ip_hdr, tcp_syn.as_slice()]).unwrap();
                assert!(enqueue_loopback_item_directed(
                    target_cpu,
                    LoopbackBacklogItem::Ipv4Packet {
                        net_ns_id: 0,
                        now_ms: 100,
                        hop: 0,
                        pkt: syn_pkt,
                    },
                    true,
                ));
                let drops_before_syn = NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed);
                assert_eq!(drain_offline_cpu_net_rx_backlog(target_cpu), 1);
                assert_eq!(
                    NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed),
                    drops_before_syn,
                    "reply generated during offline teardown must NOT be dropped on closed target_cpu"
                );
                assert!(
                    SOFTNET_DATA[local].pending.load(Ordering::Acquire),
                    "TCP RST reply from offline teardown must land on online executing CPU"
                );
                assert_eq!(drain_softnet_cpu(local, 8), 1);
                mark_cpu_net_rx_online(target_cpu);

                // Ordinary inline `kick_net_rx_softirq(target_cpu, false)` on a
                // retiring CPU with an unsteered reply-generating packet must
                // leave it for offline teardown instead of dropping its reply.
                let res_kick = reserve_softnet_slot(target_cpu).expect("reserve before offline");
                mark_cpu_net_rx_offline(target_cpu);
                let syn_pkt2 = WirePacket::try_from_slices(&[&ip_hdr, tcp_syn.as_slice()]).unwrap();
                res_kick.publish(LoopbackBacklogItem::Ipv4Packet {
                    net_ns_id: 0,
                    now_ms: 100,
                    hop: 0,
                    pkt: syn_pkt2,
                });
                let drops_before_kick = NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed);
                kick_net_rx_softirq(target_cpu, false);
                assert!(
                    SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire),
                    "ordinary inline kick must not drain retiring target_cpu"
                );
                assert_eq!(
                    NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed),
                    drops_before_kick
                );
                assert_eq!(drain_offline_cpu_net_rx_backlog(target_cpu), 1);
                assert_eq!(
                    NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed),
                    drops_before_kick,
                    "offline teardown after ordinary kick must deliver reply onto online local CPU"
                );
                assert_eq!(drain_softnet_cpu(local, 8), 1);
                mark_cpu_net_rx_online(target_cpu);

                // Non-blocking deferred reactivation: `mark_cpu_net_rx_online`
                // while a reservation is held must return immediately with
                // admission still closed, and dropping the reservation must
                // complete reactivation automatically without spinning.
                let held_res =
                    reserve_softnet_slot(target_cpu).expect("reserve for deferred reactivation");
                mark_cpu_net_rx_offline(target_cpu);
                mark_cpu_net_rx_online(target_cpu);
                assert!(
                    reserve_softnet_slot(target_cpu).is_err(),
                    "admission must stay closed while in-flight reservation is still held"
                );
                drop(held_res);
                assert!(
                    reserve_softnet_slot(target_cpu).is_ok(),
                    "cancelling the final reservation must complete deferred reactivation"
                );

                // Anti-starvation: even when `local` backlog + retiring `target_cpu`
                // exceed `NET_RX_SOFTIRQ_BUDGET` (`256 + 80 > 300`), a single
                // `drain_net_rx_softirq()` pass must still give `target_cpu` its
                // reserved bounded share (`OFFLINE_TEARDOWN_RESERVED_BUDGET`) and
                // finish both queues on the subsequent pass.
                let mut local_enqueued = 0usize;
                for _ in 0..NET_RX_BACKLOG_CAPACITY {
                    if enqueue_loopback_item(
                        local,
                        LoopbackBacklogItem::Ipv4Packet {
                            net_ns_id: 1,
                            now_ms: 100,
                            hop: 0,
                            pkt: WirePacket::try_copy_from_slice(&[0u8; 20]).unwrap(),
                        },
                    ) {
                        local_enqueued += 1;
                    }
                }
                assert_eq!(local_enqueued, NET_RX_BACKLOG_CAPACITY);
                let offline_count = OFFLINE_TEARDOWN_RESERVED_BUDGET + 5;
                for _ in 0..offline_count {
                    assert!(enqueue_loopback_item_directed(
                        target_cpu,
                        LoopbackBacklogItem::Ipv4Packet {
                            net_ns_id: 1,
                            now_ms: 100,
                            hop: 0,
                            pkt: WirePacket::try_copy_from_slice(&[0u8; 20]).unwrap(),
                        },
                        true,
                    ));
                }
                mark_cpu_net_rx_offline(target_cpu);
                drain_net_rx_softirq();
                let offline_remaining = SOFTNET_DATA[target_cpu]
                    .directed_pending
                    .load(Ordering::Acquire);
                assert_eq!(
                    offline_remaining,
                    offline_count - OFFLINE_TEARDOWN_RESERVED_BUDGET,
                    "offline teardown must receive its guaranteed bounded share under saturated local traffic"
                );
                drain_net_rx_softirq();
                assert!(
                    !SOFTNET_DATA[target_cpu].pending.load(Ordering::Acquire),
                    "second softirq pass must finish draining retiring target_cpu"
                );
                while drain_softnet_cpu(local, NET_RX_SOFTIRQ_BUDGET) > 0 {}
                mark_cpu_net_rx_online(target_cpu);
            }
        } else {
            let _ = drain_softnet_cpu(target_cpu, 8);
        }
        // RPS mask pointing exclusively at offline CPUs must fall back to
        // local unsteered delivery so work is never stranded on offline CPUs.
        let offline_mask = !cpu_local::online_cpu_mask();
        if offline_mask != 0 {
            let offline_cpu = offline_mask.trailing_zeros() as usize;
            if offline_cpu < cpu_local::MAX_CPUS {
                rps_set_cpu_mask(1u64 << offline_cpu);
                let local = current_softnet_cpu();
                assert_eq!(
                    rps_select_cpu_with_provenance(0x1234, local),
                    (local, false),
                    "RPS mask with no online CPUs must fall back to unsteered local CPU"
                );
            }
        }
        rps_set_cpu_mask(saved_rps);

        // 2. Out-of-range CPU and empty redirect target fail closed and increment drops.
        assert!(!xdp_execute_redirect(
            crate::socket::XdpRedirectTarget::Cpu(cpu_local::MAX_CPUS + 1),
            NamespaceId::new(1),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
        ));
        assert!(!xdp_execute_redirect(
            crate::socket::XdpRedirectTarget::None,
            NamespaceId::new(1),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
        ));
        // 3. Unknown DEVMAP ifindex fails closed and increments drops.
        assert!(!xdp_execute_redirect(
            crate::socket::XdpRedirectTarget::Dev {
                ifindex: 9999,
                link_gen: None,
            },
            NamespaceId::new(1),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
        ));
        assert!(xdp_redirect_stats().drops.load(Ordering::Relaxed) >= before_drops + 3);

        // 4. Stale physical ingress_pin fails closed for both DEVMAP and CPUMAP
        //    redirects, and a queued CPUMAP frame with a stale pin is dropped on
        //    softirq drain before reaching process_frame_inner / ARP.
        let drops_before_stale = xdp_redirect_stats().drops.load(Ordering::Relaxed);
        assert!(!xdp_execute_redirect_pinned(
            crate::socket::XdpRedirectTarget::Dev {
                ifindex: crate::route::IFINDEX_ETH0,
                link_gen: Some(0),
            },
            NamespaceId::new(0),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
            Some((0, 999)),
        ));
        assert!(!xdp_execute_redirect_pinned(
            crate::socket::XdpRedirectTarget::Cpu(target_cpu),
            NamespaceId::new(0),
            crate::route::IFINDEX_ETH0,
            mac,
            Ipv4Addr([10, 0, 2, 15]),
            &frame,
            100,
            Some((0, 999)),
        ));
        assert!(xdp_redirect_stats().drops.load(Ordering::Relaxed) >= drops_before_stale + 2);
        let drops_before_drain = xdp_redirect_stats().drops.load(Ordering::Relaxed);
        let stale_item = LoopbackBacklogItem::XdpRedirectFrame {
            net_ns_id: NamespaceId::new(0),
            rx_ifindex: crate::route::IFINDEX_ETH0,
            virtual_link_gen: None,
            our_mac: mac,
            our_ip: Ipv4Addr([10, 0, 2, 15]),
            now_ms: 100,
            ingress_pin: Some((0, 999)),
            frame: WirePacket::try_copy_from_slice(&frame).expect("wire frame"),
        };
        assert!(enqueue_loopback_item(target_cpu, stale_item));
        let _ = drain_softnet_cpu(target_cpu, 8);
        assert!(xdp_redirect_stats().drops.load(Ordering::Relaxed) > drops_before_drain);
    }

    #[test]
    fn rx_ingress_pool_constants_and_irq_resched_hint_contract() {
        // Hardware RX stocking must cover at least one full NAPI poll weight so
        // real traffic bursts can saturate NAPI budget and re-arm continuous draining.
        assert!(RX_DEVICE_OUTSTANDING_CAP >= RX_INGRESS_POLL_BUDGET);
        assert!(RX_BUF_POOL_SIZE >= RX_DEVICE_OUTSTANDING_CAP * 2);
        assert!(RX_INGRESS_MIN_INTERVAL_MS <= 2);
        assert_eq!(effective_rx_device_cap(1), RX_DEVICE_OUTSTANDING_CAP);
        assert_eq!(effective_rx_device_cap(2), RX_DEVICE_OUTSTANDING_CAP);
        assert_eq!(effective_rx_device_cap(3), RX_BUF_POOL_SIZE / 3);
        assert!(effective_rx_device_cap(3) * 3 <= RX_BUF_POOL_SIZE);
        assert!(effective_rx_device_cap(crate::MAX_NET_DEVICES) >= 32);
        assert!(
            effective_rx_device_cap(crate::MAX_NET_DEVICES) * crate::MAX_NET_DEVICES
                <= RX_BUF_POOL_SIZE
        );

        mark_rx_napi_resched_pending();
        assert!(rx_napi_resched_pending());
        RX_NAPI_RESCHED_PENDING.store(false, Ordering::Release);
    }

    #[test]
    fn ipv6_ingress_enforces_default_deny_firewall_and_echo_payload_cap() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_id = 91_882u64;
        crate::firewall::firewall_remove_ns(ns_id);

        let our_mac = EthAddr::new(0x02, 0x00, 0x00, 0x00, 0x88, 0x01);
        let peer_mac = EthAddr::new(0x02, 0x00, 0x00, 0x00, 0x88, 0x02);
        let our_ll6 = Ipv6Addr::from_eui64(our_mac).unwrap();
        let peer_ll6 = Ipv6Addr::from_eui64(peer_mac).unwrap();
        let eth = EthHeader {
            dst: our_mac,
            src: peer_mac,
            ethertype: ETHERTYPE_IPV6,
        };
        let stats = NetStats::new();

        // 1. Unsolicited external IPv6 UDP packet is dropped by default-deny FirewallTable.
        let udp_pkt =
            crate::udp::build_udp_datagram_v6(peer_ll6, our_ll6, 40000, 8888, b"blocked").unwrap();
        let ip6_udp = build_ipv6_header(
            peer_ll6,
            our_ll6,
            IPV6_NEXT_UDP,
            udp_pkt.len() as u16,
            64,
            0,
            0,
        );
        let pkt = WirePacket::try_from_slices(&[&ip6_udp, udp_pkt.as_slice()]).unwrap();
        let res = process_ipv6_on_if(
            pkt.as_slice(),
            &eth,
            our_mac,
            &stats,
            NamespaceId(ns_id),
            crate::route::IFINDEX_ETH0,
            10_000,
        );
        assert!(matches!(
            res,
            ProcessResult::Dropped(DropReason::Firewall { .. })
        ));

        // 2. Oversized ICMPv6 Echo Reply payload (> ICMP_MAX_ECHO_PAYLOAD + 4) is rejected.
        let oversized = alloc::vec![0x55u8; 4 + crate::icmp::ICMP_MAX_ECHO_PAYLOAD + 1];
        assert!(build_icmpv6_echo_reply(our_ll6, peer_ll6, &oversized).is_err());

        // 3. Explicit allow rule permits IPv6 UDP on dport 8888.
        crate::firewall::firewall_table_for_ns(ns_id)
            .apply_control_command("allow udp dport 8888")
            .expect("allow udp 8888");
        let res_allowed = process_ipv6_on_if(
            pkt.as_slice(),
            &eth,
            our_mac,
            &stats,
            NamespaceId(ns_id),
            crate::route::IFINDEX_ETH0,
            10_001,
        );
        assert!(matches!(res_allowed, ProcessResult::Handled));

        crate::firewall::firewall_remove_ns(ns_id);
    }

    #[test]
    fn af_packet_egress_on_veth_enforces_egress_firewall() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_a = 91_883u64;
        let ns_b = 91_884u64;
        crate::firewall::firewall_remove_ns(ns_a);
        crate::firewall::firewall_remove_ns(ns_b);

        let (v_a, v_b) =
            crate::veth::create_veth_pair(ns_a, "vfw0", ns_b, "vfw1").expect("veth pair");
        let _ = crate::veth::set_veth_flags(
            ns_a,
            v_a,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
        );
        let _ = crate::veth::set_veth_flags(
            ns_b,
            v_b,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
            crate::route::IFF_UP | crate::route::IFF_RUNNING,
        );

        let src_ip = Ipv4Addr([10, 91, 0, 1]);
        let dst_ip = Ipv4Addr([10, 91, 0, 2]);
        let udp =
            crate::udp::build_udp_datagram(src_ip, dst_ip, 50000, 9999, b"raw-veth").expect("udp");
        let ip_hdr_bytes =
            crate::ipv4::build_ipv4_header(src_ip, dst_ip, Ipv4Proto::Udp, udp.len() as u16, 64);
        let frame = try_build_ethernet_frame_from_parts(
            EthAddr([0x02, 0, 0, 0, 0, 2]),
            EthAddr([0x02, 0, 0, 0, 0, 1]),
            ETHERTYPE_IPV4,
            &[&ip_hdr_bytes, udp.as_slice()],
        )
        .expect("eth frame");

        // Under default-deny FirewallTable, raw AF_PACKET IPv4 egress on veth must be denied.
        assert_eq!(
            transmit_packet_frame(ns_a, v_a, frame.as_slice()),
            Err(TxError::FirewallDenied)
        );

        // Once explicitly allowed, AF_PACKET IPv4 egress on veth succeeds.
        crate::firewall::firewall_table_for_ns(ns_a)
            .apply_control_command("allow udp dport 9999")
            .expect("allow udp 9999");
        assert_eq!(transmit_packet_frame(ns_a, v_a, frame.as_slice()), Ok(()));

        let _ = crate::veth::veth_drain_ns(ns_a);
        crate::firewall::firewall_remove_ns(ns_a);
        crate::firewall::firewall_remove_ns(ns_b);
    }

    #[test]
    fn veth_bridge_tuntap_and_packet_sock_enforce_per_ns_quotas() {
        let _root_cfg_serial = GLOBAL_ROOT_NET_CONFIG_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = 91_885u64;
        // Packet sockets per-ns cap (MAX_PACKET_SOCKETS_PER_NS = 16).
        let mut psocks = alloc::vec::Vec::new();
        for _ in 0..crate::packet_sock::MAX_PACKET_SOCKETS_PER_NS {
            psocks.push(
                crate::packet_sock::create_packet_socket(
                    ns,
                    crate::packet_sock::PacketSockKind::PacketRaw,
                    ETHERTYPE_IPV4,
                )
                .expect("within per-ns packet sock quota"),
            );
        }
        assert_eq!(
            crate::packet_sock::create_packet_socket(
                ns,
                crate::packet_sock::PacketSockKind::PacketRaw,
                ETHERTYPE_IPV4,
            ),
            Err(crate::packet_sock::PacketSockError::TableFull)
        );
        // Root namespace (0) still has reserved slots.
        let root_ps = crate::packet_sock::create_packet_socket(
            0,
            crate::packet_sock::PacketSockKind::PacketRaw,
            ETHERTYPE_IPV4,
        )
        .expect("root packet sock must remain available");
        crate::packet_sock::close_packet_socket(root_ps);
        crate::packet_sock::packet_sock_drain_ns(ns);

        // Bridges per-ns cap (MAX_BRIDGES_PER_NS = 8).
        for i in 0..crate::bridge::MAX_BRIDGES_PER_NS {
            let name = alloc::format!("brq{}", i);
            crate::bridge::create_bridge(ns, &name).expect("within per-ns bridge quota");
        }
        assert_eq!(
            crate::bridge::create_bridge(ns, "brq_over"),
            Err(crate::bridge::BridgeError::TableFull)
        );
        let _ = crate::bridge::bridge_drain_ns(ns);

        // Verify `rebind_root_primary_mac` rejects zero/multicast MACs, updates
        // root `our_mac`, clears stale gateway state on switch, and restore the
        // original root config so sibling tests see unchanged global state.
        let orig_cfg = {
            let cfg = net_state().config.lock();
            NetConfigSnapshot {
                our_ip: cfg.our_ip,
                our_mac: cfg.our_mac,
                gateway_ip: cfg.gateway_ip,
                gateway_mac: cfg.gateway_mac,
                subnet_prefix_len: cfg.subnet_prefix_len,
            }
        };
        assert!(!rebind_root_primary_mac(EthAddr::ZERO));
        assert!(!rebind_root_primary_mac(EthAddr([
            0x01, 0x00, 0x5e, 0x00, 0x00, 0x01
        ])));
        let mac_a = EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]);
        let mac_b = EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x02]);
        assert!(rebind_root_primary_mac(mac_a));
        assert_eq!(network_config().our_mac, mac_a);
        assert!(!rebind_root_primary_mac(mac_a));
        assert!(rebind_root_primary_mac(mac_b));
        let rebound = network_config();
        assert_eq!(rebound.our_mac, mac_b);
        assert_eq!(rebound.gateway_ip, Ipv4Addr::UNSPECIFIED);
        assert_eq!(rebound.gateway_mac, EthAddr::ZERO);
        // Simulate an in-flight pre-move send trying to seed the old static
        // gateway after `rebind_root_primary_mac` cleared the gateway: the
        // cache's gateway policy must reject the stale seed atomically under
        // the cache lock so parked frames cannot see the old gateway MAC.
        let stale_gw = Ipv4Addr([10, 0, 2, 2]);
        let stale_gw_mac = EthAddr([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
        {
            let mut arp = net_state().arp.lock();
            arp.seed_static_gateway(stale_gw, stale_gw_mac, 100)
                .expect("stale seed is safely ignored");
            assert!(!arp.has_static_entry(stale_gw));
        }
        assert_eq!(
            resolve_dst_mac(stale_gw, &rebound, 0),
            Err(TxError::NeighborUnresolved)
        );
        // Changing root IPv4 address via `set_root_ipv4_and_prefix` flushes
        // dynamic entries and any parked frames carrying the withdrawn IP.
        let peer_ip = Ipv4Addr([10, 0, 2, 99]);
        let peer_mac = EthAddr([0x02, 0x99, 0x00, 0x00, 0x00, 0x01]);
        {
            let mut arp = net_state().arp.lock();
            arp.insert(peer_ip, peer_mac, crate::arp::ArpEntryKind::Dynamic, 100)
                .expect("insert dynamic peer");
            assert_eq!(arp.lookup(peer_ip, 100), Some(peer_mac));
        }
        assert_eq!(
            set_root_ipv4_and_prefix(Ipv4Addr([10, 0, 2, 16]), 24),
            Ok(())
        );
        assert_eq!(net_state().arp.lock().lookup(peer_ip, 100), None);
        // Moving root `eth0` onto a different subnet clears an off-subnet
        // static gateway instead of recreating a broken default route or
        // re-authorizing the old gateway MAC in the ARP cache.
        {
            let mut cfg = net_state().config.lock();
            cfg.gateway_ip = stale_gw;
            cfg.gateway_mac = stale_gw_mac;
        }
        assert_eq!(
            set_root_ipv4_and_prefix(Ipv4Addr([192, 0, 2, 10]), 24),
            Ok(())
        );
        let moved_subnet = network_config();
        assert_eq!(moved_subnet.our_ip, Ipv4Addr([192, 0, 2, 10]));
        assert_eq!(moved_subnet.gateway_ip, Ipv4Addr::UNSPECIFIED);
        assert_eq!(moved_subnet.gateway_mac, EthAddr::ZERO);
        assert!(
            !root_list_v4_routes()
                .expect("root routes")
                .as_slice()
                .iter()
                .any(|r| r.prefix_len == 0 && r.gateway == Some(stale_gw)),
            "off-subnet gateway must not be recreated as default route"
        );
        {
            let mut arp = net_state().arp.lock();
            let _ = arp.seed_static_gateway(stale_gw, stale_gw_mac, 200);
            assert!(!arp.has_static_entry(stale_gw));
            assert!(arp.allows_identity(Ipv4Addr([192, 0, 2, 10]), mac_b));
            assert!(!arp.allows_identity(Ipv4Addr([10, 0, 2, 16]), mac_b));
            assert!(!arp.allows_identity(Ipv4Addr([192, 0, 2, 10]), mac_a));
        }
        // Revoking root ARP identity on last-NIC loss blocks a resumed pre-move
        // RX poll from learning a dynamic neighbor; returning the same MAC
        // restores authorization on a clean cache.
        revoke_root_arp_identity();
        {
            let mut arp = net_state().arp.lock();
            assert!(!arp.allows_identity(Ipv4Addr([192, 0, 2, 10]), mac_b));
            if arp.allows_identity(Ipv4Addr([192, 0, 2, 10]), mac_b) {
                let _ = arp.insert(peer_ip, peer_mac, crate::arp::ArpEntryKind::Dynamic, 210);
            }
            assert_eq!(arp.lookup(peer_ip, 210), None);
        }
        assert!(!rebind_root_primary_mac(mac_b));
        {
            let mut arp = net_state().arp.lock();
            assert!(arp.allows_identity(Ipv4Addr([192, 0, 2, 10]), mac_b));
            arp.insert(peer_ip, peer_mac, crate::arp::ArpEntryKind::Dynamic, 220)
                .expect("insert after same-MAC reacquisition");
            assert_eq!(arp.lookup(peer_ip, 220), Some(peer_mac));
        }
        // Switching to a different primary device index with the SAME MAC must
        // still flush cached neighbors from the previous LAN and clear gateway.
        assert!(!rebind_root_primary_device(0, mac_b));
        assert_eq!(net_state().arp.lock().lookup(peer_ip, 220), Some(peer_mac));
        assert!(rebind_root_primary_device(1, mac_b));
        assert_eq!(net_state().arp.lock().lookup(peer_ip, 220), None);
        net_state()
            .primary_device_idx
            .store(u32::MAX, Ordering::Release);
        {
            let mut cfg = net_state().config.lock();
            cfg.our_ip = orig_cfg.our_ip;
            cfg.our_mac = orig_cfg.our_mac;
            cfg.gateway_ip = orig_cfg.gateway_ip;
            cfg.gateway_mac = orig_cfg.gateway_mac;
            cfg.subnet_prefix_len = orig_cfg.subnet_prefix_len;
        }
        let orig_gw = (!orig_cfg.gateway_ip.is_unspecified()
            && orig_cfg.gateway_mac != EthAddr::ZERO)
            .then_some((orig_cfg.gateway_ip, orig_cfg.gateway_mac));
        let orig_id_policy = (orig_cfg.our_mac != EthAddr::ZERO)
            .then_some(Some((orig_cfg.our_ip, orig_cfg.our_mac)));
        flush_root_arp_cache_for_identity(orig_id_policy, orig_gw);
        {
            let mut rt = net_state().routes.lock();
            let _ = rt.try_sync_connected_and_default(&orig_cfg);
            ROOT_FIB_RCU.publish(&rt);
        }

        // Verify TCP GSO MSS clamping respects a lowered namespace `eth0` MTU
        // (both plain 20B and timestamped 32B TCP headers) so software GSO and
        // hardware TSO never emit wire frames exceeding the link MTU.
        assert_eq!(
            clamp_tcp_gso_mss_for_mtu(1200, TCP_HEADER_MIN_LEN, crate::tcp::TCP_ETHERNET_MSS),
            Some(1160)
        );
        assert_eq!(
            clamp_tcp_gso_mss_for_mtu(
                1200,
                TCP_HEADER_MIN_LEN + crate::tcp::TCP_TIMESTAMP_OPT_ALIGNED_LEN,
                crate::tcp::TCP_ETHERNET_MSS
            ),
            Some(1148)
        );
        let clamped_mss =
            clamp_tcp_gso_mss_for_mtu(1200, TCP_HEADER_MIN_LEN, crate::tcp::TCP_ETHERNET_MSS)
                .unwrap();
        let local_ip = Ipv4Addr([10, 0, 2, 15]);
        let remote_ip = Ipv4Addr([10, 0, 2, 2]);
        let ip_hdr = build_ipv4_header(local_ip, remote_ip, Ipv4Proto::Tcp, (20 + 1300) as u16, 64);
        let mut tcp_super = alloc::vec![0u8; TCP_HEADER_MIN_LEN + 1300];
        tcp_super[0..2].copy_from_slice(&41005u16.to_be_bytes());
        tcp_super[2..4].copy_from_slice(&80u16.to_be_bytes());
        tcp_super[4..8].copy_from_slice(&1000u32.to_be_bytes());
        tcp_super[12] = 5u8 << 4;
        tcp_super[13] = crate::tcp::TCP_FLAG_ACK | crate::tcp::TCP_FLAG_PSH;
        let mut frame = crate::build_ethernet_frame(
            EthAddr([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]),
            EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]),
            ETHERTYPE_IPV4,
            &[&ip_hdr[..], &tcp_super[..]].concat(),
        );
        let mut sw_ip_lens = alloc::vec::Vec::new();
        dispatch_eth0_tx_offload(
            crate::DeviceCaps::default(),
            &mut frame,
            Ipv4Proto::Tcp,
            Some(clamped_mss),
            |seg, _| {
                sw_ip_lens.push(seg.len() - ETH_HEADER_SIZE);
                Ok(())
            },
        )
        .expect("sw gso at clamped MTU 1200");
        assert_eq!(sw_ip_lens, alloc::vec![1200, 180]);

        // Verify a physical VLAN on IFINDEX_ETH0 created at MTU 1500 has its
        // egress / TCP path MTU capped when the namespace's eth0 MTU is lowered
        // to 1200.
        let _mtu_guard = TEST_ETH0_MTU_LOCK.lock();
        let _root_vlan_guard = crate::vlan::ROOT_VLAN_TEST_LOCK.lock();
        struct RestoreMtu(u32);
        impl Drop for RestoreMtu {
            fn drop(&mut self) {
                let _ = set_root_eth0_mtu(self.0);
            }
        }
        let _restore_mtu = RestoreMtu(root_eth0_mtu());
        set_root_eth0_mtu(1500).expect("ensure root eth0 MTU is 1500");
        let vlan_if = crate::vlan::create_vlan(
            0,
            "eth0.1200",
            crate::route::IFINDEX_ETH0,
            1200,
            EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]),
            1500,
        )
        .expect("create eth0 vlan");
        let _ = crate::vlan::set_vlan_flags(0, vlan_if, crate::route::IFF_UP, crate::route::IFF_UP);
        assert_eq!(
            resolve_virtual_egress_meta(0, vlan_if).map(|(m, _, _)| m),
            Some(1500)
        );
        set_root_eth0_mtu(1200).expect("lower root eth0 MTU to 1200");
        assert_eq!(
            resolve_virtual_egress_meta(0, vlan_if).map(|(m, _, _)| m),
            Some(1200)
        );
        // Verify prepared IPv4 frames (untagged and 802.1Q VLAN-tagged) parked
        // at MTU 1500 are rejected by `preflight_prepared_reply` once `eth0`
        // MTU is lowered to 1200.
        let udp_1300_ip = {
            let mut pkt = alloc::vec![0u8; IPV4_HEADER_MIN_LEN + crate::udp::UDP_HEADER_LEN + 1300];
            let hdr = build_ipv4_header(
                local_ip,
                remote_ip,
                Ipv4Proto::Udp,
                (crate::udp::UDP_HEADER_LEN + 1300) as u16,
                64,
            );
            pkt[..IPV4_HEADER_MIN_LEN].copy_from_slice(&hdr);
            let udp_len = (crate::udp::UDP_HEADER_LEN + 1300) as u16;
            pkt[IPV4_HEADER_MIN_LEN..IPV4_HEADER_MIN_LEN + 2]
                .copy_from_slice(&40000u16.to_be_bytes());
            pkt[IPV4_HEADER_MIN_LEN + 2..IPV4_HEADER_MIN_LEN + 4]
                .copy_from_slice(&53u16.to_be_bytes());
            pkt[IPV4_HEADER_MIN_LEN + 4..IPV4_HEADER_MIN_LEN + 6]
                .copy_from_slice(&udp_len.to_be_bytes());
            pkt
        };
        let plain_eth = crate::build_ethernet_frame(
            EthAddr([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]),
            EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]),
            ETHERTYPE_IPV4,
            &udp_1300_ip,
        );
        let mut plain_reply = PreparedReply::new(
            WirePacket::try_copy_from_slice(&plain_eth).expect("plain prepared frame"),
        );
        plain_reply.tx_context = Some(0);
        assert_eq!(
            preflight_prepared_reply(&plain_reply, 0),
            Err(TxError::InvalidBuffer)
        );
        let vlan_eth = crate::ethernet::try_build_vlan_ethernet_frame_from_parts(
            EthAddr([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]),
            EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]),
            crate::ethernet::VlanTag::new(1200),
            ETHERTYPE_IPV4,
            &[&udp_1300_ip],
        )
        .expect("vlan prepared frame");
        let mut vlan_reply = PreparedReply::new(vlan_eth);
        vlan_reply.tx_context = Some(0);
        assert_eq!(
            preflight_prepared_reply(&vlan_reply, 0),
            Err(TxError::InvalidBuffer)
        );
        let _ = crate::vlan::delete_vlan(0, vlan_if);
    }

    #[test]
    fn fq_stack_mss_clamping_fallback_policy_and_flow_hash() {
        // 1. Effective FQ batch MSS honors per-connection MSS and clamps to interface MTU.
        assert_eq!(effective_fq_batch_mss(536, 1500), 536);
        assert_eq!(effective_fq_batch_mss(0, 1500), 1460);
        assert_eq!(effective_fq_batch_mss(1460, 900), 860);
        assert_eq!(effective_fq_batch_mss(536, 900), 536);

        // 2. Fallback policy permits direct TX ONLY for table/global/memory pressure
        //    when the flow has no live/in-flight FQ packets; per-flow limit and
        //    horizon errors never bypass FQ.
        for err in [
            crate::qdisc::FqEnqueueError::FlowTableFull,
            crate::qdisc::FqEnqueueError::GlobalLimit,
            crate::qdisc::FqEnqueueError::NoMemory,
        ] {
            assert!(should_fallback_direct_tx(err, false));
            assert!(!should_fallback_direct_tx(err, true));
        }
        for err in [
            crate::qdisc::FqEnqueueError::FlowLimit,
            crate::qdisc::FqEnqueueError::HorizonExceeded,
            crate::qdisc::FqEnqueueError::DeviceStale,
        ] {
            assert!(!should_fallback_direct_tx(err, false));
            assert!(!should_fallback_direct_tx(err, true));
        }

        // 3. `tcp_v4_flow_hash` matches `fq_flow_hash_v4` with extracted TCP ports
        //    and safely handles short slices.
        let mut hdr = [0u8; 20];
        hdr[0..2].copy_from_slice(&12345u16.to_be_bytes());
        hdr[2..4].copy_from_slice(&443u16.to_be_bytes());
        let src = Ipv4Addr([10, 0, 2, 15]);
        let dst = Ipv4Addr([198, 51, 100, 1]);
        assert_eq!(
            tcp_v4_flow_hash(3, src, dst, &hdr),
            crate::qdisc::fq_flow_hash_v4(3, src, dst, 12345, 443)
        );
        assert_eq!(
            tcp_v4_flow_hash(3, src, dst, &[1, 2]),
            crate::qdisc::fq_flow_hash_v4(3, src, dst, 0, 0)
        );
    }

    #[test]
    fn fq_batch_flush_helper_preserves_partial_settled_suffix_and_drops() {
        mm::publish_heap_budgets();
        let key: FqBatchKey = (
            0,
            Some(Ipv4Addr([10, 0, 2, 15])),
            Ipv4Addr([198, 51, 100, 1]),
            0,
            64,
            1460,
            Some((0, 1)),
        );
        let mk_tok = |slot_idx: u32, tag: u8| crate::qdisc::FqInflightItem {
            item: crate::qdisc::FqDequeueItem {
                flow_hash: 0xabc,
                edt_ns: 1_000,
                pkt_len: 100,
                payload: crate::qdisc::FqTxTcpSegment {
                    sock_id: None,
                    conn_gen: 0,
                    src_ip: key.1,
                    dst_ip: key.2,
                    net_ns_id: key.3,
                    ttl: key.4,
                    mss: key.5,
                    tx_device_pin: key.6,
                    segment: WirePacket::try_copy_from_slice(&[tag; 20]).unwrap(),
                },
            },
            net_ns_id: key.3,
            slot_idx,
            next_pkt_time_ns: 1_000,
            credit_delta: -100,
            prev_new_flow_streak: 0,
        };

        // 1. Multi-packet batch: pkt 0 OK, pkt 1 terminal drop, pkt 2..=3 backpressured!
        let mut items = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        for (i, tag) in [1u8, 2, 3, 4].into_iter().enumerate() {
            items
                .try_push(mk_tok(i as u32, tag))
                .map_err(|(e, _)| e)
                .expect("push batch item");
        }
        let mut active_key = Some(key);
        let step = flush_fq_batch_with_sender(
            &mut active_key,
            &mut items,
            |_k, slice| {
                assert_eq!(slice.len(), 4);
                let mut out = BatchTxOutcome::default();
                out.record_one(true);
                out.record_one(false);
                out.backpressured_from = Some(2);
                out
            },
            |_k, _first| panic!("multi-packet batch must call send_batch"),
        );
        assert!(active_key.is_none());
        assert!(items.is_empty());
        assert!(step.backpressured);
        assert_eq!(step.settled_len, 2);
        assert_eq!(step.settled[0], (0, 0, true, 1_000, None));
        assert_eq!(step.settled[1], (1, 0, false, 1_000, None));
        assert_eq!(step.requeue.len(), 2);
        assert_eq!(
            step.requeue.as_slice()[0].item.payload.segment.as_slice()[0],
            3
        );
        assert_eq!(
            step.requeue.as_slice()[1].item.payload.segment.as_slice()[0],
            4
        );

        // 2. Single-packet backpressure moves item by ownership with zero extra alloc.
        let mut single_items = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        single_items
            .try_push(mk_tok(7, 9))
            .map_err(|(e, _)| e)
            .expect("push single item");
        let mut single_key = Some(key);
        let single_step = flush_fq_batch_with_sender(
            &mut single_key,
            &mut single_items,
            |_k, _slice| panic!("single-packet batch must call send_single"),
            |_k, _first| Err(TxError::QueueFull),
        );
        assert!(single_step.backpressured);
        assert_eq!(single_step.settled_len, 0);
        assert_eq!(single_step.requeue.len(), 1);
        assert_eq!(single_step.requeue.as_slice()[0].slot_idx, 7);

        // 3. Single-packet terminal drop records settled_ok = false.
        let mut drop_items = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        drop_items
            .try_push(mk_tok(8, 10))
            .map_err(|(e, _)| e)
            .expect("push drop item");
        let mut drop_key = Some(key);
        let drop_step = flush_fq_batch_with_sender(
            &mut drop_key,
            &mut drop_items,
            |_k, _slice| panic!("single-packet batch must call send_single"),
            |_k, _first| Err(TxError::FirewallDenied),
        );
        assert!(!drop_step.backpressured);
        assert_eq!(drop_step.settled_len, 1);
        assert_eq!(drop_step.settled[0], (8, 0, false, 0, None));
        assert!(drop_step.requeue.is_empty());

        // 4. Production single-requeue defer predicate: defers ONLY same-flow
        //    tokens (`slot_idx` match) while keeping unrelated sibling flows on
        //    the identical `(src_ip, dst_ip, ns, ttl, mss, tx_device_pin)` immediate.
        let same_flow_tok = mk_tok(7, 11);
        let sibling_flow_tok = mk_tok(99, 12);
        assert!(should_defer_fq_single_requeue(
            single_step.requeue.as_slice(),
            &same_flow_tok
        ));
        assert!(!should_defer_fq_single_requeue(
            single_step.requeue.as_slice(),
            &sibling_flow_tok
        ));
    }

    #[test]
    fn net_tcp_stack10_bridge_flood_20_veth_ports_delivers_all_and_matches_transfer_counters() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const PORT_COUNT: usize = 20;
        let ns_br = 88_200u64;
        let br_if = crate::bridge::create_bridge(ns_br, "br20").expect("create bridge");
        crate::bridge::set_bridge_flags(ns_br, br_if, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("bridge up");
        crate::bridge::add_bridge_ipv4(ns_br, br_if, Ipv4Addr::new(10, 220, 0, 1), 24)
            .expect("bridge ip");

        let table = socket_table();
        let proc_ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = crate::SocketLabel {
            creator: proc_ctx,
            secmark: 0,
        };
        let mut peer_socks = alloc::vec::Vec::with_capacity(PORT_COUNT);
        let mut br_ports = alloc::vec::Vec::with_capacity(PORT_COUNT);
        let mut peer_ns_ids = alloc::vec::Vec::with_capacity(PORT_COUNT);
        let mut peer_ifs = alloc::vec::Vec::with_capacity(PORT_COUNT);

        let mcast_dst = Ipv4Addr::new(239, 0, 0, 42);
        for i in 0..PORT_COUNT {
            let peer_ns = 88_201u64 + i as u64;
            let name_a = alloc::format!("bv20a{}", i);
            let name_b = alloc::format!("bv20b{}", i);
            let (va, vb) =
                crate::veth::create_veth_pair(ns_br, &name_a, peer_ns, &name_b).expect("veth pair");
            crate::veth::set_veth_flags(ns_br, va, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("va up");
            crate::veth::set_veth_flags(peer_ns, vb, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("vb up");
            crate::veth::add_veth_ipv4(peer_ns, vb, Ipv4Addr::new(10, 220, 0, 10 + i as u8), 24)
                .expect("vb ip");
            crate::firewall::firewall_table_for_ns(peer_ns)
                .apply_control_command("allow udp dport 9999")
                .expect("fw allow udp 9999");
            crate::bridge::add_bridge_port(ns_br, br_if, va).expect("enslave port");

            let sock = table
                .create_udp_socket_in_domain(
                    crate::SocketDomain::Inet4,
                    label,
                    NamespaceId(peer_ns),
                )
                .expect("create peer udp socket");
            table
                .bind_udp(
                    &sock,
                    &proc_ctx,
                    cap::CapId::INVALID,
                    Ipv4Addr::UNSPECIFIED,
                    Some(9999),
                    true,
                    crate::BindCharge::Explicit,
                )
                .expect("bind peer udp");
            sock.join_multicast_group(mcast_dst, vb)
                .expect("join socket multicast group");
            let _ = crate::igmp::join_group(peer_ns, mcast_dst, vb).expect("join igmp group");

            br_ports.push(va);
            peer_ns_ids.push(peer_ns);
            peer_ifs.push(vb);
            peer_socks.push(sock);
        }

        // Send one IPv4 multicast UDP packet out the bridge: all 20 veth peers must
        // receive it (previous MAX_LOOPBACK_CHAIN=16 dropped ports 16..19 silently).
        let udp = crate::udp::build_udp_datagram(
            Ipv4Addr::new(10, 220, 0, 1),
            mcast_dst,
            4000,
            9999,
            b"flood-20-ports",
        )
        .expect("build multicast udp");
        let ip_hdr = crate::ipv4::build_ipv4_header(
            Ipv4Addr::new(10, 220, 0, 1),
            mcast_dst,
            Ipv4Proto::Udp,
            udp.len() as u16,
            64,
        );
        let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("build ip pkt");
        let mut queue = VirtualHopQueue::new();
        assert!(
            dispatch_ipv4_out_virtual(ns_br, br_if, ip_pkt, 200, &mut queue, false, None, 0)
                .is_ok()
        );
        deliver_veth_chain_queue(&mut queue, 200);

        for i in 0..PORT_COUNT {
            assert_eq!(
                peer_socks[i].stats().rx_queue_len,
                1,
                "peer {} of {} must receive flooded broadcast frame",
                i,
                PORT_COUNT
            );
            let src_snap =
                crate::veth::lookup_veth_by_index(ns_br, br_ports[i]).expect("lookup bridge port");
            let peer_snap = crate::veth::lookup_veth_by_index(peer_ns_ids[i], peer_ifs[i])
                .expect("lookup peer");
            assert_eq!(
                src_snap.tx_packets, 1,
                "bridge port {} tx_packets must equal delivered frames",
                i
            );
            assert_eq!(
                peer_snap.rx_packets, 1,
                "peer {} rx_packets must equal delivered frames",
                i
            );
            assert_eq!(src_snap.tx_dropped, 0);
        }

        // Depth overflow on VirtualHopQueue must fail push() and record a drop
        // instead of falsely incrementing tx_packets/rx_packets.
        let ip_pkt_deep =
            WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("build deep ip pkt");
        let mut deep_q = VirtualHopQueue::new();
        assert_eq!(
            dispatch_ipv4_out_virtual(
                ns_br,
                br_ports[0],
                ip_pkt_deep,
                201,
                &mut deep_q,
                true,
                None,
                MAX_VETH_FORWARD_DEPTH,
            ),
            Err(TxError::QueueFull)
        );
        let src0_after =
            crate::veth::lookup_veth_by_index(ns_br, br_ports[0]).expect("lookup port 0");
        assert_eq!(
            src0_after.tx_packets, 1,
            "dropped deep hop must not increment tx_packets"
        );
        assert_eq!(
            src0_after.tx_dropped, 1,
            "dropped deep hop must increment tx_dropped"
        );

        for sock in peer_socks {
            table.close(sock.id);
        }
        for i in 0..PORT_COUNT {
            let _ = crate::igmp::leave_group(peer_ns_ids[i], mcast_dst, peer_ifs[i]);
            let _ = crate::veth::delete_veth_link(ns_br, br_ports[i]);
            crate::firewall::firewall_remove_ns(peer_ns_ids[i]);
        }
        let _ = crate::bridge::delete_bridge(ns_br, br_if);
        crate::firewall::firewall_remove_ns(ns_br);
    }

    #[test]
    fn net_tcp_stack10_chained_bridge_budget_exhaustion_matches_transfer_and_drop_counters() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Root bridge -> 5 downstream bridges -> 26 leaf veth ports each (5 + 130 = 135 hops).
        // Peak queue occupancy stays <= 125 (< 128), while cumulative hops exceed
        // MAX_VETH_HOP_BUDGET (128). Every accepted hop must be delivered (123 leaf
        // receivers), and the 7 rejected hops must increment tx_dropped without false transfers.
        const CHILD_BRIDGES: usize = 5;
        const LEAF_PORTS_PER_CHILD: usize = 26;
        let ns_root = 88_400u64;
        let root_br = crate::bridge::create_bridge(ns_root, "rbr0").expect("root bridge");
        crate::bridge::set_bridge_flags(
            ns_root,
            root_br,
            crate::route::IFF_UP,
            crate::route::IFF_UP,
        )
        .expect("root br up");
        crate::bridge::add_bridge_ipv4(ns_root, root_br, Ipv4Addr::new(10, 240, 0, 1), 16)
            .expect("root br ip");

        let table = socket_table();
        let proc_ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = crate::SocketLabel {
            creator: proc_ctx,
            secmark: 0,
        };
        let mcast_dst = Ipv4Addr::new(239, 0, 1, 42);

        let mut root_ports = alloc::vec::Vec::new();
        let mut child_ns_ids = alloc::vec::Vec::new();
        let mut child_br_ifs = alloc::vec::Vec::new();
        let mut leaf_src_ports = alloc::vec::Vec::new();
        let mut leaf_peer_ns = alloc::vec::Vec::new();
        let mut leaf_peer_ifs = alloc::vec::Vec::new();
        let mut boundary_socks = alloc::vec::Vec::new();

        let mut next_ns = 88_401u64;
        for c in 0..CHILD_BRIDGES {
            let c_ns = next_ns;
            next_ns += 1;
            let c_br = crate::bridge::create_bridge(c_ns, &alloc::format!("cbr{}", c))
                .expect("child bridge");
            crate::bridge::set_bridge_flags(c_ns, c_br, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("child br up");
            let (ra, cb) = crate::veth::create_veth_pair(
                ns_root,
                &alloc::format!("rc{}a", c),
                c_ns,
                &alloc::format!("rc{}b", c),
            )
            .expect("root-child veth");
            crate::veth::set_veth_flags(ns_root, ra, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("ra up");
            crate::veth::set_veth_flags(c_ns, cb, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("cb up");
            crate::bridge::add_bridge_port(ns_root, root_br, ra).expect("enslave ra");
            crate::bridge::add_bridge_port(c_ns, c_br, cb).expect("enslave cb");

            root_ports.push(ra);
            child_ns_ids.push(c_ns);
            child_br_ifs.push(c_br);

            for l in 0..LEAF_PORTS_PER_CHILD {
                let l_ns = next_ns;
                next_ns += 1;
                let (la, lb) = crate::veth::create_veth_pair(
                    c_ns,
                    &alloc::format!("l{}_{}a", c, l),
                    l_ns,
                    &alloc::format!("l{}_{}b", c, l),
                )
                .expect("leaf veth");
                crate::veth::set_veth_flags(c_ns, la, crate::route::IFF_UP, crate::route::IFF_UP)
                    .expect("la up");
                crate::veth::set_veth_flags(l_ns, lb, crate::route::IFF_UP, crate::route::IFF_UP)
                    .expect("lb up");
                let ip_b = Ipv4Addr::new(10, 240, (c + 1) as u8, (l + 2) as u8);
                crate::veth::add_veth_ipv4(l_ns, lb, ip_b, 16).expect("lb ip");
                crate::bridge::add_bridge_port(c_ns, c_br, la).expect("enslave la");

                // Attach real UDP multicast receivers on the final child bridge where
                // the 128-hop cutoff lands (19 delivered, 7 dropped) while keeping
                // hosted SocketObject heap usage bounded.
                if c == CHILD_BRIDGES - 1 {
                    crate::firewall::firewall_table_for_ns(l_ns)
                        .apply_control_command("allow udp dport 9998")
                        .expect("fw allow");
                    let sock = table
                        .create_udp_socket_in_domain(
                            crate::SocketDomain::Inet4,
                            label,
                            NamespaceId(l_ns),
                        )
                        .expect("leaf udp");
                    table
                        .bind_udp(
                            &sock,
                            &proc_ctx,
                            cap::CapId::INVALID,
                            Ipv4Addr::UNSPECIFIED,
                            Some(9998),
                            true,
                            crate::BindCharge::Explicit,
                        )
                        .expect("bind leaf");
                    sock.join_multicast_group(mcast_dst, lb)
                        .expect("join sock mcast");
                    let _ = crate::igmp::join_group(l_ns, mcast_dst, lb).expect("join igmp");
                    boundary_socks.push((leaf_src_ports.len(), sock));
                }

                leaf_src_ports.push((c_ns, la));
                leaf_peer_ns.push(l_ns);
                leaf_peer_ifs.push(lb);
            }
        }

        let udp = crate::udp::build_udp_datagram(
            Ipv4Addr::new(10, 240, 0, 1),
            mcast_dst,
            4001,
            9998,
            b"budget-128",
        )
        .expect("build udp");
        let ip_hdr = crate::ipv4::build_ipv4_header(
            Ipv4Addr::new(10, 240, 0, 1),
            mcast_dst,
            Ipv4Proto::Udp,
            udp.len() as u16,
            64,
        );
        let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("build ip");
        let mut q = VirtualHopQueue::new();
        assert!(
            dispatch_ipv4_out_virtual(ns_root, root_br, ip_pkt, 300, &mut q, false, None, 0)
                .is_ok()
        );
        deliver_veth_chain_queue(&mut q, 300);

        let mut total_leaf_tx = 0u64;
        let mut total_leaf_rx = 0u64;
        let mut total_leaf_dropped = 0u64;
        for i in 0..leaf_src_ports.len() {
            let (c_ns, src_if) = leaf_src_ports[i];
            let src_snap = crate::veth::lookup_veth_by_index(c_ns, src_if).expect("src snap");
            let peer_snap = crate::veth::lookup_veth_by_index(leaf_peer_ns[i], leaf_peer_ifs[i])
                .expect("peer snap");
            assert_eq!(
                src_snap.tx_packets, peer_snap.rx_packets,
                "leaf {} tx_packets and peer rx_packets must match",
                i
            );
            assert_eq!(
                src_snap.tx_packets + src_snap.tx_dropped,
                1,
                "leaf {} must be either delivered or accounted in tx_dropped",
                i
            );
            total_leaf_tx += src_snap.tx_packets;
            total_leaf_rx += peer_snap.rx_packets;
            total_leaf_dropped += src_snap.tx_dropped;
        }
        let mut boundary_delivered = 0usize;
        for &(leaf_idx, ref sock) in &boundary_socks {
            let rx_len = sock.stats().rx_queue_len;
            let (c_ns, src_if) = leaf_src_ports[leaf_idx];
            let src_snap = crate::veth::lookup_veth_by_index(c_ns, src_if).expect("src snap");
            assert_eq!(
                src_snap.tx_packets, rx_len as u64,
                "boundary leaf {} tx_packets must equal actual socket rx_queue_len",
                leaf_idx
            );
            boundary_delivered += rx_len;
        }
        let expected_leaf_delivered = MAX_VETH_HOP_BUDGET - CHILD_BRIDGES;
        assert_eq!(total_leaf_tx, expected_leaf_delivered as u64);
        assert_eq!(total_leaf_rx, expected_leaf_delivered as u64);
        assert_eq!(
            total_leaf_dropped,
            (CHILD_BRIDGES * LEAF_PORTS_PER_CHILD - expected_leaf_delivered) as u64
        );
        assert_eq!(
            boundary_delivered,
            expected_leaf_delivered - (CHILD_BRIDGES - 1) * LEAF_PORTS_PER_CHILD
        );

        for (leaf_idx, sock) in boundary_socks {
            table.close(sock.id);
            let _ = crate::igmp::leave_group(
                leaf_peer_ns[leaf_idx],
                mcast_dst,
                leaf_peer_ifs[leaf_idx],
            );
            crate::firewall::firewall_remove_ns(leaf_peer_ns[leaf_idx]);
        }
        for i in 0..leaf_peer_ns.len() {
            let (c_ns, src_if) = leaf_src_ports[i];
            let _ = crate::veth::delete_veth_link(c_ns, src_if);
        }
        for i in 0..CHILD_BRIDGES {
            let _ = crate::veth::delete_veth_link(ns_root, root_ports[i]);
            let _ = crate::bridge::delete_bridge(child_ns_ids[i], child_br_ifs[i]);
            crate::firewall::firewall_remove_ns(child_ns_ids[i]);
        }
        let _ = crate::bridge::delete_bridge(ns_root, root_br);
        crate::firewall::firewall_remove_ns(ns_root);
    }

    #[test]
    fn net_tcp_stack10_virtual_hop_oom_and_typed_errors_and_ipv6_vlan_drop() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ns_a = 88_600u64;
        let ns_b = 88_601u64;
        let br = crate::bridge::create_bridge(ns_a, "oombr0").expect("bridge");
        crate::bridge::set_bridge_flags(ns_a, br, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("br up");
        crate::bridge::add_bridge_ipv4(ns_a, br, Ipv4Addr::new(10, 241, 0, 1), 24).expect("br ip");
        let (va, vb) = crate::veth::create_veth_pair(ns_a, "ooma0", ns_b, "oomb0").expect("veth");
        crate::veth::set_veth_flags(ns_a, va, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("va up");
        crate::veth::set_veth_flags(ns_b, vb, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vb up");
        crate::bridge::add_bridge_port(ns_a, br, va).expect("enslave");

        // 1. Bridge clone OOM must account tx_dropped + global drop and return TxError::NoMemory.
        let udp = crate::udp::build_udp_datagram(
            Ipv4Addr::new(10, 241, 0, 1),
            Ipv4Addr::new(10, 241, 0, 2),
            5000,
            5001,
            b"oom-clone",
        )
        .expect("udp");
        let ip_hdr = crate::ipv4::build_ipv4_header(
            Ipv4Addr::new(10, 241, 0, 1),
            Ipv4Addr::new(10, 241, 0, 2),
            Ipv4Proto::Udp,
            udp.len() as u16,
            64,
        );
        let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("ip pkt");
        let drops_before = NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed);
        WirePacket::fail_next_admission_for_test();
        let mut q = VirtualHopQueue::new();
        assert_eq!(
            dispatch_ipv4_out_virtual(ns_a, br, ip_pkt, 400, &mut q, false, None, 0),
            Err(TxError::NoMemory)
        );
        let va_snap = crate::veth::lookup_veth_by_index(ns_a, va).expect("va snap");
        assert_eq!(va_snap.tx_packets, 0);
        assert_eq!(va_snap.tx_dropped, 1);
        assert_eq!(
            NET_RX_SOFTIRQ_STATS.dropped.load(Ordering::Relaxed),
            drops_before + 1
        );
        let br_snap_oom = crate::bridge::lookup_bridge_by_index(ns_a, br).expect("br snap");
        assert_eq!(
            br_snap_oom.tx_packets, 0,
            "bridge master tx_packets must remain 0 when all egress ports fail"
        );
        assert_eq!(
            br_snap_oom.tx_bytes, 0,
            "bridge master tx_bytes must remain 0 when all egress ports fail"
        );

        // 1b. Bridge with only an MTU-ineligible veth port returns InvalidBuffer without
        //     recording bridge master TX counters.
        crate::veth::set_veth_mtu(ns_a, va, crate::route::MIN_ETH_MTU).expect("low mtu");
        let udp_large = crate::udp::build_udp_datagram(
            Ipv4Addr::new(10, 241, 0, 1),
            Ipv4Addr::new(10, 241, 0, 2),
            5000,
            5001,
            &[0x55u8; 600],
        )
        .expect("udp large");
        let ip_hdr_large = crate::ipv4::build_ipv4_header(
            Ipv4Addr::new(10, 241, 0, 1),
            Ipv4Addr::new(10, 241, 0, 2),
            Ipv4Proto::Udp,
            udp_large.len() as u16,
            64,
        );
        let ip_pkt_mtu = WirePacket::try_from_slices(&[&ip_hdr_large, udp_large.as_slice()])
            .expect("ip pkt mtu");
        let mut q_mtu = VirtualHopQueue::new();
        assert_eq!(
            dispatch_ipv4_out_virtual(ns_a, br, ip_pkt_mtu, 400, &mut q_mtu, false, None, 0),
            Err(TxError::MessageTooLarge)
        );
        assert_eq!(
            crate::bridge::lookup_bridge_by_index(ns_a, br)
                .expect("br snap")
                .tx_packets,
            0
        );
        crate::veth::set_veth_mtu(ns_a, va, 1500).expect("restore mtu");

        // 1c. Bridge with only a down veth port returns LinkDown without recording
        //     bridge master TX counters.
        crate::veth::set_veth_flags(ns_a, va, 0, crate::route::IFF_UP).expect("va down");
        let ip_pkt_down =
            WirePacket::try_from_slices(&[&ip_hdr, udp.as_slice()]).expect("ip pkt down");
        let mut q_down = VirtualHopQueue::new();
        assert_eq!(
            dispatch_ipv4_out_virtual(ns_a, br, ip_pkt_down, 400, &mut q_down, false, None, 0),
            Err(TxError::LinkDown)
        );
        assert_eq!(
            crate::bridge::lookup_bridge_by_index(ns_a, br)
                .expect("br snap")
                .tx_packets,
            0
        );
        crate::veth::set_veth_flags(ns_a, va, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("va up restore");

        // 1d. AF_PACKET transmit_packet_frame on a bridge with a single full TAP port
        //     must propagate QueueFull (never false Ok(())) and leave bridge master stats unchanged.
        let br_tap = crate::bridge::create_bridge(ns_a, "oombrtap0").expect("br_tap");
        crate::bridge::set_bridge_flags(ns_a, br_tap, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("br_tap up");
        let tap_info = crate::tuntap::attach_or_create_tuntap(
            ns_a,
            "oomtap0",
            crate::tuntap::IFF_TAP | crate::tuntap::IFF_NO_PI,
        )
        .expect("create tap");
        crate::tuntap::set_tuntap_flags(
            ns_a,
            tap_info.ifindex,
            crate::route::IFF_UP,
            crate::route::IFF_UP,
        )
        .expect("tap up");
        crate::bridge::add_bridge_port(ns_a, br_tap, tap_info.ifindex).expect("enslave tap");
        let mut raw_l2 = [0u8; 60];
        raw_l2[0..6].copy_from_slice(&[0xff; 6]);
        raw_l2[6..12].copy_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
        raw_l2[12..14].copy_from_slice(&0x88b5u16.to_be_bytes());
        for _ in 0..crate::tuntap::MAX_TUNTAP_RX_PACKETS {
            crate::tuntap::enqueue_kernel_to_tuntap(ns_a, tap_info.ifindex, &raw_l2, 0x88b5)
                .expect("fill tap");
        }
        assert_eq!(
            transmit_packet_frame(ns_a, br_tap, &raw_l2),
            Err(TxError::QueueFull)
        );
        assert_eq!(
            crate::bridge::lookup_bridge_by_index(ns_a, br_tap)
                .expect("br_tap snap")
                .tx_packets,
            0
        );

        // 1e. Direct IPv6 TAP enqueue maps TunTapError via tuntap_err_to_tx_error.
        let mut eth_v6_tap = [0u8; ETH_HEADER_SIZE + 40];
        eth_v6_tap[0..6].copy_from_slice(&[0x02, 0, 0, 0, 0, 2]);
        eth_v6_tap[6..12].copy_from_slice(&[0x02, 0, 0, 0, 0, 1]);
        eth_v6_tap[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        eth_v6_tap[ETH_HEADER_SIZE] = 0x60;
        let v6_tap_frame = WirePacket::try_copy_from_slice(&eth_v6_tap).expect("v6 tap frame");
        let mut q6_tap = Ipv6VirtualHopQueue::new();
        assert_eq!(
            transmit_ipv6_eth_frame_step(
                ns_a,
                tap_info.ifindex,
                v6_tap_frame,
                400,
                0,
                &mut q6_tap,
                false,
            ),
            Err(TxError::QueueFull)
        );
        assert_eq!(
            tuntap_err_to_tx_error(crate::tuntap::TunTapError::NoMemory),
            TxError::NoMemory
        );
        let _ = crate::tuntap::detach_tuntap(ns_a, tap_info.ifindex);
        let _ = crate::bridge::delete_bridge(ns_a, br_tap);

        // 2. IPv6 VLAN-over-veth rejection at exceeded depth must NOT increment VLAN TX stats.
        let vlan_if =
            crate::vlan::create_vlan(ns_a, "ooma0.100", va, 100, va_snap.mac, va_snap.mtu)
                .expect("vlan");
        crate::vlan::set_vlan_flags(ns_a, vlan_if, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan up");
        let mut eth_v6 = [0u8; ETH_HEADER_SIZE + 40];
        eth_v6[0..6].copy_from_slice(&[0x02, 0, 0, 0, 0, 2]);
        eth_v6[6..12].copy_from_slice(&[0x02, 0, 0, 0, 0, 1]);
        eth_v6[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        eth_v6[ETH_HEADER_SIZE] = 0x60; // IPv6 version 6
        let v6_frame = WirePacket::try_copy_from_slice(&eth_v6).expect("v6 frame");
        let mut q6 = Ipv6VirtualHopQueue::new();
        assert_eq!(
            transmit_ipv6_eth_frame_step(
                ns_a,
                vlan_if,
                v6_frame,
                401,
                MAX_IPV6_FORWARD_DEPTH,
                &mut q6,
                false,
            ),
            Err(TxError::QueueFull)
        );
        let vlan_snap = crate::vlan::lookup_vlan_by_index(ns_a, vlan_if).expect("vlan snap");
        assert_eq!(
            vlan_snap.tx_packets, 0,
            "rejected IPv6 VLAN hop must not record VLAN TX packets"
        );
        assert_eq!(
            vlan_snap.tx_bytes, 0,
            "rejected IPv6 VLAN hop must not record VLAN TX bytes"
        );
        let va_after_v6 = crate::veth::lookup_veth_by_index(ns_a, va).expect("va snap");
        // 1 from clone OOM + 1 from MTU mismatch + 1 from IPv6 VLAN depth drop = 3
        assert_eq!(va_after_v6.tx_dropped, 3);

        let _ = crate::vlan::delete_vlan(ns_a, vlan_if);
        let _ = crate::veth::delete_veth_link(ns_a, va);
        let _ = crate::bridge::delete_bridge(ns_a, br);
        crate::firewall::firewall_remove_ns(ns_a);
        crate::firewall::firewall_remove_ns(ns_b);
    }

    #[test]
    fn net_tcp_stack10_ipv4_reply_resets_forwarding_depth_independently() {
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ns_a = 88_610u64;
        let ns_b = 0u64;
        let (va, vb) = crate::veth::create_veth_pair(ns_a, "dpa0", ns_b, "dpb0").expect("veth");
        crate::veth::set_veth_flags(ns_a, va, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("va up");
        crate::veth::set_veth_flags(ns_b, vb, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vb up");
        let ip_a = Ipv4Addr::new(10, 242, 0, 1);
        let ip_b = Ipv4Addr::new(10, 242, 0, 2);
        let port_a = 44_444u16;
        let port_b = 8080u16;
        crate::veth::add_veth_ipv4(ns_a, va, ip_a, 24).expect("va ip");
        crate::veth::add_veth_ipv4(ns_b, vb, ip_b, 24).expect("vb ip");
        let route_dst = Ipv4Addr::new(10, 242, 0, 0);
        root_add_v4_route(crate::route::Ipv4RouteEntry {
            dst: route_dst,
            prefix_len: 24,
            gateway: None,
            ifindex: vb,
            metric: 10,
            flags: crate::route::RTF_UP,
        })
        .expect("add reply route");

        // Establish a tracked TCP flow in root ns (`ns_b = 0`) so both ingress
        // and the routed ACK reply match default ESTABLISHED rules with zero
        // root firewall mutation.
        let _ = crate::conntrack::ct_egress_tcp(
            ns_b,
            ip_b,
            ip_a,
            port_b,
            port_a,
            TCP_FLAG_SYN,
            0,
            500,
            || Ok::<(), ()>(()),
        );
        let _ = crate::conntrack::ct_process_tcp(
            ns_b,
            ip_a,
            ip_b,
            port_a,
            port_b,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            0,
            501,
        );
        let _ = crate::conntrack::ct_egress_tcp(
            ns_b,
            ip_b,
            ip_a,
            port_b,
            port_a,
            TCP_FLAG_ACK,
            0,
            502,
            || Ok::<(), ()>(()),
        );

        let table = socket_table();
        let proc_ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let sock = table
            .create_tcp_socket_in_domain(
                crate::SocketDomain::Inet4,
                crate::SocketLabel {
                    creator: proc_ctx,
                    secmark: 0,
                },
                NamespaceId(ns_b),
            )
            .expect("create tcp sock");
        let mut tcb =
            crate::tcp::TcpControlBlock::new_server(ip_b, port_b, ip_a, port_a, 1000, 2000);
        tcb.state = crate::tcp::TcpState::Established;
        tcb.snd_nxt = 1001;
        tcb.snd_una = 1001;
        tcb.rcv_nxt = 2001;
        table.install_established_tcp_for_test(&sock, tcb);

        // Build an inbound TCP data segment arriving at ns_b at the maximum
        // permitted forwarding depth (MAX_VETH_FORWARD_DEPTH - 1 = 15).
        let tcp_seg = crate::tcp::build_tcp_segment(
            ip_a,
            ip_b,
            port_a,
            port_b,
            2001,
            1001,
            TCP_FLAG_ACK | crate::TCP_FLAG_PSH,
            65535,
            b"depth-reset",
        );
        let ip_hdr =
            crate::ipv4::build_ipv4_header(ip_a, ip_b, Ipv4Proto::Tcp, tcp_seg.len() as u16, 64);
        let ip_pkt = WirePacket::try_from_slices(&[&ip_hdr, tcp_seg.as_slice()]).expect("ip pkt");
        let va_snap = crate::veth::lookup_veth_by_index(ns_a, va).expect("va");
        let vb_snap = crate::veth::lookup_veth_by_index(ns_b, vb).expect("vb");

        let mut q = VirtualHopQueue::new();
        assert!(q
            .push(VethHop {
                dst_ns_id: ns_b,
                in_ifindex: vb,
                link_gen: None,
                src_mac: va_snap.mac,
                dst_mac: vb_snap.mac,
                vlan_id: None,
                depth: MAX_VETH_FORWARD_DEPTH - 1,
                ip_pkt,
            })
            .is_ok());
        deliver_veth_chain_queue(&mut q, 505);

        // The freshly generated TCP ACK reply must reset depth to 0 and traverse
        // vb -> va cleanly rather than being dropped at depth 16.
        let vb_after = crate::veth::lookup_veth_by_index(ns_b, vb).expect("vb after");
        let va_after = crate::veth::lookup_veth_by_index(ns_a, va).expect("va after");
        assert_eq!(
            vb_after.tx_packets, 1,
            "TCP ACK reply must transmit out vb at fresh depth 0"
        );
        assert_eq!(
            vb_after.tx_dropped, 0,
            "TCP ACK reply must not hit depth limit"
        );
        assert_eq!(va_after.rx_packets, 1, "TCP ACK reply must reach va");

        table.close(sock.id);
        let _ = root_del_v4_route(route_dst, 24, None);
        let _ = crate::veth::delete_veth_link(ns_a, va);
    }

    #[test]
    fn net_tcp_stack11_backpressure_wakes_vlan_tap_ipv6_depth_and_batch_owner_gen() {
        let _fq_serial = crate::SOCKET_PAYLOAD_HEAVY_TEST_LOCK.lock();
        let _serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. C-M2: AF_PACKET VLAN-over-TAP full queue must propagate TxError::QueueFull
        //    (not NoBuffers), leave VLAN TX counters unchanged, and emit no outgoing tap.
        let ns_a = 88_611u64;
        let tap_info = crate::tuntap::attach_or_create_tuntap(
            ns_a,
            "vtap0",
            crate::tuntap::IFF_TAP | crate::tuntap::IFF_NO_PI,
        )
        .expect("create tap");
        crate::tuntap::set_tuntap_flags(
            ns_a,
            tap_info.ifindex,
            crate::route::IFF_UP,
            crate::route::IFF_UP,
        )
        .expect("tap up");
        let tap_mac = EthAddr([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0xee]);
        let vlan_tap =
            crate::vlan::create_vlan(ns_a, "vtap0.200", tap_info.ifindex, 200, tap_mac, 1500)
                .expect("vlan on tap");
        crate::vlan::set_vlan_flags(ns_a, vlan_tap, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan up");
        // C-R2-m3: Attach a real AF_PACKET observer on `vlan_tap` to verify that
        // neither QueueFull nor MessageTooLarge emits an outgoing packet tap.
        let obs_sock = crate::packet_sock::create_packet_socket(
            ns_a,
            crate::packet_sock::PacketSockKind::PacketRaw,
            crate::packet_sock::ETH_P_ALL,
        )
        .expect("create AF_PACKET observer");
        crate::packet_sock::bind_packet_ll(obs_sock, vlan_tap, crate::packet_sock::ETH_P_ALL)
            .expect("bind AF_PACKET observer to vlan_tap");
        let mut frame = [0u8; 64];
        frame[0..6].copy_from_slice(&[0xff; 6]);
        frame[6..12].copy_from_slice(&tap_mac.0);
        frame[12..14].copy_from_slice(&0x88b5u16.to_be_bytes());
        for _ in 0..crate::tuntap::MAX_TUNTAP_RX_PACKETS {
            crate::tuntap::enqueue_kernel_to_tuntap(ns_a, tap_info.ifindex, &frame, 0x88b5)
                .expect("fill tap");
        }
        assert_eq!(
            transmit_packet_frame(ns_a, vlan_tap, &frame),
            Err(TxError::QueueFull)
        );
        let vlan_snap = crate::vlan::lookup_vlan_by_index(ns_a, vlan_tap).expect("vlan snap");
        assert_eq!(vlan_snap.tx_packets, 0);
        assert_eq!(vlan_snap.tx_bytes, 0);
        let mut cap_buf = [0u8; 128];
        assert!(
            matches!(
                crate::packet_sock::recv_packet_socket(obs_sock, &mut cap_buf, false),
                Err(crate::packet_sock::PacketSockError::WouldBlock)
            ),
            "QueueFull on VLAN-over-TAP must not emit an outgoing AF_PACKET tap"
        );

        // B2-2: Oversized payload on VLAN-over-TAP returns MessageTooLarge (EMSGSIZE).
        let mut big_frame = alloc::vec![0u8; ETH_HEADER_SIZE + 1600];
        big_frame[0..6].copy_from_slice(&[0xff; 6]);
        big_frame[6..12].copy_from_slice(&tap_mac.0);
        big_frame[12..14].copy_from_slice(&0x88b5u16.to_be_bytes());
        assert_eq!(
            transmit_packet_frame(ns_a, vlan_tap, &big_frame),
            Err(TxError::MessageTooLarge)
        );
        assert!(
            matches!(
                crate::packet_sock::recv_packet_socket(obs_sock, &mut cap_buf, false),
                Err(crate::packet_sock::PacketSockError::WouldBlock)
            ),
            "MessageTooLarge on VLAN-over-TAP must not emit an outgoing AF_PACKET tap"
        );
        crate::packet_sock::close_packet_socket(obs_sock);
        let _ = crate::vlan::delete_vlan(ns_a, vlan_tap);
        let _ = crate::tuntap::detach_tuntap(ns_a, tap_info.ifindex);

        // 2. C-M3 & C-R2-M1: transmit_tcp_batch_paced_for_socket rejects zero conn_gen
        //    on owned calls, rejects stale/closed owner generations fail-closed on both
        //    paced and direct branches, and transmit_tcp_batch_opts_pinned stops
        //    submitting once owner generation is invalidated.
        let mut segs = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        segs.try_push(WirePacket::try_copy_from_slice(&[0u8; 20]).expect("seg"))
            .map_err(|(e, _)| e)
            .expect("push seg");
        assert_eq!(
            transmit_tcp_batch_paced_for_socket(
                Some((42, 0)),
                Some(Ipv4Addr::new(10, 0, 0, 1)),
                Ipv4Addr::new(198, 51, 100, 99),
                segs,
                1460,
                1_000_000,
                1_000_000,
                ns_a,
                64,
            ),
            Err(TxError::InvalidBuffer)
        );
        let mut segs2 = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        segs2
            .try_push(WirePacket::try_copy_from_slice(&[0u8; 20]).expect("seg2"))
            .map_err(|(e, _)| e)
            .expect("push seg2");
        assert_eq!(
            transmit_tcp_batch_paced_for_socket(
                Some((999_999, 123)),
                Some(Ipv4Addr::new(10, 0, 0, 1)),
                Ipv4Addr::new(198, 51, 100, 99),
                segs2,
                1460,
                1_000_000,
                1_000_000,
                ns_a,
                64,
            ),
            Err(TxError::LinkDown)
        );
        // Direct-branch generation enforcement (`transmit_tcp_batch_opts_pinned` and
        // `pacing_rate_bps == 0` / local-route direct dispatch).
        let mut segs_direct = mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        segs_direct
            .try_push(WirePacket::try_copy_from_slice(&[0u8; 20]).expect("seg_d1"))
            .map_err(|(e, _)| e)
            .expect("push seg_d1");
        segs_direct
            .try_push(WirePacket::try_copy_from_slice(&[0u8; 20]).expect("seg_d2"))
            .map_err(|(e, _)| e)
            .expect("push seg_d2");
        assert_eq!(
            transmit_tcp_batch_opts_pinned(
                Some(Ipv4Addr::new(127, 0, 0, 1)),
                Ipv4Addr::new(127, 0, 0, 1),
                segs_direct.as_slice(),
                1460,
                ns_a,
                64,
                None,
                Some((999_999, 123)),
            ),
            Err(TxError::LinkDown),
            "direct batch helper must abort immediately when owner generation is not live"
        );
        assert_eq!(
            transmit_tcp_batch_paced_for_socket(
                Some((999_999, 123)),
                Some(Ipv4Addr::new(127, 0, 0, 1)),
                Ipv4Addr::new(127, 0, 0, 1),
                segs_direct,
                1460,
                0,
                1_000_000,
                ns_a,
                64,
            ),
            Err(TxError::LinkDown),
            "unpaced/local direct branch must reject stale owner generation"
        );

        // 3. C-M1: >32 distinct callbacks with backpressure + speculative rollback
        //    where a newly-arriving new_active flow (33) preempts old_active flow (32):
        //    must wake all actually settled sockets (including 33!) and never emit
        //    spurious wakes for deferred (31) or rolled-back (32) sockets.
        let _ = crate::qdisc::fq_drain_ready_tcp_v4(
            u64::MAX - 1,
            crate::qdisc::FQ_DEFAULT_PLIMIT,
            |_| {},
        );
        let _ = crate::qdisc::fq_gc_idle_flows(u64::MAX - 1, crate::qdisc::FQ_MAX_FLOWS);
        let t0 = 5_000_000_000u64;
        let mk_paced = |idx: u64| crate::qdisc::FqTxTcpSegment {
            sock_id: Some(7000 + idx),
            conn_gen: 100 + idx,
            src_ip: Some(Ipv4Addr::new(10, 0, 0, 1)),
            dst_ip: Ipv4Addr::new(198, 51, 100, 10),
            net_ns_id: ns_a,
            ttl: 64,
            mss: 1460,
            tx_device_pin: None,
            segment: WirePacket::try_copy_from_slice(&[idx as u8; 40]).expect("seg"),
        };
        // Pre-demote flow 32 into `old_active` by exhausting its initial quantum
        // (`FQ_DEFAULT_INITIAL_QUANTUM = 15_000 B`), and place its remaining packet
        // at `t0 + 1_000` (`Throttled`) so flows 1..=31 are served first before
        // old_active flow 32 matures at callback #32.
        for _ in 0..12 {
            let big = crate::qdisc::FqTxTcpSegment {
                segment: WirePacket::try_copy_from_slice(&[32u8; 1460]).expect("big32"),
                ..mk_paced(32)
            };
            crate::qdisc::fq_enqueue_tcp_v4(0x9000 + 32, big, 0, t0)
                .map_err(|(e, _)| e)
                .expect("enqueue 32");
        }
        crate::qdisc::fq_enqueue_tcp_v4(0x9000 + 32, mk_paced(32), 0, t0 + 1_000)
            .map_err(|(e, _)| e)
            .expect("enqueue 32 future");
        assert_eq!(crate::qdisc::fq_drain_ready_tcp_v4(t0, 12, |_| {}), 12);
        // Enqueue 31 fresh flows (1..=31) in `new_active`.
        for idx in 1u64..=31 {
            crate::qdisc::fq_enqueue_tcp_v4(0x9000 + idx, mk_paced(idx), 0, t0)
                .map_err(|(e, _)| e)
                .expect("enqueue");
        }
        let mut wake_buf: [crate::qdisc::FqSettledWake; 32] = [(0, 0, None); 32];
        let mut wake_count = 0usize;
        let mut held_bp: Option<crate::qdisc::FqInflightItem<crate::qdisc::FqTxTcpSegment>> = None;
        let mut did_rollback = false;
        let mut callback_seen = 0usize;
        let settled = crate::qdisc::fq_drain_ready_tcp_v4_with_backpressure_wakes(
            t0,
            32,
            &mut wake_buf,
            &mut wake_count,
            |ev| match ev {
                Some(tok) => {
                    callback_seen += 1;
                    let tag = tok.item.payload.segment.as_slice()[0];
                    if tag == 31 && !did_rollback {
                        held_bp = Some(tok);
                        // Advance drainer's effective clock to `t0 + 1_000` so old_active
                        // flow 32 matures and is popped as callback #32.
                        let _ = crate::qdisc::fq_drain_ready_tcp_v4(t0 + 1_000, 1, |_| {});
                        crate::qdisc::FqDrainStepOutcome::ok()
                    } else if let Some(a) = held_bp.take() {
                        // Flow 31 hits QueueFull (deferred), old_active flow 32 gets
                        // zero-delay speculative rollback (refunding 1 attempt), AND
                        // new_active flow 33 arrives concurrently so it preempts flow 32!
                        did_rollback = true;
                        crate::qdisc::fq_enqueue_tcp_v4(0x9000 + 33, mk_paced(33), 0, t0 + 1_000)
                            .map_err(|(e, _)| e)
                            .expect("enqueue concurrent flow 33");
                        let mut out = crate::qdisc::FqDrainStepOutcome::ok();
                        out.backpressured = true;
                        out.requeue.try_push(a).map_err(|(e, _)| e).expect("rq 31");
                        out.single_requeue = Some((tok, false));
                        out
                    } else {
                        crate::qdisc::FqDrainStepOutcome::settled_ok(&tok)
                    }
                }
                None => crate::qdisc::FqDrainStepOutcome::ok(),
            },
        );
        // 33 distinct callbacks occurred (1..=30, 31 deferred, 32 rolled back, 33 settled):
        // exactly 31 sockets settled (1..=30 + 33), zero overflow, and neither deferred 31
        // nor rolled-back 32 received a spurious wakeup!
        assert_eq!(callback_seen, 33);
        assert_eq!(settled, 31);
        assert_eq!(wake_count, 31);
        assert!(!wake_buf[..wake_count]
            .iter()
            .any(|&(sid, _, _)| sid == 7000 + 31));
        assert!(!wake_buf[..wake_count]
            .iter()
            .any(|&(sid, _, _)| sid == 7000 + 32));
        assert!(wake_buf[..wake_count]
            .iter()
            .any(|&(sid, _, _)| sid == 7000 + 33));
        let _ = crate::qdisc::fq_drain_ready_tcp_v4(
            u64::MAX - 1,
            crate::qdisc::FQ_DEFAULT_PLIMIT,
            |_| {},
        );
        let _ = crate::qdisc::fq_gc_idle_flows(u64::MAX - 1, crate::qdisc::FQ_MAX_FLOWS);

        // 4. C-m2 & C-R2-m3: AF_PACKET IPv6 VLAN-over-veth initializes receiving-veth
        //    depth to 1 (not 0), verified at the real `MAX_IPV6_FORWARD_DEPTH` (8)
        //    boundary across a 9-veth / 8-bridge chain: hop 8 (`v[7].1`) succeeds while
        //    hop 9 (`v[8].0 -> v[8].1`) is dropped as depth 9 > MAX_IPV6_FORWARD_DEPTH.
        let chain_len = usize::from(MAX_IPV6_FORWARD_DEPTH) + 1; // 9 veth pairs, 8 bridges
        let mut veths = alloc::vec::Vec::with_capacity(chain_len);
        let mut bridges = alloc::vec::Vec::with_capacity(chain_len - 1);
        for i in 0..chain_len {
            let a_name = alloc::format!("v6ca{i}");
            let b_name = alloc::format!("v6cb{i}");
            let (va, vb) =
                crate::veth::create_veth_pair(ns_a, &a_name, ns_a, &b_name).expect("chain veth");
            crate::veth::set_veth_flags(ns_a, va, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("va up");
            crate::veth::set_veth_flags(ns_a, vb, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("vb up");
            veths.push((va, vb));
        }
        for i in 0..(chain_len - 1) {
            let br_name = alloc::format!("v6br{i}");
            let br = crate::bridge::create_bridge(ns_a, &br_name).expect("chain br");
            crate::bridge::set_bridge_flags(ns_a, br, crate::route::IFF_UP, crate::route::IFF_UP)
                .expect("br up");
            crate::bridge::add_bridge_port(ns_a, br, veths[i].1).expect("attach vb");
            crate::bridge::add_bridge_port(ns_a, br, veths[i + 1].0).expect("attach next va");
            bridges.push(br);
        }
        let va0 = veths[0].0;
        let va0_snap = crate::veth::lookup_veth_by_index(ns_a, va0).expect("va0 snap");
        let vlan_v6 = crate::vlan::create_vlan(ns_a, "v6ca0.300", va0, 300, va0_snap.mac, 1500)
            .expect("vlan v6");
        crate::vlan::set_vlan_flags(ns_a, vlan_v6, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("vlan v6 up");
        let mut eth_v6 = [0u8; ETH_HEADER_SIZE + 40];
        eth_v6[0..6].copy_from_slice(&[0x02, 0, 0, 0, 0, 0x99]);
        eth_v6[6..12].copy_from_slice(&va0_snap.mac.0);
        eth_v6[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        eth_v6[ETH_HEADER_SIZE] = 0x60;
        assert_eq!(transmit_packet_frame(ns_a, vlan_v6, &eth_v6), Ok(()));
        assert_eq!(
            crate::vlan::lookup_vlan_by_index(ns_a, vlan_v6)
                .expect("vlan v6 snap")
                .tx_packets,
            1
        );
        // Hop 8 (`veths[7].1`, depth == MAX_IPV6_FORWARD_DEPTH == 8) must succeed.
        assert_eq!(
            crate::veth::lookup_veth_by_index(ns_a, veths[chain_len - 2].1)
                .expect("hop 8 peer")
                .rx_packets,
            1,
            "hop 8 (depth == MAX_IPV6_FORWARD_DEPTH) must deliver"
        );
        // Hop 9 (`veths[8].0 -> veths[8].1`, depth == 9 > 8) must be rejected;
        // if AF_PACKET VLAN-over-veth started at depth 0, hop 9 would have been depth 8!
        assert_eq!(
            crate::veth::lookup_veth_by_index(ns_a, veths[chain_len - 1].0)
                .expect("hop 9 tx")
                .tx_dropped,
            1,
            "hop 9 must drop at depth 9 > MAX_IPV6_FORWARD_DEPTH (proving initial depth == 1)"
        );
        assert_eq!(
            crate::veth::lookup_veth_by_index(ns_a, veths[chain_len - 1].1)
                .expect("hop 9 rx")
                .rx_packets,
            0,
            "hop 9 peer must not receive past MAX_IPV6_FORWARD_DEPTH"
        );
        let _ = crate::vlan::delete_vlan(ns_a, vlan_v6);
        for br in bridges {
            let _ = crate::bridge::delete_bridge(ns_a, br);
        }
        for (va, _) in veths {
            let _ = crate::veth::delete_veth_link(ns_a, va);
        }

        // 5. C-R3-m2: IPv6 bridge-to-TAP port MTU rejection must return MessageTooLarge
        //    even when the bridge master's MTU accepts the frame.
        let br_tap6 = crate::bridge::create_bridge(ns_a, "v6brtap").expect("v6brtap");
        crate::bridge::set_bridge_flags(ns_a, br_tap6, crate::route::IFF_UP, crate::route::IFF_UP)
            .expect("v6brtap up");
        let tap6 = crate::tuntap::attach_or_create_tuntap(
            ns_a,
            "v6tapmtu",
            crate::tuntap::IFF_TAP | crate::tuntap::IFF_NO_PI,
        )
        .expect("v6tapmtu");
        crate::tuntap::set_tuntap_flags(
            ns_a,
            tap6.ifindex,
            crate::route::IFF_UP,
            crate::route::IFF_UP,
        )
        .expect("v6tapmtu up");
        crate::tuntap::set_tuntap_mtu(ns_a, tap6.ifindex, 1280).expect("set tap6 mtu");
        crate::bridge::add_bridge_port(ns_a, br_tap6, tap6.ifindex).expect("attach tap6");
        let mut big_v6 = alloc::vec![0u8; ETH_HEADER_SIZE + 1320];
        big_v6[0..6].copy_from_slice(&[0xff; 6]);
        big_v6[6..12].copy_from_slice(&[0x02, 0, 0, 0, 0, 0xaa]);
        big_v6[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        big_v6[ETH_HEADER_SIZE] = 0x60;
        let big_v6_pkt = WirePacket::try_copy_from_slice(&big_v6).expect("big v6 pkt");
        let mut q_br6 = Ipv6VirtualHopQueue::new();
        assert_eq!(
            transmit_ipv6_eth_frame_step(ns_a, br_tap6, big_v6_pkt, 1320, 0, &mut q_br6, false),
            Err(TxError::MessageTooLarge),
            "IPv6 bridge-to-TAP port MTU overflow must return MessageTooLarge"
        );
        let _ = crate::bridge::delete_bridge(ns_a, br_tap6);
        let _ = crate::tuntap::detach_tuntap(ns_a, tap6.ifindex);
    }
}
